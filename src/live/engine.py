"""演示系统的后台：模拟用户在刷，手机上的真人也在刷，所有行为都走 Kafka → Flink → Redis → 模型。"""
import json
import threading
import time
import traceback
from collections import Counter, deque

import numpy as np
import redis
import torch
from confluent_kafka import Producer

from src import stream
from src.ab import mean_interval, ratio_interval
from src.dataset import HISTORY
from src.incremental import IncrementalTrainer
from src.live.recommend import ARCHITECTURES, CHANNELS, DEEP, Recommender
from src.live.simulator import SimulatedUser, feedback_events
from src.train import DEVICE

PLAY_SPEED = 5          # 播放加速：现实 1 秒 = 视频 5 秒
BOTS = 75               # 同时在刷的模拟用户。谁离开了，就换一个新用户进来
UPDATE_SECONDS = 10     # 每 10 秒用新样本更新一次模型
SHORT, LONG = stream.LIVE["short_s"], stream.LIVE["long_s"]
KPI_SECONDS = 60
ARM_USERS = 2000        # 五组对比只看每组最近离开的 2000 个用户，模型一直在学，太早的不代表现在
STUCK_SECONDS = 90      # 等反馈的曝光最多画 90 秒。正常约 38 秒就变成样本，超过说明 Flink 停了


def clean(values):
    """区间可能是 NaN（人太少），JSON 里没有 NaN，换成 None。"""
    return [None if np.isnan(v) else round(v, 4) for v in values]


def now_ms():
    return time.time_ns() // 1_000_000


class Engine:
    def __init__(self):
        self.r = Recommender()
        self.redis = redis.Redis(host="127.0.0.1", port=6379, decode_responses=True)
        self.producer = Producer({"bootstrap.servers": stream.BROKER, "linger.ms": 5})
        self.rng = np.random.default_rng()
        self.lock, self.model_lock = threading.RLock(), threading.Lock()
        self.next_exposure = now_ms()       # 用时间起步，重启后编号也不会重复
        self.next_user = int(time.time()) % 100_000_000 * 10  # 同理，否则新用户会继承 Redis 里旧用户的兴趣
        self.sessions, self.pending, self.waiting = {}, {}, {}
        self.undecided = {}                 # 还在等反馈的曝光：编号 → [曝光时间, 有没有长播]
        self.bots = []
        self.shown = np.zeros(len(self.r.videos))
        self.samples = deque()              # 最近的样本，算业务指标
        self.bot_arch, self.left = {}, {}   # 模拟用户分在哪组；离开时自己记下的总数，用来核对 Flink
        self.finished = {a: deque(maxlen=ARM_USERS) for a in ARCHITECTURES}  # 每组离开的用户：(条数, 长播, 秒)
        self.recent_sessions = deque()      # (离开时间, 秒)，算看板上的人均时长
        self.session_check = Counter()
        self.to_learn, self.trained_at, self.last_sample = [], time.time(), None
        self.trainers = {n: IncrementalTrainer(self.r.models[n], lr=1e-4) for n in DEEP}
        self.learned = {"version": 0, "samples": 0, "at": None, "ms": None}
        self.delays = {"action": deque(maxlen=200), "sample": deque(maxlen=200)}
        self.sent = Counter()
        self.history_line = deque(maxlen=180)
        self.traces = deque(maxlen=400)
        self.trace_id = 0
        self.hot, self.window_end = self.r.base_rate.copy(), 0
        self.errors = deque(maxlen=5)
        self.running = True

    def start(self):
        for target in (self.consume_loop, self.bot_loop, self.clock_loop):
            threading.Thread(target=self.guard, args=(target,), daemon=True).start()

    def guard(self, target):
        """后台线程出错时不能悄悄死掉：记下来，看板上会显示。"""
        while self.running:
            try:
                target()
            except Exception as error:
                self.errors.append(f"{target.__name__}: {error}")
                traceback.print_exc()
                time.sleep(1)

    # ---------- 给手机看的每一步 ----------
    def trace(self, session, station, ms, data):
        with self.lock:
            self.trace_id += 1
            self.traces.append({"id": self.trace_id, "session": session, "station": station,
                                "ms": round(ms, 1), "data": data})

    # ---------- 第一步：行为写进 Kafka ----------
    def produce(self, topic, row):
        """同一次曝光的消息都进同一个分区，保证先后顺序。"""
        self.producer.produce(topic, json.dumps(row).encode(), partition=row["exposure_id"] % stream.PARTITIONS[topic])
        self.producer.poll(0)
        self.sent[topic] += 1

    # ---------- 第三步：Flink 的结果写进 Redis ----------
    def save_action(self, row):
        """长播过的视频追加到用户的兴趣列表，只留最近 20 个。"""
        # Flink 重启后可能把同一条消息再发一次，set(nx=True) 只有第一次会成功
        if row["event"] == "long_view" and self.redis.set(f"done:{row['exposure_id']}", 1, nx=True, ex=600):
            key = f"user:{row['user_id']}:history"
            with self.redis.pipeline() as p:
                p.rpush(key, row["video_id"])
                p.ltrim(key, -HISTORY, -1)
                p.expire(key, 3600)
                p.execute()

    def save_windows(self, rows):
        """每个视频只存最新窗口。end_ms 一起存，读的时候才知道它有没有过期。"""
        with self.redis.pipeline() as p:
            for row in rows:
                p.hset(f"video:{row['video_id']}:{row['size_s']}s", mapping={k: row[k] for k in ("end_ms", "exposures", "click", "long_view", "like")})
            p.set("window_end", max(row["end_ms"] for row in rows))
            p.execute()

    def read_hot(self):
        """从 Redis 读最近 5 分钟的热度。这个窗口里没有曝光的视频，Flink 不会输出，旧值要当成 0。"""
        with self.redis.pipeline() as p:
            p.get("window_end")
            for v in self.r.videos:
                p.hgetall(f"video:{v}:{LONG}s")
            end, *rows = p.execute()
        end = int(end or 0)
        fresh = [row if row and int(row["end_ms"]) >= end - 2 * stream.LIVE["slide_s"] * 1000 else {} for row in rows]
        exposures, liked = (np.array([float(row.get(k, 0)) for row in fresh]) for k in ("exposures", "long_view"))
        self.hot, self.window_end = (liked + 20 * self.r.base_rate) / (exposures + 20), end
        return self.hot

    def read_history(self, user_id):
        return [int(v) for v in self.redis.lrange(f"user:{user_id}:history", 0, -1)]

    # ---------- 第四步：推荐下一条 ----------
    def show_next(self, user, session=None):
        """给 user 选下一条并记录曝光。user 是 {"id", "arch", "seen"}。"""
        started = time.perf_counter()
        history = self.read_history(user["id"])
        hot = self.read_hot() if session else self.hot
        read_ms = (time.perf_counter() - started) * 1000
        hour = time.localtime().tm_hour
        with self.model_lock:
            step = self.r.recommend(user["arch"], history, user["seen"], hot, self.shown, hour, self.rng)
        i = step["index"]
        with self.lock:
            self.next_exposure += 1
            exposure = {"exposure_id": self.next_exposure, "user_id": user["id"], "video_id": int(self.r.videos[i]), "exposure_ms": now_ms()}
            self.shown[i] += 1
            self.undecided[exposure["exposure_id"]] = [exposure["exposure_ms"], 0]
            # 存下打分那一刻的特征，等标签到了直接拿来训练，训练和线上就不会不一致
            self.pending[exposure["exposure_id"]] = (user["arch"], i, history, hour, session is None)
        if session:  # 记下这次召回的结果，看板上换模型时，同一批候选能再排一遍
            self.sessions[session]["last"] = {"channels": step["channels"], "history": history, "seen": list(user["seen"]), "hot": hot, "hour": hour}
        user["seen"].append(exposure["video_id"])
        self.produce("exposure", exposure)
        if session:
            interest = Counter(str(self.r.category[self.r.position[v]]) for v in history if v in self.r.position)
            self.trace(session, "redis", read_ms, {"key": f"user:{user['id']}:history", "history": history, "interest": dict(interest.most_common())})
            picked = {name: [int(self.r.videos[i]) for i, c in step["channels"].items() if c == name] for name in CHANNELS}
            self.trace(session, "recall", step["recall_ms"], {"pool": len(self.r.videos), "candidates": len(step["channels"]), "picked": picked})
            self.trace(session, "rank", step["rank_ms"], self.ranking(user["arch"], step))
            self.trace(session, "show", 0, {**self.card(i), "moved": step["moved"], "exposure": exposure})
        return exposure, i

    def ranking(self, arch, step):
        return {"arch": arch, "arch_name": ARCHITECTURES[arch], "ranking": [{**x, **self.card(x["index"])} for x in step["ranking"]]}

    def card(self, i):
        row = self.r.pool.iloc[i]
        return {"video_id": int(row["video_id"]), "title": row["title"], "category": row["category"], "seconds": int(row["seconds"])}

    def send_feedback(self, exposure_id, play_seconds, liked):
        events = feedback_events(play_seconds, liked)
        rows = [{"exposure_id": exposure_id, "event": e, "event_ms": now_ms(), "play_ms": int(play_seconds * 1000)} for e in [*events, "leave"]]
        for row in rows:
            self.produce("feedback", row)
        return rows

    # ---------- 手机 ----------
    def open_session(self, session, arch, persona=None):
        with self.lock:
            self.next_user += 1
            user = {"id": self.next_user, "arch": arch, "seen": []}
            interests = [persona] if persona else None
            self.sessions[session] = {"user": user, "lock": threading.Lock(), "ai": SimulatedUser(user["id"], np.random.default_rng(), interests, self.r.habits)}
        exposure, i = self.show_next(user, session)
        self.sessions[session]["now"] = (exposure["exposure_id"], i)
        return self.card(i) | {"user_id": user["id"]}

    def leave(self, session, play_seconds, liked):
        """用户划走了当前视频：上报行为，等 Flink 处理完，再推荐下一条。"""
        s = self.sessions[session]
        with s["lock"]:
            exposure_id, i = s["now"]
            play_seconds = min(max(play_seconds, 0), self.card(i)["seconds"])
            done = threading.Event()
            self.waiting[exposure_id] = (done, session, now_ms())
            started = time.perf_counter()
            rows = self.send_feedback(exposure_id, play_seconds, liked)
            self.producer.flush(2)
            self.trace(session, "action", 0, {**self.card(i), "play_seconds": round(play_seconds, 1), "events": [r["event"] for r in rows[:-1]]})
            self.trace(session, "kafka", (time.perf_counter() - started) * 1000, {"topic": "feedback", "messages": rows})
            in_time = done.wait(3)  # 等不到就用旧的兴趣先推荐，不能让用户干等
            self.waiting.pop(exposure_id, None)
            if not in_time:
                self.trace(session, "flink", 3000, {"timeout": True})
            exposure, i = self.show_next(s["user"], session)
            s["now"] = (exposure["exposure_id"], i)
        return self.card(i)

    def switch(self, session, arch):
        """换一个排序方法：刚才那批候选立刻重排一遍。人和候选都没变，变的只有模型。"""
        s = self.sessions[session]
        with s["lock"]:
            s["user"]["arch"] = arch
            with self.model_lock:
                step = self.r.rank(arch, **s["last"])
        return self.ranking(arch, step)

    def simulate(self, session):
        """让模拟用户决定当前视频看多久、点不点赞。"""
        s = self.sessions[session]
        i = s["now"][1]
        play, liked = s["ai"].watch(self.r.category[i], self.r.base_rate[i], self.card(i)["seconds"])
        return {"play_seconds": play, "liked": liked}

    # ---------- 模拟用户 ----------
    def new_bot(self, k):
        arch = list(ARCHITECTURES)[k % len(ARCHITECTURES)]  # 平均分到五组，就是一个小型 A/B 实验
        with self.lock:
            self.next_user += 1
            user_id = self.next_user
            self.bot_arch[user_id] = arch
        return {"id": user_id, "arch": arch, "seen": [], "ai": SimulatedUser(user_id, np.random.default_rng(), habits=self.r.habits),
                "until": time.time() + self.rng.random() * 5, "now": None, "watching": None}

    def bot_loop(self):
        bots = self.bots = [self.new_bot(k) for k in range(BOTS)]
        while self.running:
            for k, bot in enumerate(bots):
                if time.time() < bot["until"]:
                    continue
                if bot["now"]:
                    self.send_feedback(*bot["now"])
                    bot["now"] = None
                    ai = bot["ai"]
                    if ai.leaving:  # 连着几条不喜欢就走，换一个新用户
                        with self.lock:
                            self.left[bot["id"]] = (time.time(), (ai.views, ai.long_views, ai.play_ms))
                        bots[k] = self.new_bot(k)
                    else:
                        bot["until"] = time.time() + 0.4  # 留时间让 Flink 更新兴趣
                    continue
                exposure, i = self.show_next(bot)
                bot["watching"] = exposure["video_id"]
                play, liked = bot["ai"].watch(self.r.category[i], self.r.base_rate[i], self.card(i)["seconds"])
                bot["now"], bot["until"] = (exposure["exposure_id"], play, liked), time.time() + play / PLAY_SPEED
            time.sleep(0.02)

    # ---------- 读 Flink 的输出 ----------
    def consume_loop(self):
        consumer = stream.subscribe("user_action", "sample", "video_window", "user_session")
        while self.running:
            batch = stream.poll(consumer, timeout=0.03, limit=1000)
            windows = [row for topic, row in batch if topic == "video_window"]
            if windows:
                self.save_windows(windows)
            for topic, row in batch:
                if topic == "user_action":
                    self.on_action(row)
                elif topic == "sample":
                    self.on_sample(row)
                elif topic == "user_session":
                    self.on_session(row)
            if time.time() - self.trained_at >= UPDATE_SECONDS:
                self.update_models()
                self.trained_at = time.time()

    def on_action(self, row):
        self.save_action(row)
        if row["event"] == "long_view":
            with self.lock:
                if row["exposure_id"] in self.undecided:
                    self.undecided[row["exposure_id"]][1] = 1
        delay = now_ms() - row["event_ms"]
        self.delays["action"].append(delay)
        if row["event"] == "leave" and row["exposure_id"] in self.waiting:
            done, session, sent = self.waiting[row["exposure_id"]]
            self.trace(session, "flink", now_ms() - sent, {"topic": "user_action", "message": row})
            done.set()

    def on_sample(self, row):
        self.delays["sample"].append(now_ms() - row["exposure_ms"])
        self.last_sample = row
        with self.lock:
            self.undecided.pop(row["exposure_id"], None)
        known = self.pending.pop(row["exposure_id"], None)
        if not known:
            return  # 上一次运行留下的，或者重复的样本
        arch, i, history, hour, is_bot = known
        labels = (row["click"], row["long_view"], row["like"])
        with self.lock:
            self.samples.append((time.time(), *labels))
        self.to_learn.append((i, history, hour, labels))

    def on_session(self, row):
        """Flink 的会话窗口结算了一个用户：这次刷了几条、长播几条、看了多久。"""
        with self.lock:
            arch = self.bot_arch.pop(row["user_id"], None)
            _, truth = self.left.pop(row["user_id"], (None, None))
            if arch is None:
                return  # 手机上的真人不计入五组对比；上一次运行留下的也不算
            # 和模拟用户自己记的对一下：对不上，说明会话被切断了或者行为丢了
            self.session_check["checked"] += 1
            self.session_check["mismatched"] += truth != (row["views"], row["long_views"], row["play_ms"])
            self.finished[arch].append((row["views"], row["long_views"], row["play_ms"] / 1000))
            self.recent_sessions.append((time.time(), row["play_ms"] / 1000))

    # ---------- 增量更新 ----------
    def update_models(self):
        """把这 10 秒攒下的样本学一遍，三个深度模型都更新。"""
        rows, self.to_learn = self.to_learn, []
        if len(rows) < 32:
            self.to_learn = rows
            return
        started = time.perf_counter()
        x = self.r.features([r[1] for r in rows], rows[0][2], [r[0] for r in rows])
        y = torch.tensor([r[3] for r in rows], dtype=torch.float32, device=DEVICE)
        with self.model_lock:
            for trainer in self.trainers.values():
                trainer.update(x, y)
                trainer.model.eval()
        self.learned = {"version": self.trainers["din"].version, "samples": self.learned["samples"] + len(rows),
                        "at": time.time(), "ms": round((time.perf_counter() - started) * 1000)}

    # ---------- 看板 ----------
    def undecided_list(self, now):
        """还在等反馈的曝光：[编号, 等了多少毫秒, 有没有长播]。"""
        with self.lock:
            return [[key, now - shown_ms, long_view] for key, (shown_ms, long_view) in self.undecided.items()]

    def drop_stuck(self, now):
        with self.lock:
            for key in [k for k, (shown_ms, _) in self.undecided.items() if now - shown_ms > STUCK_SECONDS * 1000]:
                del self.undecided[key]

    def batch(self):
        """正在攒的这一批样本，下次更新模型就用它。"""
        rows = list(self.to_learn)
        return {"n": len(rows), "long_view": sum(labels[1] for *_, labels in rows)}

    def clock_loop(self):
        last = 0
        while self.running:
            time.sleep(1)
            self.read_hot()
            self.history_line.append(self.sent["exposure"] - last)
            last = self.sent["exposure"]
            self.drop_stuck(now_ms())
            # 迟迟等不到样本的曝光、迟迟等不到会话的用户，不能一直占着内存
            limit = self.next_exposure - 20_000
            with self.lock:
                for key in [k for k in self.pending if k < limit]:
                    del self.pending[key]
                for user_id in [u for u, (t, _) in self.left.items() if t < time.time() - 300]:
                    del self.left[user_id]
                    self.bot_arch.pop(user_id, None)
                    self.session_check["lost"] += 1

    def arm(self, arch, users):
        """一组的长播率和人均时长，带 95% 区间。实验单位是用户，所以区间也按用户算。"""
        views, long_views, seconds = (np.array(c, dtype=float) for c in zip(*users)) if users else (np.zeros(0),) * 3
        return {"arch": arch, "name": ARCHITECTURES[arch], "users": len(users), "views": int(views.sum()),
                "long_view": clean(ratio_interval(long_views, views)), "seconds": clean(mean_interval(seconds))}

    def state(self):
        with self.lock:
            while self.samples and self.samples[0][0] < time.time() - KPI_SECONDS:
                self.samples.popleft()
            while self.recent_sessions and self.recent_sessions[0][0] < time.time() - KPI_SECONDS:
                self.recent_sessions.popleft()
            recent = np.array([s[1:] for s in self.samples], dtype=float).reshape(-1, 3)
            seconds = [s for _, s in self.recent_sessions]
            arms = {a: list(users) for a, users in self.finished.items()}
            check = dict(self.session_check)
        top = np.argsort(-self.hot)[:5]
        def middle(name):
            return round(float(np.median(self.delays[name]))) if self.delays[name] else None
        return {
            "rate": self.history_line[-1] if self.history_line else 0, "line": list(self.history_line),
            "kpi": {"n": len(recent), **({k: float(recent[:, j].mean()) for j, k in enumerate(("click", "long_view", "like"))} if len(recent) else {}),
                    "seconds": round(float(np.mean(seconds)), 1) if seconds else None},
            "action_ms": middle("action"), "sample_ms": middle("sample"),
            "arms": [self.arm(a, users) for a, users in arms.items()],
            "sessions": check,
            "hot": [{**self.card(i), "rate": float(self.hot[i])} for i in top],
            "model": {**self.learned, "ago": round(time.time() - self.learned["at"]) if self.learned["at"] else None},
            "crowd": [bot["watching"] for bot in list(self.bots)],
            "undecided": self.undecided_list(now_ms()), "sample": self.last_sample,
            "batch": {**self.batch(), "age_ms": round((time.time() - self.trained_at) * 1000)},
            "errors": list(self.errors),
        }
