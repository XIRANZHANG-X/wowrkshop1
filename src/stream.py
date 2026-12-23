"""流式链路的开关和工具。用法（在项目根目录）：

    python -m src.stream up       启动 Kafka、Flink、Redis，清空旧数据，提交 stream/pipeline.sql
    python -m src.stream down     全部停掉
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from confluent_kafka import Consumer, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

BROKER = "127.0.0.1:9092"
COMPOSE = ["docker", "compose", "-f", "stream/docker-compose.yml"]
PARTITIONS = {"exposure": 3, "feedback": 3, "sample": 3, "video_window": 1, "user_action": 1, "user_session": 1}
PIPELINE = Path("stream/pipeline.sql")
RENDERED = Path("stream/build/pipeline.sql")
# 两套参数填进同一份 SQL，单位都是秒。wait：样本等反馈多久；action_wait：快路径在曝光后多久内还认反馈；
# slide：窗口多久更新一次；short、long：两种窗口长度；session_gap：用户多久没动静，就算这次刷完了
# buffer_ms：结果攒满缓冲区，或等满这么多毫秒，才发给下一站。回放的数据多，缓冲区很快就满，用 Flink 默认的 100
LOG = {"watermark_s": 30, "wait_s": 300, "action_wait_s": 300, "tumble_s": 10, "slide_s": 600, "short_s": 3600, "long_s": 86400,
       "session_gap_s": 1800, "buffer_ms": 100, "extra": ""}
# 模拟用户 5 倍速看完最长的视频（150 秒）要 30 秒，所以样本等 35 秒；快路径要等手机上的真人，放宽到 10 分钟
LIVE = {"watermark_s": 2, "wait_s": 35, "action_wait_s": 600, "tumble_s": 1, "slide_s": 5, "short_s": 60, "long_s": 300,
        "session_gap_s": 35,
        # 演示每秒只有十几条行为，缓冲区攒不满，每条都要等满超时。调到 5 毫秒，快路径中位数从 89 降到 37 毫秒，
        # 见 src/live/latency.py
        "buffer_ms": 5,
        # 某个分区 3 秒没有数据就先不等它，否则水位线会被它拖住
        "extra": "SET 'table.exec.source.idle-timeout' = '3s';"}
WAIT_MS = LOG["wait_s"] * 1000
DAY_MS = 86_400_000


def docker(*args, **kwargs):
    return subprocess.run([*COMPOSE, *args], check=True, text=True, encoding="utf-8", **kwargs)


def wait_until(ready, what, seconds=90):
    for _ in range(seconds):
        if ready():
            return
        time.sleep(1)
    sys.exit(f"等了 {seconds} 秒，{what}还没就绪")


def _broker_ready():
    try:
        return bool(AdminClient({"bootstrap.servers": BROKER, "log_level": 0}).list_topics(timeout=2).brokers)
    except Exception:
        return False


def _flink(*args):
    return docker("exec", "-T", "jobmanager", *args, capture_output=True).stdout


def _flink_ready():
    try:
        return "No running jobs" in _flink("bin/flink", "list")
    except subprocess.CalledProcessError:
        return False


def render(config):
    text = PIPELINE.read_text(encoding="utf-8")
    digits = {"precision": len(str(config["wait_s"])), "action_precision": len(str(config["action_wait_s"]))}
    for name, value in {**config, **digits}.items():
        text = text.replace("{" + name + "}", str(value))
    RENDERED.parent.mkdir(exist_ok=True)
    RENDERED.write_text(text, encoding="utf-8")


def up(config=LOG):
    render(config)
    # 每次都从空白开始：删掉容器，Kafka 和 Redis 里的旧数据随之清空
    docker("down", "--volumes", capture_output=True)
    docker("up", "-d", capture_output=True)
    wait_until(_broker_ready, "Kafka")
    topics = [NewTopic(name, n, 1) for name, n in PARTITIONS.items()]
    admin = AdminClient({"bootstrap.servers": BROKER})
    for future in admin.create_topics(topics).values():
        future.result()
    wait_until(_flink_ready, "Flink")
    output = _flink("bin/sql-client.sh", "-f", "/opt/build/pipeline.sql")
    if "[ERROR]" in output or "Job ID" not in output:
        sys.exit("Flink 没有接受 pipeline.sql：\n" + output[-3000:])
    wait_until(lambda: "(RUNNING)" in _flink("bin/flink", "list"), "Flink 作业")
    print("已就绪。Flink 页面：http://localhost:8081")


def messages(exposures, feedbacks, max_delay_ms=0, seed=0):
    """把两条流合成一串按到达时间排好的消息：[(到达时间, 主题, 分区, 内容)]。

    max_delay_ms 模拟客户端上报的网络延迟：每条消息晚到 0 到 max_delay_ms，于是顺序被打乱。
    """
    rng = np.random.default_rng(seed)
    result = []
    for topic, table, time_column in (("exposure", exposures, "exposure_ms"), ("feedback", feedbacks, "event_ms")):
        arrival = table[time_column].to_numpy() + rng.integers(0, max_delay_ms + 1, len(table))
        partition = table["exposure_id"].to_numpy() % PARTITIONS[topic]
        for t, p, row in zip(arrival.tolist(), partition.tolist(), table.to_dict("records")):
            result.append((t, topic, p, row))
    result.sort(key=lambda m: m[0])
    return result


def sentinels(last_ms):
    """回放结束后，水位线会停在最后一条数据上，最后几分钟的样本就出不来。
    往每个分区补两条"未来"的消息，推着水位线走完。编号为负，下游会忽略。"""
    for day in (2, 4):
        for i in range(1, 61):
            t = last_ms + day * DAY_MS
            yield t, "exposure", i % 3, {"exposure_id": -100 * day - i, "user_id": 0, "video_id": 0, "exposure_ms": t}
            yield t, "feedback", i % 3, {"exposure_id": 0, "event": "none", "event_ms": t}


def send(stream, speed=None, on_progress=None):
    """按到达时间发到 Kafka。speed=600 表示 1 秒放完日志里的 10 分钟；None 表示不等待。"""
    producer = Producer({"bootstrap.servers": BROKER, "linger.ms": 20})
    started, first = time.time(), None
    for i, (t, topic, partition, row) in enumerate(stream):
        first = t if first is None else first
        if speed:
            ahead = (t - first) / 1000 / speed - (time.time() - started)
            if ahead > 0.02:
                producer.poll(0)
                time.sleep(ahead)
        while True:
            try:
                producer.produce(topic, json.dumps(row).encode(), partition=partition)
                break
            except BufferError:  # 本地缓冲满了，等它发掉一些
                producer.poll(0.1)
        if i % 1000 == 0:
            producer.poll(0)
            if on_progress:
                on_progress(t)
    if producer.flush(60):
        sys.exit("有消息没发出去，检查 Kafka 是否正常")


def subscribe(*topics):
    """从头读取这些主题的全部分区。"""
    consumer = Consumer({"bootstrap.servers": BROKER, "group.id": "python-reader", "enable.auto.commit": False,
                         "fetch.wait.max.ms": 50})
    consumer.assign([TopicPartition(t, p, 0) for t in topics for p in range(PARTITIONS[t])])
    return consumer


def poll(consumer, timeout=0.2, limit=5000):
    """取一批消息，返回 [(主题, 内容)]。"""
    batch = []
    for message in consumer.consume(limit, timeout):
        if message.error():
            raise RuntimeError(message.error())
        batch.append((message.topic(), json.loads(message.value())))
    return batch


if __name__ == "__main__":
    commands = {"up": up, "down": lambda: docker("down", "--volumes")}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
