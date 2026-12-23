"""用模拟用户的行为微调演示模型。用法：python -m src.live.finetune

为什么要这一步：真实日志里每人只有二十来次长播，预训练模型主要学到"哪个视频受欢迎"，
对用户刚表现出的兴趣反应很弱（python -m src.probe_interest --pretrained 可以看到）。
演示里的模拟用户口味取自真实日志（见 simulator.py），在他们的行为上微调，模型才适应这 48 个视频。
"""
import numpy as np
import torch

from src.live.recommend import DEEP, LIVE_DIR, Recommender
from src.live.simulator import LONG_VIEW_SECONDS, SimulatedUser, feedback_events
from src.train import DEVICE, fit_epoch, new_optimizer

USERS, STEPS = 4000, 40


def simulate_log(r, users, seed):
    """每人随机刷 STEPS 个视频。返回用户、视频位置、当时的长播历史、三个标签。"""
    owner, positions, histories, labels = [], [], [], []
    for u in range(users):
        rng = np.random.default_rng([seed, u])
        user, history = SimulatedUser(u, rng, habits=r.habits), []
        for i in rng.choice(len(r.videos), STEPS, replace=False):
            play, liked = user.watch(r.category[i], r.base_rate[i], r.pool["seconds"][i])
            events = feedback_events(play, liked)
            owner.append(u), positions.append(i), histories.append(list(history))
            labels.append([e in events for e in ("click", "long_view", "like")])
            if "long_view" in events:
                history.append(int(r.videos[i]))
    return np.array(owner), np.array(positions), histories, np.array(labels, dtype=np.float32)


def snapshots(r, users, seed):
    """和 simulate_log 一样地刷，但每一步都记下：此刻的历史、哪些视频还没看过、每个视频对这个人的真实长播概率。"""
    histories, unseen, truth = [], [], []
    for u in range(users):
        rng = np.random.default_rng([seed, u])
        user, history = SimulatedUser(u, rng, habits=r.habits), []
        p = np.array([user.long_view_probability(r.category[i], r.base_rate[i]) for i in range(len(r.videos))])
        shown = np.zeros(len(r.videos), dtype=bool)
        for i in rng.choice(len(r.videos), STEPS, replace=False):
            histories.append(list(history)), unseen.append(~shown), truth.append(p)
            shown[i] = True
            if user.watch(r.category[i], r.base_rate[i], r.pool["seconds"][i])[0] >= LONG_VIEW_SECONDS:
                history.append(int(r.videos[i]))
    return histories, np.array(unseen), np.array(truth)


def top_choice_value(scores, truth, unseen):
    """每一步按打分，从没看过的视频里挑第一名，返回这些第一名真实长播概率的平均。线上每次请求做的就是这件事。"""
    masked = np.where(unseen, scores, -np.inf)
    return float(truth[np.arange(len(truth)), masked.argmax(axis=1)].mean())


def all_scores(r, arch, histories, chunk=2000):
    return np.vstack([r.scores(arch, histories[lo:lo + chunk], r.base_rate, 20) for lo in range(0, len(histories), chunk)])


def main():
    r = Recommender(finetuned=False)
    owner, positions, histories, y = simulate_log(r, USERS, seed=1)
    x = r.features(histories, 20, positions)
    y_gpu = torch.as_tensor(y, device=DEVICE)
    # 另一批用户，只用来检查：模拟用户知道自己对每个视频的长播概率，所以能直接算"推第一名"推得好不好。
    # 不用这批人实际刷到的标签算 GAUC：一个人的第一次长播总发生在历史为空的时候，协同过滤给的分是 0，
    # 之后有了历史，分数都变大，同一个人前后的分数没法比（和流式评估里跨模型版本比分数是同一个坑）
    histories_t, unseen_t, truth_t = snapshots(r, 500, seed=2)
    LIVE_DIR.mkdir(parents=True, exist_ok=True)

    liked = np.zeros((USERS, len(r.videos)), dtype=np.float32)
    liked[owner[y[:, 1] == 1], positions[y[:, 1] == 1]] = 1
    together = liked.T @ liked
    np.fill_diagonal(together, 0)
    norm = np.sqrt(np.maximum(liked.sum(axis=0), 1))
    r.similarity = together / norm[:, None] / norm[None, :]
    np.save(LIVE_DIR / "similarity.npy", r.similarity)

    def value(arch):
        return top_choice_value(all_scores(r, arch, histories_t), truth_t, unseen_t)
    print(f"没见过的 500 个模拟用户，每一步推第一名，平均长播概率："
          f"随机推 {np.mean([t[m].mean() for t, m in zip(truth_t, unseen_t)]):.3f}，"
          f"全知推 {np.mean([t[m].max() for t, m in zip(truth_t, unseen_t)]):.3f}")
    print(f"热门榜 {value('hot'):.3f}，协同过滤 {value('cf'):.3f}")
    for name in DEEP:
        torch.manual_seed(0)
        before = value(name)
        optimizer = new_optimizer(r.models[name], 1e-3)
        for _ in range(4):
            fit_epoch(r.models[name], optimizer, x, y_gpu, batch=2048)
        r.models[name].eval()
        torch.save(r.models[name].state_dict(), LIVE_DIR / f"{name}.pt")
        print(f"{name}：微调前 {before:.3f}，微调后 {value(name):.3f}", flush=True)


if __name__ == "__main__":
    main()
