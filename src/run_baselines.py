"""在真实日志上比较几种基线。用法（在项目根目录）：python -m src.run_baselines

做法：站在 4 月 29 日零点，只用之前的日志训练，预测之后每次曝光会不会长播。
主要看随机曝光上的结果，因为随机曝光没有被原来的推荐系统挑选过。
"""
import numpy as np
import pandas as pd

from src.baselines import ItemCF, popularity_count, popularity_rate, split_by_date
from src.metrics import gauc, top_share_rate
from src.run_sql import connect

CUTOFF = 20220429
LABEL = "long_view"


def main():
    with connect() as con:
        events = pd.read_sql_query(f"SELECT user_id, video_id, date, is_rand, {LABEL} FROM events", con)
    n_users, n_videos = events["user_id"].max() + 1, events["video_id"].max() + 1
    train, test = split_by_date(events, CUTOFF)
    train_normal, train_random = train[train["is_rand"] == 0], train[train["is_rand"] == 1]

    def by_video(video_scores):
        return lambda data: video_scores[data["video_id"]]

    item_cf = ItemCF().fit(train, LABEL, n_users, n_videos)
    rng = np.random.default_rng(0)
    methods = {
        "随机打分": lambda data: rng.random(len(data)),
        "热门榜：按长播次数（正常推荐）": by_video(popularity_count(train_normal, LABEL, n_videos)),
        "热门榜：按长播率（正常推荐）": by_video(popularity_rate(train_normal, LABEL, n_videos)),
        "热门榜：按长播率（随机曝光）": by_video(popularity_rate(train_random, LABEL, n_videos)),
        "协同过滤（全部日志）": lambda data: item_cf.score(data["user_id"], data["video_id"]),
        # 反例：统计时把测试期也算了进去，上线时不可能做到
        "反例：偷看测试期的长播率（随机曝光）": by_video(
            popularity_rate(events[events["is_rand"] == 1], LABEL, n_videos)),
    }

    test_random, test_normal = test[test["is_rand"] == 1], test[test["is_rand"] == 0]
    print(f"训练 {len(train):,} 条；测试：随机曝光 {len(test_random):,} 条（长播率 {test_random[LABEL].mean():.1%}），"
          f"正常推荐 {len(test_normal):,} 条（长播率 {test_normal[LABEL].mean():.1%}）")
    rows = []
    for name, score in methods.items():
        on_random, on_normal = score(test_random), score(test_normal)
        rows.append({
            "方法": name,
            "前20%长播率": f"{top_share_rate(test_random['user_id'], test_random[LABEL], on_random):.1%}",
            "GAUC（随机曝光）": f"{gauc(test_random['user_id'], test_random[LABEL], on_random):.3f}",
            "GAUC（正常推荐）": f"{gauc(test_normal['user_id'], test_normal[LABEL], on_normal):.3f}",
        })
    pd.set_option("display.unicode.east_asian_width", True, "display.width", 160)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
