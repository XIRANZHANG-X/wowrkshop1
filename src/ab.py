"""A/B 实验：要多少用户，结果的区间怎么算。用法：python -m src.ab"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.run_sql import connect

NAN = float("nan")


def mean_interval(values, z=1.96):
    """均值和它的 95% 区间，例如人均观看时长。不到 2 个数时没有区间。"""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (float(values.mean()) if len(values) else NAN), NAN, NAN
    mean, half = values.mean(), z * values.std(ddof=1) / np.sqrt(len(values))
    return float(mean), float(mean - half), float(mean + half)


def ratio_interval(numerator, denominator, z=1.96):
    """比率 = 分子之和 ÷ 分母之和，每个元素是一个用户。例如长播率 = 长播次数 ÷ 观看次数。

    实验按用户分组，同一个人的几次观看并不独立，所以方差也要按用户算（delta 方法）：
    方差 ≈ 每人"分子 - 比率 × 分母"的样本方差 ÷（用户数 × 人均分母²）。
    """
    num, den = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    if not den.sum():
        return NAN, NAN, NAN
    rate = num.sum() / den.sum()
    if len(den) < 2:
        return float(rate), NAN, NAN
    half = z * np.sqrt(np.var(num - rate * den, ddof=1) / (len(den) * den.mean() ** 2))
    return float(rate), float(rate - half), float(rate + half)


def users_per_group(std, difference, alpha=0.05, power=0.8):
    """每组需要多少用户，才有 power 的把握发现 difference 这么大的差异。

    n = 2 × (z₁₋α/₂ + z_power)² × 方差 ÷ 差异²。差异缩小一半，人数变成 4 倍。
    """
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(2 * (z * std / difference) ** 2))


def aa_false_alarm(values, repeats=2000, seed=0):
    """同一批用户随机分成两组比 repeats 次，两组本来就没差别，却报"显著"的比例，应接近 5%。"""
    rng, half = np.random.default_rng(seed), len(values) // 2
    alarms = 0
    for _ in range(repeats):
        shuffled = rng.permutation(values)
        a, b = shuffled[:half], shuffled[half:]
        z = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        alarms += abs(z) > 1.96
    return alarms / repeats


def main():
    with connect() as con:
        per_user = pd.read_sql_query("SELECT user_id, SUM(play_time_ms) / 60000.0 AS minutes, AVG(long_view) AS rate FROM events "
                                     "WHERE is_rand = 0 AND date BETWEEN 20220422 AND 20220428 GROUP BY user_id", con)
    minutes = per_user["minutes"].to_numpy()
    print(f"{len(minutes):,} 个用户，一周人均观看 {minutes.mean():.2f} 分钟，标准差 {minutes.std(ddof=1):.2f}（只算这批视频）")
    for lift in (0.05, 0.02, 0.01, 0.005):
        print(f"想发现人均时长 +{lift:.1%}：每组 {users_per_group(minutes.std(ddof=1), minutes.mean() * lift):,} 人")
    print(f"A/A 检验误报率：{aa_false_alarm(minutes):.1%}（应接近 5%）")


if __name__ == "__main__":
    main()
