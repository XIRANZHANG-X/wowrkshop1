"""检查：新用户连着看完 3 个同类视频后，各种架构会不会多推这个类目。用法：python -m src.probe_interest [--pretrained]"""
import sys

import numpy as np

from src.live.pool import CATEGORIES
from src.live.recommend import ARCHITECTURES, Recommender


def main():
    r = Recommender(finetuned="--pretrained" not in sys.argv)
    hot = r.base_rate
    print("前 8 名里该类目的占比：看之前 → 看完 3 个之后（该类目还剩 3 个没看，另有 42 个其他视频；随机约 7%）")
    for arch, label in ARCHITECTURES.items():
        before, after = [], []
        for name in CATEGORIES.values():
            mine = np.flatnonzero(r.category == name)
            watched, rest = mine[:3], np.setdiff1d(np.arange(48), mine[:3])
            for history, out in (([], before), ([int(v) for v in r.videos[watched]], after)):
                s = r.scores(arch, [history], hot, 20)[0]
                top = rest[np.argsort(-s[rest])][:8]
                out.append((r.category[top] == name).mean())
        print(f"{label:10} {np.mean(before):.0%} → {np.mean(after):.0%}   各类目之后：" + " ".join(f"{c}{a:.0%}" for c, a in zip(CATEGORIES.values(), after)))


if __name__ == "__main__":
    main()
