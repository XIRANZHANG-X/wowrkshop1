"""演示用的 48 个视频：8 个类目各 6 个。

编号、类目、时长、历史长播率来自 KuaiRand 日志；标题是为演示写的示意文字，不是原视频标题。
"""
import pandas as pd

CATEGORIES = {39: "影视", 7: "运动", 12: "美食", 9: "喜剧", 3: "游戏", 20: "二次元", 2: "音乐", 1: "舞蹈"}
TITLES = {
    39: ["密室里只剩三个人，谁在说谎", "他等了十年，只为这一封信", "结局反转三次的悬疑片", "小镇警察接到一通怪电话", "这段对手戏封神了", "五分钟看完一部老电影"],
    7: ["最后两秒，压哨三分！", "过掉四个人的一球", "新手跑步别再伤膝盖", "单臂隔扣，全场起立", "羽毛球反手怎么发力", "五十米开外的世界波"],
    12: ["番茄鸡蛋面，汤浓才好吃", "十分钟搞定一人食晚餐", "外酥里嫩的家常锅贴", "夜市里排队最长的摊子", "米饭这样炒粒粒分明", "一口气做五种蘸料"],
    9: ["当我妈学会了用表情包", "室友第一次做饭的下场", "面试官：说说你的缺点", "爸爸带娃现场", "东北话十级考试", "减肥第一天的我"],
    3: ["残血反杀，对面看傻了", "这个阵容真的无解", "新手必看的三个技巧", "一打五是什么体验", "地图上隐藏的彩蛋", "最后一圈的极限运营"],
    20: ["手绘一张夏日海边", "把同桌画成漫画主角", "这段打斗作画太顶了", "十分钟学会画眼睛", "治愈系动画片段", "我的手办柜大公开"],
    2: ["前奏一响回到十八岁", "地铁口的吉他手", "这首歌的和声绝了", "用玻璃杯弹一首曲子", "翻唱一首老歌", "一人乐队现场"],
    1: ["三个动作学会这段舞", "广场上的街舞少年", "姐妹齐舞，一镜到底", "零基础跟跳版", "民族舞的手部细节", "反手擦玻璃挑战"],
}
PER_CATEGORY = 6
MIN_SECONDS, MAX_SECONDS = 20, 150


def build_pool(events, videos, before):
    """每个类目挑 6 个：时长 20–150 秒，随机曝光至少 30 次，热度从中等到较高均匀取。"""
    log = events[(events["is_rand"] == 1) & (events["date"] < before)].groupby("video_id").agg(
        n=("long_view", "size"), long_view=("long_view", "sum"), like=("is_like", "mean"), click=("is_click", "mean"))
    v = videos.join(log, how="inner")
    v = v[v["duration_ms"].between(MIN_SECONDS * 1000, MAX_SECONDS * 1000) & (v["n"] >= 30)].copy()
    v["rate"] = (v["long_view"] + 20 * 0.085) / (v["n"] + 20)
    chosen = []
    for tag, name in CATEGORIES.items():
        rows = v[v["tag_raw"] == tag].sort_values("rate")
        rows = rows.iloc[[int(q * (len(rows) - 1)) for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.97)]]
        for title, (video_id, r) in zip(TITLES[tag], rows.iterrows()):
            chosen.append({"video_id": int(video_id), "category": name, "title": title, "seconds": round(r["duration_ms"] / 1000),
                           "rate": float(r["rate"]), "like": float(r["like"]), "click": float(r["click"])})
    return pd.DataFrame(chosen)
