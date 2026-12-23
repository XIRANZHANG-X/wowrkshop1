-- 模块 1 的业务指标。运行：python -m src.run_sql sql/m1_metrics.sql
-- 表 events：一行是一次曝光。is_rand = 0 是正常推荐，is_rand = 1 是随机曝光；tab 是页面编号。
-- 表 videos：一行是一个视频。

-- # 0. 总览（正常推荐）
-- 人均每天分钟：先算每个用户每天看了多久，再对所有"用户 + 日期"取平均。
SELECT COUNT(*)                                                    AS 曝光,
       ROUND(100.0 * AVG(is_click), 1)                             AS 点击率,
       ROUND(100.0 * AVG(long_view), 1)                            AS 长播率,
       (SELECT ROUND(AVG(minutes), 1)
        FROM (SELECT SUM(play_time_ms) / 60000.0 AS minutes
              FROM events WHERE is_rand = 0 GROUP BY user_id, date)) AS 人均每天分钟,
       (SELECT COUNT(DISTINCT video_id) FROM events WHERE duration_ms IS NULL) AS 没有时长的视频数
FROM events
WHERE is_rand = 0;

-- # 1. 每天的曝光、用户和观看（正常推荐）
-- 人均分钟 = 当天总观看时长 / 当天看过这批视频的用户数。只含这 7,583 个视频，不是全站时长。
SELECT date                                                        AS 日期,
       COUNT(*)                                                    AS 曝光,
       COUNT(DISTINCT user_id)                                     AS 用户,
       ROUND(100.0 * AVG(is_click), 1)                             AS 点击率,
       ROUND(100.0 * AVG(long_view), 1)                            AS 长播率,
       ROUND(SUM(play_time_ms) / 60000.0 / COUNT(DISTINCT user_id), 2) AS 人均分钟
FROM events
WHERE is_rand = 0
GROUP BY date
ORDER BY date;

-- # 2. 分页面看"点击率"（正常推荐，曝光超过 3 万的页面）
-- CASE 没有 ELSE 时返回 NULL，AVG 会跳过 NULL，所以最后一列只在"没点击"的曝光里算。
SELECT tab                                                         AS 页面,
       COUNT(*)                                                    AS 曝光,
       ROUND(100.0 * AVG(is_click), 1)                             AS 点击率,
       ROUND(100.0 * AVG(long_view), 1)                            AS 长播率,
       ROUND(100.0 * AVG(CASE WHEN is_click = 0 THEN play_time_ms = 0 END), 1) AS 没点击的里面完全没播放的占比
FROM events
WHERE is_rand = 0
GROUP BY tab
HAVING COUNT(*) > 30000
ORDER BY 曝光 DESC;

-- # 3. 正常推荐和随机曝光差多少（同一页面 tab = 1，同一时期 4/22 起）
SELECT CASE is_rand WHEN 1 THEN '随机曝光' ELSE '正常推荐' END     AS 来源,
       COUNT(*)                                                    AS 曝光,
       ROUND(100.0 * AVG(is_click), 1)                             AS 有效播放率,
       ROUND(100.0 * AVG(long_view), 1)                            AS 长播率,
       ROUND(100.0 * AVG(is_like), 2)                              AS 点赞率,
       ROUND(AVG(play_time_ms) / 1000.0, 1)                        AS 每次曝光观看秒数
FROM events
WHERE tab = 1 AND date >= 20220422
GROUP BY is_rand;

-- # 3b. 换成只比较同一用户、同一天（排除"爱看的人分到更多推荐"）
WITH per_user_day AS (
    SELECT user_id, date,
           AVG(CASE WHEN is_rand = 0 THEN play_time_ms END) / 1000.0 AS seconds_normal,
           AVG(CASE WHEN is_rand = 1 THEN play_time_ms END) / 1000.0 AS seconds_random
    FROM events
    WHERE tab = 1 AND date >= 20220422
    GROUP BY user_id, date
)
SELECT COUNT(*)                                                    AS 用户天数,
       ROUND(AVG(seconds_normal), 1)                               AS 正常推荐观看秒数,
       ROUND(AVG(seconds_random), 1)                               AS 随机曝光观看秒数
FROM per_user_day
WHERE seconds_normal IS NOT NULL AND seconds_random IS NOT NULL;

-- # 4. 这批视频发布后，曝光怎么变（正常推荐）
-- 窗口函数 SUM(...) OVER (ORDER BY ...) 用来算累计占比。
WITH by_age AS (
    SELECT CAST(julianday(substr(e.date, 1, 4) || '-' || substr(e.date, 5, 2) || '-' || substr(e.date, 7, 2))
                - julianday(v.upload_dt) AS INTEGER)               AS age,
           COUNT(*)                                                AS n
    FROM events e
    JOIN videos v ON v.video_id = e.video_id
    WHERE e.is_rand = 0
    GROUP BY age
)
SELECT age                                                         AS 发布后第几天,
       n                                                           AS 曝光,
       ROUND(100.0 * SUM(n) OVER (ORDER BY age) / SUM(n) OVER (), 1) AS 累计占比
FROM by_age
ORDER BY age
LIMIT 15;
