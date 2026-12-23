-- 练习 2 的参考答案。题目在 exercises/ex2_duration.sql，先自己写再看这里。
-- 运行：python -m src.run_sql sql/ex2_duration.sql

-- # 不同时长的视频，三个指标各是多少（随机曝光，页面 1）
SELECT CASE WHEN duration_ms <= 18000  THEN '1. ≤18秒'
            WHEN duration_ms <= 60000  THEN '2. 18–60秒'
            WHEN duration_ms <= 120000 THEN '3. 1–2分钟'
            WHEN duration_ms <= 300000 THEN '4. 2–5分钟'
            ELSE '5. >5分钟' END                                   AS 时长,
       COUNT(*)                                                    AS 曝光数,
       ROUND(100.0 * AVG(play_time_ms >= duration_ms), 2)          AS "完播率%",
       ROUND(100.0 * AVG(long_view), 2)                            AS "长播率%",
       ROUND(AVG(play_time_ms) / 1000.0, 2)                        AS 平均观看秒数
FROM events
WHERE is_rand = 1 AND tab = 1
  AND duration_ms IS NOT NULL   -- 不排除的话，没有时长的视频会掉进最后的 ELSE
GROUP BY 时长
ORDER BY 时长;
