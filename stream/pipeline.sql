-- 流式链路的全部逻辑：两条流进，拼成样本，再算滑动窗口特征和每个用户这次刷了多久。
-- 花括号里的参数由 src/stream.py 填入：回放日志用一套（等 5 分钟、窗口 1 小时），
-- 现场演示用一套（等 35 秒、窗口 1 分钟），逻辑完全相同。

SET 'table.local-time-zone' = 'UTC';
SET 'parallelism.default' = '3';
SET 'execution.checkpointing.interval' = '10s';
SET 'pipeline.name' = 'mini-recsys';
-- 结果先攒在缓冲区里，攒满或等满这么久才发给下一站。数据少时攒不满，这个超时就是每一站的延迟
SET 'execution.buffer-timeout.interval' = '{buffer_ms} ms';
{extra}

-- ========== 输入 ==========
-- 水位线 = 见过的最大事件时间 - 30 秒。意思是"比它更早的数据，我认为都到齐了"。
CREATE TABLE exposure (
    exposure_id BIGINT, user_id INT, video_id INT, exposure_ms BIGINT,
    ts AS TO_TIMESTAMP_LTZ(exposure_ms, 3),
    WATERMARK FOR ts AS ts - INTERVAL '{watermark_s}' SECOND
) WITH (
    'connector' = 'kafka', 'topic' = 'exposure', 'properties.bootstrap.servers' = 'kafka:19092',
    'properties.group.id' = 'flink-exposure', 'scan.startup.mode' = 'earliest-offset', 'format' = 'json');

CREATE TABLE feedback (
    exposure_id BIGINT, event STRING, event_ms BIGINT, play_ms BIGINT,
    ts AS TO_TIMESTAMP_LTZ(event_ms, 3),
    WATERMARK FOR ts AS ts - INTERVAL '{watermark_s}' SECOND
) WITH (
    'connector' = 'kafka', 'topic' = 'feedback', 'properties.bootstrap.servers' = 'kafka:19092',
    'properties.group.id' = 'flink-feedback', 'scan.startup.mode' = 'earliest-offset', 'format' = 'json');

-- ========== 样本流：既是第一步的输出，又是第二步的输入 ==========
-- fixed 分区器让每个并行任务只写自己的分区，分区内部就按时间有序。
CREATE TABLE sample (
    exposure_id BIGINT, user_id INT, video_id INT, exposure_ms BIGINT,
    click INT, long_view INT, `like` INT, ready_ms BIGINT,
    ts AS TO_TIMESTAMP_LTZ(ready_ms, 3),
    WATERMARK FOR ts AS ts - INTERVAL '{watermark_s}' SECOND
) WITH (
    'connector' = 'kafka', 'topic' = 'sample', 'properties.bootstrap.servers' = 'kafka:19092',
    'properties.group.id' = 'flink-sample', 'scan.startup.mode' = 'earliest-offset', 'format' = 'json',
    'sink.partitioner' = 'fixed');

CREATE TABLE video_window (
    video_id INT, size_s INT, end_ms BIGINT,
    exposures BIGINT, click BIGINT, long_view BIGINT, `like` BIGINT
) WITH (
    'connector' = 'kafka', 'topic' = 'video_window', 'properties.bootstrap.servers' = 'kafka:19092', 'format' = 'json');

-- ========== 第一步：拼样本 ==========
-- 区间连接：只在曝光后 {wait_s} 秒内找反馈。左连接保证没有反馈的曝光也留下来当负样本。
CREATE VIEW matched AS
SELECT e.exposure_id, e.user_id, e.video_id, e.exposure_ms, e.ts, f.event
FROM exposure e LEFT JOIN feedback f
  ON e.exposure_id = f.exposure_id
 AND f.ts BETWEEN e.ts AND e.ts + INTERVAL '{wait_s}' SECOND({precision});

-- ========== 第二步：滑动窗口特征 ==========
-- 编号为负的是回放结束时的哨兵消息，只用来推动水位线，不参与计算。
CREATE VIEW real_sample AS SELECT * FROM sample WHERE exposure_id > 0;

-- 和 sample 一样，既是快路径的输出，又是会话窗口的输入
CREATE TABLE user_action (
    user_id INT, video_id INT, exposure_id BIGINT, event STRING, event_ms BIGINT, play_ms BIGINT,
    ts AS TO_TIMESTAMP_LTZ(event_ms, 3),
    WATERMARK FOR ts AS ts - INTERVAL '{watermark_s}' SECOND
) WITH (
    'connector' = 'kafka', 'topic' = 'user_action', 'properties.bootstrap.servers' = 'kafka:19092',
    'properties.group.id' = 'flink-action', 'scan.startup.mode' = 'earliest-offset', 'format' = 'json');

CREATE TABLE user_session (
    user_id INT, end_ms BIGINT, `views` BIGINT, long_views BIGINT, play_ms BIGINT
) WITH (
    'connector' = 'kafka', 'topic' = 'user_session', 'properties.bootstrap.servers' = 'kafka:19092', 'format' = 'json');

EXECUTE STATEMENT SET BEGIN

-- ========== 快路径：用户刚做了什么 ==========
-- 反馈里只有曝光编号，连上曝光流才知道是谁、看的哪个视频。
-- 这是内连接，两边一碰上就输出，不用等水位线，所以不到一秒就能更新用户的兴趣。
-- 时间上限只决定曝光在内存里留多久，不影响速度，所以放宽到 {action_wait_s} 秒，真人在一条视频上停很久也不会丢。
INSERT INTO user_action
SELECT e.user_id, e.video_id, e.exposure_id, f.event, f.event_ms, f.play_ms
FROM exposure e JOIN feedback f
  ON e.exposure_id = f.exposure_id
 AND f.ts BETWEEN e.ts AND e.ts + INTERVAL '{action_wait_s}' SECOND({action_precision})
WHERE e.exposure_id > 0;

-- ========== 会话窗口：这个用户这次刷了几条、看了多久 ==========
-- 同一个用户的行为，间隔不超过 {session_gap_s} 秒就算同一次。超过了，说明他走了，这次的总数才定下来。
-- 每条视频划走时有一条 leave，所以 leave 的条数就是看了几条，leave 上带着这条看了多少毫秒。
INSERT INTO user_session
SELECT user_id, UNIX_TIMESTAMP(CAST(window_end AS STRING)) * 1000,
       SUM(CASE WHEN event = 'leave' THEN 1 ELSE 0 END),
       SUM(CASE WHEN event = 'long_view' THEN 1 ELSE 0 END),
       SUM(CASE WHEN event = 'leave' THEN play_ms ELSE 0 END)
FROM TABLE(SESSION(TABLE user_action PARTITION BY user_id, DESCRIPTOR(ts), INTERVAL '{session_gap_s}' SECOND(4)))
GROUP BY user_id, window_start, window_end;

-- ========== 慢路径：等标签定下来，再产出训练样本 ==========

-- 一条曝光可能匹配到 0–3 种反馈，或者重复上报，用 MAX 合成一行。
INSERT INTO sample
SELECT exposure_id, user_id, video_id, exposure_ms,
       MAX(CASE WHEN event = 'click'     THEN 1 ELSE 0 END),
       MAX(CASE WHEN event = 'long_view' THEN 1 ELSE 0 END),
       MAX(CASE WHEN event = 'like'      THEN 1 ELSE 0 END),
       exposure_ms + {wait_s} * 1000
FROM TABLE(TUMBLE(TABLE matched, DESCRIPTOR(ts), INTERVAL '{tumble_s}' SECOND))
GROUP BY window_start, window_end, exposure_id, user_id, video_id, exposure_ms;

INSERT INTO video_window
SELECT video_id, {short_s}, UNIX_TIMESTAMP(CAST(window_end AS STRING)) * 1000,
       COUNT(*), SUM(click), SUM(long_view), SUM(`like`)
FROM TABLE(HOP(TABLE real_sample, DESCRIPTOR(ts), INTERVAL '{slide_s}' SECOND(6), INTERVAL '{short_s}' SECOND(6)))
GROUP BY video_id, window_start, window_end;

INSERT INTO video_window
SELECT video_id, {long_s}, UNIX_TIMESTAMP(CAST(window_end AS STRING)) * 1000,
       COUNT(*), SUM(click), SUM(long_view), SUM(`like`)
FROM TABLE(HOP(TABLE real_sample, DESCRIPTOR(ts), INTERVAL '{slide_s}' SECOND(6), INTERVAL '{long_s}' SECOND(6)))
GROUP BY video_id, window_start, window_end;

END;
