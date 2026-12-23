"""快路径为什么要 0.1 秒？测一测 Flink 的缓冲超时设成多少合适。

用法（会重启 Kafka、Flink、Redis，先停掉演示）：python -m src.live.latency

Flink 的每个任务把结果先攒在缓冲区里，攒满了，或者等满"缓冲超时"（默认 100 毫秒）才发给下一个任务。
演示里每秒只有十几条行为，缓冲区很难攒满，所以几乎每条都要等超时。
这里每种设置跑 60 秒：每秒发 15 次曝光，0.2 秒后发反馈，量"反馈发出 → 读到 Flink 的输出"用了多久。
结果写进 docs/results/latency.json。
"""
import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from confluent_kafka import Producer

from src import stream

SETTINGS = [100, 20, 5]   # 缓冲超时，单位毫秒；100 是 Flink 的默认值
RATE, WARMUP, SECONDS = 15, 10, 60
RESULT = Path("docs/results/latency.json")


def now_ms():
    return time.time_ns() // 1_000_000


def config(buffer_ms):
    return {**stream.LIVE, "buffer_ms": buffer_ms}


def measure(buffer_ms):
    stream.up(config(buffer_ms))
    producer = Producer({"bootstrap.servers": stream.BROKER, "linger.ms": 5})  # 和演示后台的设置一样
    consumer = stream.subscribe("user_action")
    delays, stop = [], threading.Event()
    measure_from = now_ms() + WARMUP * 1000  # 刚启动的头几秒不算

    def read():
        while not stop.is_set():
            for _, row in stream.poll(consumer, timeout=0.03, limit=1000):
                if row["event"] == "leave" and row["event_ms"] >= measure_from:
                    delays.append(now_ms() - row["event_ms"])

    reader = threading.Thread(target=read)
    reader.start()

    def send(topic, row):
        producer.produce(topic, json.dumps(row).encode(), partition=row["exposure_id"] % stream.PARTITIONS[topic])
        producer.poll(0)

    waiting, exposure_id, next_at = deque(), 1, time.time()
    end = time.time() + WARMUP + SECONDS
    while time.time() < end:
        if time.time() >= next_at:
            send("exposure", {"exposure_id": exposure_id, "user_id": exposure_id % 100, "video_id": exposure_id % 48, "exposure_ms": now_ms()})
            waiting.append((time.time() + 0.2, exposure_id))
            exposure_id, next_at = exposure_id + 1, next_at + 1 / RATE
        while waiting and waiting[0][0] <= time.time():
            send("feedback", {"exposure_id": waiting.popleft()[1], "event": "leave", "event_ms": now_ms(), "play_ms": 1000})
        time.sleep(0.002)
    producer.flush(5)
    time.sleep(3)
    stop.set()
    reader.join()
    return np.array(delays)


def main():
    results = []
    for buffer_ms in SETTINGS:
        d = measure(buffer_ms)
        row = {"buffer_ms": buffer_ms, "n": len(d),
               **{f"p{q}": round(float(np.percentile(d, q)), 1) for q in (50, 90, 99)}}
        results.append(row)
        print(f"缓冲超时 {row['buffer_ms']:>3} 毫秒：{row['n']} 条，中位数 {row['p50']} 毫秒，90 分位 {row['p90']}，99 分位 {row['p99']}", flush=True)
    stream.docker("down", "--volumes", capture_output=True)
    RESULT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
