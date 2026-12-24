"""演示网页的服务器。用法（在项目根目录）：

    .\\run src.live.server            启动整条链路，然后打开 http://127.0.0.1:8000
    .\\run src.live.server --lan      同一 Wi-Fi 下的手机也能打开（只在可信的网络里用）
    .\\run src.live.server --keep     链路已经在运行，只重启网页
"""
import argparse
import asyncio
import inspect
import json
import re
import socket
import textwrap
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src import stream
from src.incremental import IncrementalTrainer
from src.live import recommend
from src.live.engine import PLAY_SPEED, UPDATE_SECONDS, Engine
from src.live.pool import CATEGORIES
from src.live.simulator import LONG_VIEW_SECONDS, VALID_SECONDS

WEB = Path("web")
PORT = 8000
engine = None


def sql_section(title):
    text = stream.RENDERED.read_text(encoding="utf-8")
    found = re.search(rf"-- =+ {title}.*?(?=\n-- =====|\nEND;|\Z)", text, re.S)
    return found.group(0).strip() if found else ""


def python_step(source, start, end):
    """从函数源码里截出两个注释之间的一段。"""
    text = inspect.getsource(source)
    begin = text.rindex("\n", 0, text.index(start))
    return textwrap.dedent(text[begin + 1:text.index(end)]).rstrip()


def code():
    """看板上点每一站，显示的就是正在运行的那段代码，不是另写的示例。"""
    dedent = inspect.cleandoc
    return {
        "kafka": ["src/live/engine.py", dedent("\n" + inspect.getsource(Engine.send_feedback)) + "\n\n" + dedent("\n" + inspect.getsource(Engine.produce))],
        "flink": ["stream/pipeline.sql", sql_section("快路径")],
        "redis": ["src/live/engine.py", dedent("\n" + inspect.getsource(Engine.save_action)) + "\n\n" + dedent("\n" + inspect.getsource(Engine.read_history))],
        "recall": ["src/live/recommend.py", dedent("\n" + inspect.getsource(recommend.Recommender.recall))],
        "rank": ["src/live/recommend.py", dedent("\n" + inspect.getsource(recommend.Recommender.scores))],
        "show": ["src/live/recommend.py", python_step(recommend.Recommender.rank, "# 重排", "        return {")],
        "sample": ["stream/pipeline.sql", sql_section("慢路径")],
        "batch": ["src/live/engine.py", dedent("\n" + inspect.getsource(Engine.on_sample))],
        "train": ["src/incremental.py", dedent("\n" + inspect.getsource(IncrementalTrainer.update))],
    }


async def body(request):
    try:
        data = await request.json()
        session = str(data["session"])
    except (ValueError, KeyError, TypeError):
        raise HTTPException(400, "请求格式不对")
    if not re.fullmatch(r"[a-z0-9]{6,20}", session):
        raise HTTPException(400, "会话编号不对")
    return session, data


def known(session):
    if session not in engine.sessions:
        raise HTTPException(404, "会话不存在，刷新页面即可")
    return session


def architecture(data):
    if data.get("arch") not in recommend.ARCHITECTURES:
        raise HTTPException(400, "没有这种架构")
    return data["arch"]


class Fresh(StaticFiles):
    """每次都问一下文件有没有改过，免得手机一直用旧的样式和脚本。"""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


async def index(request):
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


async def info(request):
    clips = {int(p.stem): p.name for p in (WEB / "videos").glob("*.mp4") if p.stem.isdigit()}
    return JSONResponse({"architectures": recommend.ARCHITECTURES, "channels": recommend.CHANNELS, "categories": list(CATEGORIES.values()),
                         "pool": [engine.card(i) for i in range(len(engine.r.videos))], "play_speed": PLAY_SPEED,
                         "clips": clips, "code": code(), "wait_s": stream.LIVE["wait_s"], "update_s": UPDATE_SECONDS,
                         "seconds": {"click": VALID_SECONDS, "long_view": LONG_VIEW_SECONDS}})


async def start(request):
    session, data = await body(request)
    persona = data.get("persona") or None
    if persona and persona not in CATEGORIES.values():
        raise HTTPException(400, "没有这个类目")
    return JSONResponse(await run_in_threadpool(engine.open_session, session, architecture(data), persona))


async def leave(request):
    session, data = await body(request)
    try:
        play = float(data["play_seconds"])
        assert 0 <= play < 1e6
    except (KeyError, TypeError, ValueError, AssertionError):
        raise HTTPException(400, "观看秒数不对")
    return JSONResponse(await run_in_threadpool(engine.leave, known(session), play, data.get("liked") is True))


async def switch(request):
    session, data = await body(request)
    return JSONResponse(await run_in_threadpool(engine.switch, known(session), architecture(data)))


async def simulate(request):
    session, _ = await body(request)
    return JSONResponse(engine.simulate(known(session)))


async def events(request):
    """服务器推送（SSE）：手机的每一步立刻推，看板数字每秒推一次。同学的手机上没有看板，就不推数字，省流量。"""
    session, seen = request.query_params.get("session", ""), engine.trace_id
    dashboard = request.query_params.get("view") != "phone"

    async def push():
        nonlocal seen
        tick = 0
        while not await request.is_disconnected():
            for item in [t for t in list(engine.traces) if t["id"] > seen]:
                seen = item["id"]
                if item["session"] == session:
                    yield f"event: trace\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
            if dashboard and tick % 20 == 0:
                yield f"event: state\ndata: {json.dumps(engine.state(), ensure_ascii=False)}\n\n"
            tick += 1
            await asyncio.sleep(0.05)
    return StreamingResponse(push(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


async def on_error(request, error):
    return JSONResponse({"error": error.detail}, status_code=error.status_code)


def make_app():
    (WEB / "videos").mkdir(exist_ok=True)
    return Starlette(routes=[
        Route("/", index), Route("/api/info", info), Route("/events", events),
        Route("/api/start", start, methods=["POST"]), Route("/api/leave", leave, methods=["POST"]),
        Route("/api/switch", switch, methods=["POST"]), Route("/api/simulate", simulate, methods=["POST"]),
        Mount("/static", Fresh(directory=WEB)), Mount("/videos", StaticFiles(directory=WEB / "videos")),
    ], exception_handlers={HTTPException: on_error})


def lan_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))  # 不会真的发包，只为知道本机用哪个地址
        return s.getsockname()[0]


def main():
    global engine
    parser = argparse.ArgumentParser()
    parser.add_argument("--lan", action="store_true")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    if not args.keep:
        print("正在启动 Kafka、Flink、Redis，约 1 分钟……", flush=True)
        stream.up(stream.LIVE)
    print("正在载入模型……", flush=True)
    engine = Engine()
    engine.start()
    print(f"打开 http://127.0.0.1:{PORT}")
    if args.lan:
        print(f"同学的手机打开 http://{lan_address()}:{PORT}/?view=phone")
    uvicorn.run(make_app(), host="0.0.0.0" if args.lan else "127.0.0.1", port=PORT, log_level="warning", timeout_graceful_shutdown=1)


if __name__ == "__main__":
    main()
