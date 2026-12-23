"""录一段保底视频：自动打开网页、操作手机、配字幕，存成 docs/demo.mp4。

用法：先运行 .\\run src.live.server，等五种架构的数字积累几分钟，再在另一个终端运行 .\\run src.live.record
"""
import asyncio
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
import websockets

EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
URL, OUTPUT, PORT = "http://127.0.0.1:8000/", Path("docs/demo.mp4"), 9333
WIDTH, HEIGHT, FPS = 1440, 900, 15

HELPERS = """
window.say = text => { let e = document.getElementById('caption-bar');
  if (!e) { e = document.createElement('div'); e.id = 'caption-bar';
    e.style.cssText = 'position:fixed;left:50%;top:3px;transform:translateX(-50%);background:#191919;color:#fff;font-size:19px;font-weight:600;padding:5px 20px;border-radius:8px;z-index:9;max-width:1000px;text-align:center';
    document.body.append(e); }
  e.textContent = text; e.hidden = !text; };
window.watch = async seconds => { while (busy || watched < Math.min(seconds, now.seconds - .2)) await sleep(50); };
window.reset = async who => { while (busy) await sleep(50); $('persona').value = who; await open(); await sleep(600); };
"""

# 每一步：(字幕, 要执行的操作, 操作完停几秒)
STEPS = [
    ("系统正在运行：75 个模拟用户在刷视频，指标每秒更新", "", 6),
    ("一次操作走两条路：快路径更新兴趣，慢路径更新模型", "", 7),
    ("右边是一台手机。这是一个新用户，系统还不了解他", "$('persona').value='美食'; go('split'); await sleep(800);", 5),
    ("慢放看一次：划走之后，后台发生了什么", "$('slow').checked=true; for (let i=0;i<12 && now.category!=='美食';i++){ $('slow').checked=false; await watch(2); await next(); await sleep(250);} $('slow').checked=true; await watch(24); await next();", 3),
    ("他看完了一个美食视频，下一条马上变成美食", "", 5),
    ("每一站都能点开，看到真实数据……", "$('s-flink').click(); await sleep(2500); $('s-redis').click();", 4),
    ("……和正在运行的代码", "document.querySelector('[data-tab=code]').click(); await sleep(2500); $('s-flink').click();", 5),
    ("正常速度：模拟用户自己刷", "document.querySelector('[data-tab=data]').click(); $('slow').checked=false; setAuto(true); await sleep(20000); setAuto(false); while (busy) await sleep(50);", 1),
    ("再来一个新用户，用 DIN：看完第一个美食，前几名几乎全是美食", "await reset('美食'); for (let i=0;i<12 && now.category!=='美食';i++){ await watch(2); await next(); await sleep(300);} await watch(24); await next();", 5),
    ("同一个用户，当场换成热门榜：排序不再照顾他的口味", "await pickArch('hot'); await sleep(800); await watch(20); await next();", 6),
    ("再换回 DIN，又认得他了", "await pickArch('din'); await watch(4); await next();", 5),
    ("回到看板：五种架构同时在线，直接比较长播率", "go('board');", 7),
]


class Page:
    """通过调试协议控制 Edge：发命令、收画面。"""

    def __init__(self, socket):
        self.socket, self.count, self.answers, self.frame = socket, 0, {}, None

    async def listen(self):
        async for text in self.socket:
            message = json.loads(text)
            if "id" in message and message["id"] in self.answers:
                self.answers.pop(message["id"]).set_result(message)
            elif message.get("method") == "Page.screencastFrame":
                self.frame = base64.b64decode(message["params"]["data"])
                await self.send("Page.screencastFrameAck", sessionId=message["params"]["sessionId"])

    async def send(self, method, **params):
        self.count += 1
        future = self.answers[self.count] = asyncio.get_running_loop().create_future()
        await self.socket.send(json.dumps({"id": self.count, "method": method, "params": params}))
        return future

    async def call(self, method, **params):
        answer = await (await self.send(method, **params))
        if "error" in answer:
            raise RuntimeError(f"{method}: {answer['error']}")
        return answer["result"]

    async def run(self, code):
        result = await self.call("Runtime.evaluate", expression=f"(async () => {{ {code} }})()", awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"]["exception"].get("description"))


async def film(page, video, done):
    """按固定帧率写画面；画面没变就重复上一帧。"""
    started, written = time.time(), 0
    while not done.is_set():
        while page.frame and written < (time.time() - started) * FPS:
            await asyncio.to_thread(video.stdin.write, page.frame)
            written += 1
        await asyncio.sleep(0.02)


async def main():
    video = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg",
                              "-framerate", str(FPS), "-i", "-", "-vf", f"scale={WIDTH}:{HEIGHT}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(OUTPUT)], stdin=subprocess.PIPE)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        edge = subprocess.Popen([str(EDGE), "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={profile}", f"--window-size={WIDTH},{HEIGHT}", "--no-first-run", "about:blank"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(60):
                try:
                    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                    break
                except OSError:
                    await asyncio.sleep(0.5)
            address = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
            async with websockets.connect(address, max_size=None) as socket:
                page = Page(socket)
                listener = asyncio.create_task(page.listen())
                await page.call("Page.enable")
                await page.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=HEIGHT, deviceScaleFactor=1, mobile=False)
                await page.call("Page.navigate", url=URL)
                await asyncio.sleep(3)
                await page.run(HELPERS)
                await page.call("Page.startScreencast", format="jpeg", quality=88)
                done = asyncio.Event()
                filming = asyncio.create_task(film(page, video, done))
                for text, code, pause in STEPS:
                    print(text, flush=True)
                    await page.run(f"say({json.dumps(text, ensure_ascii=False)});")
                    await page.run(code)
                    await asyncio.sleep(pause)
                done.set()
                await filming
                await page.call("Browser.close")
                listener.cancel()
        finally:
            video.stdin.close()
            video.wait()
            if edge.poll() is None:
                edge.terminate()
    print(f"已保存 {OUTPUT}（{OUTPUT.stat().st_size / 1e6:.1f} MB）")


if __name__ == "__main__":
    asyncio.run(main())
