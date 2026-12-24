"""录一段保底视频：自动打开网页、操作手机、配字幕，存成 docs/demo.mp4。

用法：先运行 .\\run src.live.server，等五组的人数积累几分钟，再在另一个终端运行 .\\run src.live.record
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
    e.style.cssText = 'position:fixed;left:50%;bottom:4px;transform:translateX(-50%);background:#fff;color:#151b28;font-size:20px;font-weight:700;padding:5px 22px;border-radius:8px;z-index:999;white-space:nowrap;box-shadow:0 2px 12px #0006';
    document.body.append(e); }
  e.textContent = text; e.hidden = !text; };
window.watch = async seconds => { while (busy || watched < Math.min(seconds, now.seconds - .2)) await sleep(50); };
window.until = async category => { for (let i = 0; i < 12 && now.category !== category; i++) { await watch(2); await next(); await sleep(300); } };
"""

# 每一步：(字幕, 要执行的操作, 操作完停几秒)
STEPS = [
    ("一个新用户，系统还不了解他，只能推热门的和新的", "go('swipe');", 5),
    ("他看完了一个美食视频，划走。下面一站一站看", "await until('美食'); setStep(true); await watch(24); next(); await sleep(1500);", 2),
    ("行为先进 Kafka 排队：划走、长播、有效播放，排在同一条队里", "", 4),
    ("Flink 把两条流接上：他看了什么，看了多久", "next();", 5),
    ("Redis 记下他长播过的视频", "next();", 4),
    ("召回：四路各挑一些，凑出候选", "next();", 5),
    ("排序：DIN 给每个候选打分", "next();", 4),
    ("重排：同一类最多连出两条，定下一条", "next();", 4),
    ("下一条回到手机上，一圈约 40 毫秒", "next(); await sleep(800); setStep(false);", 4),
    ("每一站都能点开，看这一次的数据和正在运行的代码", "$('s-flink').click(); await sleep(3000); document.querySelector('[data-tab=code]').click();", 4),
    ("正常速度：让他自己刷", "closeDrawer(); setAuto(true); await sleep(15000); setAuto(false); while (busy) await sleep(50);", 1),
    ("同一个人、同一批候选，换成热门榜，顺序马上变", "await sleep(500); await pickArch('hot');", 5),
    ("再换回 DIN，又照顾他的口味了", "await pickArch('din');", 4),
    ("75 个模拟用户同时在刷。每个点是一次观看，橙色的是刚才那个人", "go('learn');", 8),
    ("等满 35 秒，答案才定下来，掉进训练样本", "", 8),
    ("每 10 秒，模型用这一框样本更新一次", "", 10),
    ("五种方法同时在线，比较长播率。横线是 95% 区间", "go('ab');", 7),
    ("换成人均时长再看：区间重叠的，还分不出高低", "pickMetric('seconds');", 6),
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
