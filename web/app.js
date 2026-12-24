"use strict";
// 页面只做两件事：把手机上的操作发给服务器；把服务器推来的数据画出来。推荐逻辑全在后台。
// 这个文件管手机、页头、代码抽屉和切换页面。三页的画法各在一个文件：loop.js、learn.js、ab.js。
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
const percent = v => (v * 100).toFixed(1) + "%", sleep = ms => new Promise(r => setTimeout(r, ms));
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const rem = () => parseFloat(getComputedStyle(document.documentElement).fontSize);
const session = Array.from(crypto.getRandomValues(new Uint8Array(12)), b => "abcdefghijklmnopqrstuvwxyz012345"[b % 32]).join("");
let info, state = null, videos = {};                                                     // videos：视频编号 → 标题、类目、时长
let now = null, watched = 0, liked = false, busy = false, auto = false, step = false, arch = "din";  // 手机
let frame = performance.now(), clock = 0;

async function call(path, data) {
  const r = await fetch("/api/" + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session, ...data }) });
  if (!r.ok) throw Object.assign(new Error((await r.json().catch(() => ({}))).error || "服务器出错了"), { status: r.status });
  return r.json();
}
function problem(e) { $("link").hidden = !e; $("vitals").hidden = !!e; $("link").textContent = !e ? "" : typeof e === "string" ? e : e.message; }

// ---------- 手机 ----------
function show(card) {
  now = card; watched = 0; setLike(false);
  $("title").textContent = card.title; $("tag").textContent = card.category;
  const clip = info.clips[card.video_id];
  $("clip").hidden = !clip; $("screen").hidden = !!clip;
  if (clip) { $("clip").src = "/videos/" + clip; $("clip").play().catch(() => { $("clip").hidden = true; $("screen").hidden = false; }); } else $("clip").pause();
  $("phone").classList.remove("out"); $("phone").classList.add("in"); setTimeout(() => $("phone").classList.remove("in"), 260);
}
function setLike(on) { liked = on; $("like").setAttribute("aria-pressed", on); $("sig-like").classList.toggle("lit", on); }

// 换一个新用户，从头开始
async function open() {
  if (pass) await release();
  if (busy) return;
  busy = true;
  try {
    newTrip();
    show(await call("start", { arch, persona: $("persona").value }));
  } catch (e) { problem(e); } finally { busy = false; }
}

// 划走当前视频。逐步讲解时，这个按钮先用来放行到下一站
async function next() {
  if (pass) return pass();
  if (busy || !now) return;
  busy = true;
  const slow = step;
  if (!slow) $("phone").classList.add("out");
  let lost = false;
  try {
    const card = await call("leave", { play_seconds: watched, liked });
    await sleep(200);                       // 等推送到齐，也等滑走的动画放完
    if (slow) { await chain; await gate(); $("stop-show").classList.remove("here"); $("phone").classList.add("out"); await sleep(220); }  // 六站都讲完，再换画面
    show(card);
  } catch (e) {
    lost = e.status === 404;                // 服务器重启过，重新开一个用户
    if (!lost) problem(e);
    $("phone").classList.remove("out");
  } finally { busy = false; }
  if (lost) await open();
}

async function autopilot() {
  while (auto) {
    if (busy || !now) { await sleep(100); continue; }
    try {
      const plan = await call("simulate"), card = now;
      while (auto && now === card && watched < plan.play_seconds - .3) await sleep(60);
      if (!auto) return;
      if (now !== card) continue;
      if (plan.liked && !liked) { setLike(true); await sleep(450); }
      if (auto) await next();
    } catch (e) { problem(e); await sleep(1000); if (e.status === 404) await open(); }
  }
}
function setAuto(on) { if (on === auto) return; if (on) setStep(false); auto = on; $("auto").setAttribute("aria-pressed", on); if (on) autopilot(); }
function setStep(on) {
  if (on === step) return;
  if (on) setAuto(false);
  step = on; $("step").setAttribute("aria-pressed", on); $("loop").classList.toggle("stepping", on);
  if (!on && pass) release();
}

function draw(t) {
  const dt = Math.min((t - frame) / 1000, 1), view = document.body.dataset.view; frame = t; clock += dt;
  if (now) {
    if (!busy) watched = Math.min(watched + dt * info.play_speed, now.seconds);
    if (view === "swipe" || view === "phone") {
      if (!$("screen").hidden) drawScene($("screen"), now, clock);
      for (const [name, seconds] of Object.entries(info.seconds)) $("sig-" + name).classList.toggle("lit", watched >= seconds);
      const f = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
      $("bar").style.transform = `scaleX(${watched / now.seconds})`;
      $("time").textContent = `${f(watched)} / ${f(now.seconds)}`;
    }
  }
  if (view === "learn") drawRiver(t, dt);
  requestAnimationFrame(draw);
}

// ---------- 页头的三个数 ----------
// 服务器每秒推一次，这里每 5 秒才换一次，每秒曝光取 10 秒平均：跳得慢，才看得出是涨是跌
let ticks = 0;
function renderVitals(s) {
  if (ticks++ % 5) return;
  const recent = s.line.slice(-10), rate = recent.reduce((a, b) => a + b, 0) / (recent.length || 1), k = s.kpi;
  $("vitals").replaceChildren(...[["每秒曝光", Math.round(rate) || "—"], ["长播率", k.n ? percent(k.long_view) : "—"], ["人均时长", k.seconds == null ? "—" : Math.round(k.seconds) + " 秒"]]
    .map(([name, value]) => { const d = el("div"); d.append(el("dt", name), el("dd", value)); return d; }));
}
function onState(s) {
  state = s;
  problem(s.errors.length ? "后台出错：" + s.errors.at(-1) : "");
  renderVitals(s);
  if (document.body.dataset.view === "learn") renderLearn(s);
  if (document.body.dataset.view === "ab") renderArms(s);
}

// ---------- 抽屉：任何一站都能打开，看这一次的真实数据和正在运行的代码 ----------
let drawer = null, tab = "data";
function openDrawer(name) { drawer = name; $("drawer").hidden = false; renderDrawer(); }
function closeDrawer(back = true) {
  if (!drawer) return;
  if (back) $("s-" + drawer).focus({ preventScroll: true });
  drawer = null; $("drawer").hidden = true; renderDrawer();
}
function renderDrawer() {
  document.querySelectorAll(".code-button").forEach(b => b.setAttribute("aria-expanded", b.id === "s-" + drawer));
  if (!drawer) return;
  const [file, code] = info.code[drawer], data = drawer in STOPS ? last[drawer]?.data : learnData(drawer);
  const compact = (k, v) => Array.isArray(v) && v.every(x => typeof x === "number") ? "[" + v.join(", ") + "]" : v;
  $("drawer-name").textContent = $("s-" + drawer).dataset.name;
  $("drawer-file").textContent = tab === "code" ? file : ""; $("drawer-file").hidden = tab !== "code";
  $("detail").textContent = tab === "code" ? code : data ? JSON.stringify(data, compact, 2).replace(/"\[([\d., -]*)\]"/g, "[$1]") : "划走一条视频，这里就有数据";
  document.querySelectorAll("[data-tab]").forEach(b => b.setAttribute("aria-checked", b.dataset.tab === tab));
}

// ---------- 提示 ----------
function showTip(e) {
  const from = e.target.closest?.("[data-tip]");
  $("tip").hidden = !from;
  if (!from) return;
  $("tip").textContent = from.dataset.tip;
  $("tip").style.left = Math.min(e.clientX + 14, innerWidth - $("tip").offsetWidth - 8) + "px";
  $("tip").style.top = Math.max(e.clientY - $("tip").offsetHeight - 10, 4) + "px";
}

// ---------- 切换页面、模型、深浅色 ----------
// 默认深色；教室灯亮就换浅色。选过一次就记住，网址里写 ?theme=light 也行
function setTheme(name) { document.documentElement.dataset.theme = name; localStorage.setItem("theme", name); flow = null; }
const VIEWS = ["swipe", "learn", "ab"];
function go(view) {
  closeDrawer(false);
  document.body.dataset.view = view;
  document.querySelectorAll("[data-go]").forEach(b => b.setAttribute("aria-current", b.dataset.go === view));
  if (view === "swipe") drawTrack();
  if (view === "learn" && state) renderLearn(state);
  if (view === "ab" && state) renderArms(state);
}
async function pickArch(a) {
  arch = a; document.querySelectorAll("[data-arch]").forEach(b => b.setAttribute("aria-checked", b.dataset.arch === a));
  if (!now) return;
  try { rerank(await call("switch", { arch })); } catch (e) { problem(e); }
}

async function begin() {
  info = await (await fetch("/api/info")).json();
  videos = Object.fromEntries(info.pool.map(c => [c.video_id, c]));
  takeShots(info.pool);
  $("speed").textContent = info.play_speed;
  for (const [value, text] of [["", "随机口味"], ...info.categories.map(c => [c, "爱看" + c])]) { const o = el("option", text); o.value = value; $("persona").append(o); }
  $("persona").value = "美食";
  buildLoop(); buildLearn(); buildArms();
  await pickArch(arch);
  const query = new URLSearchParams(location.search), wanted = query.get("view"), view = wanted === "phone" || VIEWS.includes(wanted) ? wanted : "swipe";
  setTheme(query.get("theme") ?? localStorage.getItem("theme") ?? "dark");
  go(view);

  // SSE：服务器有新数据就推过来，断线后浏览器会自动重连
  const source = new EventSource(`/events?session=${session}&view=${view}`);
  source.addEventListener("trace", e => onTrace(JSON.parse(e.data)));
  source.addEventListener("state", e => onState(JSON.parse(e.data)));
  source.onopen = () => problem("");
  const connected = new Promise(r => { source.addEventListener("open", r, { once: true }); setTimeout(r, 2000); });
  source.onerror = () => problem("连接断了，正在重连…");

  document.querySelectorAll("[data-go]").forEach(b => { b.onclick = () => go(b.dataset.go); });
  document.querySelectorAll("[data-tab]").forEach(b => { b.onclick = () => { tab = b.dataset.tab; renderDrawer(); }; });
  $("next").onclick = next; $("like").onclick = () => setLike(!liked); $("close").onclick = () => closeDrawer();
  $("fresh").onclick = open; $("persona").onchange = open;
  $("auto").onclick = () => setAuto(!auto); $("step").onclick = () => setStep(!step);
  $("theme").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  addEventListener("pointermove", showTip);
  let from = null, wheel = 0;
  $("phone").addEventListener("pointerdown", e => { from = e.target.closest("button") ? null : e.clientY; });
  addEventListener("pointerup", e => { if (from !== null && from - e.clientY > 50) next(); from = null; });
  $("phone").addEventListener("dblclick", e => { if (!e.target.closest("button")) setLike(!liked); });
  $("phone").addEventListener("wheel", e => { e.preventDefault(); if (e.deltaY > 0 && performance.now() - wheel > 700) { wheel = performance.now(); next(); } }, { passive: false });
  // 1 2 3 切换页面，↓ 划走，L 点赞；→ 或翻页笔：划走，逐步讲解时走到下一站
  addEventListener("keydown", e => {
    if (e.repeat || e.ctrlKey || e.altKey || e.metaKey || e.target.closest("select, pre")) return;
    if (e.key === "Escape") closeDrawer();
    if (VIEWS[e.key - 1] && document.body.dataset.view !== "phone") go(VIEWS[e.key - 1]);
    if (!["swipe", "phone"].includes(document.body.dataset.view)) return;
    if (["ArrowDown", "ArrowRight", "PageDown"].includes(e.key)) { e.preventDefault(); next(); }
    if (e.key.toLowerCase() === "l") setLike(!liked);
  });
  requestAnimationFrame(draw);
  await connected;                          // 先连上推送再开始，第一条视频的数据才不会漏
  await open();
}
addEventListener("DOMContentLoaded", () => begin().catch(e => problem("打不开：" + e.message)));
