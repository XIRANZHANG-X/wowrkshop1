"use strict";
// 页面只做两件事：把手机上的操作发给服务器；把服务器推来的数据画出来。推荐逻辑全在后台。
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
const percent = v => (v * 100).toFixed(1) + "%", sleep = ms => new Promise(r => setTimeout(r, ms));
const STATIONS = [["action", "手机", "上报行为"], ["kafka", "Kafka", "排队、存下来"], ["flink", "Flink", "拼出谁看了什么"], ["redis", "Redis", "记住最近兴趣"],
  ["recall", "召回", "48 个里挑候选"], ["rank", "排序", "给候选打分"], ["show", "重排", "定下一条"]];
const EVENTS = { click: "有效播放", long_view: "长播", like: "点赞" };
const session = Array.from(crypto.getRandomValues(new Uint8Array(12)), b => "abcdefghijklmnopqrstuvwxyz012345"[b % 32]).join("");
let info, state = null;
let now = null, watched = 0, liked = false, busy = false, auto = false, arch = "din";   // 手机
let station = "flink", tab = "data", last = {}, chain = Promise.resolve();              // 七站
let metric = "long_view";                                                               // A/B 对比看哪个指标
const METRICS = { long_view: v => percent(v), seconds: v => v.toFixed(0) + " 秒" };
let frame = performance.now(), clock = 0;

async function call(path, data) {
  const r = await fetch("/api/" + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session, ...data }) });
  if (!r.ok) throw Object.assign(new Error((await r.json().catch(() => ({}))).error || "服务器出错了"), { status: r.status });
  return r.json();
}
const problem = e => { $("link").textContent = typeof e === "string" ? e : e.message; $("link").classList.add("bad"); };

// ---------- 手机 ----------
function show(card) {
  now = card; watched = 0; setLike(false);
  $("title").textContent = card.title; $("tag").textContent = card.category;
  const clip = info.clips[card.video_id];
  $("clip").hidden = !clip; $("screen").hidden = !!clip;
  if (clip) { $("clip").src = "/videos/" + clip; $("clip").play().catch(() => { $("clip").hidden = true; $("screen").hidden = false; }); } else $("clip").pause();
  $("phone").classList.remove("out"); $("phone").classList.add("in"); setTimeout(() => $("phone").classList.remove("in"), 260);
}
function setLike(on) { liked = on; $("like").setAttribute("aria-pressed", on); }

async function open() {
  if (busy) return;
  busy = true;
  try {
    last = {}; for (const [n] of STATIONS) { paint(n); $("s-" + n).classList.remove("on"); }
    renderDetail(); renderInterest();
    const card = await call("start", { arch, persona: $("persona").value });
    $("who").textContent = "新用户 " + card.user_id; show(card);
  } catch (e) { problem(e); } finally { busy = false; }
}

async function next() {
  if (busy || !now) return;
  const slow = $("slow").checked;
  busy = true; if (!slow) $("phone").classList.add("out");
  let lost = false;
  try {
    for (const [n] of STATIONS) $("s-" + n).classList.remove("on");
    const card = await call("leave", { play_seconds: watched, liked });
    await sleep(200);                       // 等推送到齐，也等滑走的动画放完
    if (slow) { await chain; $("phone").classList.add("out"); await sleep(220); }  // 慢放时，左边走完再换画面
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
      if ($("slow").checked) await sleep(700);
      if (auto) await next();
    } catch (e) { problem(e); await sleep(1000); if (e.status === 404) await open(); }
  }
}

function draw(t) {
  const dt = Math.min((t - frame) / 1000, 1); frame = t; clock += dt;
  if (now && document.body.dataset.view !== "board") {
    if (!busy) watched = Math.min(watched + dt * info.play_speed, now.seconds);
    if (!$("screen").hidden) drawScene($("screen"), now.category, (now.video_id * 0.6180339) % 1, clock);
    const f = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
    $("bar").style.width = watched / now.seconds * 100 + "%";
    $("time").textContent = `${f(watched)} / ${f(now.seconds)}`;
  }
  requestAnimationFrame(draw);
}

// ---------- 一次操作的七站 ----------
function summary(name, d) {
  if (name === "action") return `看了 ${d.play_seconds} 秒` + (d.events.length ? "，算作" + d.events.map(e => EVENTS[e]).join("、") : "，直接划走");
  if (name === "kafka") return `写入 ${d.messages.length} 条消息`;
  if (name === "flink") return d.timeout ? "3 秒没等到，先用旧兴趣" : `用户 ${d.message.user_id} 看了视频 ${d.message.video_id}`;
  if (name === "redis") return d.history.length ? "长播过：" + Object.entries(d.interest).map(([k, v]) => k + v).join(" ") : "还没有长播记录";
  if (name === "recall") return `挑出 ${d.candidates} 个：` + Object.entries(d.channels).filter(c => c[1]).map(([k, v]) => k + v).join(" ");
  if (name === "rank") return `${d.arch_name} 最看好：${d.ranking[0].title}`;
  return `${d.category}：${d.title}` + (d.moved ? "（同类已连出两条，换一类）" : "");
}
function paint(name) {
  const b = $("s-" + name), item = last[name];
  b.querySelector("p").textContent = item ? summary(name, item.data) : "";
  b.querySelector(".ms").textContent = item && item.ms ? item.ms + " ms" : "";
}
function onTrace(item) {  // 数据到得太快，排队依次点亮；毫秒数是服务器量的真实值
  chain = chain.then(async () => {
    last[item.station] = item; paint(item.station); $("s-" + item.station).classList.add("on");
    if (item.station === "rank") renderRanking(item.data);
    if (item.station === "redis") renderInterest();
    if (item.station === "show") {
      const chosen = last.rank.data.ranking.find(r => r.chosen);
      $("why").textContent = "推荐理由：" + (chosen ? chosen.channel : "换个口味");
      const sum = STATIONS.reduce((a, [n]) => a + (last[n] ? last[n].ms : 0), 0);
      $("total").textContent = last.action ? `从划走到选出下一条，共 ${Math.round(sum)} 毫秒` : "新用户的第一条：没有兴趣记录，只能靠热门和试探";
    }
    if (item.station === station) renderDetail();
    await sleep($("slow").checked ? 900 : 30);
  });
}
function renderRanking(d) {
  const top = Math.max(...d.ranking.map(r => r.score), 1e-9);
  $("ranking").tBodies[0].replaceChildren(...d.ranking.map(r => {
    const tr = el("tr", undefined, r.chosen ? "chosen" : ""), score = el("td"), track = el("span", undefined, "score"), fill = el("i");
    fill.style.width = Math.max(r.score / top * 100, 1) + "%"; track.append(fill); score.append(track, r.score.toFixed(3));
    tr.append(el("td", r.category), el("td", r.title), el("td", r.channel), score);
    return tr;
  }));
}
function barRow(name, share, color, text, small) {
  const row = el("div", undefined, "row"), track = el("span", undefined, "track"), fill = el("i"), value = el("span", text);
  fill.style.width = share * 100 + "%"; fill.style.background = color; track.append(fill);
  if (small) value.append(" ", el("small", small));
  row.append(el("span", name), track, value);
  return row;
}
function renderInterest() {
  const rows = Object.entries(last.redis ? last.redis.data.interest : {}).slice(0, 5), max = Math.max(...rows.map(r => r[1]));
  $("interest").replaceChildren(...rows.length ? rows.map(([name, n]) => barRow(name, n / max, "var(--accent)", n + " 个")) : [el("p", "新用户，还什么都不知道。看完一个视频，这里就会变。", "note")]);
}
function renderDetail() {
  const [, name, sub] = STATIONS.find(s => s[0] === station), [file, code] = info.code[station], item = last[station];
  $("detail-name").textContent = `${name}：${sub}`;
  $("detail-file").textContent = tab === "code" ? file : "";
  const compact = (k, v) => Array.isArray(v) && v.every(x => typeof x === "number") ? "[" + v.join(", ") + "]" : v;
  $("detail").textContent = tab === "code" ? code : item ? JSON.stringify(item.data, compact, 2) : "在手机上划一下，这里显示这一步收到的真实数据";
  document.querySelectorAll("[data-tab]").forEach(b => b.setAttribute("aria-pressed", b.dataset.tab === tab));
  for (const [n] of STATIONS) $("s-" + n).setAttribute("aria-pressed", n === station);
}

// ---------- 整体看板 ----------
function renderState(s) {
  state = s;
  if (s.errors.length) problem("后台出错：" + s.errors.at(-1)); else { $("link").textContent = "实时更新中"; $("link").classList.remove("bad"); }
  const k = s.kpi, m = s.model, action = s.action_ms ?? "…", sample = s.sample_ms ? (s.sample_ms / 1000).toFixed(1) : "…";
  $("kpis").replaceChildren(...[["每秒曝光", s.rate], ["有效播放率", k.n ? percent(k.click) : "…"], ["长播率", k.n ? percent(k.long_view) : "…"],
    ["点赞率", k.n ? percent(k.like) : "…"], ["人均时长", k.seconds ?? "…", "秒"], ["行为延迟", action, "毫秒"], ["样本延迟", sample, "秒"]].map(([name, value, unit]) => {
    const d = el("div"), b = el("b", value); if (unit) b.append(el("small", unit)); d.append(el("span", name), b); return d;
  }));
  const lane = (id, rows) => $(id).replaceChildren(...rows.map(([a, b, c]) => { const li = el("li"); li.append(el("b", a), el("span", b), el("strong", c)); return li; }));
  lane("fast", [["手机", "划走时上报行为", s.rate + " 次/秒"], ["Kafka", "两条流：曝光、反馈", "先存下"], ["Flink", "拼出谁看了哪个视频", action + " 毫秒"],
    ["Redis", "每人最近 20 个长播", "内存直读"], ["召回、排序、重排", "五种架构可切换", "下一条视频"]]);
  lane("slowlane", [["Kafka", "同样的两条流", "共用"], ["Flink", `曝光后等 ${info.wait_s} 秒反馈`, sample + " 秒出样本"], ["样本流", "没有反馈就是负样本", `学了 ${m.samples.toLocaleString()} 条`],
    ["增量训练", "每 10 秒学一批", m.version ? `用时 ${m.ms} 毫秒` : "等第一批"], ["新模型上线", "直接替换参数", m.version ? `第 ${m.version} 版` : "初始版"]]);
  renderArms(s.arms);
  $("hot").replaceChildren(...s.hot.map(h => { const li = el("li"); li.append(el("em", h.category), el("span", h.title), el("b", percent(h.rate))); return li; }));
  renderLine(s.line);
}
// 每组一根条：长度是估计值，上面的横线是 95% 区间。区间和第一名重叠的，还分不出高低
function renderArms(arms) {
  const format = METRICS[metric], value = a => a[metric];
  const top = Math.max(...arms.map(a => value(a)[2] ?? value(a)[0] ?? 0), 1e-9);
  $("arms").replaceChildren(...arms.map(a => {
    const [mean, low, high] = value(a);
    const row = barRow(a.name, (mean ?? 0) / top, `var(--${a.arch})`, mean == null ? "…" : format(mean), a.users.toLocaleString() + " 人");
    if (low != null) {
      const ci = el("b", undefined, "ci"); ci.style.left = low / top * 100 + "%"; ci.style.width = (high - low) / top * 100 + "%";
      row.querySelector(".track").append(ci);
      row.dataset.tip = `${a.name}：${format(mean)}，95% 区间 ${format(low)}–${format(high)}，${a.users} 个用户、${a.views} 次观看`;
    }
    return row;
  }));
  const ready = arms.filter(a => value(a)[1] != null && a.users >= 30);
  if (ready.length < arms.length) { $("verdict").textContent = "每组满 30 个用户后，再看高低"; return; }
  const leader = ready.reduce((a, b) => value(b)[0] > value(a)[0] ? b : a);
  const tied = ready.filter(a => a !== leader && value(a)[2] >= value(leader)[1]).map(a => a.name);
  $("verdict").textContent = tied.length ? `${leader.name}最高，但和${tied.join("、")}的区间重叠，还分不出高低` : `${leader.name}最高，区间和其他组都不重叠`;
}
function showTip(e, text) {
  $("tip").hidden = false; $("tip").textContent = text;
  $("tip").style.left = Math.min(e.clientX + 12, innerWidth - 260) + "px"; $("tip").style.top = e.clientY - 34 + "px";
}
$("arms").addEventListener("pointermove", e => { const row = e.target.closest("[data-tip]"); if (row) showTip(e, row.dataset.tip); else $("tip").hidden = true; });
$("arms").addEventListener("pointerleave", () => { $("tip").hidden = true; });
function pickMetric(m) {
  metric = m; $("metric").querySelectorAll("button").forEach(b => b.setAttribute("aria-checked", b.dataset.metric === m));
  if (state) renderArms(state.arms);
}

const LINE = { w: 320, h: 132, left: 26, right: 316, n: 180 };
const lineX = (i, count) => LINE.left + (i + LINE.n - count) / (LINE.n - 1) * (LINE.right - LINE.left);
function renderLine(v) {
  if (v.length < 2) return;
  const { w, h, left } = LINE, floor = h - 18, top = Math.max(10, Math.ceil(Math.max(...v) / 10) * 10), y = n => 8 + (1 - n / top) * (floor - 8);
  const grid = [0, top / 2, top].map(n => `<line x1="${left}" x2="${w}" y1="${y(n)}" y2="${y(n)}" stroke="#d9dce0"/><text x="${left - 5}" y="${y(n) + 4}" text-anchor="end">${n}</text>`).join("");
  const points = v.map((n, i) => lineX(i, v.length).toFixed(1) + "," + y(n).toFixed(1)).join(" ");
  $("line").innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="每秒曝光数，现在 ${v.at(-1)}">${grid}<text x="${left}" y="${h - 3}">3 分钟前</text><text x="${w}" y="${h - 3}" text-anchor="end">现在</text>` +
    `<polyline points="${points}" fill="none" stroke="#0b6b5d" stroke-width="2" stroke-linejoin="round"/><line id="cross" y1="8" y2="${floor}" stroke="#5c6166" visibility="hidden"/></svg>`;
}
$("line").addEventListener("pointermove", e => {
  const svg = $("line").firstChild; if (!svg || !state) return;
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()), v = state.line;
  const i = Math.min(v.length - 1, Math.max(0, Math.round((p.x - LINE.left) / (LINE.right - LINE.left) * (LINE.n - 1) - LINE.n + v.length)));
  const cross = $("cross"); cross.setAttribute("x1", lineX(i, v.length)); cross.setAttribute("x2", lineX(i, v.length)); cross.setAttribute("visibility", "visible");
  showTip(e, `${v.length - 1 - i} 秒前：${v[i]} 次`);
});
$("line").addEventListener("pointerleave", () => { $("tip").hidden = true; });

// ---------- 按钮和按键 ----------
function go(view) {
  document.body.dataset.view = view;
  document.querySelectorAll("[data-go]").forEach(b => b.setAttribute("aria-current", b.dataset.go === view));
  if (view !== "board" && !now) open();
}
async function pickArch(a) {
  arch = a; $("arch").querySelectorAll("button").forEach(b => b.setAttribute("aria-checked", b.dataset.arch === a));
  if (now) await call("switch", { arch }).catch(problem);
}
function setAuto(on) { if (on === auto) return; auto = on; $("auto").setAttribute("aria-pressed", on); $("auto").textContent = on ? "停下，我来刷" : "让他自动刷"; if (on) autopilot(); }

async function begin() {
  info = await (await fetch("/api/info")).json();
  for (const [n, name, sub] of STATIONS) {
    const li = el("li"), b = el("button"), head = el("b", name); b.id = "s-" + n; head.append(el("span", "", "ms"));
    b.append(head, el("small", sub), el("p")); b.onclick = () => { station = n; renderDetail(); }; li.append(b); $("stations").append(li);
  }
  for (const [a, name] of Object.entries(info.architectures)) { const b = el("button", name); b.dataset.arch = a; b.setAttribute("role", "radio"); b.onclick = () => pickArch(a); $("arch").append(b); }
  for (const [value, text] of [["", "随机兴趣"], ...info.categories.map(c => [c, "爱看" + c])]) { const o = el("option", text); o.value = value; $("persona").append(o); }
  $("persona").value = "美食";
  $("credit").textContent = `播放加速 ${info.play_speed} 倍。标题和动画是示意，视频编号来自 KuaiRand`;
  const row = el("tr"), cell = el("td", "切换上面的架构，再划一下，看同一个用户会得到什么", "empty"); row.append(cell); $("ranking").tBodies[0].append(row);
  await pickArch(arch); renderDetail(); renderInterest();

  // SSE：服务器有新数据就推过来，断线后浏览器会自动重连
  const source = new EventSource("/events?session=" + session);
  source.addEventListener("trace", e => onTrace(JSON.parse(e.data)));
  source.addEventListener("state", e => renderState(JSON.parse(e.data)));
  source.onerror = () => problem("连接断了，正在重连…");

  document.querySelectorAll("[data-go]").forEach(b => { b.onclick = () => go(b.dataset.go); });
  document.querySelectorAll("[data-tab]").forEach(b => { b.onclick = () => { tab = b.dataset.tab; renderDetail(); }; });
  document.querySelectorAll("[data-metric]").forEach(b => { b.onclick = () => pickMetric(b.dataset.metric); });
  pickMetric(metric);
  $("next").onclick = next; $("like").onclick = () => setLike(!liked); $("fresh").onclick = open; $("persona").onchange = open; $("auto").onclick = () => setAuto(!auto);
  let from = null, wheel = 0;
  $("phone").addEventListener("pointerdown", e => { from = e.target.closest("button") ? null : e.clientY; });
  addEventListener("pointerup", e => { if (from !== null && from - e.clientY > 50) next(); from = null; });
  $("phone").addEventListener("dblclick", e => { if (!e.target.closest("button")) setLike(!liked); });
  $("phone").addEventListener("wheel", e => { e.preventDefault(); if (e.deltaY > 0 && performance.now() - wheel > 700) { wheel = performance.now(); next(); } }, { passive: false });
  addEventListener("keydown", e => {
    if (e.repeat || document.body.dataset.view === "board" || e.target.closest("select, pre")) return;
    if (e.key === "ArrowDown") { e.preventDefault(); next(); }
    if (e.key.toLowerCase() === "l") setLike(!liked);
  });
  requestAnimationFrame(draw);
  const view = new URLSearchParams(location.search).get("view"); go(["split", "phone"].includes(view) ? view : "board");
}
begin().catch(e => problem("打不开：" + e.message));
