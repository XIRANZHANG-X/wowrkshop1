"use strict";
// "在线学习"这一页：河里每个点是一次真实的观看。它要漂 35 秒等反馈，流到头才知道答案，掉进样本框；每 10 秒，这一框拿去更新模型。
const AFTER = 3;                           // 过了 35 秒的线，Flink 还要约 3 秒才交出样本，这一段也画出来
const dots = new Map();                    // 还在等反馈的观看：编号 → 高低位置、什么时候开始漂、有没有长播
const mine = new Set();                    // 哪些是手机上那个人的
let falling = [], flying = [], pile = { yes: 0, no: 0 }, counts = { yes: 0, no: 0 }, version = null, drawnAt = 0, flow = null;

function buildLearn() {
  $("crowd").replaceChildren(...Array.from({ length: 75 }, () => el("span", undefined, "mini")), el("span", undefined, "mini you"));
  $("flag").textContent = info.wait_s + " 秒"; $("pace").textContent = `每 ${info.update_s} 秒`;
  $("nets").replaceChildren(...["deepfm", "din", "mmoe"].map(a => {
    const net = el("figure"); net.innerHTML = drawNet(NETS[a]); net.append(el("figcaption", info.architectures[a].split(" ")[0]));
    return net;
  }));
  $("cap-sample").append(codeButton("sample", "等反馈")); $("cap-batch").append(codeButton("batch", "训练样本")); $("cap-train").append(codeButton("train", "模型更新"));
  new ResizeObserver(() => { flow = null; }).observe($("learn"));
}

// 手机换了一条视频：新的从下面滑上来。一秒里换的分散开，不然会整排一起跳
function flip(mini, id) {
  if (mini.dataset.video === String(id ?? "")) return;
  const first = mini.dataset.video === undefined;
  mini.dataset.video = id ?? "";
  setTimeout(() => {
    const picture = id ? shot(videos[id]) : el("i", undefined, "shot");
    mini.replaceChildren(picture);
    if (!first && !calm.matches) picture.animate([{ transform: "translateY(80%)" }, { transform: "none" }], { duration: 280, easing: "cubic-bezier(0.16, 1, 0.3, 1)" });
  }, first ? 0 : Math.random() * 900);
}

function renderLearn(s) {
  const t = performance.now(), arrived = new Set();
  if (t - drawnAt > 3000) { dots.clear(); falling = []; flying = []; version = s.model.version; }   // 刚切到这一页，从现在的样子画起
  drawnAt = t;
  s.crowd.forEach((id, k) => flip($("crowd").children[k], id));
  flip($("crowd").lastChild, now?.video_id);
  $("people").textContent = s.crowd.length + " 人";

  for (const [id, age, yes] of s.undecided) {
    arrived.add(id);
    const d = dots.get(id);
    if (d) { d.born += (t - age - d.born) * .3; d.yes = yes; } else dots.set(id, { y: id % 100003 * .6180339887 % 1, jam: id % 100003 * .7548776662 % 1, born: t - age, yes, grown: yes });
    dots.get(id).you = mine.has(id);
  }
  for (const [id, d] of dots) if (!arrived.has(id)) { dots.delete(id); falling.push({ ...d, start: t + Math.random() * 900 }); }

  if (version !== s.model.version) { version = s.model.version; learn(t); }
  counts = { yes: s.batch.long_view, no: s.batch.n - s.batch.long_view };
  $("version").textContent = version ? `第 ${version.toLocaleString()} 版` : "初始版";
  $("batch").textContent = s.batch.n.toLocaleString() + " 条";
  $("count-yes").textContent = counts.yes; $("count-no").textContent = counts.no;
  if (drawer) renderDrawer();
}
// 模型更新了一版：这一框样本飞进三个网络
function learn(t) {
  if (!flow || calm.matches) return;
  for (const kind of ["yes", "no"]) for (let i = 0; i < pile[kind]; i++) {
    const [x, y] = seat(kind, i), to = flow.nets[i % flow.nets.length];
    flying.push({ x, y, kind, to: [to[0] + (Math.random() - .5) * 60, to[1] + (Math.random() - .5) * 40], start: t + Math.random() * 350 });
  }
  $("nets").classList.remove("learning"); void $("nets").offsetWidth; $("nets").classList.add("learning");
}
function learnData(name) {
  if (!state) return null;
  const { undecided, sample, model } = state;
  if (name === "batch") return sample;     // 刚产出的一条，原样显示
  return name === "sample" ? { 等反馈的观看: undecided.length, 其中已长播: undecided.filter(x => x[2]).length, 等几秒: info.wait_s } : { 版本: model.version, 一共学了几条: model.samples, 上次更新用了几毫秒: model.ms };
}

// ---------- 画布：河、掉落、样本框 ----------
function measure() {
  const canvas = $("river"), base = $("learn").getBoundingClientRect(), ratio = Math.min(devicePixelRatio || 1, 2), r = rem();
  if (!base.width) return null;
  canvas.width = base.width * ratio; canvas.height = base.height * ratio;
  const c = canvas.getContext("2d"); c.setTransform(ratio, 0, 0, ratio, 0, 0);
  const spot = e => { const b = e.getBoundingClientRect(); return { l: b.left - base.left, r: b.right - base.left, t: b.top - base.top, b: b.bottom - base.top }; };
  const [s, nets, people, card] = [$("stream"), $("nets"), document.querySelector(".people"), document.querySelector(".delta")].map(spot), bins = { yes: spot($("bin-yes")), no: spot($("bin-no")) };
  const css = getComputedStyle(document.documentElement), color = n => css.getPropertyValue("--color-" + n), total = info.wait_s + AFTER;
  // 河从左往右流，到 35 秒的线后面拐弯向下，通到样本框
  const gate = s.l + (s.r - s.l) * info.wait_s / total, drop = bins.no.t - r * .4;
  const water = new Path2D(bend([[s.l, s.t], [s.r, s.t], [s.r, drop]], r * 1.8) + bend([[gate, drop], [gate, s.b], [s.l, s.b]], r * 1.8).replace("M", "L") + "Z");
  const depth = c.createLinearGradient(s.l, 0, s.r, 0); depth.addColorStop(0, color("card")); depth.addColorStop(.5, color("all-soft"));
  const middle = (nets.t + nets.b) / 2 - r, stacked = nets.r > bins.yes.l;   // 窄屏上下排，就不画左右的箭头
  const arrow = (x0, x1, y) => new Path2D(`M${x0} ${y}H${x1}` + chevron(x1, y, x1 < x0 ? Math.PI : 0, r * .6));
  const arrows = stacked ? [] : [arrow(people.r + r * .5, card.l - r * .4, (s.t + s.b) / 2), arrow(bins.yes.l - r * 1.2, nets.r + r * 1.2, middle), arrow(card.l - r * .5, people.r + r * .4, middle)];
  $("flag").style.left = gate - s.l + "px";
  $("pace").hidden = stacked; $("pace").style.left = (bins.yes.l + nets.r) / 2 + "px"; $("pace").style.top = middle - r * .7 + "px";
  return { c, w: base.width, h: base.height, r, s, gate, bins, water, depth, arrows, speed: (s.r - s.l) / total / 1000,
    nets: [...$("nets").children].map(n => { const b = spot(n); return [(b.l + b.r) / 2, (b.t + b.b) / 2]; }), line: new Path2D(`M${gate} ${s.t}V${s.b}`),
    all: color("all"), idle: color("idle"), me: color("me"), card: color("card") };
}
// 样本框里第 i 个点的位置：从底下一排排往上摞
function seat(kind, i) {
  const b = flow.bins[kind], gap = flow.r * .74, columns = Math.max(1, Math.floor((b.r - b.l - flow.r * .8) / gap)), left = b.l + (b.r - b.l - (columns - 1) * gap) / 2;
  return [left + i % columns * gap, Math.max(b.b - flow.r * .8 - Math.floor(i / columns) * gap, b.t + flow.r * .7)];
}
function drawRiver(t) {
  if (!(flow ??= measure())) return;
  const { c, r, s } = flow, clockNow = calm.matches ? drawnAt : t;
  const disc = (x, y, size, fill, stroke) => { c.beginPath(); c.arc(x, y, size, 0, 7); if (fill) { c.fillStyle = fill; c.fill(); } if (stroke) { c.strokeStyle = stroke; c.stroke(); } };
  // 漂到头还没变成样本的（Flink 停了），都挤在线后面
  const place = d => [Math.min(s.l + (clockNow - d.born) * flow.speed, s.r - r * .7 - d.jam * r * 4.2), s.t + r * .9 + d.y * (s.b - s.t - r * 1.8)];
  c.clearRect(0, 0, flow.w, flow.h);
  c.fillStyle = flow.depth; c.fill(flow.water);
  c.lineCap = c.lineJoin = "round"; c.lineWidth = r * .16; c.strokeStyle = flow.all;
  flow.arrows.forEach(a => c.stroke(a));
  c.lineWidth = r * .12; c.strokeStyle = flow.idle; c.setLineDash([r * .4, r * .4]); c.stroke(flow.line); c.setLineDash([]);

  const top = [];
  c.lineWidth = r * .1;
  for (const d of [...dots.values(), ...falling.filter(d => d.start > t)]) {
    const [x, y] = place(d);
    if (d.you) { top.push([x, y]); continue; }
    d.grown += (d.yes - d.grown) * .12;
    disc(x, y, r * (.24 + .1 * d.grown), d.yes ? flow.all : flow.card, d.yes ? null : flow.idle);
  }
  // 掉进样本框：长播进左边，没有长播进右边
  const down = { yes: 0, no: 0 };
  falling = falling.filter(d => {
    const kind = d.yes ? "yes" : "no";
    if (d.start > t) { down[kind]++; return true; }
    const k = Math.min((t - d.start) / 700, 1), e = k * k;
    d.from ??= place(d); d.seat ??= seat(kind, Math.max(counts[kind] - 1, 0));
    const mid = [(flow.gate + s.r) / 2, (s.b + d.seat[1]) / 2], at = i => (1 - e) * (1 - e) * d.from[i] + 2 * e * (1 - e) * mid[i] + e * e * d.seat[i];
    if (k < 1) { down[kind]++; if (d.you) top.push([at(0), at(1)]); else disc(at(0), at(1), r * .3, d.yes ? flow.all : flow.idle); }
    return k < 1;
  });
  for (const kind of ["yes", "no"]) {
    pile[kind] = Math.max(counts[kind] - down[kind], 0);
    for (let i = 0; i < pile[kind]; i++) disc(...seat(kind, i), r * .28, kind === "yes" ? flow.all : flow.idle);
  }
  flying = flying.filter(d => {
    const k = Math.min(Math.max((t - d.start) / 620, 0), 1), e = 1 - (1 - k) ** 3;
    c.globalAlpha = 1 - k * k; disc(d.x + (d.to[0] - d.x) * e, d.y + (d.to[1] - d.y) * e, r * .28, d.kind === "yes" ? flow.all : flow.idle); c.globalAlpha = 1;
    return k < 1;
  });
  c.lineWidth = r * .2;
  top.forEach(([x, y]) => disc(x, y, r * .62, flow.me, flow.card));
}

// ---------- 三个网络的简图，照着各自的结构画：下面是输入，上面是输出 ----------
const NETS = {
  // 左边 FM 两两组合，右边是神经网络，最后加起来
  deepfm: { nodes: { a: [18, 112], b: [56, 112], c: [94, 112], d: [132, 112], fm: [26, 56, "gate"], h1: [70, 76], h2: [102, 76], h3: [134, 76], g1: [84, 42], g2: [118, 42], out: [75, 10, "out"] },
    links: "a-fm b-fm c-fm d-fm a-h1 a-h2 b-h1 b-h3 c-h2 c-h3 d-h2 d-h3 h1-g1 h1-g2 h2-g1 h2-g2 h3-g1 h3-g2 g1-out g2-out fm-out" },
  // 看过的视频按相关程度加权：线越粗，越相关
  din: { nodes: { a: [14, 112], b: [46, 112], c: [78, 112], v: [132, 112], sum: [46, 66, "gate"], h1: [62, 36], h2: [96, 36], h3: [130, 36], out: [96, 10, "out"] },
    links: "a-sum*4 b-sum c-sum*2.6 v-sum sum-h1 sum-h2 sum-h3 v-h1 v-h2 v-h3 h1-out h2-out h3-out" },
  // 几个专家，三个目标各听各的
  mmoe: { nodes: { x: [75, 114], e1: [15, 76], e2: [55, 76], e3: [95, 76], e4: [135, 76], o1: [28, 34, "gate"], o2: [75, 34, "gate"], o3: [122, 34, "gate"] }, icons: { eye: [18, 0], star: [65, 0], heart: [112, 0] },
    links: "x-e1 x-e2 x-e3 x-e4 e1-o1*3.6 e2-o1 e3-o1 e4-o1 e1-o2 e2-o2*3.6 e3-o2*2.6 e4-o2 e1-o3 e2-o3 e3-o3 e4-o3*3.6" },
};
function drawNet({ nodes, links, icons = {} }) {
  const lines = links.split(" ").map(l => {
    const [ends, weight] = l.split("*"), [a, b] = ends.split("-").map(n => nodes[n]);
    return `<path pathLength="1" d="M${a[0]} ${a[1]}L${b[0]} ${b[1]}"${weight ? ` style="stroke-width:${weight}"` : ""}/>`;
  });
  const spots = Object.values(nodes).map(([x, y, kind = ""]) => kind === "gate" ? `<rect class="cell gate" x="${x - 7}" y="${y - 7}" width="14" height="14" rx="3" transform="rotate(45 ${x} ${y})"/>` : `<circle class="cell ${kind}" cx="${x}" cy="${y}" r="7"/>`);
  return `<svg viewBox="0 0 150 124" aria-hidden="true"><g class="links">${lines.join("")}</g>${spots.join("")}${Object.entries(icons).map(([n, [x, y]]) => use(n, x, y - 2, 20)).join("")}</svg>`;
}
