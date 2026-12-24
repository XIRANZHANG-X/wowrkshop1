"use strict";
// "实时推荐"这一页：划一下，数据从手机出发绕一圈，带回下一条视频。每一站画的都是这一次的真实数据，耗时是服务器量的。
const STOPS = { kafka: "Kafka", flink: "Flink", redis: "Redis", recall: "召回", rank: "排序", show: "重排" };
const STOP_NAMES = Object.keys(STOPS), SIGNAL = { click: "eye", long_view: "star", like: "heart", leave: "up" };
const SIGNAL_NAME = { click: "有效播放", long_view: "长播", like: "点赞", leave: "划走" };
const LANES = 3, SHELF = 20, RULER_MS = 100;
let last = {}, trail = [];                 // 这一圈每一站收到的数据；这个用户看过的视频
let chain = Promise.resolve(), queued = 0; // 数据几十毫秒就到齐了，排着队一站一站画
let stepping = false, pass = null, hurry = false;   // 这一圈要不要逐步讲解；调用 pass 放行到下一站

function buildLoop() {
  for (const [name, text] of Object.entries(STOPS)) {
    const stop = el("article", undefined, "card stop"), cap = el("div", undefined, "cap"), art = el("div", undefined, "art art-" + name);
    stop.style.gridArea = name; stop.id = "stop-" + name; art.id = "art-" + name;
    cap.append(el("b", text, "name"), el("span", "", "value ms"), codeButton(name, text));
    stop.append(cap, art); $("loop").append(stop);
  }
  const tabs = el("div", undefined, "tabs arch"); tabs.setAttribute("role", "radiogroup"); tabs.setAttribute("aria-label", "排序方法");
  for (const [a, name] of Object.entries(info.architectures)) { const b = el("button", name.split(" ")[0]); b.dataset.arch = a; b.setAttribute("role", "radio"); b.onclick = () => pickArch(a); tabs.append(b); }
  $("art-rank").append(tabs, el("ol", undefined, "ranking"));
  new ResizeObserver(drawTrack).observe($("swipe"));
}

// ---------- 绕一圈的路：手机 → Kafka → Flink → Redis，右边掉头，召回 → 排序 → 重排 → 手机 ----------
function drawTrack() {
  const svg = $("track"), base = $("swipe").getBoundingClientRect(), r = rem();
  if (!base.width || getComputedStyle(svg).display === "none") return;
  const spot = e => { const b = e.getBoundingClientRect(); return { l: b.left - base.left - r * .3, r: b.right - base.left + r * .3, y: b.top - base.top + r * 2.1 }; };
  const phone = spot($("phone")), [kafka, flink, redis, recall, rank, rerank] = STOP_NAMES.map(n => spot($("stop-" + n))), edge = redis.r + r * 1.7;
  const legs = [
    [[phone.r, kafka.y], [kafka.l, kafka.y]], [[kafka.r, flink.y], [flink.l, flink.y]], [[flink.r, redis.y], [redis.l, redis.y]],
    [[redis.r, redis.y], [edge, redis.y], [edge, recall.y], [recall.r, recall.y]],
    [[recall.l, rank.y], [rank.r, rank.y]], [[rank.l, rerank.y], [rerank.r, rerank.y]], [[rerank.l, rerank.y], [phone.r, rerank.y]],
  ];
  const lit = [...svg.children].map(g => g.classList.contains("lit"));
  svg.setAttribute("viewBox", `0 0 ${base.width} ${base.height}`);
  svg.replaceChildren(...legs.map((points, i) => {
    const g = node("g", { class: lit[i] ? "lit" : "" }), [x, y] = points.at(-1), head = chevron(x, y, x < points.at(-2)[0] ? Math.PI : 0, r * .6);
    for (const cls of ["road", "done"]) g.append(node("path", { class: cls, d: bend(points, r * 1.4), pathLength: 1 }), node("path", { class: cls + " head", d: head }));
    return g;
  }));
}
const light = i => $("track").children[i]?.classList.add("lit");

function newTrip() {
  last = {}; trail = [];
  for (const n of STOP_NAMES) drawArt(n, null);
  clearTrip();
}
function clearTrip() {
  for (const g of $("track").children) g.classList.remove("lit");
  for (const n of STOP_NAMES) { $("stop-" + n).classList.remove("on", "here", "stalled"); $("stop-" + n).querySelector(".ms").textContent = ""; }
  $("ruler").replaceChildren(); $("total").textContent = "—"; $("unit").style.visibility = "";
}

// ---------- 逐步讲解：停在每一站，点"下一步"才往前走 ----------
function gate() {
  if (hurry || !stepping) return;
  return new Promise(go => {
    $("next").textContent = "下一步";
    pass = () => { pass = null; $("next").textContent = "下一条"; go(); };
  });
}
async function release() {  // 不等了，把剩下几站放完
  hurry = true;
  if (pass) pass();
  while (busy) await sleep(30);
  hurry = false;
}

function onTrace(item) {
  if (item.station === "show") mine.add(item.data.exposure.exposure_id);
  if (item.station === "action") item.slow = step;   // 划走那一刻定下来。上一圈还没画完就点了"逐步"，也不会卡在半路
  queued++;
  chain = chain.then(() => arrive(item)).catch(problem).finally(() => { queued--; });
}
async function arrive(item) {
  const name = item.station;
  if (name === "action") stepping = item.slow;
  const quick = !stepping || hurry, pause = quick ? (queued > 8 ? 0 : 90) : 300;   // 划得太快，积压超过一圈，就不停顿，赶上来
  if (name === "action") {                 // 划走：手机上亮起的信号先出发
    clearTrip(); last = { action: item }; light(0);
    return sleep(pause);
  }
  const i = STOP_NAMES.indexOf(name), stop = $("stop-" + name);
  if (last.action && name !== "kafka") await gate();
  document.querySelectorAll(".stop.here").forEach(e => e.classList.remove("here"));
  last[name] = item;
  if (i && !(name === "redis" && (!last.action || last.flink?.data.timeout))) light(i);   // Flink 没回应时，它到 Redis 的路不亮
  stop.classList.add("on", "here"); stop.classList.toggle("stalled", !!item.data.timeout);
  if (name !== "show") stop.querySelector(".ms").textContent = `${item.ms < 10 ? item.ms : Math.round(item.ms).toLocaleString()} 毫秒`;   // 重排的时间算在排序里
  drawArt(name, item.data);
  addTime();
  if (name === "show") { light(6); trail.push(item.data); if (quick) setTimeout(() => stop.classList.remove("here"), 500); }
  if (drawer) { if (stepping) drawer = name; renderDrawer(); }
  await sleep(pause);
}

// 每一站的耗时一段段接上去，哪一段最长一眼就能看出来
function addTime() {
  if (!last.action) return;                // 新用户的第一条没有划走，不计时
  const parts = STOP_NAMES.filter(n => last[n]?.ms).map(n => [n, last[n].ms]), total = parts.reduce((a, [, v]) => a + v, 0), scale = Math.max(total, RULER_MS);
  $("total").textContent = `${Math.round(total).toLocaleString()} 毫秒`;
  $("unit").style.visibility = total > RULER_MS ? "hidden" : "";   // 超过 100 毫秒，尺子就改成按总数分，刻度不再适用
  $("ruler").replaceChildren(...parts.map(([n, v]) => {
    const e = el("i", $("ruler").clientWidth * v / scale > rem() * 3.6 ? STOPS[n] : ""); e.style.width = v / scale * 100 + "%"; e.dataset.tip = `${STOPS[n]} ${v} 毫秒`;
    return e;
  }));
}

// ---------- 六站的画 ----------
function drawArt(name, data) { ART[name]($("art-" + name), data); }
const block = (x, y, w, h, cls, r = 9) => `<rect class="${cls}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}"/>`;

const ART = {
  // 三条队伍，就是 Kafka 的三个分区。同一次观看的消息都排进同一条，先后才不会乱
  kafka(box, d) {
    const mine = d ? d.messages : [], lane = d ? mine[0].exposure_id % LANES : -1, w = 236, h = 74, gap = 14, size = 46;
    let svg = "";
    for (let k = 0; k < LANES; k++) {
      const y = 1 + k * (h + gap);
      svg += block(1, y, w - 2, h, k === lane ? "lane mine" : "lane", 14);
      for (let slot = 0; slot < 4; slot++) {
        const x = 12 + slot * 55.5, m = k === lane ? mine[mine.length - 1 - slot] : null;   // 新来的在左边，先来的在右边先走
        svg += m ? `<g class="new" style="--i:${slot}">${block(x, y + 14, size, size, "ticket")}${use(SIGNAL[m.event], x + 9, y + 23, 28)}<title>${SIGNAL_NAME[m.event]}</title></g>` : block(x, y + 14, size, size, "other");
      }
    }
    box.innerHTML = `<svg viewBox="0 0 ${w} ${3 * h + 2 * gap + 2}" preserveAspectRatio="xMinYMin" role="img" aria-label="${mine.map(m => SIGNAL_NAME[m.event]).join("、") || "还没有你的消息"}">${svg}</svg>`;
  },

  // 两条流在这里接上：曝光说的是谁看了什么，反馈说的是看了多久
  flink(box, d) {
    const seen = d && last.action?.data, late = d?.timeout, best = seen ? seen.events.at(-1) ?? "leave" : null, seconds = seen ? seen.play_seconds + " 秒" : "";
    const picture = (x, y, w, h, r) => seen ? `<svg x="${x}" y="${y}" width="${w}" height="${h}"><clipPath id="clip-${w}"><rect width="${w}" height="${h}" rx="${r}"/></clipPath><image clip-path="url(#clip-${w})" href="${shots[seen.video_id]}" width="${w}" height="${h}" preserveAspectRatio="xMidYMid slice"/></svg>` : block(x, y, w, h, "other", r);
    const pipe = d => `<path class="pipe" d="${d}"/>`;
    box.innerHTML = `<svg viewBox="0 0 330 272" preserveAspectRatio="xMinYMin" class="${late ? "late" : seen ? "live" : ""}" role="img" aria-label="${late ? "3 秒没有回应" : seen ? `曝光和反馈接上了，看了 ${seconds}` : "等下一次滑动"}">
      <text class="name" x="0" y="16">曝光</text>${picture(0, 28, 54, 96, 8)}${pipe("M64 76C128 76 118 136 166 136")}
      <text class="name" x="0" y="186">反馈</text>${block(1, 200, 122, 54, best ? "ticket" : "other", 10)}${best ? use(SIGNAL[best], 12, 214, 26) + `<text x="46" y="234">${seconds}</text>` : ""}${pipe("M133 227C160 227 134 136 166 136")}
      ${pipe("M190 136H219")}${pipe(chevron(220, 136, 0, 9))}<circle class="joint" cx="178" cy="136" r="10"/>
      ${late ? `<text class="name" x="234" y="130">没有回应</text><text x="234" y="158">等了 3 秒</text>`
        : `<g class="${seen ? "new" : ""}">${picture(234, 60, 80, 142, 10)}${best ? `<circle class="badge" cx="308" cy="64" r="21"/>${use(SIGNAL[best], 295, 51, 26)}<text x="274" y="232" text-anchor="middle">${seconds}</text>` : ""}</g>`}
    </svg>`;
  },

  // 只记最近 20 个长播过的视频，满了就挤掉最早的。下面按类目数一数，一格是一个视频
  redis(box, d) {
    const history = d ? d.history : [], before = box.dataset.history ?? "", now = history.join();
    const shelf = el("div", undefined, "shelf"), tally = el("ul", undefined, "tally");
    for (let i = 0; i < SHELF; i++) {
      const video = videos[history[i]], slot = el("span", undefined, "slot");
      if (video) slot.append(shot(video, i === history.length - 1 && now !== before && d ? "drop" : ""));
      shelf.append(slot);
    }
    for (const [name, n] of Object.entries(d ? d.interest : {}).slice(0, 4)) {
      const li = el("li"); li.append(el("b", name), ...Array.from({ length: n }, () => el("i"))); li.setAttribute("aria-label", `${name} ${n} 个`); tally.append(li);
    }
    box.dataset.history = now; box.replaceChildren(shelf, tally);
  },

  // 四路各捞各的，每一路捞到哪些视频都摆出来
  recall(box, d) {
    let i = 0;
    box.replaceChildren(...info.channels.map(name => {
      const row = el("div", undefined, "channel"), found = d ? d.picked[name] : [], head = el("p"), list = el("div", undefined, "found");
      head.append(el("b", name), " ", el("span", found.length)); row.classList.toggle("none", !found.length);
      list.append(...found.map(v => { const e = shot(videos[v], "pop"); e.style.setProperty("--i", i++); return e; }));
      row.append(head, list);
      return row;
    }));
  },

  rank(box, d) { drawRanking(d ? d.ranking : [], true); },

  // 前两条是同一类，第三条就换一类：被跳过的打叉，最后定下来的放大
  show(box, d) {
    const strip = el("div", undefined, "strip"), item = (card, cls) => { const f = el("figure", undefined, cls); f.append(shot(card), el("figcaption", card.category)); return f; };
    if (d) {
      strip.append(...trail.slice(-2).map(c => item(c, "past")));
      if (d.moved) { const skipped = item(last.rank.data.ranking[0], "skipped"); skipped.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 36 64" aria-hidden="true"><path d="M8 20L28 44M28 20L8 44"/></svg>`); strip.append(skipped); }
      strip.append(item(d, "chosen"));
    }
    box.replaceChildren(strip);
  },
};

// 分数最高的条最长。不写具体数字：五种方法的分数含义不同，只有先后能比
function drawRanking(rows, chosen) {
  const list = document.querySelector(".ranking"), top = Math.max(...rows.map(r => r.score), 1e-9), old = {};
  for (const li of list.children) old[li.dataset.video] = li.getBoundingClientRect().top;
  list.replaceChildren(...rows.map(r => {
    const li = el("li", undefined, chosen && r.chosen ? "chosen" : ""), track = el("span", undefined, "score"), fill = el("i");
    li.dataset.video = r.video_id; fill.style.transform = `scaleX(${Math.max(r.score / top, .02)})`; track.append(fill);
    li.append(shot(r), el("span", r.title, "title"), track);
    return li;
  }));
  if (!calm.matches) for (const li of list.children) {   // 换了顺序的，从原来的位置滑过去
    const from = old[li.dataset.video], move = from === undefined ? 14 : from - li.getBoundingClientRect().top;
    if (move) li.animate([{ transform: `translateY(${move}px)`, opacity: from === undefined ? 0 : 1 }, { transform: "none", opacity: 1 }], { duration: 460, easing: "cubic-bezier(0.16, 1, 0.3, 1)" });
  }
}
// 换一个模型：还是这个人、这批候选，只有先后变了
function rerank(d) {
  if (!last.rank) return;
  last.rank.data = d; drawRanking(d.ranking, false);
  if (drawer === "rank") renderDrawer();
}
