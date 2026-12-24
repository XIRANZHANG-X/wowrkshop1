"use strict";
// "A/B 实验"这一页：75 个模拟用户平均分成五组，每组用一种排序方法。点是平均值，横线是 95% 区间，浅色竖带是第一名的区间。
const PER_ARM = 15, ENOUGH = 30;           // 每组同时在线几人；离开的人满多少才下结论
const METRICS = {
  long_view: { text: percent, tick: v => +(v * 100).toFixed(1) + "%", steps: [.005, .01, .02, .05, .1, .2] },
  seconds: { text: v => v.toFixed(0) + " 秒", tick: v => v + " 秒", steps: [5, 10, 20, 50, 100, 200] },
};
let metric = "long_view";

function buildArms() {
  $("arms").replaceChildren(node("svg", { id: "plot", "aria-hidden": "true" }), ...Object.entries(info.architectures).map(([a, name]) => {
    const row = el("div", undefined, "arm"), who = el("p"), group = el("div", undefined, "group"), range = el("div", undefined, "range");
    row.id = "arm-" + a; who.append(el("b", name.split(" ")[0], "name"), " ", el("span", "", "value")); range.setAttribute("role", "img");
    group.append(...Array.from({ length: PER_ARM }, () => el("span", undefined, "mini"))); row.append(who, group, range);
    return row;
  }));
  document.querySelectorAll("[data-metric]").forEach(b => { b.onclick = () => pickMetric(b.dataset.metric); });
  pickMetric(metric);
  new ResizeObserver(() => { if (state && document.body.dataset.view === "ab") renderArms(state); }).observe($("arms"));
}
function pickMetric(m) {
  metric = m; document.querySelectorAll("[data-metric]").forEach(b => b.setAttribute("aria-checked", b.dataset.metric === m));
  if (state) renderArms(state);
}

function renderArms({ arms, crowd }) {
  const { text, tick, steps } = METRICS[metric], names = Object.keys(info.architectures), base = $("arms").getBoundingClientRect(), r = rem();
  if (!base.width) return;
  crowd.forEach((id, k) => flip($("arm-" + names[k % names.length]).children[1].children[Math.floor(k / names.length)], id));   // 和后台一样，轮流分到五组
  const rows = arms.map(a => { const [mean, low, high] = a[metric]; return { name: a.name.split(" ")[0], row: $("arm-" + a.arch), users: a.users, views: a.views, mean, low: low == null ? null : Math.max(0, low), high }; });   // 人少时区间会算出负数，比例和时长都不会小于 0
  for (const a of rows) {
    const range = a.row.lastChild;
    a.row.firstChild.lastChild.textContent = a.users.toLocaleString() + " 人";
    range.dataset.tip = a.low == null ? "人还太少" : `平均 ${text(a.mean)}，95% 区间 ${text(a.low)} 到 ${text(a.high)}，${a.users.toLocaleString()} 人看了 ${a.views.toLocaleString()} 次`;
    range.setAttribute("aria-label", range.dataset.tip);
  }
  // 区间整个低于第一名的，才算明显更低；有重叠的，还分不出高低
  const known = rows.filter(a => a.low != null), leader = known.reduce((a, b) => !a || b.mean > a.mean ? b : a, null), lower = known.filter(a => a !== leader && a.high < leader.low), tied = known.filter(a => a !== leader && !lower.includes(a));
  const list = group => group.map(a => a.name).join("、");
  $("verdict").textContent = rows.some(a => a.low == null || a.users < ENOUGH) ? `每组满 ${ENOUGH} 人后再下结论`
    : !lower.length ? `${leader.name} 暂时最高，但和其他组的区间都重叠，还分不出高低`
    : `${leader.name} 最高，明显高于 ${list(lower)}` + (tied.length ? `；和 ${list(tied)} 还分不出高低` : "");

  const plot = $("plot"), area = rows[0].row.lastChild.getBoundingClientRect(), left = area.left - base.left, width = area.width;
  plot.setAttribute("viewBox", `0 0 ${base.width} ${base.height}`);
  if (!known.length) { plot.replaceChildren(); return; }
  const lowest = Math.min(...known.map(a => a.low)), highest = Math.max(...known.map(a => a.high)), step = steps.find(s => (highest - lowest) / s <= 6) ?? steps.at(-1);
  const from = Math.floor(lowest / step) * step, to = Math.max(Math.ceil(highest / step) * step, from + step), x = v => left + (v - from) / (to - from) * width;   // 至少一格宽：刚启动时各组可能都是 0
  const top = rows[0].row.getBoundingClientRect().top - base.top, bottom = rows.at(-1).row.getBoundingClientRect().bottom - base.top;
  let svg = `<rect class="band" x="${x(leader.low)}" y="${top}" width="${x(leader.high) - x(leader.low)}" height="${bottom - top}"/>`;
  for (let i = 0; from + i * step <= to + 1e-9; i++) { const at = x(from + i * step); svg += `<path class="grid" d="M${at} ${top}V${bottom}"/><text class="tick" x="${at}" y="${bottom + r * 1.5}" text-anchor="middle">${tick(+(from + i * step).toFixed(4))}</text>`; }
  for (const a of known) {
    const box = a.row.lastChild.getBoundingClientRect(), y = (box.top + box.bottom) / 2 - base.top + r * .7, kind = a === leader ? "best" : lower.includes(a) ? "lower" : "tied", cap = r * .45;
    svg += `<g class="mark ${kind}"><path d="M${x(a.low)} ${y}H${x(a.high)}M${x(a.low)} ${y - cap}v${cap * 2}M${x(a.high)} ${y - cap}v${cap * 2}"/><circle cx="${x(a.mean)}" cy="${y}" r="${r * .6}"/><text x="${x(a.mean)}" y="${y - r * 1.1}" text-anchor="middle">${text(a.mean)}</text></g>`;
  }
  plot.innerHTML = svg;
}
