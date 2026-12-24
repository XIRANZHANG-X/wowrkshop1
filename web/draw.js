"use strict";
// 三页共用的画图小工具：SVG 节点、拐角带圆弧的折线、箭头、图标。
function node(tag, attributes = {}) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  return e;
}
// 依次经过每个点，拐弯的地方换成半径 r 的圆角
function bend(points, r) {
  const toward = ([x, y], [x1, y1], d) => { const n = Math.hypot(x1 - x, y1 - y) || 1, k = Math.min(d / n, .5); return `${x + (x1 - x) * k} ${y + (y1 - y) * k}`; };
  let d = `M${points[0].join(" ")}`;
  for (let i = 1; i < points.length - 1; i++) d += `L${toward(points[i], points[i - 1], r)}Q${points[i].join(" ")} ${toward(points[i], points[i + 1], r)}`;
  return d + `L${points.at(-1).join(" ")}`;
}
// 箭头，尖在 (x, y)，朝 angle 方向
const chevron = (x, y, angle, size) => [.72, -.72].map((turn, i) => `${i ? "L" : "M"}${x - size * Math.cos(angle + turn)} ${y - size * Math.sin(angle + turn)}${i ? "" : `L${x} ${y}`}`).join("");
const use = (name, x, y, size) => `<use class="icon" href="#i-${name}" x="${x}" y="${y}" width="${size}" height="${size}"/>`;
const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;

// 每一站右上角的 </>：打开抽屉，看这一次的数据和正在运行的代码
function codeButton(name, text) {
  const b = el("button", undefined, "code-button");
  b.id = "s-" + name; b.dataset.name = text; b.setAttribute("aria-label", `${text}：看数据和代码`); b.innerHTML = icon("code");
  b.onclick = () => drawer === name ? closeDrawer() : openDrawer(name);
  return b;
}
