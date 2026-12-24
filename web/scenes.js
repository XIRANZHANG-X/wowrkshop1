"use strict";
// 每个类目一段示意动画，代替真实视频画面。s 是视频自己的随机数，让同类目的画面也各不相同。
const TAU = Math.PI * 2;
const circle = (c, x, y, r, color) => { c.fillStyle = color; c.beginPath(); c.arc(x, y, Math.max(r, 0), 0, TAU); c.fill(); };
const box = (c, x, y, w, h, r, color) => { c.fillStyle = color; c.beginPath(); c.roundRect(x, y, w, h, r); c.fill(); };
const line = (c, points, width, color) => {
  c.strokeStyle = color; c.lineWidth = width; c.lineCap = c.lineJoin = "round";
  c.beginPath(); points.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y)); c.stroke();
};

const SCENES = {
  // 雨夜街灯下走来的人
  "影视": ["#1d2433", (c, w, h, t, s) => {
    for (let i = 0; i < 6; i++) box(c, i * w / 6 + 4, h * (.28 + .1 * Math.sin(i * 7 + s * 9)), w / 6 - 8, h, 2, "#28324a");
    for (let i = 0; i < 18; i++) if (Math.sin(i * 13 + s * 30) > 0) box(c, (i * 53 % 330) / 330 * w, h * (.42 + (i % 5) * .06), 9, 12, 1, "#e8c26a");
    c.fillStyle = "rgba(240,205,120,.16)"; c.beginPath(); c.moveTo(w * .7, h * .3); c.lineTo(w * .4, h * .82); c.lineTo(w, h * .82); c.fill();
    line(c, [[w * .7, h * .82], [w * .7, h * .3]], 5, "#0d111b"); circle(c, w * .7, h * .3, 11, "#f4d78c");
    const x = w * (.3 + .06 * (t % 6)), y = h * .7, k = Math.sin(t * 5) * 11;
    circle(c, x, y - 52, 13, "#0b0e16"); box(c, x - 15, y - 40, 30, 56, 10, "#0b0e16");
    line(c, [[x - 5, y + 10], [x - 5 - k, y + 50]], 9, "#0b0e16"); line(c, [[x + 5, y + 10], [x + 5 + k, y + 50]], 9, "#0b0e16");
    for (let i = 0; i < 50; i++) { const rx = (i * 71 + s * 99) % w, ry = (i * 137 + t * 620) % h; line(c, [[rx, ry], [rx - 3, ry + 15]], 1, "rgba(190,210,240,.4)"); }
  }],
  // 投篮
  "运动": ["#c9713b", (c, w, h, t, s) => {
    c.fillStyle = "#a9562a"; c.fillRect(0, h * .72, w, h); line(c, [[0, h * .72], [w, h * .72]], 3, "#f3d9bf");
    box(c, w * .62, h * .2, w * .3, h * .15, 4, "#f7efe6"); line(c, [[w * .7, h * .33], [w * .84, h * .33]], 5, "#d8402a");
    for (let i = 0; i < 5; i++) line(c, [[w * (.7 + i * .035), h * .33], [w * (.72 + i * .025), h * .41]], 1.5, "#fff");
    const p = (t * .55 + s) % 1, q = Math.min(p / .7, 1), x = w * (.2 + .57 * q);
    const y = p < .7 ? h * (.62 - 1.75 * q * (1 - q) - .29 * q) : h * (.33 + (p - .7) * 1.3);
    circle(c, x, y, 21, "#e98a35"); c.strokeStyle = "#7a3c12"; c.lineWidth = 2; c.beginPath(); c.arc(x, y, 21, 0, TAU);
    c.moveTo(x - 21, y); c.lineTo(x + 21, y); c.moveTo(x, y - 21); c.lineTo(x, y + 21); c.stroke();
    const j = p < .2 ? 14 * Math.sin(p * 15) : 0;
    circle(c, w * .17, h * .6 - j, 15, "#5b2b15"); box(c, w * .17 - 17, h * .62 - j + 4, 34, 58, 10, "#1f4e8c");
    line(c, [[w * .17 + 12, h * .65 - j], [w * .24, h * .59 - j]], 9, "#5b2b15");
  }],
  // 冒热气的面
  "美食": ["#f0c987", (c, w, h, t, s) => {
    c.fillStyle = "#c98d4b"; c.fillRect(0, h * .66, w, h);
    for (let i = 0; i < 4; i++) {
      const pts = []; for (let k = 0; k < 14; k++) pts.push([w * (.34 + i * .1) + 9 * Math.sin(k * .6 + t * 2.4 + i), h * (.42 - k * .018)]);
      line(c, pts, 6, `rgba(255,255,255,${.5 - i * .07})`);
    }
    c.fillStyle = "#fbf6ee"; c.beginPath(); c.ellipse(w / 2, h * .52, w * .35, h * .13, 0, 0, Math.PI); c.fill();
    c.fillStyle = s > .5 ? "#d9532f" : "#e39a3b"; c.beginPath(); c.ellipse(w / 2, h * .52, w * .33, h * .055, 0, 0, TAU); c.fill();
    for (let i = 0; i < 7; i++) line(c, [[w * (.27 + i * .06), h * .515], [w * (.31 + i * .06), h * .54], [w * (.35 + i * .06), h * .515]], 4, "#fbe6a4");
    circle(c, w * .6, h * .51, 23, "#fffdf6"); circle(c, w * .6, h * .51, 11, "#f5a81c");
    const lift = 16 * Math.sin(t * 2);
    line(c, [[w * .36, h * .5 - lift], [w * .82, h * .22 - lift]], 5, "#6d3a1c"); line(c, [[w * .4, h * .5 - lift], [w * .88, h * .25 - lift]], 5, "#6d3a1c");
  }],
  // 笑出眼泪的脸
  "喜剧": ["#f6cf4a", (c, w, h, t, s) => {
    for (let i = 0; i < 12; i++) { const a = i / 12 * TAU + t * .25; line(c, [[w / 2, h * .46], [w / 2 + Math.cos(a) * h, h * .46 + Math.sin(a) * h]], 26, "rgba(255,255,255,.2)"); }
    c.save(); c.translate(w / 2, h * .46 + 7 * Math.sin(t * 9)); c.rotate(.12 * Math.sin(t * 3 + s * 6));
    circle(c, 0, 0, w * .29, s > .5 ? "#ef7d57" : "#5aa9a2");
    for (const d of [-1, 1]) line(c, [[d * 58, -20], [d * 40, -36], [d * 20, -20]], 7, "#2a1a16");
    c.fillStyle = "#4a1512"; c.beginPath(); c.arc(0, 10, 50, 0, Math.PI); c.fill();
    c.fillStyle = "#f2768a"; c.beginPath(); c.ellipse(0, 47, 26, 12, 0, 0, TAU); c.fill();
    for (const d of [-1, 1]) circle(c, d * (82 + 8 * Math.sin(t * 8)), -6 + 13 * Math.abs(Math.sin(t * 4)), 8, "#6cc3ee");
    c.restore();
  }],
  // 像素横版闯关
  "游戏": ["#14323a", (c, w, h, t, s) => {
    const u = w / 14, move = t * 3 % 16;
    for (let i = -1; i < 16; i++) {
      const x = i * u - (move % 1) * u; box(c, x, h * .7, u - 2, u - 2, 2, "#3f8f5b");
      for (let k = 1; k < 9; k++) box(c, x, h * .7 + k * u, u - 2, u - 2, 2, "#6b4a2f");
    }
    for (let i = 0; i < 4; i++) {
      const x = ((i * 4 + 16 - move + s * 5) % 16 - 1) * u, y = h * (.42 + .05 * (i % 2)); box(c, x, y, u * 2 - 2, u - 2, 2, "#c98b3a");
      if (i % 2) circle(c, x + u, y - u * .8 + 4 * Math.sin(t * 6), u * .36, "#ffd84a");
    }
    const y = h * .7 - u * 2 - Math.abs(Math.sin(t * 2.6)) * u * 3, x = w * .3;
    box(c, x, y, u * 1.4, u * .7, 1, "#e2513f"); box(c, x + 3, y + u * .7, u * 1.2, u * .6, 1, "#f5c9a0"); box(c, x, y + u * 1.3, u * 1.4, u * .7, 1, "#3e6fd0");
    box(c, 18, h * .15, w * .42, 12, 6, "#0a1a1f"); box(c, 20, h * .15 + 2, (w * .42 - 4) * (.35 + .3 * Math.abs(Math.sin(t))), 8, 4, "#ea5a4a");
  }],
  // 海边的少女
  "二次元": ["#bfe0ee", (c, w, h, t, s) => {
    c.fillStyle = "#5fa8cf"; c.fillRect(0, h * .56, w, h);
    for (let i = 0; i < 6; i++) { const pts = []; for (let k = 0; k <= 12; k++) pts.push([k * w / 12, h * (.6 + i * .045) + 4 * Math.sin(k + t * 2 + i)]); line(c, pts, 2, "rgba(255,255,255,.55)"); }
    for (let i = 0; i < 3; i++) { const x = (i * 140 + t * 14 + s * 90) % (w + 120) - 60, y = h * (.16 + i * .08); circle(c, x, y, 21, "#fff"); circle(c, x + 23, y + 4, 27, "#fff"); circle(c, x + 50, y + 6, 18, "#fff"); }
    const x = w / 2, y = h * .46, hair = s > .5 ? "#3b4a86" : "#b4577a", sway = 9 * Math.sin(t * 1.8);
    c.fillStyle = hair; c.beginPath(); c.moveTo(x - 52, y); c.quadraticCurveTo(x - 70 + sway, y + 100, x - 34 + sway * 2, y + 150);
    c.lineTo(x + 34 + sway * 2, y + 150); c.quadraticCurveTo(x + 70 + sway, y + 100, x + 52, y); c.fill();
    c.fillStyle = "#fdfdfd"; c.beginPath(); c.moveTo(x, y + 44); c.lineTo(x - 56, h * .84); c.lineTo(x + 56, h * .84); c.fill();
    circle(c, x, y, 50, hair); c.fillStyle = "#fbe0cf"; c.beginPath(); c.ellipse(x, y + 10, 39, 42, 0, 0, TAU); c.fill();
    c.fillStyle = hair; c.beginPath(); c.moveTo(x - 44, y + 4); c.quadraticCurveTo(x, y - 60, x + 44, y + 4); c.lineTo(x + 14, y - 14); c.lineTo(x + 2, y + 4); c.lineTo(x - 14, y - 14); c.fill();
    const blink = t % 3 < .14 ? 1 : 10;
    for (const d of [-1, 1]) {
      c.fillStyle = "#2b2b45"; c.beginPath(); c.ellipse(x + d * 17, y + 15, 6, blink, 0, 0, TAU); c.fill();
      if (blink > 1) circle(c, x + d * 17 + 2, y + 11, 2.4, "#fff"); circle(c, x + d * 25, y + 29, 6, "rgba(240,130,130,.4)");
    }
    line(c, [[x - 6, y + 34], [x, y + 37], [x + 6, y + 34]], 2, "#a34b4b");
  }],
  // 吉他和声波
  "音乐": ["#27203f", (c, w, h, t, s) => {
    for (let i = 0; i < 22; i++) { const v = h * .035 + h * .11 * Math.abs(Math.sin(t * 4 + i * .8 + s * 9) * Math.sin(t * 1.7 + i)); box(c, i * w / 22 + 2, h * .27 - v, w / 22 - 4, v * 2, 4, i % 3 ? "#7c68c9" : "#e59ac0"); }
    c.save(); c.translate(w * .44, h * .56); c.rotate(-.55 + .04 * Math.sin(t * 3));
    box(c, 38, -9, 135, 18, 3, "#5b351d"); box(c, 164, -14, 36, 28, 5, "#3d2212");
    circle(c, -44, 0, 58, "#d18a3e"); circle(c, 20, 0, 43, "#d18a3e"); circle(c, 6, 0, 19, "#2a170c"); box(c, -66, -20, 9, 40, 3, "#3d2212");
    for (let i = 0; i < 4; i++) { const pts = []; for (let k = 0; k <= 20; k++) pts.push([-62 + k * 11.6, -6 + i * 4 + 2 * Math.sin(k * 2 + t * 40) * Math.sin(k / 20 * Math.PI)]); line(c, pts, 1, "#f5e9d0"); }
    c.restore();
  }],
  // 三个人齐舞
  "舞蹈": ["#e8a0a8", (c, w, h, t, s) => {
    c.fillStyle = "#c9737f"; c.beginPath(); c.ellipse(w / 2, h * .7, w * .44, h * .05, 0, 0, TAU); c.fill();
    const beat = Math.sin(t * 5), other = Math.cos(t * 2.5);
    [[-.27, .8, "rgba(255,255,255,.55)"], [.27, .8, "rgba(255,255,255,.55)"], [0, 1.1, s > .5 ? "#2f3a66" : "#5a2745"]].forEach(([dx, k, color]) => {
      const x = w / 2 + dx * w + 10 * other, y = h * .48 + 8 * beat, q = (a, b) => [x + a * k, y + b * k];
      circle(c, ...q(6 * beat, -78), 19 * k, color); line(c, [q(4 * beat, -50), q(-5 * beat, 16)], 25 * k, color);
      line(c, [q(0, -48), q(-38, -48 - 26 * beat), q(-54 - 10 * other, -72 - 36 * beat)], 11 * k, color);
      line(c, [q(0, -48), q(38, -48 + 26 * beat), q(54 + 10 * other, -72 + 36 * beat)], 11 * k, color);
      line(c, [q(-5, 16), q(-26 - 9 * beat, 56), q(-20 - 22 * beat, 106)], 13 * k, color);
      line(c, [q(0, 16), q(24 - 9 * beat, 56), q(28 - 14 * beat, 106)], 13 * k, color);
    });
  }],
};

function paint(c, w, h, category, seed, t) {
  const scene = SCENES[category];
  if (!scene) return;
  c.fillStyle = scene[0]; c.fillRect(0, 0, w, h); scene[1](c, w, h, t, seed);
}
const seedOf = card => (card.video_id * 0.6180339) % 1;

// 手机上正在播的画面，每一帧重画
function drawScene(canvas, card, t) {
  const ratio = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio)) canvas.width = Math.round(w * ratio);
  if (canvas.height !== Math.round(h * ratio)) canvas.height = Math.round(h * ratio);
  const c = canvas.getContext("2d");
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  paint(c, w, h, card.category, seedOf(card), t);
}

// 每个视频截一张小图。到处都用：Redis 的格子、候选、排序、75 台小手机。用法：<i class="shot v-视频编号">
const POSE = { "运动": 1.1, "影视": 2.5, "喜剧": 1.9 };  // 截哪一刻好看
const shots = {};
function takeShots(pool) {
  const w = 340, h = 604, small = .53, canvas = document.createElement("canvas"), c = canvas.getContext("2d"), sheet = el("style");
  canvas.width = w * small; canvas.height = h * small;
  for (const card of pool) {
    c.setTransform(small, 0, 0, small, 0, 0);
    paint(c, w, h, card.category, seedOf(card), (POSE[card.category] ?? .6) + seedOf(card) * .3);
    shots[card.video_id] = canvas.toDataURL("image/webp", .86);
    sheet.textContent += `.v-${card.video_id}{background-image:url(${shots[card.video_id]})}`;
  }
  document.head.append(sheet);
}
function shot(card, cls = "") {
  const e = el("i", undefined, `shot v-${card.video_id} ${cls}`);
  e.title = `${card.category}：${card.title}`;
  return e;
}
