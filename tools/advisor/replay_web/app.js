"use strict";

const WINDS = ["東", "南", "西", "北"];
const RELS = ["bottom", "right", "top", "left"];
const HONORS = { E: "Ton", S: "Nan", W: "Shaa", N: "Pei", P: "Haku", F: "Hatsu", C: "Chun" };
const SUITS = { m: "Man", s: "Sou", p: "Pin" };
const FACE = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "E", "S", "W", "N", "P", "F", "C"];
const W = 1200, H = 760;

let G = null, idx = 0, timer = null, cv = null, g = null;
const IMG = {};

function tileKey(t) {
  if (!t) return "Back";
  if (t.endsWith("r")) return SUITS[t[1]] + "5-Dora";
  if (HONORS[t]) return HONORS[t];
  return SUITS[t.slice(-1)] + t[0];
}
function tileImg(t) {
  const k = tileKey(t);
  if (!IMG[k]) {
    IMG[k] = new Image();
    IMG[k].onload = () => { if (G) render(); };
    IMG[k].src = "tiles/" + k + ".png";
  }
  return IMG[k];
}
function sortKey(t) {
  if (t.length === 1) return 300 + "ESWNPFC".indexOf(t);
  return "mps".indexOf(t.slice(-1)) * 100 + parseInt(t[0], 10);
}
function relSeat(rel) { return (G.meta.me + rel) % 4; }
function playerAt(seat) { return (G.meta.players || []).find(p => p.seat === seat) || { name: "P" + seat }; }

/* ---------- drawing ---------- */
function rrect(x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  g.beginPath();
  g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r); g.closePath();
}
function drawTile(t, x, y, w, h, opt) {
  opt = opt || {};
  g.save();
  if (opt.rot) { g.translate(x + w / 2, y + h / 2); g.rotate(Math.PI / 2); x = -h / 2; y = -w / 2; const tmp = w; w = h; h = tmp; }
  if (opt.back) {
    const grd = g.createLinearGradient(x, y, x + w, y + h);
    grd.addColorStop(0, "#2f8365"); grd.addColorStop(.55, "#25624b"); grd.addColorStop(1, "#1b4b38");
    rrect(x, y, w, h, 4); g.fillStyle = grd; g.fill();
    g.strokeStyle = "rgba(255,255,255,.18)"; g.lineWidth = 1; g.stroke();
    g.fillStyle = "rgba(255,255,255,.10)";
    for (let yy = y + 7; yy < y + h - 4; yy += 8) for (let xx = x + 5; xx < x + w - 3; xx += 8) g.fillRect(xx, yy, 1.6, 1.6);
    g.fillStyle = "rgba(0,0,0,.18)"; g.fillRect(x, y + h - 3, w, 3);
  } else {
    const grd = g.createLinearGradient(x, y, x, y + h);
    grd.addColorStop(0, "#fffef9"); grd.addColorStop(.55, "#f8f1de"); grd.addColorStop(1, "#e9dfc4");
    rrect(x, y, w, h, 4); g.fillStyle = grd; g.fill();
    g.strokeStyle = "rgba(90,70,30,.35)"; g.lineWidth = 1; g.stroke();
    const img = tileImg(t);
    if (img.complete && img.naturalWidth) {
      g.drawImage(img, x + w * 0.045, y + h * 0.04, w * 0.91, h * 0.90);
    }
    g.fillStyle = "rgba(0,0,0,.16)"; g.fillRect(x + 2, y + h - 2.5, w - 4, 2);
  }
  if (opt.hi) {
    g.strokeStyle = "#ffd479"; g.lineWidth = 2.2;
    rrect(x - 1, y - 1, w + 2, h + 2, 5); g.stroke();
    g.shadowColor = "rgba(255,212,121,.75)"; g.shadowBlur = 8;
    rrect(x - 1, y - 1, w + 2, h + 2, 5); g.stroke();
    g.shadowBlur = 0;
  }
  g.restore();
}
function pill(cx, y, w, h, text, opt) {
  opt = opt || {};
  rrect(cx - w / 2, y, w, h, h / 2);
  g.fillStyle = opt.bg || "rgba(10,18,13,.9)"; g.fill();
  g.strokeStyle = opt.border || "rgba(255,220,160,.28)"; g.lineWidth = 1; g.stroke();
  g.fillStyle = opt.fg || "#f2ecdc";
  g.font = (opt.bold ? "600 " : "") + (opt.size || 13) + "px 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif";
  g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(text, cx, y + h / 2 + 0.5);
}
function drawTable() {
  const grd = g.createLinearGradient(0, 0, 0, H);
  grd.addColorStop(0, "#3b2a16"); grd.addColorStop(.06, "#5d4423"); grd.addColorStop(.08, "#3b2a16");
  grd.addColorStop(.92, "#3b2a16"); grd.addColorStop(.94, "#5d4423"); grd.addColorStop(1, "#3b2a16");
  g.fillStyle = grd; g.fillRect(0, 0, W, H);
  const felt = g.createRadialGradient(W / 2, H * .45, 60, W / 2, H * .5, 720);
  felt.addColorStop(0, "#3f8666"); felt.addColorStop(.45, "#2c6249"); felt.addColorStop(1, "#173a2a");
  g.fillStyle = felt; g.fillRect(14, 14, W - 28, H - 28);
  g.save(); g.beginPath(); g.rect(14, 14, W - 28, H - 28); g.clip();
  const vig = g.createRadialGradient(W / 2, H / 2, 260, W / 2, H / 2, 760);
  vig.addColorStop(0, "rgba(0,0,0,0)"); vig.addColorStop(1, "rgba(0,0,0,.42)");
  g.fillStyle = vig; g.fillRect(0, 0, W, H);
  g.restore();
  g.strokeStyle = "rgba(255,235,190,.10)"; g.lineWidth = 1; g.strokeRect(16.5, 16.5, W - 33, H - 33);
}

function drawWalls(st) {
  const n = Math.min(17, Math.max(6, Math.ceil(st.wall / 4)));
  const tw = 30, th = 40, gap = 2;
  const x0 = W / 2 - (n * (tw + gap) - gap) / 2;
  for (let i = 0; i < n; i++) {
    drawTile(null, x0 + i * (tw + gap), 86, tw, th, { back: true });
    drawTile(null, x0 + i * (tw + gap), 128, tw, th, { back: true });
    drawTile(null, x0 + i * (tw + gap), 568, tw, th, { back: true });
    drawTile(null, x0 + i * (tw + gap), 610, tw, th, { back: true });
  }
  const y0 = H / 2 - (n * (th + gap) - gap) / 2;
  for (let i = 0; i < n; i++) {
    drawTile(null, 56, y0 + i * (th + gap), tw, th, { back: true });
    drawTile(null, 88, y0 + i * (th + gap), tw, th, { back: true });
    drawTile(null, W - 56 - tw, y0 + i * (th + gap), tw, th, { back: true });
    drawTile(null, W - 88 - tw, y0 + i * (th + gap), tw, th, { back: true });
  }
}

function drawRiver(rel, st) {
  const seat = relSeat(rel);
  const rv = st.rivers[seat] || [];
  const tw = 26, th = 35, gap = 3;
  const side = RELS[rel];
  for (let i = 0; i < rv.length; i++) {
    const r = rv[i];
    const hi = (st.last === r.t && st.last_seat === seat && i === rv.length - 1);
    if (side === "top" || side === "bottom") {
      const col = i % 6, row = Math.floor(i / 6);
      const x = 515 + col * (tw + gap);
      const y = (side === "top" ? 180 : 532) + (side === "top" ? 1 : -1) * row * (th + gap);
      drawTile(r.t, x, y, tw, th, { hi });
      if (r.r) { g.fillStyle = "rgba(255,107,107,.85)"; g.fillRect(x, y + th - 2, tw, 2); }
    } else {
      const row = i % 6, col = Math.floor(i / 6);
      const x = (side === "left" ? 340 : 860) + (side === "left" ? -1 : 1) * col * (th + gap);
      const y = 267 + row * (tw + gap);
      drawTile(r.t, x, y, th, tw, { hi, rot: true });
      if (r.r) { g.fillStyle = "rgba(255,107,107,.85)"; g.fillRect(x - 2, y, 2, tw); }
    }
  }
}

function drawCenter(st) {
  const x = 505, y = 300, w = 190, h = 160;
  g.save();
  g.shadowColor = "rgba(0,0,0,.55)"; g.shadowBlur = 18; g.shadowOffsetY = 4;
  rrect(x, y, w, h, 10); g.fillStyle = "rgba(8,16,12,.93)"; g.fill();
  g.restore();
  rrect(x, y, w, h, 10); g.strokeStyle = "rgba(255,220,160,.32)"; g.lineWidth = 1; g.stroke();
  g.textAlign = "center"; g.textBaseline = "middle";
  g.fillStyle = "#ffe6a8"; g.font = "600 22px 'Microsoft YaHei', sans-serif";
  g.fillText(WINDS[st.chang % 4] + (st.ju + 1) + "局", x + w / 2, y + 30);
  g.fillStyle = "#cddccf"; g.font = "12px 'Microsoft YaHei', sans-serif";
  g.fillText(st.ben + "本場  ·  残り " + st.wall + " 枚", x + w / 2, y + 56);
  if (st.kyotaku) { g.fillStyle = "#ffd479"; g.fillText((st.kyotaku / 1000) + " 本供託", x + w / 2, y + 76); }
  g.strokeStyle = "rgba(255,255,255,.12)"; g.beginPath();
  g.moveTo(x + 14, y + 94); g.lineTo(x + w - 14, y + 94); g.stroke();
  g.fillStyle = "#9fb8aa"; g.font = "10.5px 'Microsoft YaHei', sans-serif";
  g.fillText("宝 牌", x + w / 2, y + 108);
  const dt = st.dora || [];
  const dw = 24, dgap = 4, total = dt.length * (dw + dgap) - dgap;
  dt.forEach((t, i) => drawTile(t, x + (w - total) / 2 + i * (dw + dgap), y + 118, dw, 32, {}));
}

function drawHand(rel, st, reveal) {
  const seat = relSeat(rel);
  const hand = (st.hands[seat] || []).slice();
  const melds = st.melds[seat] || [];
  let sorted = hand.sort((a, b) => sortKey(a) - sortKey(b));
  if (reveal && st.agari && st.agari.hu_tile) sorted = sorted.concat([st.agari.hu_tile]);
  if (rel === 0) {
    const tw = 44, th = 62, gap = 1;
    const hasDraw = sorted.length === 14;
    const base = hasDraw ? sorted.length - 1 : sorted.length;
    const total = base * (tw + gap) + (hasDraw ? 12 + tw : 0);
    let x = W / 2 - total / 2;
    const y = H - 10 - th;
    for (let i = 0; i < sorted.length; i++) {
      drawTile(sorted[i], x, y, tw, th, {});
      x += tw + gap;
      if (hasDraw && i === base - 1) x += 11;
    }
    let mx = W / 2 - total / 2 - 12;
    for (let m = melds.length - 1; m >= 0; m--) {
      const tiles = melds[m].tiles || [];
      const mw = tiles.length * 27 + (tiles.length - 1);
      mx -= mw + 10;
      tiles.forEach((t, i) => drawTile((t === "?" ? null : t), mx + i * 28, H - 12 - 35, 27, 35, { back: t === "?" }));
    }
  } else if (rel === 2) {
    const tw = 36, th = 50, gap = 1;
    const total = sorted.length * (tw + gap) - gap;
    let x = W / 2 - total / 2;
    sorted.forEach(t => { drawTile(reveal ? t : null, x, 24, tw, th, { back: !reveal }); x += tw + gap; });
    let mx = x + 10;
    melds.forEach(m => {
      (m.tiles || []).forEach((t, i) => drawTile(t === "?" ? null : t, mx + i * 28, 20, 27, 35, { back: t === "?" }));
      mx += (m.tiles || []).length * 28 + 8;
    });
  } else {
    const side = rel === 1 ? "right" : "left";
    const tw = 44, th = 16, gap = 1;
    const total = sorted.length * (th + gap) - gap;
    let y = H / 2 - total / 2 + 6;
    const x = side === "left" ? 8 : W - 10 - tw;
    sorted.forEach(t => { drawTile(reveal ? t : null, x, y, tw, th, { back: !reveal }); y += th + gap; });
    let my = y + 10;
    melds.forEach(m => {
      const tiles = m.tiles || [];
      const mw = tiles.length * 31;
      let mx = side === "left" ? 20 : W - 20 - mw;
      tiles.forEach((t) => { drawTile(t === "?" ? null : t, mx, my, 30, 40, { back: t === "?" }); mx += 31; });
      my += 44;
    });
  }
}

function drawResult(st, ag) {
  const x = W / 2 - 200, y = 286, w = 400, h = 190;
  g.save();
  g.shadowColor = "rgba(0,0,0,.6)"; g.shadowBlur = 24; g.shadowOffsetY = 6;
  rrect(x, y, w, h, 12); g.fillStyle = "rgba(10,18,14,.95)"; g.fill();
  g.restore();
  rrect(x, y, w, h, 12); g.strokeStyle = "rgba(255,220,160,.45)"; g.lineWidth = 1.2; g.stroke();
  g.textAlign = "center"; g.textBaseline = "middle";
  if (ag.ryukyoku) {
    g.fillStyle = "#ffe6a8"; g.font = "700 26px 'Microsoft YaHei', sans-serif";
    g.fillText(ag.liujumanguan ? "九種九牌" : "流局", W / 2, y + 50);
    g.fillStyle = "#cddccf"; g.font = "13px 'Microsoft YaHei', sans-serif";
    g.fillText("荒牌流局 · 听牌者收点", W / 2, y + 96);
    return;
  }
  const p = playerAt(ag.seat);
  const wind = WINDS[(ag.seat - (st.ju % 4) + 4) % 4];
  g.fillStyle = "#ffd479"; g.font = "700 30px 'Microsoft YaHei', sans-serif";
  g.fillText(ag.multi ? "双响" : (ag.zimo ? "自摸" : "荣和"), W / 2, y + 44);
  g.fillStyle = "#f4efe1"; g.font = "600 16px 'Microsoft YaHei', sans-serif";
  g.fillText(p.name + " · " + wind + " · " + ag.hu_tile, W / 2, y + 88);
  g.fillStyle = "#bfe3cf"; g.font = "600 18px 'Microsoft YaHei', sans-serif";
  g.fillText(ag.han + " 翻 " + ag.fu + " 符 · " + ag.point + " 点", W / 2, y + 124);
  const d = ag.delta || [];
  g.font = "12px 'Microsoft YaHei', sans-serif";
  let s = "";
  for (let i = 0; i < 4; i++) s += (i ? "   " : "") + (d[i] > 0 ? "+" : "") + (d[i] || 0);
  g.fillStyle = "#9fb8aa"; g.fillText(s, W / 2, y + 160);
}

function drawPinfo(rel, st) {
  const seat = relSeat(rel);
  const p = playerAt(seat);
  const dealer = st.ju % 4;
  const wind = WINDS[(seat - dealer + 4) % 4] + (seat === dealer ? "親" : "");
  const me = seat === G.meta.me ? "（我）" : "";
  const name = p.name + me;
  const txt = name + "  " + wind + "  " + st.scores[seat];
  g.font = "600 13px 'Microsoft YaHei', sans-serif";
  const w = Math.max(120, g.measureText(txt).width + 26);
  const hi = st.last_seat === seat;
  if (rel === 0) pill(W / 2, 662, w, 24, txt, { border: hi ? "#ffd479" : null, bold: true });
  else if (rel === 2) pill(W / 2, 2, w, 24, txt, { border: hi ? "#ffd479" : null, bold: true });
  else {
    g.save();
    g.font = "600 12.5px 'Microsoft YaHei', sans-serif";
    g.textAlign = rel === 3 ? "left" : "right";
    g.textBaseline = "middle";
    g.fillStyle = "rgba(0,0,0,.55)";
    const tw2 = g.measureText(txt).width + 18;
    const bx = rel === 3 ? 52 : W - 52 - tw2;
    rrect(bx, 6, tw2, 22, 11); g.fill();
    g.fillStyle = "#f2ecdc"; g.fillText(txt, rel === 3 ? 61 : W - 61, 17);
    g.restore();
  }
}

function render() {
  if (!G) return;
  const sc = cv.width / W;
  g.setTransform(sc, 0, 0, sc, 0, 0);
  const st = G.steps[idx].st;
  g.clearRect(0, 0, W, H);
  drawTable();
  drawWalls(st);
  for (let rel = 0; rel < 4; rel++) drawRiver(rel, st);
  const ag = st.agari && !st.agari.ryukyoku ? st.agari : null;
  if (ag) drawResult(st, ag); else drawCenter(st);
  const revealSeat = ag ? ag.seat : -1;
  drawHand(0, st, revealSeat === relSeat(0)); drawHand(1, st, revealSeat === relSeat(1));
  drawHand(2, st, revealSeat === relSeat(2)); drawHand(3, st, revealSeat === relSeat(3));
  if (!ag && st.agari && st.agari.ryukyoku) drawResult(st, st.agari);
  for (let rel = 0; rel < 4; rel++) drawPinfo(rel, st);
  const ev = recText(G.steps[idx]);
  g.font = "12.5px 'Microsoft YaHei', sans-serif";
  const ew = g.measureText(ev).width + 22;
  g.save();
  rrect(14, H - 40, ew, 26, 13); g.fillStyle = "rgba(0,0,0,.55)"; g.fill();
  g.strokeStyle = "rgba(255,255,255,.10)"; g.stroke();
  g.fillStyle = "#fff"; g.textAlign = "left"; g.textBaseline = "middle";
  g.fillText(ev, 25, H - 27);
  g.restore();
  document.getElementById("counter").textContent = (idx + 1) + " / " + G.steps.length;
  document.getElementById("slider").value = String(idx);
  markTurn();
}

function resize() {
  const stage = document.getElementById("stage");
  if (!stage || !cv) return;
  const availW = stage.clientWidth - 30;
  const availH = stage.clientHeight - 86;
  if (availW < 320 || availH < 200) return;
  let cssW = Math.min(availW, availH * W / H);
  cssW = Math.max(420, Math.round(cssW));
  const dpr = window.devicePixelRatio || 1;
  cv.style.width = cssW + "px";
  cv.style.height = Math.round(cssW * H / W) + "px";
  cv.width = Math.round(cssW * dpr);
  cv.height = Math.round(cssW * H / W * dpr);
  render();
}

function renderTurns() {
  const box = document.getElementById("turns");
  if (!box) return;
  box.innerHTML = "";
  const idxs = Object.keys(G.steps).map(Number).filter(i => G.steps[i].adv);
  idxs.forEach((i, n) => {
    const a = G.steps[i].adv;
    const st = G.steps[i].st || {};
    const ky = ["東", "南", "西", "北"][st.chang || 0] + ((st.ju || 0) + 1) + "局";
    const d = document.createElement("div");
    d.className = "turn";
    d.dataset.step = String(i);
    let mid, qtxt;
    if (a.mode === "call") {
      const kind = { chi: "吃", pon: "碰", daiminkan: "大明杠", ankan: "暗杠", kakan: "加杠" }[a.kind] || "鸣";
      mid = '<span class="tile">' + kind + " " + a.actual + '</span><span class="arrow">vs 过</span>';
      qtxt = a.delta == null ? "—" : (a.delta >= 0 ? "+" : "") + a.delta.toFixed(2);
    } else {
      const top = a.top && a.top[0] ? a.top[0][0] : "?";
      const q = a.top && a.top[0] ? a.top[0][1] : 0;
      mid = '<span class="tile">' + a.actual + '</span><span class="arrow">→</span>' +
        '<span class="tile">' + top + '</span>';
      qtxt = (!a.ok && a.delta != null) ? "Δ " + a.delta.toFixed(2)
        : (q >= 0 ? "+" : "") + q.toFixed(2);
    }
    d.innerHTML = '<span class="n">' + (n + 1) + '</span>' +
      '<span class="k">' + ky + '</span>' + mid +
      '<span class="' + (a.ok ? 'ok' : 'no') + '">' + (a.ok ? '✓' : '✗') + '</span>' +
      '<span class="q">' + qtxt + '</span>';
    d.onclick = () => setIdx(i);
    box.appendChild(d);
  });
  const st = G.advice_stats;
  if (st) {
    let txt = "打牌 <b>" + st.n + "</b> 手 · 一致 <b>" + st.hit + "</b>（<b>" +
      (st.rate * 100).toFixed(1) + "%</b>）";
    if (st.n_call) txt += " · 鸣牌 <b>" + st.hit_call + "/" + st.n_call + "</b>";
    document.getElementById("stats").innerHTML = txt;
  }
  markTurn();
}

function markTurn() {
  const box = document.getElementById("turns");
  if (!box) return;
  for (const el of box.children) {
    const s = Number(el.dataset.step);
    el.classList.toggle("cur", s === idx);
    if (s === idx) el.scrollIntoView({ block: "nearest" });
  }
}

function recText(step) {
  const d = step.data || {}, name = step.rec || "";
  const nm = (s) => playerAt(s).name;
  if (name === "RecordNewRound") return "第" + ((step.st.ju || 0) + 1) + "局 开局";
  if (name === "RecordDealTile") return nm(d.seat) + " 摸牌";
  if (name === "RecordDiscardTile") {
    let s = d.seat != null ? nm(d.seat) + " 打 " + d.tile : "打 " + d.tile;
    if (d.is_liqi) s += "（立直）";
    else if (d.moqie) s += "（摸切）";
    return s;
  }
  if (name === "RecordChiPengGang") {
    const kind = { 0: "吃", 1: "碰", 2: "大明杠" }[d.type] || "鸣";
    return (d.seat != null ? nm(d.seat) + " " : "") + kind;
  }
  if (name === "RecordAnGangAddGang") {
    const kind = { 2: "加杠", 3: "暗杠" }[d.type] || "杠";
    return (d.seat != null ? nm(d.seat) + " " : "") + kind;
  }
  if (name === "RecordHule") {
    const h = (d.hules || [])[0] || {};
    return "和了 " + (h.seat != null ? nm(h.seat) : "") + " " + (h.hu_tile || "");
  }
  if (name === "RecordNoTile") return "流局";
  if (name === "RecordLiuJu") return "途中流局";
  return name.replace("Record", "");
}

function setIdx(i) {
  idx = Math.max(0, Math.min(G.steps.length - 1, i));
  render();
}
function play() {
  const btn = document.getElementById("b-play");
  if (timer) { clearInterval(timer); timer = null; btn.textContent = "▶"; return; }
  if (idx >= G.steps.length - 1) setIdx(0);
  const ms = parseInt(document.getElementById("speed").value, 10);
  timer = setInterval(() => {
    if (idx >= G.steps.length - 1) { clearInterval(timer); timer = null; btn.textContent = "▶"; return; }
    setIdx(idx + 1);
  }, ms);
  btn.textContent = "⏸";
}

async function main() {
  cv = document.getElementById("cv"); g = cv.getContext("2d");
  try {
    const _uuid = new URLSearchParams(location.search).get("uuid") || "";
    const resp = await fetch("/api/game" + (_uuid ? "?uuid=" + encodeURIComponent(_uuid) : ""));
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    G = await resp.json();
  } catch (e) { console.error(e); return; }
  const slider = document.getElementById("slider");
  slider.max = String(G.steps.length - 1);
  const sp = new URLSearchParams(location.search);
  const want = parseInt(sp.get("step") || "0", 10);
  idx = Math.max(0, Math.min(want, G.steps.length - 1));
  slider.value = String(idx);
  document.getElementById("b-first").onclick = () => setIdx(0);
  document.getElementById("b-prev").onclick = () => setIdx(idx - 1);
  document.getElementById("b-next").onclick = () => setIdx(idx + 1);
  document.getElementById("b-last").onclick = () => setIdx(G.steps.length - 1);
  document.getElementById("b-play").onclick = play;
  slider.oninput = (e) => setIdx(parseInt(e.target.value, 10));
  document.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") setIdx(idx + 1);
    else if (e.key === "ArrowLeft") setIdx(idx - 1);
    else if (e.key === " ") { e.preventDefault(); play(); }
  });
  // preload every tile used
  ["m", "p", "s"].forEach(s => { for (let i = 1; i <= 9; i++) tileImg(i + s); tileImg("5" + s + "r"); });
  ["E", "S", "W", "N", "P", "F", "C"].forEach(tileImg);
  tileImg(""); // back
  window.addEventListener("resize", resize);
  resize();
  renderTurns();
  render();
}
main();
