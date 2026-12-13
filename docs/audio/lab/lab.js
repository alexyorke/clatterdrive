"use strict";
const $ = id => document.getElementById(id);
const player = $("player");
const rate = 14700;
let series, trace, duration, overview, frame;
let dragging = false;

function surface(id) {
  const c = $(id);
  const w = c.clientWidth, h = c.clientHeight, scale = window.devicePixelRatio || 1;
  if (c.width !== Math.round(w * scale) || c.height !== Math.round(h * scale)) {
    c.width = Math.round(w * scale);
    c.height = Math.round(h * scale);
  }
  const g = c.getContext("2d");
  g.setTransform(scale, 0, 0, scale, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = "11px Consolas, monospace";
  return {c, g, w, h, left: w > 550 ? 75 : 61, right: w - 16};
}

function rule(g, x1, y1, x2, y2, color) {
  g.strokeStyle = color;
  g.beginPath();
  g.moveTo(x1, y1);
  g.lineTo(x2, y2);
  g.stroke();
}

function axes({g, left, right}, top, bottom, labels) {
  g.fillStyle = "#bfc8c8";
  g.textAlign = "right";
  labels.forEach((label, i) => {
    const y = top + i * (bottom - top) / (labels.length - 1);
    g.fillText(label, left - 8, y + 4);
    rule(g, left, y, right, y, "#374241");
  });
}

// The diagnostic samples interleave fractional stroke and signed amperes.
// Preserve short current spikes by showing both extrema in each screen pixel.
function drawTrack({g, left, right}, offset, span, channel, top, bottom, color) {
  const count = right - left;
  g.strokeStyle = color;
  g.beginPath();
  let first = true;
  function line(x, value) {
    const fraction = channel === 1 ? 0.5 - value / 1.5 : 1 - value;
    const y = fraction * (bottom - top) + top;
    if (first) g.moveTo(x, y);
    else g.lineTo(x, y);
    first = false;
  }
  for (let x = 0; x < count; x++) {
    const start = Math.max(0, Math.floor((offset + x * span / count) * rate));
    const end = Math.min(series.length / 2, Math.ceil((offset + (x + 1) * span / count) * rate));
    if (start >= end) continue;
    let lo = Infinity, hi = -Infinity;
    for (let i = start; i < end; i++) {
      const sample = series[i * 2 + channel] / 30000;
      lo = Math.min(lo, sample);
      hi = Math.max(hi, sample);
    }
    line(left + x, lo);
    line(left + x, hi);
  }
  g.stroke();
}

function overviewChart() {
  const plot = surface("overview");
  const {g, left, right, w, h, c} = plot;
  axes(plot, 14, h - 25, ["Inner", "50%", "Outer"]);
  g.textAlign = "center";
  for (let i = 0; i <= Math.floor(duration); i += w < 510 ? 2 : 1) {
    const x = left + i * (right - left) / duration;
    rule(g, x, 14, x, h - 25, "#263739");
    g.fillText(i + " s", x, h - 8);
  }
  drawTrack(plot, 0, duration, 0, 14, h - 25, "#89dfc6");
  // Cache the full take. Only its cursor moves during playback.
  const copy = document.createElement("canvas");
  copy.width = c.width;
  copy.height = c.height;
  copy.getContext("2d").drawImage(c, 0, 0);
  overview = {...plot, copy};
}

function draw() {
  const t = player.currentTime || 0;
  const p = overview;
  const x = p.left + (p.right - p.left) * t / duration;
  p.g.clearRect(0, 0, p.w, p.h);
  p.g.drawImage(p.copy, 0, 0, p.w, p.h);
  rule(p.g, x, 4, x, p.h - 20, "#fff7e9");
  p.c.setAttribute("aria-valuenow", t.toFixed(3));
  p.c.setAttribute("aria-valuetext", t.toFixed(3) + " seconds");

  const detail = surface("detail");
  const {g, left, right} = detail;
  axes(detail, 16, 89, ["Inner", "50%", "Outer"]);
  axes(detail, 119, 193, ["+0.75 A", "0 A", "−0.75 A"]);
  g.textAlign = "center";
  for (let i = -2; i <= 2; i++) {
    const u = left + (i + 2) * (right - left) / 4;
    rule(g, u, 12, u, 195, i === 0 ? "#e4f7ef" : "#374241");
    g.fillText((i > 0 ? "+" : "") + i * 25 + (i === 0 ? " ms" : ""), u, 217);
  }
  drawTrack(detail, t - 0.05, 0.1, 0, 16, 89, "#89dfc6");
  drawTrack(detail, t - 0.05, 0.1, 1, 119, 193, "#ff9169");

  const idx = Math.min(series.length / 2 - 1, Math.round(t * rate)) * 2;
  const stroke = series[idx] / 300;
  $("stroke").value = stroke;
  $("position").textContent = stroke.toFixed(2) + "%";
  $("current").textContent = (series[idx + 1] / 30000).toFixed(3) + " A";
  $("time").textContent = t.toFixed(3) + " s";
  const event = trace.events.findLast(row => row[0] <= t);
  const [at, block, surfaceId, servo, rotation, transfer] = event || [];
  const elapsed = (t - at) * 1000;
  let phase = t >= 2 && t < 6 ? "Between seeks" : "Idle";
  if (event) {
    if (elapsed < servo) phase = "Positioning";
    else if (elapsed < servo + rotation) phase = "Waiting for sector";
    else if (elapsed < servo + rotation + transfer) phase = "Reading";
  }
  $("state").textContent = phase;
  $("lba").textContent = event ? block.toLocaleString("en-US") : "—";
  $("head").textContent = event ? surfaceId : "—";
  $("servo").textContent = event ? servo.toFixed(2) + " ms" : "—";
}

function play() {
  $("error").hidden = true;
  player.play().catch(error => {
    if (error.name !== "AbortError") $("error").hidden = false;
  });
}

function select(name) {
  if (trace === recordings[name]) return;
  const at = player.ended ? 0 : player.currentTime;
  const resume = !player.paused;
  player.pause();
  trace = recordings[name];
  series = new Int16Array(Uint8Array.from(atob(trace.samples), c => c.charCodeAt(0)).buffer);
  duration = series.length / (2 * rate);
  player.src = trace.wav || name + ".wav";
  player.playbackRate = Number($("rate").value);
  $("overview").setAttribute("aria-valuemax", duration.toFixed(3));
  $("wd").setAttribute("aria-pressed", String(name === "Ultrastar"));
  $("sg").setAttribute("aria-pressed", String(name === "IronWolf"));
  $("seed").textContent = trace.seed ?? 719;
  const contrast = trace.contrast ?? (name === "Ultrastar" ? 15.85 : 4.03);
  $("contrast").textContent = "Seek vs idle  +" + contrast.toFixed(2) + " dB(A)";
  $("wav").href = player.src;
  $("wav").download = name + ".wav";
  $("json").download = name + "-events.json";
  $("json").href = trace.json || $("json").download;
  overviewChart();
  seek(at);
  if (resume) play();
}

function seek(t) {
  player.currentTime = Math.max(0, Math.min(t, duration));
  draw();
}

function inspect(t) {
  player.pause();
  seek(t);
}

function scrub(e) {
  const {c, left, right} = overview;
  seek((e.clientX - c.getBoundingClientRect().left - left) / (right - left) * duration);
}

function step() {
  cancelAnimationFrame(frame);
  draw();
  if (!player.paused) frame = requestAnimationFrame(step);
}

$("wd").onclick = () => select("Ultrastar");
$("sg").onclick = () => select("IronWolf");
$("rate").onchange = e => { player.defaultPlaybackRate = player.playbackRate = Number(e.target.value); };
$("before").onclick = () => inspect(player.currentTime - 0.001);
$("after").onclick = () => inspect(player.currentTime + 0.001);
$("first").onclick = () => inspect(trace.events[0][0] + 0.002);
document.querySelectorAll("[data-t]").forEach(b => b.onclick = () => {
  seek(Number(b.dataset.t));
  play();
});
$("overview").onpointerdown = e => {
  dragging = true;
  e.target.setPointerCapture(e.pointerId);
  scrub(e);
};
$("overview").onpointermove = e => { if (dragging) scrub(e); };
$("overview").onlostpointercapture = () => { dragging = false; };
$("overview").onkeydown = e => {
  const delta = e.shiftKey ? 0.001 : 0.1;
  const times = {
    ArrowLeft: player.currentTime - delta, ArrowDown: player.currentTime - delta,
    ArrowRight: player.currentTime + delta, ArrowUp: player.currentTime + delta,
    Home: 0, End: duration,
  };
  if (Object.hasOwn(times, e.key)) {
    e.preventDefault();
    inspect(times[e.key]);
  }
};
player.onplay = player.onpause = player.onended = step;
player.onseeked = player.onloadedmetadata = draw;
window.onresize = () => { overviewChart(); draw(); };
select("Ultrastar");
