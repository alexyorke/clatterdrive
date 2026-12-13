"use strict";
const byId = id => document.getElementById(id);
const audio = byId("audio");
const tracks = Array.from(document.querySelectorAll("[data-clip]"));
const time = byId("time");
const canvas = document.querySelector("canvas");
let selected = tracks[0];
let frame;
let bars = [];

function resize() {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvas.clientWidth * ratio);
  canvas.height = Math.round(canvas.clientHeight * ratio);
  const peaks = clipPeaks[selected.dataset.clip];
  const count = Math.max(1, Math.floor(canvas.clientWidth / 4));
  bars = Array.from({length: count}, (_, i) => {
    const start = Math.floor(i * peaks.length / count);
    const stop = Math.ceil((i + 1) * peaks.length / count);
    return Math.max(...peaks.slice(start, stop));
  });
  draw();
}

function draw() {
  const t = audio.currentTime;
  const duration = Number(time.max);
  time.value = t;
  time.setAttribute("aria-valuetext", t.toFixed(2) + " seconds");
  byId("clock").textContent = t.toFixed(2) + " / " + duration.toFixed(2) + " s";
  const {width, height} = canvas;
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, width, height);
  const step = width / bars.length;
  const cursor = t / duration * width;
  bars.forEach((peak, i) => {
    const h = Math.max(height * .035, height * Math.sqrt(peak / 255));
    g.fillStyle = i * step <= cursor ? "#ff622e" : "#abb7b6";
    g.fillRect(Math.floor(i * step), (height - h) / 2, step * .57, h);
  });
  g.fillStyle = "#ff622e";
  g.fillRect(cursor, 0, 2 * window.devicePixelRatio, height);
}

function refresh() {
  cancelAnimationFrame(frame);
  draw();
  if (!audio.paused) frame = requestAnimationFrame(refresh);
}

function sync() {
  const playing = !audio.paused;
  const label = playing ? "Pause" : "Play";
  for (const button of [...tracks, byId("toggle"), byId("demo")]) {
    button.classList.toggle("playing", playing && (!button.dataset.clip || button === selected));
  }
  byId("demo").querySelector("span").textContent = label + " demo";
  byId("toggle").setAttribute("aria-label", label);
  refresh();
}

function toggle(track) {
  if (track === selected && !audio.paused) {
    audio.pause();
    return;
  }
  byId("error").hidden = true;
  if (track !== selected) {
    selected.setAttribute("aria-pressed", "false");
    selected = track;
    track.setAttribute("aria-pressed", "true");
    byId("mount").textContent = track.dataset.mount;
    byId("title").textContent = track.querySelector("strong").textContent;
    byId("save").href = audio.src = track.nextElementSibling.href;
    time.max = track.dataset.duration;
    resize();
  }
  audio.play().catch(error => {
    if (error.name !== "AbortError") byId("error").hidden = false;
    sync();
  });
}

audio.controls = false;
document.querySelector(".transport-bar").hidden = false;
for (const track of tracks) {
  track.disabled = false;
  track.onclick = () => toggle(track);
}
byId("toggle").onclick = byId("demo").onclick = () => toggle(selected);
byId("loop").onclick = () => {
  audio.loop = !audio.loop;
  byId("loop").setAttribute("aria-pressed", String(audio.loop));
};
time.oninput = () => { audio.currentTime = Number(time.value); draw(); };
audio.onloadedmetadata = () => { time.max = audio.duration; draw(); };
audio.onplay = audio.onpause = audio.onended = sync;
audio.onseeked = draw;
audio.onerror = () => { byId("error").hidden = false; };
window.addEventListener("resize", resize);
resize();
