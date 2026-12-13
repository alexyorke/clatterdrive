"use strict";
const el = id => document.getElementById(id);
let serving = false;

function update() {
  const drive = el("drive").value;
  const seed = el("seed").value;
  const name = drive + "-" + seed;
  el("live").setAttribute("aria-pressed", String(serving));
  el("offline").setAttribute("aria-pressed", String(!serving));
  el("serve-options").hidden = el("upload").hidden = !serving;
  el("render-options").hidden = el("result").hidden = serving;
  el("filename").textContent = name + ".wav";
  el("purpose").textContent = serving
    ? "Use a fresh demo folder. The anonymous server can change real files in that folder. Keep it on loopback. Each run replaces the session WAV and trace."
    : "Run this from the project folder to make a sound file and a matching event trace. A repeat run replaces the same two files.";
  el("cmd").textContent = serving
    ? "uv run clatterdrive serve --host 127.0.0.1 --port 8080 --backing-dir .runtime/demo --drive-profile " + drive
        + " --acoustic-profile " + el("mount").value + " --audio " + el("sound").value
        + " --audio-tee-path .runtime/session.wav --event-trace-path .runtime/events.json"
    : "uv run python -m tools.firmware_benchmark --profile " + drive
        + " --seed " + seed + " --wav " + name + ".wav --trace " + name + ".json";
}

function transfer(windows) {
  const curl = windows ? "curl.exe" : "curl";
  el("pwsh").setAttribute("aria-pressed", String(windows));
  el("unix").setAttribute("aria-pressed", String(!windows));
  el("transfer").textContent = curl + " -fsS -T README.md http://127.0.0.1:8080/demo.md\n"
    + curl + " -fsS http://127.0.0.1:8080/demo.md";
}

el("offline").onclick = () => { serving = false; update(); };
el("live").onclick = () => { serving = true; update(); };
el("pwsh").onclick = () => transfer(true);
el("unix").onclick = () => transfer(false);
document.querySelectorAll("select").forEach(select => select.onchange = update);
for (const button of document.querySelectorAll("[data-copy]")) {
  const title = button.textContent;
  button.onclick = async () => {
    const block = el(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(block.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(block);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      button.textContent = "Selected · Ctrl+C or ⌘C";
    }
    setTimeout(() => { button.textContent = title; }, 2000);
  };
}
update();
transfer(!/Mac|Linux|iPhone|iPad/.test(navigator.platform));
