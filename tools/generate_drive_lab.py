"""Rebuild Drive Lab's paired firmware renders and synchronized motion graphs."""

from __future__ import annotations

import argparse
import base64
import json
import wave
from pathlib import Path

import numpy as np

from clatterdrive.audio.engine import HDDAudioSynthesizer
from clatterdrive.servo import VCM
from clatterdrive.storage_events import StorageEvent
from tools.firmware_benchmark import benchmark

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LAB = DOCS / "audio/lab"
PROFILES = {"Ultrastar": "wd_ultrastar_hc550", "IronWolf": "seagate_ironwolf_pro_16tb"}


def motion_data(wav: Path, trace: Path, profile: str, seed: int) -> dict[str, object]:
    """Replay the exact events and check against PCM before extracting diagnostic channels."""
    payload = json.loads(trace.read_text(encoding="utf-8"))
    if payload["dropped_events"]:
        raise ValueError(f"Incomplete controller trace in {trace}")
    events = [StorageEvent(**row) for row in payload["events"]]
    with wave.open(str(wav), "rb") as audio:
        frames = audio.getnframes()
        fs = audio.getframerate()
        samples = np.frombuffer(audio.readframes(frames), dtype="<i2").astype(float) / 32767
    if fs != 44100:
        raise ValueError("Drive Lab requires 44.1 kHz audio")
    synth = HDDAudioSynthesizer(
        sample_rate=fs, drive_profile=profile, acoustic_profile="bare_drive_lab", seed=seed,
    )
    diagnostic = synth.render_diagnostic_chunk(frames, [(e, round(e.emitted_at * fs)) for e in events])
    normalized = diagnostic.output * 0.82 / np.max(np.abs(diagnostic.output))
    if not np.allclose(samples, normalized, rtol=0, atol=1.01 / 32767):
        raise ValueError(f"Motion replay differs from {wav} by more than a PCM step")

    # lab.js reads interleaved signed 16-bit values at 14.7 kHz, scaled by 30,000.
    current = diagnostic.actuator_torque / VCM.torque_nm_a
    signals = np.column_stack((diagnostic.actuator_pos[::3], current[::3]))
    packed = np.rint(signals * 30000)
    if not np.isfinite(packed).all() or np.max(np.abs(packed)) > 32767:
        raise ValueError("Diagnostic values cannot be represented by the Drive Lab format")
    passes = [
        [round(e.emitted_at, 7), e.media_lba, e.surface, round(e.transfer_delay_ms - e.rotation_ms, 5),
         round(e.rotation_ms, 5), round(e.transfer_ms, 5), round(e.peak_current_a, 5)]
        for e in events if e.media_lba is not None
    ]
    return {
        "profile": profile, "count": len(passes),
        "samples": base64.b64encode(packed.astype("<i2").tobytes()).decode("ascii"),
        "events": passes,
    }


def standalone_page(recordings: dict[str, dict[str, object]], destination: Path) -> None:
    """Embed the local charts, media and downloads so a lab can travel as one file."""
    html = (LAB / "index.html").read_text(encoding="utf-8")
    css = (DOCS / "site.css").read_text(encoding="utf-8")
    js = (LAB / "lab.js").read_text(encoding="utf-8")
    logo = base64.b64encode((DOCS / "mark.svg").read_bytes()).decode("ascii")
    data = json.dumps(recordings, separators=(",", ":"))
    html = html.replace('<link rel="stylesheet" href="../../site.css">', f"<style>{css}</style>")
    html = html.replace("../../mark.svg", f"data:image/svg+xml;base64,{logo}")
    html = html.replace('href="../../', 'href="https://alexyorke.github.io/clatterdrive/')
    html = html.replace('href="../workloads/', 'href="https://alexyorke.github.io/clatterdrive/audio/workloads/')
    html = html.replace('<script src="recordings.js"></script>', f"<script>const recordings = {data};</script>")
    html = html.replace('<script src="lab.js"></script>', f"<script>{js}</script>")
    destination.write_text(html, encoding="utf-8", newline="\n")


def generate(output_dir: Path, seed: int) -> Path:
    published = output_dir.resolve() == LAB.resolve()
    if published and seed != 719:
        raise ValueError("Use a scratch directory for other seeds. The published comparison uses seed 719.")
    output_dir.mkdir(parents=True, exist_ok=True)
    recordings = {}
    for name, profile in PROFILES.items():
        wav = output_dir / f"{name}.wav"
        trace = output_dir / f"{name}-events.json"
        result = benchmark(seed, wav=wav, trace=trace, profile=profile)
        data = motion_data(wav, trace, profile, seed)
        if not published:
            data["seed"] = seed
            data["contrast"] = round(float(result["seek_minus_idle_db_a"]), 2)
            data["wav"] = "data:audio/wav;base64," + base64.b64encode(wav.read_bytes()).decode("ascii")
            data["json"] = "data:application/json;base64," + base64.b64encode(trace.read_bytes()).decode("ascii")
        recordings[name] = data
    if published:
        payload = json.dumps(recordings, separators=(",", ":"))
        (LAB / "recordings.js").write_text(f"const recordings = {payload};\n", encoding="utf-8", newline="\n")
    else:
        standalone_page(recordings, output_dir / "index.html")
    return output_dir / "index.html"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=719)
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".runtime/drive-lab")
    args = parser.parse_args()
    print(generate(args.output_dir, args.seed))


if __name__ == "__main__":
    main()
