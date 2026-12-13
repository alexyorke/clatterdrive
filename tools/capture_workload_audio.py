from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import wave
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from clatterdrive.audio import HDDAudioEngine
from clatterdrive.audio.workload import expand_workload_event
from clatterdrive.hdd import VirtualHDD
from clatterdrive.runtime.deps import RuntimeDeps
from clatterdrive.storage_events import StorageEvent, StorageEventRecorder, StorageEventSink
from tools.generate_audio_samples import normalize_demo_audio, write_wav


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "docs" / "audio" / "workloads"
DEFAULT_RUNTIME_DIR = ROOT / ".runtime" / "workload-audio"
WORKLOAD_RMS_CAP = 0.050
WORKLOAD_PEAK_CAP = 0.45


@dataclass
class ScriptClock:
    current_time: float = 0.0

    def now(self) -> float:
        return self.current_time


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    title: str
    description: str
    wav_path: Path
    events_path: Path
    metrics_path: Path
    duration_s: float
    event_count: int
    expanded_event_count: int
    metadata_event_count: int
    max_fragmentation_score: int
    max_directory_entry_count: int
    rms: float
    peak: float
    p95_lag_ms: float
    max_lag_ms: float


class TimelineStorageEventSink:
    def __init__(self, sinks: Sequence[StorageEventSink]) -> None:
        self.sinks = tuple(sinks)
        self.current_time_s = 0.0
        self.command_start_s = 0.0

    def now(self) -> float:
        return self.current_time_s

    def publish_event(self, event: StorageEvent) -> None:
        if event.command_offset_ms == 0:
            self.command_start_s = self.current_time_s
        staged = replace(event, emitted_at=self.command_start_s + event.command_offset_ms * 0.001)
        for sink in self.sinks:
            sink.publish_event(staged)
        # Only add listening pauses between host commands. Keep every
        # surface change and retry at the calculated offset in that command.
        occupied = max(
            (event.transfer_delay_ms + event.transfer_ms) / 1000.0,
            (event.motion_duration_ms + event.settle_duration_ms) / 1000.0,
        )
        self.current_time_s = max(
            self.current_time_s, staged.emitted_at + occupied,
            self.command_start_s + self._spacing_s(event),
        )

    def _spacing_s(self, event: StorageEvent) -> float:
        transfer_s = max(0.0, event.transfer_ms / 1000.0)
        blocks = max(1, event.block_count)
        if event.op_kind in {"journal", "metadata"}:
            directory_s = min(0.014, max(0, event.directory_entry_count) * 0.000055)
            return min(0.050, 0.024 + directory_s + 0.00045 * math.log2(blocks + 1))
        if event.op_kind in {"data", "writeback"}:
            return min(0.070, max(0.010, transfer_s * 0.90))
        if event.op_kind == "flush" or event.is_flush:
            return min(0.055, max(0.018, transfer_s))
        return min(0.030, max(0.008, transfer_s))


Workload = Callable[[VirtualHDD], None]


def _large_sequential_write(vhdd: VirtualHDD) -> None:
    vhdd.access_file("/large-sequential.bin", 0, 4 * 1024 * 1024, is_write=True)
    vhdd.sync_all()


def _small_file_metadata_storm(vhdd: VirtualHDD) -> None:
    vhdd.create_directory("/small")
    for index in range(96):
        vhdd.access_file(f"/small/file-{index:03d}.txt", 0, 1024 + (index % 7) * 73, is_write=True)
    vhdd.list_directory("/small")
    vhdd.sync_all()


def _fragmented_rewrite_churn(vhdd: VirtualHDD) -> None:
    vhdd.create_directory("/frag")
    for index in range(20):
        vhdd.access_file(f"/frag/filler-{index:02d}.bin", 0, 4096 + (index % 3) * 4096, is_write=True)
    vhdd.sync_all()
    for index in range(0, 20, 2):
        vhdd.delete_path(f"/frag/filler-{index:02d}.bin")
    vhdd.access_file("/frag/fragmented.bin", 0, 128 * 1024, is_write=True)
    vhdd.access_file("/frag/fragmented.bin", 16 * 1024, 64 * 1024, is_write=True)
    vhdd.access_file("/frag/fragmented.bin", 0, 128 * 1024, is_write=False)
    vhdd.sync_all()


def _sync_heavy_flushes(vhdd: VirtualHDD) -> None:
    vhdd.create_directory("/sync")
    for index in range(24):
        vhdd.access_file(f"/sync/record-{index:02d}.bin", 0, 4096, is_write=True, sync=True)
        vhdd.touch_metadata(f"/sync/record-{index:02d}.bin", source="mtime_update")
    vhdd.list_directory("/sync")
    vhdd.sync_all()


SCENARIOS: tuple[tuple[str, str, str, Workload], ...] = (
    (
        "large-sequential-write",
        "Large Sequential Write",
        "One 4 MiB file starts with a few metadata updates, then settles into sequential writing.",
        _large_sequential_write,
    ),
    (
        "small-file-metadata-storm",
        "Small File Metadata Storm",
        "Creating 96 small files in one folder triggers short seeks between the journal and directory records.",
        _small_file_metadata_storm,
    ),
    (
        "fragmented-rewrite-churn",
        "Fragmented Rewrite Churn",
        "Deleting alternate files leaves gaps. A later write uses those gaps, splitting the file across extents.",
        _fragmented_rewrite_churn,
    ),
    (
        "sync-heavy-flushes",
        "Sync Heavy Flushes",
        "Each of 24 small writes waits for a flush, then updates the modification time.",
        _sync_heavy_flushes,
    ),
)


def _wav_metrics(path: Path) -> tuple[float, float]:
    with wave.open(str(path), "rb") as wav_file:
        samples = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16).astype(np.float64) / 32767.0
    if samples.size == 0:
        return 0.0, 0.0
    return float(np.sqrt(np.mean(samples**2))), float(np.max(np.abs(samples)))


def _cap_workload_loudness(samples: np.ndarray) -> np.ndarray:
    if samples.size == 0:
        return samples
    rms = float(np.sqrt(np.mean(samples**2)))
    peak = float(np.max(np.abs(samples)))
    if rms <= 1e-9 or peak <= 1e-9:
        return samples
    scale = min(1.0, WORKLOAD_RMS_CAP / rms, WORKLOAD_PEAK_CAP / peak)
    return samples * scale


def _render_audio(engine: HDDAudioEngine, duration_s: float, clock: ScriptClock) -> np.ndarray:
    total_frames = math.ceil(duration_s * engine.fs)
    rendered: list[np.ndarray] = []
    frames_left = total_frames
    frame_cursor = 0
    while frames_left > 0:
        frames = min(engine.chunk_size, frames_left)
        clock.current_time = frame_cursor / engine.fs
        rendered.append(engine.render_chunk(frames))
        frame_cursor += frames
        frames_left -= frames
    return np.concatenate(rendered) if rendered else np.zeros(0, dtype=np.float64)


def capture_scenario(
    name: str,
    title: str,
    description: str,
    workload: Workload,
    *,
    output_dir: Path,
    runtime_dir: Path,
    seed: int = 17,
) -> ScenarioResult:
    scenario_runtime = runtime_dir / name
    if scenario_runtime.exists():
        shutil.rmtree(scenario_runtime)
    scenario_runtime.mkdir(parents=True, exist_ok=True)

    clock = ScriptClock()
    audio = HDDAudioEngine(
        seed=seed,
        max_pending_events=20000,
        deps=RuntimeDeps(clock=clock),
    )
    recorder = StorageEventRecorder(max_events=50000)
    timeline = TimelineStorageEventSink([audio, recorder])
    vhdd = VirtualHDD(
        str(scenario_runtime / "backing"), latency_scale=0.0, event_sink=timeline,
        deps=RuntimeDeps(clock=timeline),
    )
    try:
        workload(vhdd)
        vhdd.sync_all()
    finally:
        vhdd.stop()

    events = recorder.snapshot()
    duration_s = max(1.2, timeline.current_time_s + 1.0)
    samples = _cap_workload_loudness(normalize_demo_audio(_render_audio(audio, duration_s, clock), target_peak=0.86))

    output_dir.mkdir(parents=True, exist_ok=True)
    wav_path = output_dir / f"{name}.wav"
    events_path = output_dir / f"{name}.events.json"
    metrics_path = output_dir / f"{name}.metrics.json"
    write_wav(wav_path, samples, audio.fs)
    recorder.export_json(str(events_path))
    rms, peak = _wav_metrics(wav_path)
    lag = audio.audio_lag_snapshot()
    expanded_event_count = sum(len(expand_workload_event(event, audio.fs)) for event in events)
    metadata_event_count = len([event for event in events if event.op_kind in {"journal", "metadata"}])
    max_fragmentation_score = max((event.fragmentation_score for event in events), default=0)
    max_directory_entry_count = max((event.directory_entry_count for event in events), default=0)
    metrics = {
        "name": name,
        "title": title,
        "duration_s": duration_s,
        "event_count": len(events),
        "expanded_event_count": expanded_event_count,
        "metadata_event_count": metadata_event_count,
        "max_fragmentation_score": max_fragmentation_score,
        "max_directory_entry_count": max_directory_entry_count,
        "rms": rms,
        "rms_cap": WORKLOAD_RMS_CAP,
        "peak": peak,
        "peak_cap": WORKLOAD_PEAK_CAP,
        "audio_lag": lag,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8", newline="\n")
    return ScenarioResult(
        name=name,
        title=title,
        description=description,
        wav_path=wav_path,
        events_path=events_path,
        metrics_path=metrics_path,
        duration_s=duration_s,
        event_count=len(events),
        expanded_event_count=expanded_event_count,
        metadata_event_count=metadata_event_count,
        max_fragmentation_score=max_fragmentation_score,
        max_directory_entry_count=max_directory_entry_count,
        rms=rms,
        peak=peak,
        p95_lag_ms=float(lag["p95_lag_ms"]),
        max_lag_ms=float(lag["max_lag_ms"]),
    )


def write_listening_page(results: Sequence[ScenarioResult], output_dir: Path) -> Path:
    rows = []
    bars = []
    largest = max((result.event_count for result in results), default=0) or 1
    for result in results:
        key = html.escape(result.name)
        title = html.escape(result.title)
        wav = html.escape(result.wav_path.name)
        count = result.event_count
        metadata = result.metadata_event_count
        bars.append(f"""
  <div class="compare">
    <a href="#{key}">{title}</a>
    <div class="bar-bg" aria-hidden="true">
      <i style="width:{100 * count / largest:.2f}%"><i style="width:{100 * metadata / max(1, count):.2f}%"></i></i>
    </div>
    <b>{count}</b>
  </div>""")
        rows.append(f"""
  <section class="scenario panel" id="{key}">
    <h2>{title}</h2>
    <p>{html.escape(result.description)}</p>
    <audio controls preload="metadata" aria-label="{title}" src="{wav}"></audio>
    <dl>
      <div><dt>Events</dt><dd>{count}</dd></div>
      <div><dt>Metadata</dt><dd>{metadata}</dd></div>
      <div><dt>Duration</dt><dd>{result.duration_s:.2f} s</dd></div>
    </dl>
    <details>
      <summary>Render statistics</summary>
      <dl>
        <div><dt>Commands</dt><dd>{result.expanded_event_count}</dd></div>
        <div><dt>Peak frag. score</dt><dd>{result.max_fragmentation_score}</dd></div>
        <div><dt>RMS</dt><dd>{result.rms:.4f}</dd></div>
        <div><dt>Peak</dt><dd>{result.peak:.4f}</dd></div>
        <div><dt>p95 lag</dt><dd>{result.p95_lag_ms:.1f} ms</dd></div>
      </dl>
      <p class="note">The fragmentation score tracks how many pieces a file occupies. RMS and peak describe the digital signal. Lag measures how late the renderer received events.</p>
    </details>
    <div class="actions">
      <a href="{wav}" download>WAV ↓</a>
      <a href="{html.escape(result.events_path.name)}" download>Event JSON ↓</a>
      <a href="{html.escape(result.metrics_path.name)}" download>Metrics ↓</a>
    </div>
  </section>""")

    page = Path(__file__).with_name("workloads.html").read_text(encoding="utf-8")
    page = page.replace("<!-- comparison -->", "".join(bars)).replace("<!-- scenarios -->", "".join(rows))
    if output_dir.resolve() != DEFAULT_OUTPUT_DIR.resolve():
        # Standalone exports keep their local clips and style. Resolve the rest against the published site.
        css = (ROOT / "docs/site.css").read_text(encoding="utf-8")
        page = page.replace('<link rel="stylesheet" href="../../site.css">', f"<style>{css}</style>")
        site = "https://alexyorke.github.io/clatterdrive/"
        page = page.replace('href="../../', f'href="{site}').replace('src="../../', f'src="{site}')
        page = page.replace('href="../lab/', f'href="{site}audio/lab/')
        # Keep the scripted comparison playable offline in a custom output directory.
        sample = ROOT / "docs/audio/metadata-storm.wav"
        target = output_dir / sample.name
        if sample.resolve() != target.resolve():
            shutil.copyfile(sample, target)
        page = page.replace('src="../metadata-storm.wav"', 'src="metadata-storm.wav"')
    output_path = output_dir / "index.html"
    output_path.write_text(page, encoding="utf-8", newline="\n")
    return output_path


def capture_workload_audio(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
) -> list[ScenarioResult]:
    results = [
        capture_scenario(name, title, description, workload, output_dir=output_dir, runtime_dir=runtime_dir)
        for name, title, description, workload in SCENARIOS
    ]
    write_listening_page(results, output_dir)
    return results


def refresh_listening_page(output_dir: Path) -> Path:
    """Update copy and layout without changing the measured workload runs."""
    results = []
    for name, title, description, _ in SCENARIOS:
        metrics_path = output_dir / f"{name}.metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        results.append(ScenarioResult(
            name=name, title=title, description=description,
            wav_path=output_dir / f"{name}.wav",
            events_path=output_dir / f"{name}.events.json",
            metrics_path=metrics_path,
            duration_s=metrics["duration_s"],
            event_count=metrics["event_count"],
            expanded_event_count=metrics["expanded_event_count"],
            metadata_event_count=metrics["metadata_event_count"],
            max_fragmentation_score=metrics["max_fragmentation_score"],
            max_directory_entry_count=metrics["max_directory_entry_count"],
            rms=metrics["rms"], peak=metrics["peak"],
            p95_lag_ms=metrics["audio_lag"]["p95_lag_ms"],
            max_lag_ms=metrics["audio_lag"]["max_lag_ms"],
        ))
    return write_listening_page(results, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture ClatterDrive workload audio samples and a listening page.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--page-only", action="store_true", help="Use saved metrics and leave the recordings untouched.")
    args = parser.parse_args()
    if args.page_only:
        print(refresh_listening_page(args.output_dir))
        return
    results = capture_workload_audio(output_dir=args.output_dir, runtime_dir=args.runtime_dir)
    print(json.dumps([asdict(result) | {"wav_path": str(result.wav_path)} for result in results], default=str, indent=2))


if __name__ == "__main__":
    main()
