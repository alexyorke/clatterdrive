"""Measure render deadlines and, optionally, actual device underruns.

Run independently of the test suite or other simulator instances. --live
plays sound on the configured output device; it is never enabled by default.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

from clatterdrive.audio import HDDAudioEngine
from clatterdrive.hdd import HDDLatencyModel
from clatterdrive.runtime.deps import RuntimeDeps
from tools.generate_audio_samples import ScriptClock


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, default=200)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--seconds", type=float, default=20.0)
    args = parser.parse_args()
    if args.chunks < 1 or args.seconds <= 0:
        parser.error("chunks and seconds must be positive")
    clock = ScriptClock()
    deps = RuntimeDeps(clock=clock)
    engine = HDDAudioEngine(seed=7, deps=deps)
    engine.time_origin = 0.0
    blocks = 2_621_440
    rng = random.Random(7)
    drive = HDDLatencyModel(
        blocks, latency_scale=0, automatic_maintenance=False, event_sink=engine, deps=deps,
    )
    times: list[float] = []
    commands = 0
    passes = 0
    try:
        for index in range(args.chunks + 8):
            start = time.perf_counter()
            until = (index + 1) * engine.chunk_size / engine.fs
            while clock.current_time < until:
                # Include uncached servo planning, surface changes and rendering
                # in one budget with a continuously busy virtual drive.
                count = 1024 if commands % 7 == 0 else 1
                stats = drive.submit_physical_access(
                    rng.randrange(blocks - count), count * drive.block_bytes, commands % 3 == 0,
                )
                clock.current_time += stats.total_ms / 1000
                drive.position_updated_at = clock.current_time
                commands += 1
                passes += stats.media_passes
            engine.render_chunk(engine.chunk_size)
            if index >= 8:
                times.append((time.perf_counter() - start) * 1000)
    finally:
        drive.stop()
    budget = engine.chunk_size / engine.fs * 1000
    report: dict[str, object] = {
        "measured_buffers": len(times), "commands_including_warmup": commands,
        "media_passes_including_warmup": passes,
        "sample_rate": engine.fs, "chunk_frames": engine.chunk_size,
        "deadline_ms": budget, "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)), "max_ms": max(times),
        "over_deadline_chunks": sum(value > budget for value in times),
    }
    engine.stop()
    failed = float(np.percentile(times, 95)) >= budget
    if args.live:
        engine = HDDAudioEngine(seed=7)
        drive = HDDLatencyModel(blocks, event_sink=engine)
        try:
            engine.start()
            if not engine.output_enabled or engine.stream is None:
                raise RuntimeError("Live benchmark requires a real audio device and live audio enabled")
            end = time.monotonic() + args.seconds
            while time.monotonic() < end:
                drive.submit_physical_access(rng.randrange(blocks), drive.block_bytes, False)
                time.sleep(0.15)
        finally:
            drive.stop()
            engine.stop()
        health = engine.playback_health()
        report["playback"] = health
        failed = failed or bool(health["buffer_underruns"] or health["device_underflows"] or health["render_error"])
    print(json.dumps(report, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
