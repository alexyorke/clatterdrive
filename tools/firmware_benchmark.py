"""Deterministic idle, random positioning and continuous streaming measurement."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from clatterdrive.audio.engine import HDDAudioSynthesizer
from clatterdrive.hardware_priors import ironwolf_pro_16tb_prior
from clatterdrive.hdd import HDDLatencyModel
from clatterdrive.runtime.deps import RuntimeDeps
from clatterdrive.storage_events import StorageEvent, StorageEventRecorder
from tools.generate_audio_samples import ScriptClock, write_wav


def weighted_power(samples: NDArray[np.float64], fs: int) -> float:
    """Relative PCM mean square with IEC 61672 A-weighting, normalized at 1 kHz."""
    f2 = np.fft.rfftfreq(samples.size, 1.0 / fs) ** 2
    response = 12194.0**2 * f2**2 / (
        (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2)
    )
    weighted = np.fft.irfft(np.fft.rfft(samples) * (response * 10**0.1), n=samples.size)
    return float(np.mean(weighted**2))


def benchmark(
    seed: int = 113, *, wav: Path | None = None, trace: Path | None = None,
    profile: str = "seagate_ironwolf_pro_16tb",
) -> dict[str, float | int | str]:
    recorder = StorageEventRecorder()
    clock = ScriptClock()
    fs = 44100
    model = HDDLatencyModel(
        addressable_blocks=64 * 1024**2, latency_scale=0.0, drive_profile=profile,
        enable_retry_recovery=False, enable_background_scan=False,
        event_sink=recorder, deps=RuntimeDeps(clock=clock),
    )
    recorder.publish_event(StorageEvent(
        model.target_rpm, 0.0, heads_loaded=True, target_track=0.0, power_state="active",
    ))
    rng = random.Random(seed)
    # Approximate the manufacturer's seek duty with access = seek + half-turn.
    dwell = 0.5 if profile == "wd_ultrastar_hc550" else 1.0
    period_s = (model.avg_seek_ms + dwell * model.ms_per_rotation) / 400.0
    seeks = []
    try:
        index = 0
        while 2.0 + index * period_s < 6.0:
            clock.current_time = 2.0 + index * period_s
            stats = model.submit_physical_access(rng.randrange(model.addressable_blocks), model.block_bytes, False)
            seeks.append(stats)
            model.position_updated_at = clock.now() + stats.total_ms / 1000
            index += 1
        clock.current_time = 6.5
        stream = model.submit_physical_access(0, 192 * 1024**2, False)
        end_s = clock.now() + stream.total_ms / 1000 + 1.0
    finally:
        model.stop()
    events = recorder.snapshot()
    synth = HDDAudioSynthesizer(
        sample_rate=fs, drive_profile=profile, acoustic_profile="bare_drive_lab", seed=seed,
    )
    samples = synth.render_chunk(
        round(end_s * fs), [(event, round(event.emitted_at * fs)) for event in events],
    )
    idle = weighted_power(samples[fs:2 * fs], fs)
    seek = weighted_power(samples[2 * fs:6 * fs], fs)
    if wav:
        # One gain for the entire take keeps the idle-to-seek contrast intact.
        write_wav(wav, samples * (0.82 / max(1e-9, float(np.max(np.abs(samples))))), fs)
    if trace:
        recorder.export_json(str(trace))
    result: dict[str, float | int | str] = {
        "drive": profile, "seed": seed, "rpm": model.target_rpm,
        "revolution_ms": model.ms_per_rotation, "seeks": len(seeks),
        "mean_acquisition_ms": float(np.mean([s.servo_ms for s in seeks])),
        "mean_rotational_wait_ms": float(np.mean([s.rotation_ms for s in seeks])),
        "mean_coil_loss_w_during_seek_workload": sum(s.coil_loss_j for s in seeks) / 4.0,
        "peak_current_a": max(event.peak_current_a for event in events),
        "max_abs_final_error_nm": max(abs(event.position_error_nm) for event in events),
        "stream_tracks": stream.media_passes, "stream_elapsed_ms": stream.total_ms,
        "stream_MB_s": stream.size_bytes / (1000.0 * stream.total_ms),
        "pcm_peak_before_normalization": float(np.max(np.abs(samples))),
        "seek_minus_idle_db_a": 10 * math.log10(seek / idle),
    }
    if profile == "seagate_ironwolf_pro_16tb":
        prior = ironwolf_pro_16tb_prior()
        result["manual_typical_delta_db_a"] = round(10 * (prior.acoustic_seek_typ_bels - prior.acoustic_idle_typ_bels), 2)
    elif profile == "desktop_7200_internal":
        result["manual_typical_delta_db_a"] = 2.0
    elif profile == "wd_ultrastar_hc550":
        result["manual_typical_delta_db_a"] = 16.0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--profile", default="seagate_ironwolf_pro_16tb")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.seed, wav=args.wav, trace=args.trace, profile=args.profile), indent=2))


if __name__ == "__main__":
    main()
