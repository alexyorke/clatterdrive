from __future__ import annotations

import random
from bisect import bisect_left
import shutil
import wave
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

from clatterdrive.audio import HDDAudioEngine, HDDAudioEvent
from clatterdrive.hdd import HDDLatencyModel, StartupTracePoint
from clatterdrive.profiles import AcousticProfile, DriveProfile
from clatterdrive.runtime.deps import NoOpSleeper, RuntimeDeps
from clatterdrive.storage_events import StorageEventRecorder


ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "samples"
DOCS_AUDIO_DIR = ROOT / "docs" / "audio"
FloatArray = npt.NDArray[np.float64]
ScenarioUpdater = Callable[[HDDAudioEngine, float, set[str]], None]
PowerOnTrace = tuple[tuple[StartupTracePoint, ...], float]


@dataclass
class ScriptClock:
    current_time: float = 0.0

    def now(self) -> float:
        return self.current_time


def _load_power_on_trace(drive_profile: str | DriveProfile | None = None) -> PowerOnTrace:
    model = HDDLatencyModel(
        addressable_blocks=4096,
        latency_scale=0.0,
        start_ready=False,
        drive_profile=drive_profile,
    )
    try:
        stages = model._build_startup_sequence("power_on")
        trace = tuple(model._build_startup_trace_from_stages("power_on", stages))
    finally:
        model.stop()
    total_s = (trace[-1].time_ms / 1000.0) if trace else 0.0
    return trace, total_s


def render_chunk(engine: HDDAudioEngine, frames: int) -> FloatArray:
    return engine.render_chunk(frames)


def write_wav(path: Path, samples: FloatArray, sample_rate: int) -> None:
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def normalize_demo_audio(samples: FloatArray, *, target_peak: float = 0.92) -> FloatArray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 1e-9:
        return samples
    scale = target_peak / peak
    return np.clip(samples * scale, -0.995, 0.995)


def mirror_demo_sample_to_docs(path: Path) -> None:
    DOCS_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, DOCS_AUDIO_DIR / path.name)


def render_scenario(
    name: str,
    duration_s: float,
    update_func: ScenarioUpdater,
    seed: int = 7,
    drive_profile: str | DriveProfile | None = None,
    acoustic_profile: str | AcousticProfile | None = None,
    normalize_peak: float | None = None,
    force_silence_prefix_s: float = 0.0,
) -> Path:
    clock = ScriptClock()
    engine = HDDAudioEngine(
        sample_rate=44100,
        seed=seed,
        drive_profile=drive_profile,
        acoustic_profile=acoustic_profile,
        deps=RuntimeDeps(clock=clock, sleeper=NoOpSleeper()),
    )
    total_frames = int(duration_s * engine.fs)
    rendered: list[FloatArray] = []
    emitted_flags: set[str] = set()

    while total_frames > 0:
        frames = min(engine.chunk_size, total_frames)
        chunk_index = len(rendered)
        current_time = (chunk_index * engine.chunk_size) / engine.fs
        clock.current_time = current_time
        update_func(engine, current_time, emitted_flags)
        rendered.append(render_chunk(engine, frames))
        total_frames -= frames

    output_path = SAMPLES_DIR / f"{name}.wav"
    samples = np.concatenate(rendered) if rendered else np.zeros(0, dtype=np.float64)
    if normalize_peak is not None:
        samples = normalize_demo_audio(samples, target_peak=normalize_peak)
    if force_silence_prefix_s > 0.0 and samples.size:
        silence_frames = min(len(samples), int(force_silence_prefix_s * engine.fs))
        samples[:silence_frames] = 0.0
    write_wav(output_path, samples, engine.fs)
    return output_path


def startup_only_duration(
    drive_profile: str | DriveProfile | None = None,
    *,
    silence_lead_s: float = 0.85,
    steady_hold_s: float = 1.75,
) -> float:
    return silence_lead_s + _load_power_on_trace(drive_profile)[1] + steady_hold_s


def update_startup_only(engine: HDDAudioEngine, t: float, emitted_flags: set[str]) -> None:
    startup_delay_s = 0.85
    if t < startup_delay_s:
        return
    if "startup-command" in emitted_flags:
        return

    emitted_flags.add("startup-command")
    target_rpm = float(engine.synthesizer.drive_profile.rpm)
    engine.publish_event(
        HDDAudioEvent(
            rpm=0.0,
            emitted_at=engine.clock.now(),
            target_rpm=target_rpm,
            queue_depth=1,
            op_kind="background",
            is_sequential=False,
            is_flush=False,
            is_spinup=True,
            power_state="starting",
            heads_loaded=False,
            servo_mode="idle",
            track_delta=0.0,
            transfer_activity=0.0,
            motion_duration_ms=0.0,
            settle_duration_ms=0.0,
        )
    )


@lru_cache(maxsize=12)
def _power_demo(profile: DriveProfile, wake: bool) -> tuple[HDDAudioEvent, ...]:
    """Replay power observations through the same firmware as the mounted volume."""
    clock = ScriptClock()
    recorder = StorageEventRecorder()
    blocks = 2_621_440
    model = HDDLatencyModel(
        addressable_blocks=blocks, latency_scale=0, drive_profile=profile,
        event_sink=recorder, automatic_maintenance=False, enable_retry_recovery=False,
        start_ready=wake, deps=RuntimeDeps(clock=clock),
    )

    def replay(kind: str, points: list[StartupTracePoint], start: float, duration: float) -> None:
        previous = 0.0
        for point in points:
            clock.current_time = start + duration * point.time_ms / points[-1].time_ms
            model.apply_power_sample(kind, point, point.time_ms - previous)
            previous = point.time_ms

    try:
        if wake:
            recorder.publish_event(HDDAudioEvent(
                profile.rpm, 0, target_track=0.0, heads_loaded=True, power_state="active",
            ))
            stages = model._build_spindown_sequence_locked()
            replay("spindown", model._build_spindown_trace_from_stages(stages), 1.0, 2.0)
        origin = "standby" if wake else "power_on"
        stages = model._build_startup_sequence(origin)
        startup = model._build_startup_trace_from_stages(origin, stages)
        start = 3.8 if wake else 0.85
        duration = 1.6 if wake else startup[-1].time_ms / 1000
        replay("startup", startup, start, duration)
        ready = start + duration
        model.power_state = "active"
        model.ready_event.set()
        rng = random.Random(19 if wake else 7)
        for index in range(10 if wake else 20):
            clock.current_time = ready + 0.05 + index * (0.115 if wake else 0.09)
            lba = rng.randrange(blocks) if index % 3 == 0 else rng.randrange(blocks // 16)
            stats = model.submit_physical_access(lba, 4096, False, op_kind="metadata")
            model.position_updated_at = clock.now() + stats.total_ms / 1000
        if not wake:
            # Shorten just the user's wait before the idle unload timer.
            clock.current_time = ready + 3.6
            model.unload_after_s = 1.5
            model._background_power_step()
        return tuple(recorder.snapshot())
    finally:
        model.stop()


def _publish_power_block(engine: HDDAudioEngine, t: float, *, wake: bool) -> None:
    if engine.time_origin is None:
        engine.time_origin = 0.0
    events = _power_demo(engine.synthesizer.drive_profile, wake)
    # Use integer frame boundaries to avoid skipped or duplicated observations.
    frame = round(t * engine.fs)
    first = bisect_left(events, frame, key=lambda event: round(event.emitted_at * engine.fs))
    for index in range(first, len(events)):
        event = events[index]
        if round(event.emitted_at * engine.fs) >= frame + engine.chunk_size:
            break
        engine.publish_event(event)


def update_spinup_idle(engine: HDDAudioEngine, t: float, emitted_flags: set[str]) -> None:
    _publish_power_block(engine, t, wake=False)


def update_sequential_read(engine: HDDAudioEngine, t: float, emitted_flags: set[str]) -> None:
    target_rpm = float(engine.synthesizer.drive_profile.rpm)
    seek = False
    seek_dist = 0

    if "initial-seek" not in emitted_flags:
        emitted_flags.add("initial-seek")
        seek = True
        seek_dist = 220
    elif abs((t % 1.0) - 0.0) < 0.03 and f"boundary-{int(t)}" not in emitted_flags:
        emitted_flags.add(f"boundary-{int(t)}")
        seek = True
        seek_dist = 6

    engine.emit_telemetry(
        target_rpm,
        seek_trigger=seek,
        seek_dist=seek_dist,
        is_seq=True,
        queue_depth=2,
        op_kind="data",
    )


def update_random_flush(engine: HDDAudioEngine, t: float, emitted_flags: set[str]) -> None:
    target_rpm = float(engine.synthesizer.drive_profile.rpm)
    step = int(t * 12)
    should_seek = False
    seek_dist = 0
    op_kind = "data"
    is_flush = False
    queue_depth = 4 + (step % 5)

    event_key = f"event-{step}"
    if event_key not in emitted_flags:
        emitted_flags.add(event_key)
        should_seek = True

        if step % 7 == 0:
            op_kind = "flush"
            is_flush = True
            seek_dist = 260
        elif step % 3 == 0:
            op_kind = "journal"
            seek_dist = 80
        else:
            op_kind = "data"
            seek_dist = 40 + ((step * 53) % 700)

    engine.emit_telemetry(
        target_rpm,
        seek_trigger=should_seek,
        seek_dist=seek_dist,
        queue_depth=queue_depth,
        op_kind=op_kind,
        is_flush=is_flush,
    )


def update_copy_heavy(engine: HDDAudioEngine, t: float, emitted_flags: set[str]) -> None:
    target_rpm = float(engine.synthesizer.drive_profile.rpm)
    step = int(t * 10)
    event_key = f"copy-{step}"
    if event_key in emitted_flags:
        return
    emitted_flags.add(event_key)
    seek_dist = 28 + ((step * 71) % 240)
    op_kind = "writeback" if step % 2 else "data"
    queue_depth = 3 + (step % 4)
    engine.emit_telemetry(
        target_rpm,
        seek_trigger=True,
        seek_dist=seek_dist,
        queue_depth=queue_depth,
        op_kind=op_kind,
        is_seq=(step % 3 == 0),
    )


def update_idle_to_standby_wake(engine: HDDAudioEngine, t: float, emitted_flags: set[str]) -> None:
    _publish_power_block(engine, t, wake=True)


def update_metadata_storm(engine: HDDAudioEngine, t: float, emitted_flags: set[str]) -> None:
    if "storm" in emitted_flags:
        return
    emitted_flags.add("storm")
    # Script directory locality and pauses, then let the same physical model
    # as WebDAV determine seek direction, braking time and rotational waits.
    # Scheduling the whole sequence avoids quantizing requests to audio blocks.
    clock = ScriptClock(t)
    rng = random.Random(23)
    blocks = 2_621_440
    model = HDDLatencyModel(
        addressable_blocks=blocks, latency_scale=0, drive_profile=engine.synthesizer.drive_profile,
        event_sink=engine, automatic_maintenance=False, enable_retry_recovery=False,
        deps=RuntimeDeps(clock=clock),
    )
    try:
        while clock.current_time < 5.8:
            directory = rng.randrange(blocks // 10, blocks * 9 // 10)
            requests = [("journal", rng.randrange(8000))]
            for _ in range(rng.randint(3, 10)):
                requests.append(("metadata", directory + rng.randrange(-48000, 48000)))
            requests.append(("flush", rng.randrange(8000)))
            for kind, lba in requests:
                # A journal commit is a real sector write with FUA. An empty
                # cache flush on its own would cause no mechanical activity.
                commit = kind == "flush"
                stats = model.submit_physical_access(
                    lba, 4096, True, op_kind="journal" if commit else kind, force_unit_access=commit,
                )
                # With sleeps disabled the script owns the completion clock.
                clock.current_time += stats.total_ms / 1000
                model.position_updated_at = clock.current_time
                if clock.current_time >= 5.8:
                    return
            clock.current_time += rng.uniform(0.025, 0.19)
    finally:
        model.stop()


EXTRA_SCENARIOS: tuple[tuple[str, float, ScenarioUpdater, int], ...] = (
    ("copy-heavy-writeback", 6.0, update_copy_heavy, 17),
    ("idle-standby-wake", 7.0, update_idle_to_standby_wake, 19),
    ("metadata-storm", 6.0, update_metadata_storm, 23),
)


def generate_readme_demo_samples() -> list[Path]:
    random.seed(7)
    np.random.seed(7)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        render_scenario(
            "spinup-idle-park",
            _load_power_on_trace()[1] + 5.25,
            update_spinup_idle,
            seed=7,
            acoustic_profile="drive_on_desk",
            normalize_peak=0.92,
            force_silence_prefix_s=0.85,
        ),
        render_scenario(
            "idle-standby-wake",
            7.0,
            update_idle_to_standby_wake,
            seed=19,
            acoustic_profile="drive_on_desk",
            normalize_peak=0.92,
        ),
        render_scenario(
            "metadata-storm",
            6.0,
            update_metadata_storm,
            seed=23,
            acoustic_profile="bare_drive_lab",
            normalize_peak=0.92,
        ),
    ]
    for output in outputs:
        mirror_demo_sample_to_docs(output)
    return outputs


def generate_extended_scenario_samples() -> list[Path]:
    random.seed(7)
    np.random.seed(7)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    return [
        render_scenario(name, duration_s, update_func, seed=seed)
        for name, duration_s, update_func, seed in EXTRA_SCENARIOS
    ]


def main() -> None:
    outputs = generate_readme_demo_samples()

    for output in outputs:
        print(f"generated {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
