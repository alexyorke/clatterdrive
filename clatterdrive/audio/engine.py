from __future__ import annotations

import json
import threading
import wave
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

from .core import (
    AudioDiagnosticTrace,
    AudioModeBank,
    AudioRenderState,
    ScheduledEvent,
    apply_event as apply_audio_event,
    build_mode_bank,
    concatenate_diagnostic_traces,
    initialize_render_state,
    reinitialize_mode_state,
    render_diagnostic_chunk as render_audio_diagnostic_chunk,
    render_chunk as render_audio_chunk,
)
from .workload import expand_workload_event
from ..profiles import (
    AcousticProfile,
    DriveProfile,
    resolve_selected_profiles,
    resolve_selected_profiles_from_env,
)
from ..runtime.deps import RuntimeDeps
from ..storage_events import StorageEvent, StorageEventBus, StorageEventSink


FloatArray = npt.NDArray[np.float64]
HDDAudioEvent = StorageEvent
HDDAudioEventBus = StorageEventBus


def _parse_audio_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    candidate = value.strip()
    if not candidate:
        return None
    if candidate.isdigit():
        return int(candidate)
    return candidate


class _WaveTeeRecorder:
    """Incrementally records the rendered output stream to a mono WAV file."""

    def __init__(self, path: str, sample_rate: int) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("wb")
        self._writer = wave.open(self._file, "wb")  # noqa: SIM115
        self._writer.setnchannels(1)
        self._writer.setsampwidth(2)
        self._writer.setframerate(sample_rate)

    def write_chunk(self, chunk: FloatArray) -> None:
        pcm = np.clip(chunk * 32767.0, -32768.0, 32767.0).astype(np.int16)
        self._writer.writeframes(pcm.tobytes())

    def close(self) -> None:
        try:
            self._writer.close()
        finally:
            self._file.close()


class HDDAudioSynthesizer:
    """
    Thin shell over the pure audio core.

    The shell owns only RNG selection and the current render state. Profile
    derivation, event application, and chunk rendering all live in `audio_core`.
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        seed: int | None = None,
        drive_profile: str | DriveProfile | None = None,
        acoustic_profile: str | AcousticProfile | None = None,
        deps: RuntimeDeps | None = None,
    ) -> None:
        self.deps = deps or RuntimeDeps()
        self.fs = sample_rate
        self.seed = 0 if seed is None else int(seed) & 0xFFFFFFFFFFFFFFFF
        self.drive_profile: DriveProfile
        self.acoustic_profile: AcousticProfile
        self.mode_bank: AudioModeBank
        self.state: AudioRenderState

        resolved_drive, resolved_acoustic = resolve_selected_profiles(drive_profile, acoustic_profile)
        self.drive_profile = resolved_drive
        self.acoustic_profile = resolved_acoustic
        self.mode_bank = build_mode_bank(self.drive_profile, self.fs, self.acoustic_profile)
        self.state = initialize_render_state(self.fs, self.mode_bank, self.acoustic_profile)

    @property
    def rpm(self) -> float:
        return self.state.target_rpm

    @property
    def actual_rpm(self) -> float:
        return self.state.spindle_omega * 60.0 / (2.0 * np.pi)

    @property
    def pending_impulses(self) -> tuple[ScheduledEvent, ...]:
        return tuple(self.state.deferred_events)

    def configure_profiles(
        self,
        drive_profile: str | DriveProfile | None = None,
        acoustic_profile: str | AcousticProfile | None = None,
    ) -> None:
        resolved_drive, resolved_acoustic = resolve_selected_profiles(drive_profile, acoustic_profile)
        self.drive_profile = resolved_drive
        self.acoustic_profile = resolved_acoustic
        self.mode_bank = build_mode_bank(self.drive_profile, self.fs, self.acoustic_profile)
        self.state = reinitialize_mode_state(self.state, self.mode_bank, self.acoustic_profile)

    def apply_event(self, event: HDDAudioEvent, start_frame: int = 0) -> None:
        self.state = apply_audio_event(
            self.state,
            event,
            self.mode_bank,
            self.drive_profile,
            start_frame=start_frame,
        )

    def _noise_block(self, start_frame: int, frames: int, *, salt: int) -> FloatArray:
        if frames <= 0:
            return np.zeros(0, dtype=np.float64)
        mask = (1 << 64) - 1
        positions = np.arange(start_frame, start_frame + frames, dtype=np.uint64)
        seed_offset = (0x9E3779B97F4A7C15 * max(1, salt)) & mask
        state = positions + np.uint64(self.seed) + np.uint64(seed_offset)
        values = np.zeros(frames, dtype=np.float64)
        for factor in (0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93):
            mixed = state + np.uint64(factor)
            mixed ^= mixed >> np.uint64(30)
            mixed *= np.uint64(0xBF58476D1CE4E5B9)
            mixed ^= mixed >> np.uint64(27)
            mixed *= np.uint64(0x94D049BB133111EB)
            mixed ^= mixed >> np.uint64(31)
            values += ((mixed >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))) * 2.0 - 1.0
        return values / 3.0

    def render_chunk(
        self,
        frames: int,
        scheduled_events: Sequence[ScheduledEvent] = (),
    ) -> FloatArray:
        frame_origin = self.state.sample_clock
        bearing_noise = self._noise_block(frame_origin, frames, salt=17)
        windage_noise = self._noise_block(frame_origin, frames, salt=29)
        self.state, chunk = render_audio_chunk(
            self.state,
            self.mode_bank,
            self.drive_profile,
            self.acoustic_profile,
            frames,
            scheduled_events=list(scheduled_events),
            bearing_noise_raw=bearing_noise,
            windage_noise_raw=windage_noise,
        )
        return chunk

    def render_diagnostic_chunk(
        self,
        frames: int,
        scheduled_events: Sequence[ScheduledEvent] = (),
    ) -> AudioDiagnosticTrace:
        frame_origin = self.state.sample_clock
        bearing_noise = self._noise_block(frame_origin, frames, salt=17)
        windage_noise = self._noise_block(frame_origin, frames, salt=29)
        self.state, _chunk, diagnostics = render_audio_diagnostic_chunk(
            self.state,
            self.mode_bank,
            self.drive_profile,
            self.acoustic_profile,
            frames,
            scheduled_events=list(scheduled_events),
            bearing_noise_raw=bearing_noise,
            windage_noise_raw=windage_noise,
        )
        return diagnostics


class HDDAudioEngine:
    """
    Realtime HDD audio engine.

    The HDD model emits control events into an event bus. The synthesizer drains
    and renders them in realtime. This keeps event production separate from the
    actual sound synthesis/output device path.
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        seed: int | None = None,
        max_pending_events: int = 2048,
        drive_profile: str | DriveProfile | None = None,
        acoustic_profile: str | AcousticProfile | None = None,
        tee_path: str | None = None,
        event_trace_sink: StorageEventSink | None = None,
        deps: RuntimeDeps | None = None,
    ) -> None:
        self.deps = deps or RuntimeDeps()
        self.clock = self.deps.clock
        self.env = self.deps.env
        self.fs = sample_rate
        self.chunk_size = 1024
        self.events = StorageEventBus(max_pending=max_pending_events)
        self.synthesizer = HDDAudioSynthesizer(
            sample_rate=sample_rate,
            seed=seed,
            drive_profile=drive_profile,
            acoustic_profile=acoustic_profile,
            deps=self.deps,
        )
        self.stream: Any | None = None
        self.render_lock = threading.Lock()
        self.last_render_at: float | None = None
        self.time_origin: float | None = None
        self.render_frame_cursor = 0
        self.output_enabled = True
        self.tee_path: str | None = tee_path
        self.tee_recorder: _WaveTeeRecorder | None = None
        self._headless_stop_event = threading.Event()
        self._headless_render_thread: threading.Thread | None = None
        self._live_stop_event = threading.Event()
        self._live_render_thread: threading.Thread | None = None
        self._live_chunks: deque[FloatArray] = deque()
        self._live_current = np.zeros(0, dtype=np.float64)
        self._live_offset = 0
        self._live_underruns = 0
        self._device_underflows = 0
        self._live_render_error: Exception | None = None
        self.event_trace_sink = event_trace_sink
        self._audio_lag_samples_ms: deque[float] = deque(maxlen=1024)
        self._max_scheduled_events_per_chunk = max(256, max_pending_events * 4)
        self._dropped_expanded_events = 0
        self.configure_tee(tee_path)

    def configure_tee(self, tee_path: str | None) -> None:
        with self.render_lock:
            self._configure_tee_locked(tee_path)

    def _configure_tee_locked(self, tee_path: str | None) -> None:
        normalized = None
        if tee_path is not None:
            candidate = tee_path.strip()
            if candidate:
                normalized = candidate
        if normalized == self.tee_path and ((normalized is None) == (self.tee_recorder is None)):
            return
        if self.tee_recorder is not None:
            self.tee_recorder.close()
            self.tee_recorder = None
        self.tee_path = normalized
        if normalized is not None:
            self.tee_recorder = _WaveTeeRecorder(normalized, self.fs)

    def emit_telemetry(
        self,
        rpm: float,
        seek_trigger: bool = False,
        seek_dist: float = 0,
        is_seq: bool = False,
        is_park: bool = False,
        is_cal: bool = False,
        queue_depth: int = 1,
        op_kind: str = "data",
        is_flush: bool = False,
        is_spinup: bool = False,
    ) -> None:
        servo_mode = "track" if is_seq else None
        if is_park:
            servo_mode = "park"
        elif seek_trigger:
            servo_mode = "seek"
        elif is_cal:
            servo_mode = "calibration"

        self.publish_event(
            HDDAudioEvent(
                rpm=rpm,
                emitted_at=self.clock.now(),
                target_rpm=rpm,
                queue_depth=queue_depth,
                op_kind=op_kind,
                is_sequential=is_seq,
                is_flush=is_flush,
                is_spinup=is_spinup,
                power_state="active" if rpm > 0.0 else "standby",
                heads_loaded=rpm > 0.0 and not is_park and not is_spinup,
                servo_mode=servo_mode,
                track_delta=min(max(seek_dist / 1200.0, -1.0), 1.0) if seek_trigger else 0.0,
                motion_duration_ms=2.4 if seek_trigger else 0.0,
                settle_duration_ms=1.5 if (seek_trigger or is_cal or is_park) else 0.0,
                transfer_activity=(
                    0.86 if is_flush else 0.70 if op_kind == "writeback" else 0.62 if op_kind == "data" else 0.44
                )
                * (1.10 if is_seq else 1.0)
                * (1.0 + 0.05 * max(queue_depth - 1, 0)),
                seek_distance=seek_dist,
            )
        )

    def publish_event(self, event: HDDAudioEvent) -> None:
        self.events.publish(event)
        if self.event_trace_sink is not None:
            self.event_trace_sink.publish_event(event)

    def _update_telemetry(self, *args: Any, **kwargs: Any) -> None:
        self.emit_telemetry(*args, **kwargs)

    def configure_profiles(
        self,
        drive_profile: str | DriveProfile | None = None,
        acoustic_profile: str | AcousticProfile | None = None,
    ) -> None:
        with self.render_lock:
            self.synthesizer.configure_profiles(drive_profile=drive_profile, acoustic_profile=acoustic_profile)

    def _schedule_events_for_chunk(self, frames: int) -> list[ScheduledEvent]:
        if not frames:
            return []
        events = self.events.drain()
        if not events:
            return []

        if self.time_origin is None:
            self.time_origin = min(event.emitted_at for event in events) - self.render_frame_cursor / self.fs

        scheduled: list[ScheduledEvent] = []
        for event in events:
            expanded_events = expand_workload_event(event, self.fs)
            remaining_capacity = self._max_scheduled_events_per_chunk - len(scheduled)
            if remaining_capacity <= 0:
                self._dropped_expanded_events += len(expanded_events)
                continue
            if len(expanded_events) > remaining_capacity:
                self._dropped_expanded_events += len(expanded_events) - remaining_capacity
                expanded_events = expanded_events[:remaining_capacity]

            for expanded_event, _relative_frame in expanded_events:
                absolute_frame = round((expanded_event.emitted_at - self.time_origin) * self.fs)
                frame_offset = max(0, absolute_frame - self.render_frame_cursor)
                scheduled.append((expanded_event, frame_offset))
                audio_cursor_time = self.time_origin + (self.render_frame_cursor / self.fs)
                lag_ms = max(0.0, (audio_cursor_time - expanded_event.emitted_at) * 1000.0)
                self._audio_lag_samples_ms.append(lag_ms)
        scheduled.sort(key=lambda item: item[1])
        return scheduled

    def audio_lag_snapshot(self) -> dict[str, float | int]:
        samples = sorted(self._audio_lag_samples_ms.copy())
        if not samples:
            return {
                "event_count": 0,
                "p95_lag_ms": 0.0,
                "max_lag_ms": 0.0,
                "pending_events": self.events.pending_count(),
                "dropped_events": self.events.dropped_count() + self._dropped_expanded_events,
            }
        p95_index = min(len(samples) - 1, round((len(samples) - 1) * 0.95))
        return {
            "event_count": len(samples),
            "p95_lag_ms": float(samples[p95_index]),
            "max_lag_ms": float(samples[-1]),
            "pending_events": self.events.pending_count(),
            "dropped_events": self.events.dropped_count() + self._dropped_expanded_events,
        }

    def render_chunk(self, frames: int) -> FloatArray:
        if frames < 0:
            raise ValueError("frames must be nonnegative")
        with self.render_lock:
            scheduled_events = self._schedule_events_for_chunk(frames)
            chunk = self.synthesizer.render_chunk(frames, scheduled_events=scheduled_events)
            if self.tee_recorder is not None:
                self.tee_recorder.write_chunk(chunk)
            self.render_frame_cursor += frames
            self.last_render_at = self.clock.now()
            return chunk

    def render_chunk_with_diagnostics(self, frames: int) -> tuple[FloatArray, AudioDiagnosticTrace]:
        if frames < 0:
            raise ValueError("frames must be nonnegative")
        with self.render_lock:
            scheduled_events = self._schedule_events_for_chunk(frames)
            diagnostics = self.synthesizer.render_diagnostic_chunk(frames, scheduled_events=scheduled_events)
            if self.tee_recorder is not None:
                self.tee_recorder.write_chunk(diagnostics.output)
            self.render_frame_cursor += frames
            self.last_render_at = self.clock.now()
            return diagnostics.output, diagnostics

    def render_diagnostics(
        self,
        total_frames: int,
        *,
        chunk_size: int | None = None,
    ) -> AudioDiagnosticTrace:
        with self.render_lock:
            frames_remaining = max(0, total_frames)
            frames_per_chunk = max(1, chunk_size or self.chunk_size)
            diagnostics: list[AudioDiagnosticTrace] = []
            while frames_remaining > 0:
                frames = min(frames_remaining, frames_per_chunk)
                scheduled_events = self._schedule_events_for_chunk(frames)
                diagnostics.append(
                    self.synthesizer.render_diagnostic_chunk(
                        frames,
                        scheduled_events=scheduled_events,
                    )
                )
                self.render_frame_cursor += frames
                frames_remaining -= frames

            if self.tee_recorder is not None and diagnostics:
                self.tee_recorder.write_chunk(np.concatenate([trace.output for trace in diagnostics]))
            self.last_render_at = self.clock.now()

        return concatenate_diagnostic_traces(diagnostics)

    def export_diagnostics_json(
        self,
        path: str,
        total_frames: int,
        *,
        chunk_size: int | None = None,
    ) -> AudioDiagnosticTrace:
        diagnostics = self.render_diagnostics(total_frames, chunk_size=chunk_size)
        payload = {
            "sample_rate": self.fs,
        }
        payload.update(
            {
                field_name: getattr(diagnostics, field_name).tolist()
                for field_name in diagnostics.__dataclass_fields__
            }
        )
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return diagnostics

    def _audio_callback(self, outdata: Any, frames: int, _time_info: Any, status: Any) -> None:
        # Only copy already-rendered PCM here. No synthesis, file I/O or waits
        # on the device's deadline-sensitive callback thread.
        if status and status.output_underflow:
            self._device_underflows += 1
        written = 0
        while written < frames:
            if self._live_offset == len(self._live_current):
                try:
                    self._live_current = self._live_chunks.popleft()
                except IndexError:
                    outdata[written:] = 0.0
                    self._live_underruns += 1
                    return
                self._live_offset = 0
            count = min(frames - written, len(self._live_current) - self._live_offset)
            outdata[written:written + count, 0] = self._live_current[self._live_offset:self._live_offset + count]
            self._live_offset += count
            written += count

    def playback_health(self) -> dict[str, int | str | None]:
        return {
            "buffer_underruns": self._live_underruns,
            "device_underflows": self._device_underflows,
            "buffered_chunks": len(self._live_chunks),
            "render_error": str(self._live_render_error) if self._live_render_error else None,
        }

    def _live_render_loop(self) -> None:
        try:
            while not self._live_stop_event.is_set():
                if len(self._live_chunks) >= 4:
                    self._live_stop_event.wait(self.chunk_size / self.fs / 2)
                    continue
                self._live_chunks.append(self.render_chunk(self.chunk_size))
        except Exception as exc:
            self._live_render_error = exc
            self._live_stop_event.set()

    def _start_live_render_loop(self) -> None:
        self._reset_render_clock()
        self._live_stop_event.clear()
        self._live_chunks.clear()
        self._live_current = np.zeros(0, dtype=np.float64)
        self._live_offset = 0
        self._live_underruns = self._device_underflows = 0
        self._live_render_error = None
        # About 93 ms of bounded lookahead at 44.1 kHz, plus device latency.
        for _ in range(4):
            self._live_chunks.append(self.render_chunk(self.chunk_size))
        # The next producer block covers the most recently elapsed interval.
        # Counting the prebuffer as elapsed wall time forces every new event
        # to frame zero, collapsing closely spaced seeks into one command.
        self._anchor_producer_clock()
        self._live_render_thread = threading.Thread(
            target=self._live_render_loop, name="clatterdrive-audio-render", daemon=True,
        )
        self._live_render_thread.start()

    def _stop_live_render_loop(self) -> None:
        self._live_stop_event.set()
        if self._live_render_thread is not None:
            self._live_render_thread.join(timeout=5.0)
            if self._live_render_thread.is_alive():
                raise RuntimeError("Audio renderer did not stop; recorder remains open")
            self._live_render_thread = None

    def _reset_render_clock(self) -> None:
        self.time_origin = self.clock.now()
        self.render_frame_cursor = 0
        self.last_render_at = self.clock.now()

    def _anchor_producer_clock(self) -> None:
        self.time_origin = self.clock.now() - (self.render_frame_cursor + self.chunk_size) / self.fs

    def _headless_render_loop(self) -> None:
        frame_period_s = self.chunk_size / self.fs
        deadline = self.clock.now()
        try:
            while not self._headless_stop_event.is_set():
                self.render_chunk(self.chunk_size)
                deadline += frame_period_s
                self._headless_stop_event.wait(max(0.0, deadline - self.clock.now()))
        except Exception as exc:
            self._live_render_error = exc
            self._headless_stop_event.set()

    def _start_headless_render_loop(self) -> None:
        if self.tee_recorder is None or self._headless_render_thread is not None:
            return
        self._headless_stop_event.clear()
        self._live_render_error = None
        self._reset_render_clock()
        self._anchor_producer_clock()
        self._headless_render_thread = threading.Thread(
            target=self._headless_render_loop,
            name="clatterdrive-audio-tee",
            daemon=True,
        )
        self._headless_render_thread.start()

    def _stop_headless_render_loop(self) -> None:
        if self._headless_render_thread is None:
            return
        self._headless_stop_event.set()
        self._headless_render_thread.join(timeout=2.0)
        if self._headless_render_thread.is_alive():
            raise RuntimeError("headless audio renderer did not stop; recorder remains open")
        self._headless_render_thread = None

    def start(self) -> None:
        if self.stream is not None or self._headless_render_thread is not None:
            return
        resolved_drive, resolved_acoustic = resolve_selected_profiles_from_env(
            self.synthesizer.drive_profile,
            self.synthesizer.acoustic_profile,
            env=self.env,
        )
        self.configure_profiles(
            drive_profile=resolved_drive,
            acoustic_profile=resolved_acoustic,
        )
        self.configure_tee(self.env.get("FAKE_HDD_AUDIO_TEE_PATH", self.tee_path))
        audio_setting = (self.env.get("FAKE_HDD_AUDIO", "live") or "live").strip().lower()
        if audio_setting in {"0", "off", "false", "disabled", "none"}:
            self.output_enabled = False
            self._start_headless_render_loop()
            return
        if sd is None:
            self.output_enabled = False
            self._start_headless_render_loop()
            return
        self.output_enabled = True
        stream_kwargs: dict[str, Any] = {
            "samplerate": self.fs,
            "channels": 1,
            "callback": self._audio_callback,
            "blocksize": self.chunk_size,
        }
        device = _parse_audio_device(self.env.get("FAKE_HDD_AUDIO_DEVICE"))
        if device is not None:
            stream_kwargs["device"] = device
        try:
            stream = sd.OutputStream(**stream_kwargs)
            self._start_live_render_loop()
            stream.start()
        except Exception as exc:
            self.output_enabled = False
            self._stop_live_render_loop()
            stream = locals().get("stream")
            if stream is not None:
                stream.close()
            pulse_server = self.env.get("PULSE_SERVER")
            detail = ""
            if device is not None:
                detail = f" (device={device!r})"
            elif pulse_server:
                detail = f" (PULSE_SERVER={pulse_server!r})"
            raise RuntimeError(
                "live audio output could not be opened"
                f"{detail}; use FAKE_HDD_AUDIO=off for headless runs or set "
                "FAKE_HDD_AUDIO_DEVICE/PULSE_SERVER for container-host audio bridging"
            ) from exc
        self.stream = stream

    def stop(self) -> None:
        self._stop_headless_render_loop()
        try:
            if self.stream is not None:
                try:
                    self.stream.stop()
                finally:
                    try:
                        self.stream.close()
                    finally:
                        self.stream = None
        finally:
            self._stop_live_render_loop()
            with self.render_lock:
                recorder, self.tee_recorder = self.tee_recorder, None
                self.last_render_at = None
                self.time_origin = None
                self.render_frame_cursor = 0
                self.output_enabled = False
                self.events.drain()
                self.synthesizer.state = initialize_render_state(
                    self.fs, self.synthesizer.mode_bank, self.synthesizer.acoustic_profile,
                )
                self._live_chunks.clear()
                if recorder is not None:
                    recorder.close()

_runtime_engine: HDDAudioEngine | None = None


def get_runtime_engine() -> HDDAudioEngine:
    global _runtime_engine
    if _runtime_engine is None:
        _runtime_engine = HDDAudioEngine()
    return _runtime_engine
