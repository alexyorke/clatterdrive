from __future__ import annotations

import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from clatterdrive.audio.engine import HDDAudioEngine, HDDAudioSynthesizer
from clatterdrive.hdd import HDDLatencyModel
from clatterdrive.hdd.core import CacheSpan
from clatterdrive.runtime.deps import RuntimeDeps
from clatterdrive.storage_events import StorageEvent, StorageEventRecorder
from tools.generate_audio_samples import ScriptClock, update_metadata_storm


@pytest.mark.parametrize("rate", [22050, 44100, 48000])
@pytest.mark.parametrize("stroke", [-0.6, 0.6, 0.001])
def test_seek_reaches_target_and_brakes_before_transfer(rate: int, stroke: float) -> None:
    synth = HDDAudioSynthesizer(sample_rate=rate)
    origin = 0.5 - stroke / 2
    target = origin + stroke
    event = StorageEvent(
        7200, 0, servo_mode="seek", target_track=target, track_delta=stroke,
        motion_duration_ms=8, settle_duration_ms=3, transfer_delay_ms=11, transfer_ms=2,
    )
    trace = synth.render_diagnostic_chunk(rate // 50, [(event, 0)])
    finish = int(np.ceil(rate * 0.008))
    assert trace.actuator_pos[finish - 1] == pytest.approx(target)
    assert np.all(np.diff(trace.actuator_pos) * stroke >= -1e-12)
    assert np.allclose(trace.actuator_pos[finish:], target)
    assert trace.actuator_torque[0] * stroke > 0
    assert trace.actuator_torque[finish - 2] * stroke < 0
    assert not np.any(trace.actuator_torque[finish:])
    assert not np.any(trace.contact_force)


def test_same_cylinder_head_switch_is_a_fine_correction() -> None:
    trace = HDDAudioSynthesizer().render_diagnostic_chunk(500, [(StorageEvent(
        7200, 0, servo_mode="seek", target_track=0.42, motion_duration_ms=0.8,
    ), 0)])
    assert np.allclose(trace.actuator_pos, 0.42)
    assert np.max(np.abs(trace.wedge_force)) > 0.001
    assert np.count_nonzero(trace.contact_force) == 0


def test_metadata_demo_uses_bidirectional_nonoverlapping_physical_seeks() -> None:
    recorder = StorageEventRecorder()
    engine = HDDAudioEngine(event_trace_sink=recorder)
    emitted: set[str] = set()
    for index in range(260):
        update_metadata_storm(engine, index * engine.chunk_size / engine.fs, emitted)
    events = recorder.snapshot()
    assert all(event.target_track is not None for event in events)
    assert any(event.track_delta > 0 for event in events)
    assert any(event.track_delta < 0 for event in events)
    spacing = np.diff([event.emitted_at for event in events])
    busy = [(event.transfer_delay_ms + event.transfer_ms) / 1000 for event in events[:-1]]
    assert np.all(spacing + 1e-9 >= busy)
    assert spacing.min() < 0.015 and spacing.max() > 0.1


def test_fast_short_seek_rings_above_the_same_idle_bed() -> None:
    idle = StorageEvent(7200, 0, target_track=0.5, heads_loaded=True)
    seek = replace(
        idle, servo_mode="seek", target_track=0.501, track_delta=0.001,
        motion_duration_ms=0.7, settle_duration_ms=0.35,
    )
    quiet = HDDAudioSynthesizer(seed=8).render_chunk(4096, [(idle, 0)])
    moving = HDDAudioSynthesizer(seed=8).render_chunk(4096, [(seek, 0)])
    reaction = moving - quiet
    assert np.max(np.abs(reaction[:441])) > 2 * np.max(np.abs(quiet[:441]))
    assert np.std(reaction[-441:]) < 0.05 * np.std(reaction[:441])


def test_transition_observations_preserve_park_and_load() -> None:
    synth = HDDAudioSynthesizer()
    synth.apply_event(StorageEvent(7200, 0, power_state="active", heads_loaded=True))
    sample = StorageEvent(
        7200, 0.01, target_rpm=0, rpm_sampled=True, power_state="spinning_down", heads_loaded=False,
    )
    events = [(replace(sample, servo_mode="park"), 0)]
    events.extend((replace(sample, emitted_at=0.01 + i / 44100), i) for i in range(220, 1761, 220))
    events.append((replace(sample, rpm=0, emitted_at=0.06), 2205))
    trace = synth.render_diagnostic_chunk(4410, events)
    assert np.max(np.abs(trace.contact_force[1400:1800])) > 0.01
    assert synth.state.plant.actuator_pos == pytest.approx(0.04)
    assert synth.state.supervisor.load_state == "parked"
    assert synth.actual_rpm == 0
    assert not np.any(trace.spindle_tone[-1000:])

    start = replace(sample, rpm=7120, emitted_at=0.2, target_rpm=7200, power_state="starting", is_spinup=True)
    load = replace(start, heads_loaded=True, emitted_at=0.22)
    trace = synth.render_diagnostic_chunk(2000, [(start, 0), (load, 882), (replace(load, emitted_at=0.23), 1323)])
    assert synth.actual_rpm == pytest.approx(7120)
    assert synth.state.supervisor.heads_loaded
    assert np.max(np.abs(trace.contact_force[882:930])) > 0.01
    assert abs(trace.contact_force[1323]) < 0.01


def test_batched_power_cycle_matches_diagnostic_path_across_irregular_chunks() -> None:
    fast = HDDAudioSynthesizer(seed=45)
    reference = HDDAudioSynthesizer(seed=45)
    ramp = StorageEvent(0, 0, target_rpm=7200, is_spinup=True, rpm_sampled=True, heads_loaded=False)
    events = [
        (ramp, 0),
        (replace(ramp, emitted_at=0.005, rpm=3600), 220),
        (replace(ramp, emitted_at=0.01, rpm=7200), 441),
        (replace(ramp, emitted_at=0.02, rpm=7200, heads_loaded=True), 882),
        (StorageEvent(7200, 0.03, heads_loaded=False, servo_mode="park"), 1323),
    ]
    expected = reference.render_diagnostic_chunk(4410, events).output
    actual = np.concatenate([fast.render_chunk(111, events), fast.render_chunk(2012), fast.render_chunk(2287)])
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("diagnostics", [False, True])
def test_empty_render_keeps_telemetry_and_silent_prefix_does_not_shift_events(diagnostics: bool) -> None:
    engine = HDDAudioEngine()
    engine.render_chunk(2048)
    engine.publish_event(StorageEvent(0, 10))
    engine.publish_event(StorageEvent(7200, 10 + 200 / engine.fs))
    render = engine.render_chunk_with_diagnostics if diagnostics else engine.render_chunk
    render(0)
    assert engine.events.pending_count() == 2
    trace = engine.render_chunk_with_diagnostics(400)[1]
    assert not np.any(trace.actual_rpm[:200])
    assert np.allclose(trace.actual_rpm[200:], 7200)


def test_prebuffer_does_not_coalesce_close_events() -> None:
    clock = ScriptClock(5.0)
    engine = HDDAudioEngine(deps=RuntimeDeps(clock=clock))
    engine.render_chunk(4 * engine.chunk_size)
    engine._anchor_producer_clock()
    engine.publish_event(StorageEvent(5400, 5.0 - 800 / engine.fs))
    engine.publish_event(StorageEvent(7200, 5.0 - 200 / engine.fs))
    trace = engine.render_chunk_with_diagnostics(engine.chunk_size)[1]
    assert np.allclose(trace.actual_rpm[:224], 0)
    assert np.allclose(trace.actual_rpm[224:824], 5400)
    assert np.allclose(trace.actual_rpm[824:], 7200)


def test_apply_event_honors_frame_offset_across_profile_and_render_changes() -> None:
    synth = HDDAudioSynthesizer()
    synth.apply_event(StorageEvent(7200, 0), start_frame=512)
    assert not np.any(synth.render_chunk(256))
    synth.configure_profiles(acoustic_profile="drive_on_desk")
    assert not np.any(synth.render_diagnostic_chunk(256).actual_rpm)
    assert synth.render_diagnostic_chunk(1).actual_rpm[0] == pytest.approx(7200)
    assert not synth.pending_impulses


def test_disconnect_finalizes_tee_and_does_not_replay_stale_events(tmp_path: Path) -> None:
    class Disconnected:
        def stop(self) -> None:
            raise OSError("disconnected")

        def close(self) -> None:
            pass

    path = tmp_path / "capture.wav"
    engine = HDDAudioEngine(tee_path=str(path))
    engine.stream = Disconnected()
    engine.synthesizer.apply_event(StorageEvent(7200, 0), start_frame=128)
    engine.render_chunk(64)
    engine.publish_event(StorageEvent(7200, 1))
    with pytest.raises(OSError, match="disconnected"):
        engine.stop()
    assert engine.tee_recorder is None
    with wave.open(str(path)) as recording:
        assert recording.getnframes() == 64
    assert not np.any(engine.render_chunk(512))


def test_cache_combines_adjacent_and_overlapping_spans_but_stops_at_a_hole() -> None:
    recorder = StorageEventRecorder()
    model = HDDLatencyModel(addressable_blocks=100000, latency_scale=0, event_sink=recorder)
    try:
        expiry = model.clock.now() + 5
        model.read_cache.extend(CacheSpan(a, b, expiry) for a, b in [(105, 105), (102, 104), (100, 102), (107, 109)])
        assert model.submit_physical_access(100, 6 * model.block_bytes, False).cache_hit
        assert recorder.snapshot() == []
        requested = 6 * model.block_bytes + 17
        stats = model.submit_physical_access(100, requested, False)
        assert stats.partial_hit and stats.size_bytes == requested and stats.block_count == 7
        [event] = recorder.snapshot()
        assert event.block_count == 1 and event.size_bytes == 17
    finally:
        model.stop()


def test_background_scan_reports_inward_seek_and_physical_transfer() -> None:
    recorder = StorageEventRecorder()
    model = HDDLatencyModel(
        addressable_blocks=100000, latency_scale=0, event_sink=recorder,
        unload_after_s=10, enable_background_scan=True,
    )
    try:
        model.submit_physical_access(90000, 4096, False)
        recorder.clear()
        now = model.clock.now()
        model._background_scan_step(now + 7)
        [scan] = recorder.snapshot()
        assert scan.track_delta < 0 and scan.target_track == 0
        assert scan.transfer_ms > 0 and scan.is_sequential
        assert scan.transfer_delay_ms >= scan.motion_duration_ms + scan.settle_duration_ms
        assert scan.size_bytes == scan.block_count * model.block_bytes
        assert model.position_updated_at == model.background_busy_until
    finally:
        model.stop()
