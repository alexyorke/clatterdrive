from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from clatterdrive.audio.engine import HDDAudioSynthesizer
from clatterdrive.hdd import HDDLatencyModel
from clatterdrive.hdd.core import simulate_spin_decay, spindle_for
from clatterdrive.hdd.firmware import plan_command, rotation_wait_ms, sector_phase
from clatterdrive.profiles import DRIVE_PROFILES
from clatterdrive.runtime.deps import RuntimeDeps
from clatterdrive.scheduler_core import SchedulerRequest, dispatchable_tags, merge_request
from clatterdrive.servo import VCM, run_servo
from clatterdrive.storage_events import StorageEventRecorder
from tools.firmware_benchmark import benchmark, weighted_power
from tools.generate_audio_samples import ScriptClock, _power_demo


@pytest.mark.parametrize("rpm", [5400, 5900, 7200])
def test_controller_uses_wedge_clock_and_bounded_signed_current(rpm: int) -> None:
    positive = run_servo(0.8, 13, 0.35, rpm, True)
    negative = run_servo(-0.8, 13, 0.35, rpm, True)
    assert positive.tick_s == pytest.approx(60 / (rpm * 256))
    assert positive.duration_ms >= 13.35
    assert positive.locked_samples >= 5
    assert abs(positive.final_error_nm) < 5.27
    assert 0 < positive.copper_loss_j < 0.1
    assert max(map(abs, positive.voltage_v)) <= VCM.supply_v
    assert max(map(abs, positive.current_a)) <= VCM.limit_a + 1e-10
    assert min(positive.current_a) < -0.1 < 0.1 < max(positive.current_a)
    np.testing.assert_allclose(positive.current_a, -np.array(negative.current_a), atol=1e-11)
    energy = np.trapezoid(np.square(positive.current_a) * VCM.resistance_ohm, dx=positive.tick_s)
    assert positive.copper_loss_j == pytest.approx(energy, rel=0.01)


def test_feedback_corrects_plant_mismatch_and_retimes_an_impossible_stroke() -> None:
    motor = replace(VCM, inertia_kg_m2=VCM.inertia_kg_m2 * 1.02, limit_a=0.75)
    actual = run_servo(0.9, 3, 0, 7200, True, motor=motor)
    assert actual.duration_ms > 10
    assert abs(actual.final_error_nm) < 5.27
    assert actual.position[-1] == pytest.approx(0.9, abs=3e-7)
    assert max(map(abs, actual.current_a)) <= 0.75 + 1e-10


def test_ironwolf_spindle_energy_and_final_braking() -> None:
    model = HDDLatencyModel(500000, drive_profile="seagate_ironwolf_pro_16tb", automatic_maintenance=False)
    try:
        rotor = spindle_for(model.drive_profile)
        omega = math.tau * 120
        assert 110 < 0.5 * rotor.inertia_kg_m2 * omega**2 < 125
        assert 0 < rotor.loss_w(omega) < 6.19
        assert rotor.loss_w(0.0) == 0
        speeds = simulate_spin_decay(model.core_config, 1200, 0, 932, 10)
        assert speeds[-1] == 0
        assert all(a > b for a, b in pairwise(speeds))
    finally:
        model.stop()


@pytest.mark.parametrize("profile", DRIVE_PROFILES)
def test_whole_track_timing_and_skew_allow_continuous_crossings(profile: str) -> None:
    model = HDDLatencyModel(64 * 1024**2, drive_profile=profile, automatic_maintenance=False)
    try:
        n = model.blocks_per_track_outer
        config = model.core_config
        state = model._core_mechanical_state()
        plan = plan_command(config, state, 0, n * (model.num_heads + 1), now=None, writing=True)
        assert len(plan.steps) == model.num_heads + 1
        assert plan.steps[0].transfer_ms == pytest.approx(model.ms_per_rotation)
        assert plan.steps[1].head_trim == 1 and plan.steps[1].stroke == 0
        assert plan.steps[-1].head == 0 and plan.steps[-1].stroke > 0
        for step in plan.steps:
            assert step.wait_ms < model.ms_per_rotation * 0.15
            first_byte_turns = (step.start_ms + step.acquire_ms + step.wait_ms) / model.ms_per_rotation
            assert math.remainder(first_byte_turns - step.phase, 1.0) == pytest.approx(0, abs=1e-9)
        for zone in model.zones[:-1]:
            plan = plan_command(config, state, zone.end_lba, 2, now=None, writing=True)
            assert len(plan.steps) == 2
            assert plan.steps[-1].wait_ms < model.ms_per_rotation * 0.15
    finally:
        model.stop()


def test_one_wedge_too_late_means_waiting_another_turn() -> None:
    period = 60_000.0 / 7200
    assert rotation_wait_ms(0.75, 0.75, period) == 0
    assert rotation_wait_ms(0.75 + 1 / 256, 0.75, period) == pytest.approx(255 / 256 * period)


def test_empty_flush_is_silent_and_zero_scale_still_accounts_for_startup() -> None:
    recorder = StorageEventRecorder()
    model = HDDLatencyModel(
        2_621_440, start_ready=False, latency_scale=0, automatic_maintenance=False, event_sink=recorder,
    )
    try:
        flush = model.submit_physical_access(0, 4096, True, op_kind="flush", force_unit_access=True)
        assert not recorder.snapshot() and flush.media_passes == flush.block_count == 0
        assert model.current_rpm == 0
        read = model.submit_physical_access(100, 4096, False)
        assert read.total_ms >= model.power_on_to_ready_ms + read.transfer_ms
        assert read.total_ms < model.power_on_to_ready_ms + 100
    finally:
        model.stop()


def test_full_command_has_one_clock_for_audio_and_storage() -> None:
    recorder = StorageEventRecorder()
    model = HDDLatencyModel(
        2_621_440, latency_scale=0, automatic_maintenance=False, event_sink=recorder,
        deps=RuntimeDeps(clock=ScriptClock()),
    )
    try:
        stats = model.submit_physical_access(100_000, 10 * 1024**2, True)
        events = recorder.snapshot()
        assert stats.media_passes == len(events) > 4
        assert stats.coil_loss_j == pytest.approx(sum(e.coil_loss_j for e in events))
        assert sum(e.size_bytes for e in events) == 10 * 1024**2
        assert stats.total_ms == pytest.approx(
            model._command_overhead_for("data", 1) + stats.servo_ms + stats.rotation_ms + stats.transfer_ms,
        )
        for before, after in pairwise(events):
            assert after.emitted_at == pytest.approx(
                before.emitted_at + (before.transfer_delay_ms + before.transfer_ms) / 1000,
            )
        last = events[-1]
        assert model.spindle_phase == pytest.approx(
            (last.media_phase + last.transfer_ms / model.ms_per_rotation) % 1.0,
        )
        assert model.spindle_phase == pytest.approx(
            sector_phase(model.core_config, model.current_cyl, model.current_head, model.current_sector),
        )
        synth = HDDAudioSynthesizer(seed=31)
        scheduled = [(e, round(e.emitted_at * 44100)) for e in events]
        frames = math.ceil(stats.total_ms * 44.1) + 200
        trace = synth.render_diagnostic_chunk(frames, scheduled)
        assert max(abs(trace.actuator_torque)) == pytest.approx(
            VCM.torque_nm_a * max(e.peak_current_a for e in events), rel=0.04,
        )
        assert trace.actuator_pos[-1] == pytest.approx(last.target_track)
        fast = HDDAudioSynthesizer(seed=31)
        actual = np.concatenate([fast.render_chunk(712, scheduled), fast.render_chunk(frames - 712)])
        np.testing.assert_allclose(actual, trace.output, atol=1e-10, rtol=1e-8)
    finally:
        model.stop()


def test_recovery_revisits_exact_sector_on_each_revolution() -> None:
    recorder = StorageEventRecorder()
    model = HDDLatencyModel(
        2_621_440, latency_scale=0, automatic_maintenance=False, event_sink=recorder,
        weak_sectors={4: 2, 7: 1}, deps=RuntimeDeps(clock=ScriptClock()),
    )
    try:
        stats = model.submit_physical_access(2, 10 * 4096, False, queue_depth=7)
        assert stats.retry_count == 3 and stats.recovery_ms == pytest.approx(25)
        events = recorder.snapshot()
        assert [e.media_lba for e in events if e.retry_pass] == [4, 4, 7]
        assert sum(e.block_count for e in events) == 13
        for block in (4, 7):
            times = [e.emitted_at + e.transfer_delay_ms / 1000 for e in events if e.media_lba == block]
            np.testing.assert_allclose(np.diff(times), model.ms_per_rotation / 1000, atol=1e-12)
        assert model.submit_physical_access(4, 4096, True).retry_count == 0
    finally:
        model.stop()


def test_prefetch_is_causal_and_continues_across_partial_hits() -> None:
    clock = ScriptClock()
    model = HDDLatencyModel(
        2_621_440, latency_scale=0, automatic_maintenance=False, deps=RuntimeDeps(clock=clock),
    )
    try:
        block_s = model.ms_per_rotation / (model.blocks_per_track_outer * 1000)
        model.submit_physical_access(0, 16 * 4096, False)
        assert model._cache_overlap_blocks(16, 16, clock.now()) == 0
        for lba in range(16, 320, 16):
            clock.current_time += block_s * 7.5
            stats = model.submit_physical_access(lba, 16 * 4096, False)
            assert stats.partial_hit and not stats.cache_hit
            assert stats.rotation_ms == 0.0
            assert stats.transfer_ms == pytest.approx(8.5 * block_s * 1000)
        clock.current_time += 20 * block_s
        assert model.submit_physical_access(320, 16 * 4096, False).cache_hit
        model.submit_physical_access(200000, 4096, True)
        clock.current_time += 0.1
        assert not model.submit_physical_access(400, 4096, False).cache_hit
    finally:
        model.stop()


def _tag(name: str, lba: int, *, write: bool = False, kind: str = "data") -> SchedulerRequest:
    return SchedulerRequest(name, lba, 4096, write, kind, False, 0.0, 0.5)


def test_tag_window_never_bypasses_conflicting_accesses_or_flush() -> None:
    a, b, c = _tag("a", 10, write=True), _tag("b", 10), _tag("c", 20)
    fence, d = _tag("flush", 0, kind="flush"), _tag("d", 11, write=True)
    queue = (a, b, c, fence, d)
    assert dispatchable_tags(queue, block_bytes=4096, ncq_depth=2) == (a,)
    assert dispatchable_tags(queue, block_bytes=4096, ncq_depth=32) == (a, c)
    assert dispatchable_tags(queue[3:], block_bytes=4096, ncq_depth=32) == (fence,)
    assert merge_request(queue[:-1], d, block_bytes=4096)[1] is None
    assert merge_request((a, _tag("r", 11)), d, block_bytes=4096)[1] is None


def test_power_traces_gate_motion_and_do_not_read_while_parked() -> None:
    events = _power_demo(DRIVE_PROFILES["desktop_7200_internal"], True)
    assert any(e.servo_mode == "park" for e in events)
    assert any(e.servo_rpm and e.heads_loaded for e in events)
    assert all(e.heads_loaded for e in events if e.media_lba is not None)
    assert all(e.rpm >= 0.972 * 7200 for e in events if e.power_state == "starting" and e.heads_loaded)
    assert all(e.transfer_ms == 0 for e in events if e.rpm_sampled)


def test_weighting_retains_one_khz_and_deemphasizes_bass() -> None:
    t = np.arange(44100) / 44100
    assert weighted_power(np.sin(math.tau * 1000 * t), 44100) == pytest.approx(0.5, rel=0.001)
    assert weighted_power(np.sin(math.tau * 100 * t), 44100) < 0.01


@pytest.mark.parametrize("profile", ["desktop_7200_internal", "seagate_ironwolf_pro_16tb", "wd_ultrastar_hc550"])
def test_independent_seek_sequence_retains_relative_level(profile: str) -> None:
    report = benchmark(719, profile=profile)
    assert abs(float(report["seek_minus_idle_db_a"]) - float(report["manual_typical_delta_db_a"])) < 1.0
    assert float(report["pcm_peak_before_normalization"]) < 1
    assert abs(float(report["mean_rotational_wait_ms"]) - 60_000.0 / 7200 / 2) < 1.0
