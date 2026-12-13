from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from ..hardware_priors import fit_ironwolf_physics
from ..profiles import DriveProfile


@dataclass(frozen=True)
class Zone:
    start_cyl: int
    end_cyl: int
    start_lba: int
    end_lba: int
    blocks_per_track: int
    transfer_rate_mbps: float


@dataclass(frozen=True)
class CacheSpan:
    start_lba: int
    end_lba: int
    expires_at: float


@dataclass(frozen=True)
class StartupStage:
    name: str
    duration_ms: float
    start_rpm: float
    end_rpm: float
    calibration_pulses: int = 0
    head_load: bool = False
    head_unload: bool = False
    park: bool = False


@dataclass(frozen=True)
class StartupTracePoint:
    time_ms: float
    stage: str
    rpm: float
    heads_loaded: bool
    is_spinup: bool
    self_test_active: bool
    servo_locked: bool
    is_calibration: bool
    seek_distance: float = 0.0
    head_load_event: bool = False
    park_event: bool = False


@dataclass(frozen=True)
class CacheState:
    spans: tuple[CacheSpan, ...] = ()
    last_read_end_lba: int = -1
    read_ahead_window_blocks: int = 0


@dataclass(frozen=True)
class MechanicalState:
    current_rpm: float
    current_cyl: int
    current_head: int
    current_sector: int
    power_state: str
    heads_loaded: bool
    has_completed_power_on: bool
    last_access_time: float
    position_updated_at: float
    load_unload_count: int
    spindle_phase: float | None = None


@dataclass(frozen=True)
class TransitionState:
    kind: str | None = None
    origin: str | None = None
    stage: str | None = None
    total_ms: float = 0.0


@dataclass(frozen=True)
class HDDCoreState:
    mechanical: MechanicalState
    transition: TransitionState = TransitionState()
    cache: CacheState = CacheState()
    last_idle_calibration_time: float = 0.0


@dataclass(frozen=True)
class HDDCoreConfig:
    drive_profile: DriveProfile
    block_bytes: int
    addressable_blocks: int
    target_rpm: float
    num_heads: int
    ms_per_rotation: float
    avg_seek_ms: float
    track_to_track_ms: float
    settle_ms: float
    head_switch_ms: float
    read_ahead_blocks: int
    low_rpm_rpm: float
    unload_to_ready_ms: float
    low_rpm_to_ready_ms: float
    standby_to_ready_ms: float
    power_on_to_ready_ms: float
    spin_down_ms: float
    blocks_per_track_outer: int
    blocks_per_track_inner: int
    total_cylinders: int
    seek_curve_b: float
    zones: tuple[Zone, ...]
    command_overhead_ms: float
    command_overhead_by_kind: dict[str, float]
    queue_depth_penalty_ms: float
    track_skew_blocks: int
    cylinder_skew_blocks: int
    aam_seek_penalty: float


@dataclass(frozen=True)
class ReadyPollPlan:
    startup_ms: float = 0.0
    startup_origin: str | None = None
    ready_poll_ms: float = 0.0
    ready_poll_count: int = 0


@dataclass(frozen=True)
class BackgroundDecision:
    rpm: float
    park: bool = False
    calibrate: bool = False
    should_low_rpm: bool = False
    should_spindown: bool = False
    next_power_state: str | None = None
    next_heads_loaded: bool | None = None
    load_unload_delta: int = 0
    next_idle_calibration_time: float | None = None


@dataclass(frozen=True)
class OperationStats:
    total_ms: float = 0.0
    cache_hit: bool = True
    partial_hit: bool = False
    extents: int = 0
    cyl: int | str = "-"
    head: int | str = "-"
    startup_ms: float = 0.0
    startup_origin: str | None = None
    ready_poll_ms: float = 0.0
    ready_poll_count: int = 0
    op_type: str = ""
    transfer_rate_mbps: float | None = None
    retry_count: int = 0
    recovery_ms: float = 0.0
    maintenance_wait_ms: float = 0.0
    size_bytes: int = 0
    block_count: int = 0
    extent_count: int = 0
    transfer_ms: float = 0.0
    directory_entry_count: int = 0
    fragmentation_score: int = 0
    servo_ms: float = 0.0
    rotation_ms: float = 0.0
    coil_loss_j: float = 0.0
    media_passes: int = 0

    def __getitem__(self, key: str) -> Any:
        if key == "type":
            return self.op_type
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except AttributeError:
            return default

    def with_updates(self, **changes: Any) -> OperationStats:
        if "type" in changes:
            changes["op_type"] = changes.pop("type")
        return replace(self, **changes)


def empty_operation_stats(op_type: str, total_ms: float = 0.01) -> OperationStats:
    return OperationStats(total_ms=total_ms, cache_hit=True, extents=0, op_type=op_type)


def merge_operation_stats(op_type: str, *results: OperationStats | None) -> OperationStats:
    saw_result = False
    combined = OperationStats(op_type=op_type)
    for result in results:
        if result is None:
            continue
        saw_result = True
        combined = OperationStats(
            total_ms=combined.total_ms + result.total_ms,
            cache_hit=combined.cache_hit and result.cache_hit,
            partial_hit=combined.partial_hit or result.partial_hit,
            extents=combined.extents + result.extents,
            cyl=result.cyl if result.cyl != "-" else combined.cyl,
            head=result.head if result.head != "-" else combined.head,
            startup_ms=combined.startup_ms + result.startup_ms,
            startup_origin=combined.startup_origin or result.startup_origin,
            ready_poll_ms=combined.ready_poll_ms + result.ready_poll_ms,
            ready_poll_count=combined.ready_poll_count + result.ready_poll_count,
            op_type=op_type,
            transfer_rate_mbps=result.transfer_rate_mbps
            if result.transfer_rate_mbps is not None
            else combined.transfer_rate_mbps,
            retry_count=combined.retry_count + result.retry_count,
            recovery_ms=combined.recovery_ms + result.recovery_ms,
            maintenance_wait_ms=combined.maintenance_wait_ms + result.maintenance_wait_ms,
            size_bytes=combined.size_bytes + result.size_bytes,
            block_count=combined.block_count + result.block_count,
            extent_count=combined.extent_count + result.extent_count,
            transfer_ms=combined.transfer_ms + result.transfer_ms,
            servo_ms=combined.servo_ms + result.servo_ms,
            rotation_ms=combined.rotation_ms + result.rotation_ms,
            coil_loss_j=combined.coil_loss_j + result.coil_loss_j,
            media_passes=combined.media_passes + result.media_passes,
            directory_entry_count=max(combined.directory_entry_count, result.directory_entry_count),
            fragmentation_score=max(combined.fragmentation_score, result.fragmentation_score),
        )
    if not saw_result:
        return empty_operation_stats(op_type)
    return combined


def build_zones(
    *,
    addressable_blocks: int,
    num_heads: int,
    blocks_per_track_outer: int,
    blocks_per_track_inner: int,
    outer_rate: float,
    inner_rate: float,
    zone_count: int = 8,
) -> tuple[Zone, ...]:
    if addressable_blocks <= 0:
        raise ValueError("addressable_blocks must be positive")
    if num_heads <= 0:
        raise ValueError("num_heads must be positive")

    zones: list[Zone] = []
    effective_zone_count = max(1, min(int(zone_count), addressable_blocks))
    blocks_per_tracks = [
        round(
            blocks_per_track_outer
            + (blocks_per_track_inner - blocks_per_track_outer)
            * (idx / max(effective_zone_count - 1, 1))
        )
        for idx in range(effective_zone_count)
    ]
    remaining_weight = sum(blocks_per_tracks)
    remaining_blocks = addressable_blocks
    current_lba = 0
    current_cyl = 0

    for idx, blocks_per_track in enumerate(blocks_per_tracks):
        fraction = idx / max(effective_zone_count - 1, 1)
        transfer_rate = outer_rate + (inner_rate - outer_rate) * fraction
        zones_left = effective_zone_count - idx
        if zones_left == 1:
            zone_blocks = remaining_blocks
        else:
            proportional_blocks = round(remaining_blocks * blocks_per_track / remaining_weight)
            zone_blocks = max(1, min(proportional_blocks, remaining_blocks - (zones_left - 1)))
        cylinder_count = max(1, math.ceil(zone_blocks / (num_heads * blocks_per_track)))
        zone_end = current_lba + zone_blocks - 1
        zones.append(
            Zone(
                start_cyl=current_cyl,
                end_cyl=current_cyl + cylinder_count - 1,
                start_lba=current_lba,
                end_lba=zone_end,
                blocks_per_track=blocks_per_track,
                transfer_rate_mbps=transfer_rate,
            )
        )
        current_lba = zone_end + 1
        current_cyl += cylinder_count
        remaining_blocks -= zone_blocks
        remaining_weight -= blocks_per_track
    return tuple(zones)


def mean_sqrt_seek_distance(
    zones: Sequence[Zone],
    addressable_blocks: int,
    num_heads: int,
    sample_count: int = 257,
) -> float:
    """Approximate E[sqrt(|cylinder_a-cylinder_b|)] for uniformly random LBAs."""
    count = max(2, min(int(sample_count), addressable_blocks))
    sampled_cylinders: list[int] = []
    for index in range(count):
        lba = round(index * (addressable_blocks - 1) / (count - 1))
        zone = next((candidate for candidate in zones if lba <= candidate.end_lba), zones[-1])
        relative = max(0, lba - zone.start_lba)
        blocks_per_cyl = max(1, num_heads * zone.blocks_per_track)
        cylinder_offset = min(zone.end_cyl - zone.start_cyl, relative // blocks_per_cyl)
        sampled_cylinders.append(zone.start_cyl + cylinder_offset)

    total = 0.0
    pair_count = 0
    for left in sampled_cylinders:
        for right in sampled_cylinders:
            total += math.sqrt(abs(left - right))
            pair_count += 1
    return total / max(pair_count, 1)


def build_resume_sequence(config: HDDCoreConfig, start_rpm: float, heads_loaded: bool) -> list[StartupStage]:
    stages: list[StartupStage] = []
    clamped_rpm = max(0.0, min(float(start_rpm), float(config.target_rpm)))

    if clamped_rpm < config.target_rpm:
        rpm_gap = max(0.0, (config.target_rpm - clamped_rpm) / config.target_rpm)
        rpm_recover_ms = max(180.0, config.low_rpm_to_ready_ms * max(rpm_gap, 0.15))
        stages.append(StartupStage("rpm_recover", rpm_recover_ms, clamped_rpm, config.target_rpm))

    if not heads_loaded:
        head_load_ms, servo_lock_ms = allocate_stage_durations(
            max(config.unload_to_ready_ms, 220.0),
            weights=[0.58, 0.42],
            minimums=[120.0, 80.0],
        )
        stages.append(
            StartupStage(
                "head_load",
                head_load_ms,
                config.target_rpm,
                config.target_rpm,
                head_load=True,
            )
        )
        stages.append(
            StartupStage(
                "servo_lock",
                servo_lock_ms,
                config.target_rpm,
                config.target_rpm,
                calibration_pulses=1,
            )
        )
    elif stages:
        stages.append(
            StartupStage(
                "servo_lock",
                max(120.0, config.settle_ms * 400.0),
                config.target_rpm,
                config.target_rpm,
                calibration_pulses=1,
            )
        )

    return stages


def resolve_startup_plan(
    config: HDDCoreConfig,
    mechanical: MechanicalState,
) -> tuple[str | None, list[StartupStage], float]:
    if not mechanical.has_completed_power_on:
        origin = "power_on"
        stages = build_startup_sequence(config, origin)
    elif mechanical.current_rpm <= 0.0:
        origin = "standby"
        stages = build_startup_sequence(config, origin)
    elif not mechanical.heads_loaded and mechanical.current_rpm >= config.target_rpm * 0.98:
        origin = "unloaded_idle"
        stages = build_startup_sequence(config, origin)
    elif not mechanical.heads_loaded and mechanical.current_rpm <= config.low_rpm_rpm * 1.05:
        origin = "low_rpm_idle"
        stages = build_startup_sequence(config, origin)
    elif mechanical.current_rpm < config.target_rpm:
        origin = "resume"
        stages = build_resume_sequence(config, mechanical.current_rpm, mechanical.heads_loaded)
    elif not mechanical.heads_loaded:
        origin = "unloaded_idle"
        stages = build_startup_sequence(config, origin)
    else:
        return None, [], 0.0

    return origin, stages, sum(stage.duration_ms for stage in stages)


def build_spindown_sequence(config: HDDCoreConfig, mechanical: MechanicalState) -> list[StartupStage]:
    if mechanical.current_rpm <= 0.0 and not mechanical.heads_loaded:
        return []

    stages = []
    current_rpm = max(0.0, mechanical.current_rpm)
    low_rpm_target = min(current_rpm, float(config.low_rpm_rpm))
    lock_entry_rpm = max(48.0, min(low_rpm_target * 0.18, current_rpm * 0.22))
    unload_end_rpm = max(
        low_rpm_target,
        current_rpm - max(current_rpm * 0.02, min(180.0, current_rpm * 0.05)),
    )

    if current_rpm > low_rpm_target + 1.0:
        durations = allocate_stage_durations(
            config.spin_down_ms,
            weights=[0.16, 0.24, 0.50, 0.10] if mechanical.heads_loaded else [0.34, 0.56, 0.10],
            minimums=[120.0, 180.0, 320.0, 90.0] if mechanical.heads_loaded else [180.0, 320.0, 90.0],
        )
        if mechanical.heads_loaded:
            unload_ms, brake_ms, coast_ms, lock_ms = durations
            stages.append(
                StartupStage(
                    "head_unload",
                    unload_ms,
                    current_rpm,
                    unload_end_rpm,
                    head_unload=True,
                    park=True,
                )
            )
        else:
            brake_ms, coast_ms, lock_ms = durations
        stages.append(
            StartupStage(
                "spindle_brake",
                brake_ms,
                unload_end_rpm if mechanical.heads_loaded else current_rpm,
                low_rpm_target,
            )
        )
        stages.append(StartupStage("coast_down", coast_ms, low_rpm_target, lock_entry_rpm))
        stages.append(StartupStage("spindle_lock", lock_ms, lock_entry_rpm, 0.0))
    else:
        durations = allocate_stage_durations(
            config.spin_down_ms,
            weights=[0.18, 0.64, 0.18] if mechanical.heads_loaded else [0.82, 0.18],
            minimums=[120.0, 240.0, 90.0] if mechanical.heads_loaded else [240.0, 90.0],
        )
        if mechanical.heads_loaded:
            unload_ms, coast_ms, lock_ms = durations
            stages.append(
                StartupStage(
                    "head_unload",
                    unload_ms,
                    current_rpm,
                    unload_end_rpm,
                    head_unload=True,
                    park=True,
                )
            )
        else:
            coast_ms, lock_ms = durations
        stages.append(
            StartupStage(
                "coast_down",
                coast_ms,
                unload_end_rpm if mechanical.heads_loaded else current_rpm,
                lock_entry_rpm,
            )
        )
        stages.append(StartupStage("spindle_lock", lock_ms, lock_entry_rpm, 0.0))

    return stages


def build_low_rpm_sequence(config: HDDCoreConfig, current_rpm: float) -> list[StartupStage]:
    clamped_rpm = max(float(current_rpm), float(config.low_rpm_rpm))
    if clamped_rpm <= config.low_rpm_rpm + 1.0:
        return []

    reduce_ms = max(
        220.0,
        config.spin_down_ms * max((clamped_rpm - config.low_rpm_rpm) / max(config.target_rpm, 1.0), 0.22),
    )
    return [StartupStage("rpm_reduce", reduce_ms, clamped_rpm, float(config.low_rpm_rpm))]


def startup_trace_step_ms(total_ms: float) -> float:
    return min(10.0, max(3.0, total_ms / 2200.0))


@dataclass(frozen=True, slots=True)
class Spindle:
    inertia_kg_m2: float
    viscous_nm_s: float
    windage_nm_s2: float

    def loss_w(self, omega: float) -> float:
        return (self.viscous_nm_s + self.windage_nm_s2 * abs(omega)) * omega**2


@lru_cache(maxsize=24)
def spindle_for(profile: DriveProfile) -> Spindle:
    if profile.hardware_prior == "seagate_ironwolf_pro_16tb":
        fitted = fit_ironwolf_physics().derived
        return Spindle(
            fitted.rotor_inertia_kg_m2, fitted.viscous_drag_coefficient_n_m_s,
            fitted.windage_drag_coefficient_n_m_s2,
        )
    # Effective 3.5-inch platter approximation for unmeasured stacks.
    inertia = 0.5 * profile.platters * 0.040 * 0.047**2 * profile.spindle_inertia_scale
    nominal = profile.rpm * math.tau / 60
    shaft_w = (0.85 + profile.platters * (0.16 if profile.helium else 0.43)) * (profile.rpm / 7200)**2
    share = 0.34 if profile.helium else 0.60
    return Spindle(inertia, shaft_w * (1 - share) / nominal**2, shaft_w * share / nominal**3)


def rotational_drag_terms(config: HDDCoreConfig) -> tuple[float, float]:
    """Divide Jω' = τ - bω - cω|ω| by J and normalize speed by rated ω."""
    stack = spindle_for(config.drive_profile)
    omega = config.target_rpm * math.tau / 60.0
    return stack.viscous_nm_s / stack.inertia_kg_m2, stack.windage_nm_s2 * omega / stack.inertia_kg_m2


def simulate_rotational_transition(
    config: HDDCoreConfig,
    start_rpm: float,
    end_rpm: float,
    duration_ms: float,
    step_ms: float,
) -> list[float]:
    total_ms = max(float(duration_ms), 0.0)
    step_ms = max(float(step_ms), 1.0)
    if total_ms <= 0.0 or math.isclose(start_rpm, end_rpm, abs_tol=1e-6):
        sample_count = max(1, math.ceil(total_ms / step_ms))
        return [float(end_rpm)] * (sample_count + 1)

    sample_count = max(1, math.ceil(total_ms / step_ms))
    duration_s = max(total_ms / 1000.0, 1e-6)
    sample_dt = duration_s / sample_count
    integration_dt = min(0.002, max(sample_dt / 16.0, 0.0005))
    max_rpm = max(float(config.target_rpm), 1.0)
    start_norm = max(0.0, float(start_rpm) / max_rpm)
    end_norm = max(0.0, float(end_rpm) / max_rpm)
    linear_drag, quadratic_drag = rotational_drag_terms(config)
    drag_load = linear_drag * max(start_norm, end_norm) + quadratic_drag * max(start_norm, end_norm) ** 2
    mean_command = (end_norm - start_norm) / duration_s
    span = max(0.35, abs(mean_command) + drag_load + 0.35)
    lower_bound = mean_command - span
    upper_bound = mean_command + span

    def simulate(command: float) -> list[float]:
        norm = start_norm
        values = [float(start_rpm)]
        for _ in range(sample_count):
            elapsed_s = 0.0
            while elapsed_s < sample_dt - 1e-12:
                dt = min(integration_dt, sample_dt - elapsed_s)
                drag = linear_drag * norm + quadratic_drag * norm * abs(norm)
                # Keep trial speeds signed. Clipping at zero makes *every*
                # over-braked trial appear to meet the final rpm target.
                midpoint = norm + 0.5 * (command - drag) * dt
                norm += (command - linear_drag * midpoint - quadratic_drag * midpoint * abs(midpoint)) * dt
                elapsed_s += dt
            values.append(norm * max_rpm)
        return values

    low_samples = simulate(lower_bound)
    high_samples = simulate(upper_bound)
    for _ in range(12):
        low_final = low_samples[-1]
        high_final = high_samples[-1]
        if low_final <= float(end_rpm) <= high_final:
            break
        span *= 2.0
        lower_bound = mean_command - span
        upper_bound = mean_command + span
        low_samples = simulate(lower_bound)
        high_samples = simulate(upper_bound)

    best = high_samples
    for _ in range(40):
        command = (lower_bound + upper_bound) / 2.0
        candidate = simulate(command)
        if candidate[-1] < float(end_rpm):
            lower_bound = command
        else:
            upper_bound = command
            best = candidate

    best[-1] = float(end_rpm)
    return best


def simulate_spin_ramp(
    config: HDDCoreConfig,
    start_rpm: float,
    end_rpm: float,
    duration_ms: float,
    step_ms: float,
) -> list[float]:
    return simulate_rotational_transition(config, start_rpm, end_rpm, duration_ms, step_ms)


def simulate_spin_decay(
    config: HDDCoreConfig,
    start_rpm: float,
    end_rpm: float,
    duration_ms: float,
    step_ms: float,
) -> list[float]:
    return simulate_rotational_transition(config, start_rpm, end_rpm, duration_ms, step_ms)


def stage_bounds(
    stage_windows: Sequence[tuple[float, float, StartupStage]],
    *,
    name: str | None = None,
    head_load: bool = False,
) -> tuple[float | None, float | None, StartupStage | None]:
    for start_ms, end_ms, stage in stage_windows:
        if name is not None and stage.name == name:
            return start_ms, end_ms, stage
        if head_load and stage.head_load:
            return start_ms, end_ms, stage
    return None, None, None


def build_trace_times(
    total_ms: float,
    step_ms: float,
    stage_windows: Sequence[tuple[float, float, StartupStage]],
) -> list[float]:
    point_count = max(1, math.ceil(total_ms / step_ms))
    trace_times = {round(min(index * step_ms, total_ms), 6) for index in range(point_count + 1)}
    trace_times.add(round(total_ms, 6))
    for start_ms, end_ms, _stage in stage_windows:
        trace_times.add(round(start_ms, 6))
        trace_times.add(round(end_ms, 6))
    return [float(point) for point in sorted(trace_times)]


def startup_rpm_threshold(config: HDDCoreConfig, transition: str, *, start_rpm: float, end_rpm: float) -> float:
    target = float(config.target_rpm)
    if transition == "self_test":
        floor = target * 0.88
        ramp_fraction = 0.12
    elif transition == "head_load":
        floor = target * 0.972
        ramp_fraction = 0.55
    elif transition == "servo_lock":
        floor = target * 0.992
        ramp_fraction = 0.78
    else:
        return float(end_rpm)

    threshold = start_rpm + (end_rpm - start_rpm) * ramp_fraction
    return min(float(end_rpm), max(float(start_rpm), floor, threshold))


def _sample_ramp(samples: list[float], elapsed_ms: float, duration_ms: float) -> float:
    if duration_ms <= 0:
        return samples[-1]
    tick = min(1.0, max(0.0, elapsed_ms / duration_ms)) * (len(samples) - 1)
    left = min(int(tick), len(samples) - 2)
    return samples[left] + (tick - left) * (samples[left + 1] - samples[left])


def build_startup_trace_from_stages(
    config: HDDCoreConfig,
    origin: str,
    stages: list[StartupStage],
    *,
    step_ms: float | None = None,
    initial_heads_loaded: bool = False,
) -> list[StartupTracePoint]:
    if not stages:
        return []

    total_ms = sum(stage.duration_ms for stage in stages)
    base_step_ms = startup_trace_step_ms(total_ms)
    trace_step_ms = base_step_ms if step_ms is None else min(float(step_ms), base_step_ms)
    stage_windows: list[tuple[float, float, StartupStage]] = []
    cursor_ms = 0.0
    for stage in stages:
        stage_windows.append((cursor_ms, cursor_ms + stage.duration_ms, stage))
        cursor_ms += stage.duration_ms

    # Controller setpoints change at unlock, acceleration, self-test,
    # head load and servo lock. Solve the torque for each interval.
    ramps = [
        simulate_spin_ramp(config, stage.start_rpm, stage.end_rpm, stage.duration_ms, trace_step_ms)
        for stage in stages
    ]

    self_test_start_ms, _self_test_end_ms, self_test_stage = stage_bounds(stage_windows, name="self_test")
    head_load_start_ms, _head_load_end_ms, head_load_stage = stage_bounds(stage_windows, head_load=True)
    servo_lock_start_ms, _servo_lock_end_ms, servo_lock_stage = stage_bounds(stage_windows, name="servo_lock")

    self_test_threshold_rpm = (
        startup_rpm_threshold(config, "self_test", start_rpm=self_test_stage.start_rpm, end_rpm=self_test_stage.end_rpm)
        if self_test_stage is not None
        else None
    )
    head_load_threshold_rpm = (
        startup_rpm_threshold(config, "head_load", start_rpm=head_load_stage.start_rpm, end_rpm=head_load_stage.end_rpm)
        if head_load_stage is not None
        else None
    )
    servo_lock_threshold_rpm = (
        startup_rpm_threshold(config, "servo_lock", start_rpm=servo_lock_stage.start_rpm, end_rpm=servo_lock_stage.end_rpm)
        if servo_lock_stage is not None
        else None
    )

    pre_ready_stage_name = {
        "power_on": "spinup",
        "standby": "spinup",
        "low_rpm_idle": "rpm_recover",
        "resume": "rpm_recover",
        "unloaded_idle": "head_load",
    }.get(origin, "spinup")

    self_test_trigger_ms: float | None = None
    head_load_trigger_ms: float | None = 0.0 if initial_heads_loaded else None
    servo_lock_trigger_ms: float | None = None
    next_seek_ms = math.inf
    next_cal_ms = math.inf
    trace_times = build_trace_times(total_ms, trace_step_ms, stage_windows)
    trace: list[StartupTracePoint] = []

    for elapsed_ms in trace_times:
        stage_index = len(stages) - 1
        for index, (_, end_ms, _) in enumerate(stage_windows):
            if elapsed_ms <= end_ms + 1e-9:
                stage_index = index
                break
        start_ms, _, stage = stage_windows[stage_index]
        nominal_stage_name = stage.name
        rpm = _sample_ramp(ramps[stage_index], elapsed_ms - start_ms, stage.duration_ms)

        if (
            self_test_trigger_ms is None
            and self_test_start_ms is not None
            and self_test_threshold_rpm is not None
            and elapsed_ms >= self_test_start_ms
            and rpm >= self_test_threshold_rpm
        ):
            self_test_trigger_ms = elapsed_ms
            next_cal_ms = elapsed_ms + max(35.0, trace_step_ms * 0.5)

        head_load_event = False
        if (
            head_load_trigger_ms is None
            and head_load_start_ms is not None
            and head_load_threshold_rpm is not None
            and elapsed_ms >= head_load_start_ms
            and rpm >= head_load_threshold_rpm
        ):
            head_load_trigger_ms = elapsed_ms
            head_load_event = True
            next_seek_ms = elapsed_ms + max(60.0, trace_step_ms)

        heads_loaded = initial_heads_loaded or head_load_trigger_ms is not None
        if (
            servo_lock_trigger_ms is None
            and heads_loaded
            and servo_lock_start_ms is not None
            and servo_lock_threshold_rpm is not None
            and elapsed_ms >= servo_lock_start_ms
            and rpm >= servo_lock_threshold_rpm
        ):
            servo_lock_trigger_ms = elapsed_ms

        self_test_active = self_test_trigger_ms is not None
        servo_locked = servo_lock_trigger_ms is not None

        if self_test_active:
            if head_load_trigger_ms is None:
                stage_name = "self_test"
            elif not servo_locked:
                stage_name = "head_load"
            elif elapsed_ms < total_ms:
                stage_name = "servo_lock"
            else:
                stage_name = nominal_stage_name
        elif nominal_stage_name in {"self_test", "head_load", "servo_lock"}:
            stage_name = pre_ready_stage_name
        else:
            stage_name = nominal_stage_name

        seek_distance = 0.0
        is_calibration = False
        activity_start_ms = self_test_trigger_ms if self_test_trigger_ms is not None else head_load_trigger_ms
        if activity_start_ms is not None and activity_start_ms <= elapsed_ms < total_ms:
            progress = 0.0
            if total_ms > activity_start_ms:
                progress = max(0.0, min((elapsed_ms - activity_start_ms) / (total_ms - activity_start_ms), 1.0))
            if heads_loaded and elapsed_ms + 1e-9 >= next_seek_ms:
                base_span = config.total_cylinders * (0.18 * (1.0 - progress) ** 1.55 + 0.0025)
                seek_distance = max(12.0, base_span)
                if origin in {"unloaded_idle", "resume"}:
                    seek_distance *= 0.45
                elif origin == "low_rpm_idle":
                    seek_distance *= 0.65
                if servo_locked:
                    seek_distance *= 0.45
                next_seek_ms += (120.0 + 420.0 * progress**1.2) * (1.45 if servo_locked else 1.0)
            if self_test_active and elapsed_ms + 1e-9 >= next_cal_ms:
                is_calibration = True
                next_cal_ms += (80.0 + 260.0 * progress**1.3) * (1.35 if servo_locked else 1.0)

        if head_load_event and seek_distance <= 0.0:
            seek_distance = 28.0

        trace.append(
            StartupTracePoint(
                time_ms=elapsed_ms,
                stage=stage_name,
                rpm=rpm,
                heads_loaded=heads_loaded,
                is_spinup=stage.end_rpm > stage.start_rpm,
                self_test_active=self_test_active,
                servo_locked=servo_locked,
                is_calibration=is_calibration,
                seek_distance=seek_distance,
                head_load_event=head_load_event,
            )
        )

    if trace:
        last = trace[-1]
        trace[-1] = StartupTracePoint(
            time_ms=last.time_ms,
            stage=last.stage,
            rpm=float(stages[-1].end_rpm),
            heads_loaded=last.heads_loaded or any(stage.head_load for stage in stages),
            is_spinup=False,
            self_test_active=last.self_test_active,
            servo_locked=True if servo_lock_stage is not None else last.servo_locked,
            is_calibration=False,
            seek_distance=0.0,
            head_load_event=last.head_load_event,
            park_event=False,
        )
    return trace


def build_spindown_trace_from_stages(
    config: HDDCoreConfig,
    stages: list[StartupStage],
    *,
    step_ms: float | None = None,
    initial_heads_loaded: bool = True,
) -> list[StartupTracePoint]:
    if not stages:
        return []

    total_ms = sum(stage.duration_ms for stage in stages)
    base_step_ms = startup_trace_step_ms(total_ms)
    trace_step_ms = base_step_ms if step_ms is None else min(float(step_ms), base_step_ms)
    stage_windows: list[tuple[float, float, StartupStage]] = []
    cursor_ms = 0.0
    for stage in stages:
        stage_windows.append((cursor_ms, cursor_ms + stage.duration_ms, stage))
        cursor_ms += stage.duration_ms

    stage_decays: dict[int, list[float]] = {}
    for stage_index, (_start_ms, _end_ms, stage) in enumerate(stage_windows):
        if stage.end_rpm + 1e-6 < stage.start_rpm:
            stage_decays[stage_index] = simulate_spin_decay(
                config,
                stage.start_rpm,
                stage.end_rpm,
                stage.duration_ms,
                trace_step_ms,
            )

    unload_start_ms = next((start_ms for start_ms, _, stage in stage_windows if stage.head_unload), None)
    park_emitted = False
    trace_times = build_trace_times(total_ms, trace_step_ms, stage_windows)
    trace: list[StartupTracePoint] = []

    for elapsed_ms in trace_times:
        stage_name = stages[-1].name
        stage_end_rpm = stages[-1].end_rpm
        stage_start_ms = total_ms
        stage_end_ms = total_ms
        stage_index = len(stage_windows) - 1
        for candidate_index, (_start_ms, end_ms, stage) in enumerate(stage_windows):
            if elapsed_ms <= end_ms + 1e-9:
                stage_name = stage.name
                stage_end_rpm = stage.end_rpm
                stage_start_ms = _start_ms
                stage_end_ms = end_ms
                stage_index = candidate_index
                break

        if stage_index in stage_decays:
            rpm = _sample_ramp(stage_decays[stage_index], elapsed_ms - stage_start_ms, stage_end_ms - stage_start_ms)
        else:
            rpm = float(stage_end_rpm)

        heads_loaded = initial_heads_loaded
        park_event = False
        if unload_start_ms is not None and elapsed_ms >= unload_start_ms:
            heads_loaded = False
            if not park_emitted:
                park_event = True
                park_emitted = True

        trace.append(
            StartupTracePoint(
                time_ms=elapsed_ms,
                stage=stage_name,
                rpm=rpm,
                heads_loaded=heads_loaded,
                is_spinup=False,
                self_test_active=False,
                servo_locked=False,
                is_calibration=False,
                seek_distance=0.0,
                head_load_event=False,
                park_event=park_event,
            )
        )

    if trace:
        last = trace[-1]
        trace[-1] = StartupTracePoint(
            time_ms=last.time_ms,
            stage=last.stage,
            rpm=float(stages[-1].end_rpm),
            heads_loaded=False,
            is_spinup=False,
            self_test_active=False,
            servo_locked=False,
            is_calibration=False,
            seek_distance=0.0,
            head_load_event=False,
            park_event=last.park_event,
        )
    return trace


def build_startup_sequence(config: HDDCoreConfig, origin: str) -> list[StartupStage]:
    if origin == "power_on":
        total_ms = config.power_on_to_ready_ms
        electronics_ms, spindle_unlock_ms, spinup_ms, self_test_ms, head_load_ms, servo_lock_ms = allocate_stage_durations(
            total_ms,
            weights=[0.04, 0.03, 0.68, 0.13, 0.04, 0.08],
            minimums=[120.0, 90.0, 300.0, 250.0, 100.0, 140.0],
        )
        unlock_rpm = max(config.target_rpm * 0.08, 120.0)
        spinup_end_rpm = config.target_rpm * 0.93
        self_test_end_rpm = config.target_rpm * 0.975
        head_load_end_rpm = config.target_rpm * 0.993
        return [
            StartupStage("electronics_init", electronics_ms, 0.0, 0.0, calibration_pulses=0),
            StartupStage("spindle_unlock", spindle_unlock_ms, 0.0, unlock_rpm, calibration_pulses=0),
            StartupStage("spinup", spinup_ms, unlock_rpm, spinup_end_rpm, calibration_pulses=0),
            StartupStage("self_test", self_test_ms, spinup_end_rpm, self_test_end_rpm, calibration_pulses=2),
            StartupStage(
                "head_load",
                head_load_ms,
                self_test_end_rpm,
                head_load_end_rpm,
                calibration_pulses=0,
                head_load=True,
            ),
            StartupStage(
                "servo_lock",
                servo_lock_ms,
                head_load_end_rpm,
                config.target_rpm,
                calibration_pulses=2,
            ),
        ]
    if origin == "standby":
        total_ms = config.standby_to_ready_ms
        spinup_ms, head_load_ms, servo_lock_ms = allocate_stage_durations(
            total_ms,
            weights=[0.84, 0.05, 0.11],
            minimums=[250.0, 90.0, 120.0],
        )
        spinup_end_rpm = config.target_rpm * 0.965
        head_load_end_rpm = config.target_rpm * 0.993
        return [
            StartupStage("spinup", spinup_ms, 0.0, spinup_end_rpm, calibration_pulses=0),
            StartupStage(
                "head_load",
                head_load_ms,
                spinup_end_rpm,
                head_load_end_rpm,
                calibration_pulses=0,
                head_load=True,
            ),
            StartupStage(
                "servo_lock",
                servo_lock_ms,
                head_load_end_rpm,
                config.target_rpm,
                calibration_pulses=1,
            ),
        ]
    if origin == "low_rpm_idle":
        total_ms = config.low_rpm_to_ready_ms
        rpm_recover_ms, head_load_ms, servo_lock_ms = allocate_stage_durations(
            total_ms,
            weights=[0.72, 0.12, 0.16],
            minimums=[250.0, 120.0, 120.0],
        )
        rpm_recover_end_rpm = config.target_rpm * 0.985
        head_load_end_rpm = config.target_rpm * 0.997
        return [
            StartupStage("rpm_recover", rpm_recover_ms, config.low_rpm_rpm, rpm_recover_end_rpm, calibration_pulses=0),
            StartupStage("head_load", head_load_ms, rpm_recover_end_rpm, head_load_end_rpm, head_load=True),
            StartupStage("servo_lock", servo_lock_ms, head_load_end_rpm, config.target_rpm, calibration_pulses=1),
        ]
    if origin == "unloaded_idle":
        total_ms = config.unload_to_ready_ms
        head_load_ms, servo_lock_ms = allocate_stage_durations(
            total_ms,
            weights=[0.58, 0.42],
            minimums=[120.0, 80.0],
        )
        return [
            StartupStage("head_load", head_load_ms, config.target_rpm, config.target_rpm, calibration_pulses=0, head_load=True),
            StartupStage("servo_lock", servo_lock_ms, config.target_rpm, config.target_rpm, calibration_pulses=1),
        ]
    return []


def estimated_lba(config: HDDCoreConfig, mechanical: MechanicalState) -> int:
    zone = zone_for_cyl(config, mechanical.current_cyl)
    blocks_per_cyl = config.num_heads * zone.blocks_per_track
    cyl_offset = mechanical.current_cyl - zone.start_cyl
    estimated = (
        zone.start_lba
        + cyl_offset * blocks_per_cyl
        + mechanical.current_head * zone.blocks_per_track
        + mechanical.current_sector
    )
    return min(estimated, zone.end_lba)


def zone_for_lba(config: HDDCoreConfig, lba: int) -> Zone:
    clamped_lba = min(max(lba, 0), config.addressable_blocks - 1)
    for zone in config.zones:
        if clamped_lba <= zone.end_lba:
            return zone
    return config.zones[-1]


def zone_for_cyl(config: HDDCoreConfig, cyl: int) -> Zone:
    for zone in config.zones:
        if zone.start_cyl <= cyl <= zone.end_cyl:
            return zone
    return config.zones[-1]


def lba_to_chs(config: HDDCoreConfig, lba: int) -> tuple[int, int, int, Zone]:
    zone = zone_for_lba(config, lba)
    relative_lba = max(0, min(lba, zone.end_lba) - zone.start_lba)
    blocks_per_cyl = config.num_heads * zone.blocks_per_track
    cyl = zone.start_cyl + (relative_lba // blocks_per_cyl)
    remaining = relative_lba % blocks_per_cyl
    head = remaining // zone.blocks_per_track
    sector = remaining % zone.blocks_per_track
    return cyl, head, sector, zone


def prune_cache(cache_state: CacheState, now: float) -> CacheState:
    return replace(cache_state, spans=tuple(span for span in cache_state.spans if span.expires_at >= now))


def cache_overlap_blocks(cache_state: CacheState, lba: int, blocks: int) -> int:
    """Count the contiguous cached prefix, including adjacent read/write spans."""
    cursor = lba
    for span in sorted(cache_state.spans, key=lambda item: item.start_lba):
        if span.start_lba > cursor:
            break
        cursor = max(cursor, span.end_lba + 1)
        if cursor >= lba + blocks:
            break
    return min(cursor - lba, max(0, blocks))


def remember_read(config: HDDCoreConfig, cache_state: CacheState, lba: int, blocks: int, now: float) -> CacheState:
    pruned = prune_cache(cache_state, now)
    max_window = max(config.read_ahead_blocks * 4, blocks)
    initial_window = max(blocks * 2, config.read_ahead_blocks // 2)
    is_first_read = cache_state.last_read_end_lba < 0
    is_contiguous = lba == cache_state.last_read_end_lba + 1

    if is_first_read or is_contiguous:
        previous_window = cache_state.read_ahead_window_blocks or initial_window
        cache_blocks = min(max_window, max(blocks, previous_window * 2))
    else:
        cache_blocks = max(blocks, min(blocks * 2, max(1, config.read_ahead_blocks // 8)))
    span = CacheSpan(lba, min(config.addressable_blocks - 1, lba + cache_blocks - 1), now + 2.0)
    return replace(
        pruned,
        spans=(*pruned.spans, span),
        last_read_end_lba=lba + blocks - 1,
        read_ahead_window_blocks=cache_blocks,
    )


def remember_cached_write(config: HDDCoreConfig, cache_state: CacheState, lba: int, size_bytes: int, now: float) -> CacheState:
    blocks = max(1, math.ceil(size_bytes / config.block_bytes))
    span = CacheSpan(lba, lba + blocks - 1, now + 1.0)
    pruned = prune_cache(cache_state, now)
    return replace(pruned, spans=(*pruned.spans, span))


def actuator_timing_ms(
    config: HDDCoreConfig, distance: float, head_switch: bool, *, writing: bool = False,
) -> tuple[float, float]:
    """Use one motion/settle budget for the storage and acoustic models."""
    if distance <= 0:
        return (config.head_switch_ms if head_switch else 0.0), 0.0
    motion_ms = config.track_to_track_ms + config.seek_curve_b * math.sqrt(distance)
    if config.drive_profile.name == "desktop_7200_internal":
        # Barracuda 7200.14 section 2.6. Anchor adjacent seeks separately from
        # random seek averages. A tiny virtual disk still has a full stroke.
        if config.total_cylinders >= 128:
            motion_ms = max(motion_ms, 1.0 - config.settle_ms)
        if writing:
            # Allow 0.2 ms more settling, plus slower travel on longer writes.
            excess = max(0.0, motion_ms + config.settle_ms - 1.0)
            motion_ms += 0.8 * excess / max(1.0, config.avg_seek_ms - 1.0)
            return motion_ms * config.aam_seek_penalty, (config.settle_ms + 0.2) * config.aam_seek_penalty
    return motion_ms * config.aam_seek_penalty, config.settle_ms * config.aam_seek_penalty


def calculate_position_latency(
    config: HDDCoreConfig,
    mechanical: MechanicalState,
    target_lba: int,
    block_count: int,
    now: float | None = None,
) -> tuple[float, int, int, int, int, Zone]:
    from .firmware import plan_command

    plan = plan_command(config, mechanical, target_lba, block_count, now=now)
    first = plan.steps[0]
    return (
        plan.total_ms, first.cyl, first.head, first.sector,
        abs(first.cyl - mechanical.current_cyl), first.zone,
    )


def transfer_ms_for_span(config: HDDCoreConfig, start_lba: int, block_count: int) -> float:
    if block_count <= 0:
        return 0.0
    if start_lba < 0 or start_lba >= config.addressable_blocks:
        raise ValueError(f"start LBA {start_lba} is outside the addressable range")
    if block_count > config.addressable_blocks - start_lba:
        raise ValueError(
            f"LBA span [{start_lba}, {start_lba + block_count}) exceeds "
            f"the {config.addressable_blocks}-block addressable range"
        )

    remaining_blocks = block_count
    lba = start_lba
    transfer_ms = 0.0
    while remaining_blocks > 0:
        zone = zone_for_lba(config, lba)
        zone_blocks = min(remaining_blocks, zone.end_lba - lba + 1)
        # Vendor sustained rates are decimal MB/s, not MiB/s.
        transfer_ms += (zone_blocks * config.block_bytes) / (zone.transfer_rate_mbps * 1_000_000) * 1000.0
        remaining_blocks -= zone_blocks
        lba += zone_blocks
    return transfer_ms


def command_overhead_for(config: HDDCoreConfig, op_kind: str, queue_depth: int) -> float:
    base_ms = config.command_overhead_by_kind.get(op_kind, config.command_overhead_ms)
    queue_scale = 1.0
    if op_kind in {"journal", "flush"}:
        queue_scale = 1.25
    elif op_kind in {"metadata", "background"}:
        queue_scale = 0.85
    queue_penalty_ms = max(queue_depth - 1, 0) * config.queue_depth_penalty_ms * queue_scale
    return base_ms + queue_penalty_ms


def allocate_stage_durations(total_ms: float, weights: list[float], minimums: list[float]) -> list[float]:
    total_ms = max(float(total_ms), 0.0)
    if not weights:
        return []

    weight_sum = sum(max(weight, 0.0) for weight in weights)
    safe_weights = [max(weight, 0.0) for weight in weights]
    safe_mins = [max(minimum, 0.0) for minimum in minimums]
    minimum_sum = sum(safe_mins)

    if total_ms <= 0.0:
        return [0.0] * len(weights)

    if minimum_sum > 0.0 and total_ms <= minimum_sum:
        scale = total_ms / minimum_sum
        durations = [minimum * scale for minimum in safe_mins]
    else:
        residual = max(total_ms - minimum_sum, 0.0)
        if weight_sum <= 0.0:
            extra_share = residual / len(safe_weights)
            durations = [minimum + extra_share for minimum in safe_mins]
        else:
            durations = [
                minimum + residual * (weight / weight_sum)
                for weight, minimum in zip(safe_weights, safe_mins, strict=True)
            ]

    durations[-1] = max(0.0, total_ms - sum(durations[:-1]))
    return durations


def background_decision(
    config: HDDCoreConfig,
    mechanical: MechanicalState,
    *,
    transition_active: bool,
    now: float,
    last_idle_calibration_time: float,
    unload_after_s: float,
    low_rpm_after_s: float,
    standby_after_s: float,
) -> BackgroundDecision:
    idle_s = now - mechanical.last_access_time
    if idle_s >= standby_after_s and mechanical.power_state in {"low_rpm_idle", "unloaded_idle", "active"} and not transition_active:
        return BackgroundDecision(rpm=mechanical.current_rpm, should_spindown=True)
    if idle_s >= unload_after_s and mechanical.power_state == "active" and not transition_active:
        return BackgroundDecision(
            rpm=mechanical.current_rpm,
            park=True,
            next_power_state="unloaded_idle",
            next_heads_loaded=False,
            load_unload_delta=1,
        )
    if idle_s >= low_rpm_after_s and mechanical.power_state == "unloaded_idle" and not transition_active:
        return BackgroundDecision(rpm=mechanical.current_rpm, should_low_rpm=True)
    if (
        idle_s >= 8.0
        and mechanical.power_state == "active"
        and not transition_active
        and now - last_idle_calibration_time >= 6.0
    ):
        return BackgroundDecision(
            rpm=mechanical.current_rpm,
            calibrate=True,
            next_idle_calibration_time=now,
        )
    return BackgroundDecision(rpm=mechanical.current_rpm)
