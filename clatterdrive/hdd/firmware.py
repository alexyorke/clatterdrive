"""Drive-side command execution, from actuator acquisition to the last sector."""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..servo import VCM, ServoTrace, run_servo
from ..storage_events import StorageEvent
from .core import HDDCoreConfig, MechanicalState, Zone, actuator_timing_ms, lba_to_chs


@dataclass(frozen=True, slots=True)
class MediaStep:
    lba: int
    count: int
    cyl: int
    head: int
    sector: int
    zone: Zone
    phase: float
    stroke: float
    head_trim: int
    start_ms: float
    motion_ms: float
    settle_ms: float
    servo: ServoTrace | None
    wait_ms: float
    transfer_ms: float
    attempt: int

    @property
    def acquire_ms(self) -> float:
        return self.servo.duration_ms if self.servo else 0.0

    @property
    def end_ms(self) -> float:
        return self.start_ms + self.acquire_ms + self.wait_ms + self.transfer_ms


@dataclass(frozen=True, slots=True)
class CommandPlan:
    steps: tuple[MediaStep, ...]
    final_phase: float

    @property
    def total_ms(self) -> float:
        return self.steps[-1].end_ms


def maintenance_motion(
    config: HDDCoreConfig, cyl: int, mode: str, distance: float, *,
    at: float, rpm: float, power: str, setpoint: float,
) -> tuple[int, StorageEvent]:
    """Bound a calibration stroke or ramp unload to the simulated geometry."""
    last = max(1, config.total_cylinders - 1)
    if mode == "park":
        target = 0
    else:
        span = max(1, round(distance))
        target = min(last, cyl + span) if cyl <= last // 2 else max(0, cyl - span)
    stroke = (target - cyl) / last
    motion, settle = actuator_timing_ms(config, abs(target - cyl), False)
    if mode == "park":
        # Slower controlled unload followed by the mechanical ramp stop.
        motion = max(24.0, 1.4 * motion)
        settle = 1.8
    servo = run_servo(stroke, motion, settle, config.target_rpm, False)
    return target, StorageEvent(
        rpm=rpm, target_rpm=setpoint, emitted_at=at, op_kind="background",
        power_state=power, heads_loaded=mode != "park", servo_mode=mode,
        rpm_sampled=power in {"starting", "spinning_down", "slowing_to_low_rpm"},
        is_spinup=power == "starting", servo_rpm=config.target_rpm,
        target_track=target / last, track_delta=stroke, seek_distance=abs(target - cyl),
        motion_duration_ms=motion, servo_min_settle_ms=settle,
        settle_duration_ms=max(0.0, servo.duration_ms - motion),
        coil_loss_j=servo.copper_loss_j, peak_current_a=max(map(abs, servo.current_a)),
        position_error_nm=servo.final_error_nm,
    )


def _skews(config: HDDCoreConfig, zone: Zone) -> tuple[float, float]:
    # Factory format offsets, in turns. Leave enough room for settle and
    # write qualification at each boundary, rounded up to a whole block.
    period = config.ms_per_rotation
    guard_ms = 7 * period / VCM.wedges
    adjacent_ms = sum(actuator_timing_ms(config, 1, True, writing=True))
    n = zone.blocks_per_track
    head = max(config.track_skew_blocks, math.ceil((config.head_switch_ms + guard_ms) * n / period))
    cylinder = max(config.cylinder_skew_blocks, math.ceil((adjacent_ms + guard_ms) * n / period))
    return head / n, cylinder / n


def sector_phase(config: HDDCoreConfig, cyl: int, head: int, sector: int) -> float:
    """Absolute angular address. The same LBA has the same angle from either direction."""
    origin = 0.0
    for zone in config.zones:
        head_turns, step_turns = _skews(config, zone)
        cyl_turns = (config.num_heads - 1) * head_turns + step_turns
        if cyl <= zone.end_cyl:
            return (origin + (cyl - zone.start_cyl) * cyl_turns
                    + head * head_turns + sector / zone.blocks_per_track) % 1.0
        # A shortened final cylinder need not contain every surface or sector.
        _, last_head, last_sector, _ = lba_to_chs(config, zone.end_lba)
        origin += ((zone.end_cyl - zone.start_cyl) * cyl_turns + last_head * head_turns
                   + (last_sector + 1) / zone.blocks_per_track + step_turns)
    raise ValueError("cylinder outside the medium")


def spindle_phase(config: HDDCoreConfig, state: MechanicalState, now: float | None) -> float:
    phase = state.spindle_phase
    if phase is None:
        phase = sector_phase(config, state.current_cyl, state.current_head, state.current_sector)
    elapsed = max(0.0, now - state.position_updated_at) if now is not None else 0.0
    return (phase + elapsed * state.current_rpm / 60.0) % 1.0


def rotation_wait_ms(phase: float, target: float, period_ms: float) -> float:
    turns = (target - phase) % 1.0
    # A numerically equal wedge must not introduce an extra revolution.
    return 0.0 if turns >= 1.0 - 1e-10 else turns * period_ms


def plan_command(
    config: HDDCoreConfig, state: MechanicalState, lba: int, blocks: int, *,
    now: float | None, writing: bool = False, weak_sectors: tuple[tuple[int, int], ...] = (),
    in_progress_ms: float | None = None,
) -> CommandPlan:
    if lba < 0 or blocks < 1 or lba + blocks > config.addressable_blocks:
        raise ValueError("command outside the addressable range")
    if writing and weak_sectors:
        raise ValueError("read recovery cannot be requested for a write")
    if any(not lba <= block < lba + blocks or tries <= 0 for block, tries in weak_sectors):
        raise ValueError("invalid recovery location or retry count")
    faults = iter(sorted(weak_sectors))
    fault, retries = next(faults, (-1, 0))
    cyl, head = state.current_cyl, state.current_head
    period = config.ms_per_rotation
    phase = spindle_phase(config, state, now)
    elapsed = 0.0
    steps: list[MediaStep] = []
    attempt = 0
    while blocks:
        new_cyl, new_head, sector, zone = lba_to_chs(config, lba)
        n = zone.blocks_per_track
        count = min(blocks, n - sector, zone.end_lba - lba + 1)
        if fault > lba:
            count = min(count, fault - lba)
        elif lba == fault:
            # Re-read exactly this sector, preserving the next defect.
            count = 1
        distance = new_cyl - cyl
        stroke = distance / max(1, config.total_cylinders - 1)
        trim = (new_head > head) - (new_head < head)
        motion, settle = actuator_timing_ms(config, abs(distance), bool(trim), writing=writing)
        servo = None
        if distance or trim:
            servo = run_servo(stroke, motion, settle, config.target_rpm, writing, trim)
        acquired = servo.duration_ms if servo else 0.0
        target = sector_phase(config, new_cyl, new_head, sector)
        wait = rotation_wait_ms(phase + acquired / period, target, period)
        transfer = period * count / n
        if in_progress_ms is not None:
            if writing or servo or weak_sectors or not 0 <= in_progress_ms < period / n:
                raise ValueError("invalid in-flight read")
            # An unbroken read-ahead stream is partway through this sector.
            wait = 0.0
            transfer -= in_progress_ms
            in_progress_ms = None
        step = MediaStep(
            lba, count, new_cyl, new_head, sector, zone, target, stroke, trim,
            elapsed, motion, settle, servo, wait, transfer, attempt,
        )
        steps.append(step)
        elapsed = step.end_ms
        phase = (target + count / n) % 1.0
        cyl, head = new_cyl, new_head
        if lba == fault and retries:
            retries -= 1
            attempt += 1
        else:
            if lba == fault:
                fault, retries = next(faults, (-1, 0))
            attempt = 0
            lba += count
            blocks -= count
    return CommandPlan(tuple(steps), phase)


def predict_access_ms(
    config: HDDCoreConfig, state: MechanicalState, lba: int, now: float, *, writing: bool,
) -> float:
    """Controller's cheap RPO predictor. Never run a full servo simulation per queued tag."""
    cyl, head, sector, _ = lba_to_chs(config, lba)
    motion, settle = actuator_timing_ms(
        config, abs(cyl - state.current_cyl), head != state.current_head, writing=writing,
    )
    tick = config.ms_per_rotation / VCM.wedges
    acquire = 0.0
    if motion:
        acquire = (math.ceil(motion / tick) + max(math.ceil(settle / tick), 4 if writing else 2)) * tick
    phase = spindle_phase(config, state, now) + acquire / config.ms_per_rotation
    target = sector_phase(config, cyl, head, sector)
    return acquire + rotation_wait_ms(phase, target, config.ms_per_rotation)
