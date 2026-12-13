from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from itertools import pairwise

import numpy as np
import numpy.typing as npt
from scipy.signal import lfilter

from .commands import AudioCommand, command_from_event
from .calibration import resolve_drive_modal_calibration
from ..servo import ServoTrace, VCM
from . import physics
from ..profiles import AcousticProfile, DriveProfile
from ..storage_events import StorageEvent


FloatArray = npt.NDArray[np.float64]
ScheduledEvent = tuple[StorageEvent, int]
TAU = physics.TAU
EPS = physics.EPS


@dataclass(frozen=True)
class DiscreteModalBank:
    coeff_xx: FloatArray
    coeff_xv: FloatArray
    coeff_vx: FloatArray
    coeff_vv: FloatArray
    input_gain: FloatArray
    output_gain: FloatArray

    @property
    def size(self) -> int:
        return int(self.output_gain.size)


@dataclass(frozen=True)
class AudioModeBank:
    base: DiscreteModalBank
    cover: DiscreteModalBank
    actuator: DiscreteModalBank
    enclosure: DiscreteModalBank
    desk: DiscreteModalBank
    spindle_harmonics: tuple[int, ...]
    spindle_weights: FloatArray
    direct_gain: float
    running_gain: float
    platter_gain: float
    cover_gain: float
    actuator_gain: float
    structure_gain: float
    enclosure_gain: float
    desk_gain: float
    final_lowpass_alpha: float
    final_highpass_alpha: float
    calibration_id: str
    reference_bucket: str | None
    startup_windage_airborne_gain: float


@dataclass
class PlantState:
    spindle_phase: float = 0.0
    spindle_omega: float = 0.0
    motor_drive: float = 0.0
    actuator_pos: float = 0.52
    actuator_vel: float = 0.0
    actuator_torque: float = 0.0
    motor_reaction: float = 0.0
    running_mix: float = 1.0
    ramp_frames: int = 0
    ramp_omega: float | None = None
    boundary_timer_s: float = 0.0
    windage_low_state: float = 0.0
    windage_high_state: float = 0.0
    bearing_state: float = 0.0
    coil_state: float = 0.0
    wedge_fast_state: float = 0.0
    wedge_slow_state: float = 0.0
    contact_fast_state: float = 0.0
    contact_slow_state: float = 0.0
    base_disp: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    base_vel: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    cover_disp: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    cover_vel: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    actuator_disp: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    actuator_vel_modes: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    enclosure_disp: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    enclosure_vel: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    desk_disp: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    desk_vel: FloatArray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))


@dataclass
class SupervisorState:
    target_rpm: float = 0.0
    power_state: str = "standby"
    startup_elapsed_s: float = 0.0
    servo_mode: str = "idle"
    load_state: str = "parked"
    heads_loaded: bool = False
    is_sequential: bool = False
    is_flush: bool = False
    queue_depth: int = 1
    op_kind: str = "data"
    transfer_activity: float = 0.0
    transfer_remaining_s: float = 0.0
    transfer_delay_s: float = 0.0
    directory_activity: float = 0.0
    fragmentation_activity: float = 0.0
    target_track: float = 0.52
    seek_origin: float = 0.52
    seek_duration_s: float = 0.0
    seek_elapsed_s: float = 0.0
    settle_remaining_s: float = 0.0
    wedge_impulse: float = 0.0
    contact_impulse: float = 0.0
    maintenance_activity: float = 0.0
    retry_activity: float = 0.0
    last_event_signature: int = 0
    last_event_emitted_at: float = -1.0
    repetition_pressure: float = 0.0
    repetition_variant: float = 0.0
    physical_telemetry: bool = False
    media_pass: bool = False
    servo_trace: ServoTrace | None = None
    reaction_gain: float = 0.0


@dataclass
class AudioRenderState:
    fs: int
    sample_clock: int = 0
    deferred_events: list[ScheduledEvent] = field(default_factory=list)
    plant: PlantState = field(default_factory=PlantState)
    supervisor: SupervisorState = field(default_factory=SupervisorState)
    output_lowpass_state: float = 0.0
    output_highpass_state: float = 0.0
    output_highpass_prev_input: float = 0.0

    @property
    def target_rpm(self) -> float:
        return self.supervisor.target_rpm

    @property
    def spindle_omega(self) -> float:
        return self.plant.spindle_omega

    @property
    def servo_mode(self) -> str:
        return self.supervisor.servo_mode


@dataclass
class AudioDiagnosticTrace:
    time_s: FloatArray
    target_rpm: FloatArray
    actual_rpm: FloatArray
    actuator_pos: FloatArray
    actuator_torque: FloatArray
    source_base_force: FloatArray
    source_cover_force: FloatArray
    source_actuator_force: FloatArray
    source_enclosure_force: FloatArray
    source_desk_force: FloatArray
    acoustic_airborne: FloatArray
    acoustic_structure: FloatArray
    windage: FloatArray
    bearing: FloatArray
    spindle_tone: FloatArray
    wedge_force: FloatArray
    contact_force: FloatArray
    structure_base_velocity: FloatArray
    structure_cover_velocity: FloatArray
    structure_enclosure_velocity: FloatArray
    structure_desk_velocity: FloatArray
    output: FloatArray


@dataclass
class RenderBlockResult:
    state: AudioRenderState
    samples: FloatArray
    diagnostics: AudioDiagnosticTrace


def _clamp(value: float, lo: float, hi: float) -> float:
    return physics.clamp(value, lo, hi)


def _one_pole_alpha(cutoff_hz: float, sample_rate: int) -> float:
    return physics.one_pole_alpha(cutoff_hz, sample_rate)


def _configure_modes(
    definitions: tuple[tuple[float, float, float], ...],
    *,
    sample_rate: int,
    freq_scale: float,
    gain_scale: float,
    input_scale: float,
) -> DiscreteModalBank:
    frequencies = np.asarray([definition[0] * freq_scale for definition in definitions], dtype=np.float64)
    damping = np.asarray([definition[1] for definition in definitions], dtype=np.float64)
    output_gain = np.asarray([definition[2] * gain_scale for definition in definitions], dtype=np.float64)
    wn = TAU * frequencies
    decay = np.exp(-damping * wn / sample_rate)
    wd = wn * np.sqrt(np.maximum(1.0 - damping**2, 1e-6))
    theta = wd / sample_rate
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    coeff_xx = decay * (cos_theta + (damping * wn / np.maximum(wd, EPS)) * sin_theta)
    coeff_xv = decay * (sin_theta / np.maximum(wd, EPS))
    coeff_vx = -decay * ((wn**2 / np.maximum(wd, EPS)) * sin_theta)
    coeff_vv = decay * (cos_theta - (damping * wn / np.maximum(wd, EPS)) * sin_theta)
    # Force acts for dt seconds; a fixed velocity kick per sample made a
    # structure driven at 48 kHz louder than the same structure at 22.05 kHz.
    input_gain = (44100.0 / sample_rate) * 0.00135 * input_scale * np.maximum(output_gain, 0.12)
    return DiscreteModalBank(
        coeff_xx=coeff_xx,
        coeff_xv=coeff_xv,
        coeff_vx=coeff_vx,
        coeff_vv=coeff_vv,
        input_gain=input_gain,
        output_gain=output_gain,
    )


def build_mode_bank(
    drive_profile: DriveProfile,
    sample_rate: int,
    acoustic_profile: AcousticProfile,
) -> AudioModeBank:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    calibration = resolve_drive_modal_calibration(drive_profile.name)
    enclosure_modes = (
        (58.0, 0.120, 0.54),
        (96.0, 0.104, 0.60),
        (146.0, 0.088, 0.42),
        (220.0, 0.074, 0.22),
    )
    desk_modes = (
        (44.0, 0.135, 0.72),
        (82.0, 0.110, 0.62),
        (142.0, 0.094, 0.36),
    )
    spindle_weights = np.asarray(drive_profile.spindle_harmonic_weights, dtype=np.float64)
    spindle_weights /= max(float(np.sum(spindle_weights)), EPS)
    base_gain_scale = acoustic_profile.structure_gain * 0.62
    cover_gain_scale = acoustic_profile.cover_gain * acoustic_profile.enclosure_coupling
    enclosure_gain_scale = acoustic_profile.structure_gain * acoustic_profile.enclosure_radiation_gain
    desk_gain_scale = acoustic_profile.structure_gain * acoustic_profile.table_radiation_gain
    actuator_gain_scale = acoustic_profile.actuator_gain * drive_profile.actuator_gain_scale
    return AudioModeBank(
        base=_configure_modes(
            calibration.base_modes,
            sample_rate=sample_rate,
            freq_scale=0.96 + 0.05 * drive_profile.cover_frequency_scale,
            gain_scale=base_gain_scale,
            input_scale=1.5,
        ),
        cover=_configure_modes(
            calibration.cover_modes,
            sample_rate=sample_rate,
            freq_scale=drive_profile.cover_frequency_scale,
            gain_scale=cover_gain_scale,
            input_scale=0.88,
        ),
        actuator=_configure_modes(
            calibration.actuator_modes,
            sample_rate=sample_rate,
            freq_scale=drive_profile.actuator_frequency_scale,
            gain_scale=actuator_gain_scale,
            input_scale=1.9,
        ),
        enclosure=_configure_modes(
            enclosure_modes,
            sample_rate=sample_rate,
            freq_scale=acoustic_profile.enclosure_resonance_scale,
            gain_scale=enclosure_gain_scale,
            input_scale=1.12,
        ),
        desk=_configure_modes(
            desk_modes,
            sample_rate=sample_rate,
            freq_scale=acoustic_profile.table_resonance_scale,
            gain_scale=desk_gain_scale,
            input_scale=1.5,
        ),
        spindle_harmonics=drive_profile.spindle_harmonics,
        spindle_weights=spindle_weights,
        direct_gain=acoustic_profile.direct_gain * acoustic_profile.output_gain,
        # Equalize the running paths after replacing the rectified servo
        # signal. Keep the separate startup reference calibration intact.
        running_gain=acoustic_profile.running_gain,
        platter_gain=acoustic_profile.platter_gain,
        cover_gain=acoustic_profile.cover_gain,
        actuator_gain=acoustic_profile.actuator_gain,
        structure_gain=acoustic_profile.structure_gain,
        enclosure_gain=acoustic_profile.enclosure_radiation_gain,
        desk_gain=acoustic_profile.table_radiation_gain,
        final_lowpass_alpha=_one_pole_alpha(acoustic_profile.final_lowpass_hz, sample_rate),
        final_highpass_alpha=_one_pole_alpha(acoustic_profile.final_highpass_hz, sample_rate),
        calibration_id=calibration.calibration_id,
        reference_bucket=calibration.reference_bucket,
        startup_windage_airborne_gain=drive_profile.startup_windage_airborne_gain,
    )


def _zeros(size: int) -> FloatArray:
    return np.zeros(size, dtype=np.float64)


def initialize_render_state(
    sample_rate: int,
    mode_bank: AudioModeBank,
    acoustic_profile: AcousticProfile,
) -> AudioRenderState:
    del acoustic_profile
    return AudioRenderState(
        fs=sample_rate,
        plant=PlantState(
            base_disp=_zeros(mode_bank.base.size),
            base_vel=_zeros(mode_bank.base.size),
            cover_disp=_zeros(mode_bank.cover.size),
            cover_vel=_zeros(mode_bank.cover.size),
            actuator_disp=_zeros(mode_bank.actuator.size),
            actuator_vel_modes=_zeros(mode_bank.actuator.size),
            enclosure_disp=_zeros(mode_bank.enclosure.size),
            enclosure_vel=_zeros(mode_bank.enclosure.size),
            desk_disp=_zeros(mode_bank.desk.size),
            desk_vel=_zeros(mode_bank.desk.size),
        ),
    )


def reinitialize_mode_state(
    state: AudioRenderState,
    mode_bank: AudioModeBank,
    acoustic_profile: AcousticProfile,
) -> AudioRenderState:
    # Only the resonator coordinates depend on modal bank dimensions. Keep
    # every other dynamic state, including in-flight motion and pending events.
    modes = initialize_render_state(state.fs, mode_bank, acoustic_profile).plant
    plant = replace(
        state.plant,
        base_disp=modes.base_disp, base_vel=modes.base_vel,
        cover_disp=modes.cover_disp, cover_vel=modes.cover_vel,
        actuator_disp=modes.actuator_disp, actuator_vel_modes=modes.actuator_vel_modes,
        enclosure_disp=modes.enclosure_disp, enclosure_vel=modes.enclosure_vel,
        desk_disp=modes.desk_disp, desk_vel=modes.desk_vel,
    )
    return replace(
        state, plant=plant, supervisor=replace(state.supervisor),
        deferred_events=state.deferred_events.copy(),
    )


def _empty_trace() -> AudioDiagnosticTrace:
    empty = np.zeros(0, dtype=np.float64)
    return AudioDiagnosticTrace(**{trace_field.name: empty for trace_field in fields(AudioDiagnosticTrace)})


def concatenate_diagnostic_traces(traces: Sequence[AudioDiagnosticTrace]) -> AudioDiagnosticTrace:
    if not traces:
        return _empty_trace()
    return AudioDiagnosticTrace(
        **{
            trace_field.name: np.concatenate([getattr(trace, trace_field.name) for trace in traces])
            for trace_field in fields(AudioDiagnosticTrace)
        }
    )


def _startup_active(
    plant: PlantState,
    supervisor: SupervisorState,
    target_omega: float,
) -> bool:
    if target_omega <= EPS or supervisor.heads_loaded:
        return False
    if supervisor.power_state == "starting":
        return True
    return supervisor.servo_mode == "idle" and plant.spindle_omega < target_omega * 0.992


def _apply_command(
    state: AudioRenderState,
    command: AudioCommand,
    drive_profile: DriveProfile,
) -> AudioRenderState:
    plant = state.plant
    supervisor = state.supervisor
    previous_heads_loaded = supervisor.heads_loaded
    previous_power_state = supervisor.power_state
    first_event = supervisor.last_event_emitted_at < 0.0
    previous_track = supervisor.target_track
    if command.target_track is not None:
        # A transfer can cross cylinders. The next seek starts from its
        # reported source, not necessarily from the previous initial LBA.
        previous_track = _clamp(command.target_track - command.track_delta, 0.0, 1.0)
        plant.actuator_pos = previous_track
        plant.actuator_vel = 0.0
    emitted_gap_s = (
        command.emitted_at - supervisor.last_event_emitted_at
        if not first_event
        else math.inf
    )
    repeated_pattern = (
        command.event_signature == supervisor.last_event_signature
        and 0.0 <= emitted_gap_s <= 0.45
    )
    if repeated_pattern:
        supervisor.repetition_pressure = min(1.0, supervisor.repetition_pressure * 0.60 + 0.34)
        variant_cycle = (-0.85, -0.20, 0.45, 0.95)
        cycle_index = int(supervisor.repetition_pressure * 4.0 + abs(previous_track) * 17.0)
        supervisor.repetition_variant = variant_cycle[cycle_index % len(variant_cycle)]
    else:
        supervisor.repetition_pressure *= 0.28
        supervisor.repetition_variant *= 0.35
    supervisor.last_event_signature = command.event_signature
    supervisor.last_event_emitted_at = command.emitted_at
    supervisor.target_rpm = max(float(command.target_rpm), 0.0)
    # The storage model has already integrated a speed trace. Interpolate
    # its samples with continuous phase instead of applying a second ramp.
    if command.sampled_rpm is not None:
        if first_event and command.power_state in {"spinning_down", "slowing_to_low_rpm"}:
            # Joining an already-running drive must not create a full-speed
            # acceleration pulse at the start of a coast-down trace.
            plant.spindle_omega = command.sampled_rpm * TAU / 60.0
        plant.ramp_omega = command.sampled_rpm * TAU / 60.0
        plant.ramp_frames = max(1, round(state.fs * _clamp(emitted_gap_s, 0.003, 0.010)))
    else:
        plant.ramp_omega = None
        plant.ramp_frames = 0
        plant.motor_reaction = 0.0
    supervisor.power_state = command.power_state
    if command.sampled_rpm is not None and command.heads_loaded and command.power_state == "starting":
        supervisor.power_state = "active"
    elif command.is_spinup and previous_power_state != "starting":
        supervisor.startup_elapsed_s = 0.0

    if command.sampled_rpm is not None and command.servo_mode == "idle" and (
        supervisor.load_state == "parking"
        or (command.heads_loaded and previous_heads_loaded and supervisor.servo_mode in {"seek", "calibration", "settle"})
    ):
        # Speed samples arrive more frequently than a full seek or unload.
        return state
    supervisor.queue_depth = max(1, int(command.queue_depth))
    supervisor.op_kind = command.op_kind
    supervisor.physical_telemetry = command.target_track is not None
    supervisor.media_pass = command.media_pass
    supervisor.servo_trace = command.servo_trace
    supervisor.reaction_gain = drive_profile.reaction_gain
    if supervisor.physical_telemetry or command.sampled_rpm is not None:
        supervisor.repetition_pressure = 0.0
        supervisor.repetition_variant = 0.0
    supervisor.transfer_activity = float(command.transfer_activity) * (
        1.0 + 0.09 * supervisor.repetition_pressure * supervisor.repetition_variant
    )
    supervisor.transfer_remaining_s = max(supervisor.transfer_remaining_s, command.transfer_duration_s)
    if supervisor.physical_telemetry:
        supervisor.transfer_remaining_s = command.transfer_duration_s
        supervisor.transfer_delay_s = command.transfer_delay_s
        plant.boundary_timer_s = physics.sequential_track_interval(command.target_rpm, 1.0) * (1.0 - command.track_phase)
    supervisor.directory_activity = (
        min(1.0, math.log2(command.directory_entry_count + 1) / 11.0)
        if command.directory_entry_count > 0
        else 0.0
    )
    supervisor.fragmentation_activity = (
        min(1.0, math.log2(command.fragmentation_score + 1) / 4.0)
        if command.fragmentation_score > 1
        else 0.0
    )
    supervisor.is_sequential = bool(command.is_sequential)
    supervisor.is_flush = bool(command.is_flush)
    supervisor.maintenance_activity = 0.55 if command.maintenance else 0.0
    supervisor.retry_activity = 0.70 if command.retry else 0.0
    supervisor.heads_loaded = bool(
        command.heads_loaded and supervisor.power_state not in {"standby", "starting"}
        and command.servo_mode != "park"
    )
    supervisor.load_state = "loaded" if supervisor.heads_loaded else "parked"
    if not supervisor.heads_loaded or command.sampled_rpm is not None:
        supervisor.transfer_activity = 0.0
        supervisor.transfer_remaining_s = 0.0
        supervisor.transfer_delay_s = 0.0
    if not previous_heads_loaded and supervisor.heads_loaded and not first_event:
        supervisor.contact_impulse += physics.head_load_contact_force(False, True)
    if command.sampled_rpm is None and supervisor.power_state == "active" and supervisor.target_rpm > 0.0:
        plant.spindle_omega = supervisor.target_rpm * TAU / 60.0
    if supervisor.power_state == "standby":
        supervisor.target_rpm = 0.0

    servo_mode = command.servo_mode or "idle"
    if not supervisor.heads_loaded and servo_mode != "park":
        servo_mode = "idle"
    supervisor.servo_mode = servo_mode
    media_event_forces = physics.head_media_event_forces(
        op_kind=command.op_kind,
        directory_activity=supervisor.directory_activity,
        fragmentation_activity=supervisor.fragmentation_activity,
        repetition_pressure=supervisor.repetition_pressure,
        repetition_variant=supervisor.repetition_variant,
    )
    if not supervisor.physical_telemetry and supervisor.heads_loaded:
        supervisor.wedge_impulse += media_event_forces.wedge
    supervisor.contact_impulse += media_event_forces.contact

    if command.servo_trace is not None and command.target_track is not None:
        supervisor.seek_origin = plant.actuator_pos
        supervisor.target_track = command.target_track
        supervisor.seek_duration_s = command.servo_trace.duration_ms * 0.001
        supervisor.seek_elapsed_s = 0.0
        supervisor.settle_remaining_s = 0.0
        if servo_mode == "park":
            supervisor.load_state = "parking"
            supervisor.heads_loaded = False
    elif servo_mode == "park":
        supervisor.seek_origin = plant.actuator_pos
        supervisor.target_track = 0.04
        supervisor.seek_duration_s = max(command.motion_duration_s, 0.024)
        supervisor.seek_elapsed_s = 0.0
        supervisor.settle_remaining_s = max(command.settle_duration_s, 0.010)
        supervisor.wedge_impulse += physics.actuator_latch_event_force(servo_mode)
        supervisor.load_state = "parking"
        supervisor.heads_loaded = False
    elif servo_mode == "calibration":
        calibration_target = 0.5 if plant.actuator_pos < 0.5 else 0.45
        supervisor.seek_origin = plant.actuator_pos
        supervisor.target_track = calibration_target
        supervisor.seek_duration_s = max(command.motion_duration_s, 0.014)
        supervisor.seek_elapsed_s = 0.0
        supervisor.settle_remaining_s = max(command.settle_duration_s, 0.006)
        supervisor.wedge_impulse += physics.actuator_latch_event_force(servo_mode)
    elif servo_mode in {"seek", "track"} and command.target_track is not None:
        supervisor.seek_origin = plant.actuator_pos
        supervisor.target_track = _clamp(command.target_track, 0.0, 1.0)
        supervisor.seek_duration_s = command.motion_duration_s
        supervisor.seek_elapsed_s = 0.0
        supervisor.settle_remaining_s = command.settle_duration_s
        if servo_mode == "seek" and command.track_delta == 0.0 and command.motion_duration_s > 0.0:
            # A head switch incurs a fine positioning correction, no radial flight.
            supervisor.wedge_impulse += 0.20 * drive_profile.boundary_excitation_gain
    elif servo_mode in {"seek", "track"}:
        delta = command.track_delta
        if abs(delta) < 0.015 and servo_mode == "seek" and command.sampled_rpm is None:
            delta = math.copysign(0.06, delta if delta != 0.0 else 1.0)
        if supervisor.repetition_pressure > 0.0 and command.op_kind in {"data", "writeback", "metadata"}:
            delta += 0.020 * supervisor.repetition_pressure * supervisor.repetition_variant
        # Unsigned legacy seek distances must not pin the arm to an end stop.
        if previous_track + delta > 0.96:
            delta = -delta
        target = _clamp(previous_track + delta, 0.04, 0.96)
        supervisor.seek_origin = plant.actuator_pos
        supervisor.target_track = target
        seek_duration_s = max(
            command.motion_duration_s,
            drive_profile.track_to_track_ms / 1000.0 + 0.010 * abs(delta),
        )
        seek_duration_s *= 1.0 + 0.10 * supervisor.repetition_pressure * max(0.0, supervisor.repetition_variant)
        supervisor.seek_duration_s = seek_duration_s
        supervisor.seek_elapsed_s = 0.0
        settle_duration_s = max(command.settle_duration_s, 0.004 if servo_mode == "track" else 0.009)
        settle_duration_s *= 1.0 + 0.14 * supervisor.repetition_pressure * max(0.0, -supervisor.repetition_variant)
        supervisor.settle_remaining_s = settle_duration_s
    else:
        supervisor.target_track = command.target_track if command.target_track is not None else previous_track
        supervisor.seek_origin = plant.actuator_pos
        supervisor.seek_duration_s = 0.0
        supervisor.seek_elapsed_s = 0.0
        supervisor.settle_remaining_s = max(command.settle_duration_s, 0.0)

    return state


def apply_event(
    state: AudioRenderState,
    event: StorageEvent,
    mode_bank: AudioModeBank,
    drive_profile: DriveProfile,
    start_frame: int = 0,
) -> AudioRenderState:
    del mode_bank
    if start_frame > 0:
        state.deferred_events.append((event, int(start_frame)))
        return state
    command = command_from_event(event)
    return _apply_command(state, command, drive_profile)


def _advance_actuator(plant: PlantState, supervisor: SupervisorState, dt: float) -> None:
    if supervisor.seek_elapsed_s < supervisor.seek_duration_s:
        supervisor.seek_elapsed_s = min(supervisor.seek_duration_s, supervisor.seek_elapsed_s + dt)
        trace = supervisor.servo_trace
        if trace is not None:
            # Resample controller telemetry without quantizing motion to PCM.
            tick = supervisor.seek_elapsed_s / trace.tick_s
            left = min(int(tick), len(trace.position) - 2)
            fraction = min(1.0, tick - left)
            plant.actuator_pos = supervisor.seek_origin + (
                (1.0 - fraction) * trace.position[left] + fraction * trace.position[left + 1]
            )
            plant.actuator_vel = (1.0 - fraction) * trace.velocity[left] + fraction * trace.velocity[left + 1]
            current = (1.0 - fraction) * trace.current_a[left] + fraction * trace.current_a[left + 1]
            torque = VCM.torque_nm_a * current
        else:
            plant.actuator_pos, plant.actuator_vel, torque = physics.seek_motion(
                supervisor.seek_origin, supervisor.target_track,
                supervisor.seek_elapsed_s, supervisor.seek_duration_s,
            )
    else:
        torque = 0.0
        plant.actuator_vel = 0.0
        plant.actuator_pos = supervisor.target_track
        if supervisor.servo_mode in {"seek", "park", "calibration"}:
            supervisor.servo_mode = "settle"
        if supervisor.servo_mode == "settle":
            supervisor.settle_remaining_s = max(0.0, supervisor.settle_remaining_s - dt)
            if supervisor.settle_remaining_s <= 0.0:
                supervisor.servo_mode = "idle"
                if supervisor.load_state == "parking":
                    supervisor.load_state = "parked"
                    supervisor.contact_impulse += physics.park_stop_contact_force()
                elif supervisor.is_sequential and supervisor.transfer_activity > 0.2:
                    supervisor.servo_mode = "track"
    if torque != plant.actuator_torque:
        if supervisor.servo_trace is not None:
            # Reaction torque from the stator couples through the mount.
            supervisor.wedge_impulse += (torque - plant.actuator_torque) * supervisor.reaction_gain
        else:
            supervisor.wedge_impulse += physics.voice_coil_force_transfer(
                torque - plant.actuator_torque, supervisor.servo_mode,
            )
        plant.actuator_torque = torque


def _step_modal_bank(
    bank: DiscreteModalBank,
    displacement: FloatArray,
    velocity: FloatArray,
    force: float,
) -> tuple[FloatArray, FloatArray, float]:
    return physics.step_modal_bank(bank, displacement, velocity, force)


def _step_reaction_mode(
    fast_state: float,
    slow_state: float,
    *,
    excitation: float,
    dt: float,
    fast_tau_s: float,
    slow_tau_s: float,
    slow_input_scale: float,
) -> tuple[float, float, float]:
    return physics.step_stiffness_damping_contact(
        fast_state,
        slow_state,
        excitation=excitation,
        dt=dt,
        fast_tau_s=fast_tau_s,
        slow_tau_s=slow_tau_s,
        slow_input_scale=slow_input_scale,
    )


def _filter_modal_block(
    bank: DiscreteModalBank,
    displacement: FloatArray,
    velocity: FloatArray,
    force: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Run the same two-state resonators as compiled second-order filters.

    Cayley-Hamilton gives denominator [1, -trace(A), det(A)]. Initial
    filter delays encode the existing displacement/velocity, including kicks.
    No modal feedback enters the motor/servo model, so batching is exact
    apart from floating-point roundoff.
    """
    signal = np.zeros_like(force)
    next_x = displacement.copy()
    next_v = velocity.copy()
    for mode in range(bank.size):
        a, b = bank.coeff_xx[mode], bank.coeff_xv[mode]
        c, d = bank.coeff_vx[mode], bank.coeff_vv[mode]
        gain = bank.input_gain[mode]
        determinant = a * d - b * c
        denominator = [1.0, -(a + d), determinant]
        x, v = displacement[mode], velocity[mode]
        positions, _ = lfilter(
            [b * gain, 0.0, 0.0], denominator, force,
            zi=[a * x + b * v, -determinant * x],
        )
        velocities, _ = lfilter(
            [d * gain, -determinant * gain, 0.0], denominator, force,
            zi=[c * x + d * v, -determinant * v],
        )
        next_x[mode], next_v[mode] = positions[-1], velocities[-1]
        signal += velocities * bank.output_gain[mode]
    return next_x, next_v, signal


def _batch_sources(
    state: AudioRenderState, bank: AudioModeBank, drive: DriveProfile,
    acoustic: AcousticProfile, mechanics: FloatArray,
    bearing_raw: FloatArray, windage_raw: FloatArray,
) -> FloatArray:
    """Batch feed-forward noise/rotor radiation; scalar diagnostics are the oracle."""
    torque, wedge, contact, coil, transfer, directory, fragmentation, ramp, phase, rpm, startup, rotor_gain = mechanics
    active = startup.astype(bool)
    plant = state.plant
    windage = np.empty_like(rpm)
    bearing = np.empty_like(rpm)
    # A startup transition can occur inside a block. Preserve its exact sample
    # and carry filter states between spans rather than smoothing the boundary.
    edges = np.concatenate(([0], np.flatnonzero(np.diff(startup)) + 1, [len(rpm)]))
    for left, right in pairwise(edges):
        starting = bool(active[left])
        rate = 22050 if starting else 44100
        scale = math.sqrt(state.fs / rate)
        low_alpha = physics.resample_alpha(drive.startup_windage_low_alpha if starting else 0.020, state.fs, rate)
        high_alpha = physics.resample_alpha(drive.startup_windage_high_alpha if starting else 0.130, state.fs, rate)
        bearing_alpha = physics.resample_alpha(0.010 if starting else 0.060, state.fs, rate)
        low, _ = lfilter([low_alpha], [1, -(1-low_alpha)], windage_raw[left:right] * scale,
                         zi=[(1-low_alpha) * plant.windage_low_state])
        high, _ = lfilter([high_alpha], [1, -(1-high_alpha)], low,
                          zi=[(1-high_alpha) * plant.windage_high_state])
        vibration, _ = lfilter([bearing_alpha], [1, -(1-bearing_alpha)], bearing_raw[left:right] * scale,
                               zi=[(1-bearing_alpha) * plant.bearing_state])
        plant.windage_low_state, plant.windage_high_state = float(low[-1]), float(high[-1])
        plant.bearing_state = float(vibration[-1])
        speed = rpm[left:right]
        flow_gain = (0.002 * speed + drive.startup_windage_strength * speed**4 * speed**0.8
                     if starting else 0.010 * speed + 0.18 * speed**2)
        bearing_gain = (0.002 * speed + 0.012 * speed**3 if starting else 0.006 * speed + 0.034 * speed**1.25)
        windage[left:right] = (low-high) * flow_gain * drive.windage_gain
        bearing[left:right] = vibration * bearing_gain * drive.bearing_gain
    tone = np.zeros_like(rpm)
    # The rotating assembly amplitude-modulates the turbulent airflow.
    # A higher motor order follows shaft angle, with a small bearing ripple.
    windage *= np.where(active, 1.0, 2.6 + 0.36 * np.sin(phase))
    offsets = np.linspace(0.15, 1.4, len(bank.spindle_harmonics))
    for harmonic, weight, offset in zip(bank.spindle_harmonics, bank.spindle_weights, offsets, strict=True):
        runout = np.where(active, rpm ** (0.55 * max(harmonic - 1, 0)), 1.0)
        tone += weight * runout * np.sin(phase * harmonic + offset)
    winding = drive.startup_winding_gain * np.maximum(0.0, 1.0 - rpm) * (
        np.sin(6 * phase) + 0.35 * np.sin(12 * phase)
    )
    tone = np.where(active, tone + winding, drive.platter_gain_scale * (
        tone + 0.045 * np.sin(6 * phase + 120 * bearing)
        + 0.026 * np.sin(12 * phase + 240 * bearing)
    ))
    if plant.ramp_omega is not None and state.supervisor.power_state == "starting":
        tone += winding
    tone *= np.minimum(rpm, 1.0) * np.where(active, 0.005 + 0.018 * rpm**2, 0.012 + 0.040 * rpm**2) * bank.platter_gain
    tone *= rotor_gain
    windage *= rotor_gain
    bearing *= rotor_gain
    flow = drive.startup_windage_structure_scale * windage
    base = np.where(active, 1.55*torque + 0.14*tone*ramp + 0.06*bearing + 0.03*flow,
                    0.58*torque + 0.36*wedge + 0.42*contact + 0.16*bearing + 0.10*tone)
    cover = np.where(active, 0.44*torque + 0.08*tone*ramp + 0.03*flow + 0.02*bearing,
                     0.24*torque + 0.34*wedge + 0.20*contact + 0.14*windage)
    actuator = np.where(active, 0.0, 0.24*wedge + coil + 0.10*contact
                         + 0.06*transfer + 0.045*directory + 0.055*fragmentation)
    enclosure = acoustic.enclosure_coupling * np.where(active, 0.52*base + 0.22*cover, 0.30*base + 0.20*cover)
    enclosure += acoustic.internal_air_coupling * np.where(active, 0.04*flow + 0.04*tone, 0.14*windage + 0.08*tone)
    desk = acoustic.desk_coupling * np.where(active, 0.94*base + 0.20*cover,
                                            0.44*base + 0.18*cover + 0.58*wedge + 0.26*contact)
    return np.array([base, cover, actuator, enclosure, desk, tone, windage, bearing, rpm, startup])


def _finish_acoustic_block(
    state: AudioRenderState, bank: AudioModeBank,
    acoustic: AcousticProfile, inputs: FloatArray,
) -> FloatArray:
    plant = state.plant
    signals = []
    for name, velocity_name, force in zip(
        ("base", "cover", "actuator", "enclosure", "desk"),
        ("base_vel", "cover_vel", "actuator_vel_modes", "enclosure_vel", "desk_vel"),
        inputs[:5], strict=True,
    ):
        x, v, signal = _filter_modal_block(
            getattr(bank, name), getattr(plant, name + "_disp"),
            getattr(plant, velocity_name), force,
        )
        setattr(plant, name + "_disp", x)
        setattr(plant, velocity_name, v)
        signals.append(signal)
    base, cover, actuator, enclosure, desk = signals
    tone, windage, bearing, rpm, startup = inputs[5:]
    active = startup.astype(bool)
    structure = bank.structure_gain * np.where(
        active, 1.72 * base + 0.78 * cover + 1.02 * enclosure + 1.42 * desk,
        base + cover + enclosure + desk,
    )
    airborne = np.where(
        active,
        bank.direct_gain * rpm**2 * (0.16 * tone + bank.startup_windage_airborne_gain * windage + 0.03 * bearing)
        + 0.07 * bank.cover_gain * cover,
        bank.direct_gain * (0.18 * tone + 0.22 * windage + 0.12 * bearing)
        + 0.12 * bank.cover_gain * cover + 0.22 * bank.actuator_gain * actuator,
    )
    mixed = (airborne + structure) * np.where(active, 1.0, bank.running_gain)
    hp_decay = 1.0 - bank.final_highpass_alpha
    highpass, _ = lfilter(
        [1.0, -1.0], [1.0, -hp_decay], mixed,
        zi=[hp_decay * state.output_highpass_state - state.output_highpass_prev_input],
    )
    lp_decay = 1.0 - bank.final_lowpass_alpha
    lowpass, _ = lfilter(
        [bank.final_lowpass_alpha], [1.0, -lp_decay], highpass,
        zi=[lp_decay * state.output_lowpass_state],
    )
    state.output_highpass_prev_input = float(mixed[-1])
    state.output_highpass_state = float(highpass[-1])
    state.output_lowpass_state = float(lowpass[-1])
    return lowpass * 2.0 * acoustic.output_gain


def _render_segment_internal(
    state: AudioRenderState,
    mode_bank: AudioModeBank,
    drive_profile: DriveProfile,
    acoustic_profile: AcousticProfile,
    frames: int,
    *,
    bearing_noise_raw: FloatArray,
    windage_noise_raw: FloatArray,
    with_diagnostics: bool,
) -> RenderBlockResult:
    if frames <= 0:
        return RenderBlockResult(state=state, samples=np.zeros(0, dtype=np.float64), diagnostics=_empty_trace())

    dt = 1.0 / state.fs
    samples = np.zeros(frames, dtype=np.float64)
    acoustic_inputs = np.empty((12, frames), dtype=np.float64) if not with_diagnostics else None
    diagnostics = _empty_trace()
    if with_diagnostics:
        diagnostics = AudioDiagnosticTrace(
            time_s=(state.sample_clock + np.arange(frames, dtype=np.float64)) / state.fs,
            target_rpm=np.zeros(frames, dtype=np.float64),
            actual_rpm=np.zeros(frames, dtype=np.float64),
            actuator_pos=np.zeros(frames, dtype=np.float64),
            actuator_torque=np.zeros(frames, dtype=np.float64),
            source_base_force=np.zeros(frames, dtype=np.float64),
            source_cover_force=np.zeros(frames, dtype=np.float64),
            source_actuator_force=np.zeros(frames, dtype=np.float64),
            source_enclosure_force=np.zeros(frames, dtype=np.float64),
            source_desk_force=np.zeros(frames, dtype=np.float64),
            acoustic_airborne=np.zeros(frames, dtype=np.float64),
            acoustic_structure=np.zeros(frames, dtype=np.float64),
            windage=np.zeros(frames, dtype=np.float64),
            bearing=np.zeros(frames, dtype=np.float64),
            spindle_tone=np.zeros(frames, dtype=np.float64),
            wedge_force=np.zeros(frames, dtype=np.float64),
            contact_force=np.zeros(frames, dtype=np.float64),
            structure_base_velocity=np.zeros(frames, dtype=np.float64),
            structure_cover_velocity=np.zeros(frames, dtype=np.float64),
            structure_enclosure_velocity=np.zeros(frames, dtype=np.float64),
            structure_desk_velocity=np.zeros(frames, dtype=np.float64),
            output=np.zeros(frames, dtype=np.float64),
        )

    plant = state.plant
    supervisor = state.supervisor
    target_omega = supervisor.target_rpm * TAU / 60.0
    harmonic_phases = np.linspace(0.15, 1.4, len(mode_bank.spindle_harmonics), dtype=np.float64)
    # Legacy decay constants were calibrated at 44.1 kHz.
    decays = {value: value ** (44100.0 / state.fs) for value in (
        0.9991, 0.9988, 0.9990, 0.9992, 0.96, 0.95,
    )}
    nominal_omega = drive_profile.rpm * TAU / 60.0
    coil_alpha = _one_pole_alpha(1800.0, state.fs)
    reaction_alpha = 1.0 - math.exp(-dt / 0.016)
    run_alpha = 1.0 - math.exp(-dt / 0.080)
    # Match the fundamental across the switch from the startup response to
    # the running response, then bring in windage and the higher motor orders.
    running_level = 0.18 * 0.052 * mode_bank.running_gain * drive_profile.platter_gain_scale
    initial_gain = min(1.0, (0.16 * 0.023) / max(running_level, EPS))
    drive_alphas = {False: 1.0 - math.exp(-dt / 0.08), True: 1.0 - math.exp(-dt / 0.22)}

    for index in range(frames):
        target_omega = supervisor.target_rpm * TAU / 60.0
        if plant.ramp_omega is not None:
            previous = plant.spindle_omega
            if plant.ramp_frames > 0:
                plant.spindle_omega += (plant.ramp_omega - previous) / plant.ramp_frames
                plant.ramp_frames -= 1
            plant.spindle_phase = (plant.spindle_phase + 0.5 * (plant.spindle_omega + previous) * dt) % TAU
            rpm_norm = _clamp(plant.spindle_omega / nominal_omega, 0.0, 1.35)
            drive_target = _clamp(1.0 - rpm_norm, 0.0, 1.0) if target_omega > previous else 0.0
            plant.motor_drive += (drive_target - plant.motor_drive) * drive_alphas[supervisor.power_state == "starting"]
            # A sampled derivative is noisy at irregular trace boundaries.
            # Smooth only the chassis reaction, never the integrated phase.
            reaction = drive_profile.spindle_inertia_scale * (plant.spindle_omega - previous) / dt
            plant.motor_reaction += (reaction - plant.motor_reaction) * reaction_alpha
            motor_reaction = plant.motor_reaction
        elif not with_diagnostics and plant.spindle_omega == target_omega:
            # Exact equilibrium, not an epsilon snap: motor and drag cancel.
            plant.motor_drive += -plant.motor_drive * drive_alphas[supervisor.power_state == "starting"]
            plant.spindle_phase = (plant.spindle_phase + target_omega * dt) % TAU
            rpm_norm = _clamp(target_omega / max(nominal_omega, EPS), 0.0, 1.35)
            motor_reaction = 0.0
        else:
            spindle_step = physics.step_spindle_motor(
                plant.spindle_omega, plant.motor_drive, target_omega=target_omega,
                nominal_omega=nominal_omega, power_state=supervisor.power_state,
                spinup_ms=drive_profile.spinup_ms, spin_down_ms=drive_profile.spin_down_ms,
                dt=dt, inertia=drive_profile.spindle_inertia_scale,
                windage_drag_share_at_nominal=drive_profile.windage_drag_share_at_nominal,
            )
            plant.motor_drive = spindle_step.motor_drive
            plant.spindle_omega = spindle_step.spindle_omega
            plant.spindle_phase = (plant.spindle_phase + spindle_step.phase_increment) % TAU
            rpm_norm = spindle_step.rpm_norm
            motor_reaction = spindle_step.motor_reaction
        # With real controller telemetry the same rotor, bearings and airflow
        # persist through head load. A standalone target-only command retains
        # the separately calibrated startup model.
        startup_active = plant.ramp_omega is None and _startup_active(plant, supervisor, target_omega)
        if startup_active and target_omega > 0.0 and plant.spindle_omega >= target_omega * 0.992:
            supervisor.power_state = "active"
            startup_active = False
        if startup_active:
            plant.running_mix = 0.0
            rotor_gain = 1.0
            if plant.ramp_omega != 0.0:
                supervisor.startup_elapsed_s += dt
        else:
            plant.running_mix += run_alpha * (1.0 - plant.running_mix)
            rotor_gain = initial_gain + (1.0 - initial_gain) * plant.running_mix
            supervisor.startup_elapsed_s = 0.0

        if startup_active:
            plant.actuator_vel = 0.0
            plant.actuator_torque = 0.0
            plant.boundary_timer_s = 0.0
        else:
            _advance_actuator(plant, supervisor, dt)

            transfer_waiting = supervisor.physical_telemetry and supervisor.transfer_delay_s > 0.0
            if transfer_waiting:
                supervisor.transfer_delay_s = max(0.0, supervisor.transfer_delay_s - dt)
                supervisor.transfer_activity = 0.0
            elif supervisor.transfer_remaining_s > 0.0:
                if supervisor.physical_telemetry:
                    supervisor.transfer_activity = float(supervisor.heads_loaded)
                supervisor.transfer_remaining_s = max(0.0, supervisor.transfer_remaining_s - dt)
            else:
                supervisor.transfer_activity *= decays[0.9991]
                if supervisor.physical_telemetry:
                    supervisor.transfer_activity = 0.0
                supervisor.directory_activity *= decays[0.9988]
                supervisor.fragmentation_activity *= decays[0.9990]
            if supervisor.repetition_pressure > 0.0:
                supervisor.repetition_pressure *= decays[0.9992]
                supervisor.repetition_variant *= decays[0.9988]

            if (not supervisor.media_pass and supervisor.is_sequential
                    and supervisor.transfer_activity > 0.2 and supervisor.heads_loaded):
                plant.boundary_timer_s -= dt
                if plant.boundary_timer_s <= 0.0:
                    interval = physics.sequential_track_interval(
                        plant.spindle_omega * 60.0 / TAU, supervisor.transfer_activity
                    )
                    plant.boundary_timer_s += interval
                    supervisor.wedge_impulse += physics.sequential_boundary_contact_force(
                        boundary_gain=acoustic_profile.sequential_boundary_gain * drive_profile.boundary_excitation_gain,
                        rpm_norm=rpm_norm,
                        fragmentation_activity=0.0 if supervisor.physical_telemetry else supervisor.fragmentation_activity,
                    )
            elif not supervisor.physical_telemetry:
                plant.boundary_timer_s = 0.0

        startup_ramp = physics.motor_startup_current_envelope(supervisor.startup_elapsed_s, startup_active)
        startup_drive_force = physics.spindle_motor_reaction_force(plant.motor_drive, rpm_norm, startup_ramp)
        torque_structure = physics.chassis_reaction_force(
            startup_active=startup_active,
            startup_current_envelope=startup_ramp,
            motor_reaction=motor_reaction,
            motor_reaction_force=startup_drive_force,
        )
        mount_damping = max(acoustic_profile.mount_damping_scale, 0.35)
        wedge_excitation = 0.0 if startup_active else supervisor.wedge_impulse
        contact_excitation = 0.0 if startup_active else supervisor.contact_impulse
        supervisor.wedge_impulse = 0.0
        supervisor.contact_impulse = 0.0
        if startup_active:
            plant.wedge_fast_state *= decays[0.96]
            plant.wedge_slow_state *= decays[0.96]
            plant.contact_fast_state *= decays[0.95]
            plant.contact_slow_state *= decays[0.95]
            wedge_force = 0.0
            contact_force = 0.0
        else:
            plant.wedge_fast_state, plant.wedge_slow_state, wedge_force = _step_reaction_mode(
                plant.wedge_fast_state,
                plant.wedge_slow_state,
                excitation=wedge_excitation,
                dt=dt,
                fast_tau_s=0.00022 / mount_damping,
                slow_tau_s=0.00135 / mount_damping,
                slow_input_scale=0.58,
            )
            plant.contact_fast_state, plant.contact_slow_state, contact_force = _step_reaction_mode(
                plant.contact_fast_state,
                plant.contact_slow_state,
                excitation=contact_excitation,
                dt=dt,
                fast_tau_s=0.00034 / mount_damping,
                slow_tau_s=0.00260 / mount_damping,
                slow_input_scale=0.72,
            )

        # The arm responds directly to current changes and ramp impacts,
        # before the slower chassis relaxation. Let its own modes ring.
        plant.coil_state += coil_alpha * (plant.wedge_fast_state - plant.coil_state)
        coil_force = 0.0 if startup_active else acoustic_profile.impulse_gain * (
            14.0 * plant.coil_state * (0.86 + 0.28 * plant.actuator_pos)
            + 6.0 * plant.contact_fast_state
            + 310.0 * contact_excitation * (state.fs / 44100.0)
        )
        if acoustic_inputs is not None:
            acoustic_inputs[:, index] = (
                torque_structure, wedge_force, contact_force, coil_force,
                0.0 if supervisor.physical_telemetry else supervisor.transfer_activity,
                0.0 if supervisor.physical_telemetry else supervisor.directory_activity,
                0.0 if supervisor.physical_telemetry else supervisor.fragmentation_activity,
                startup_ramp, plant.spindle_phase, rpm_norm, startup_active, rotor_gain,
            )
            continue

        windage_step = physics.step_windage_noise(
            plant.windage_low_state,
            plant.windage_high_state,
            float(windage_noise_raw[index]),
            rpm_norm=rpm_norm,
            startup_active=startup_active,
            windage_gain=drive_profile.windage_gain,
            startup_low_alpha=drive_profile.startup_windage_low_alpha,
            startup_high_alpha=drive_profile.startup_windage_high_alpha,
            startup_strength=drive_profile.startup_windage_strength,
            sample_rate=state.fs,
        )
        plant.windage_low_state = windage_step.primary_state
        plant.windage_high_state = windage_step.secondary_state
        windage = windage_step.signal
        if not startup_active:
            windage *= 2.6 + 0.36 * math.sin(plant.spindle_phase)

        bearing_step = physics.step_bearing_noise(
            plant.bearing_state,
            float(bearing_noise_raw[index]),
            rpm_norm=rpm_norm,
            startup_active=startup_active,
            bearing_gain=drive_profile.bearing_gain,
            sample_rate=state.fs,
        )
        plant.bearing_state = bearing_step.primary_state
        bearing = bearing_step.signal

        spindle_tone = physics.spindle_rotor_excitation(
            spindle_phase=plant.spindle_phase,
            harmonics=mode_bank.spindle_harmonics,
            weights=mode_bank.spindle_weights,
            phase_offsets=harmonic_phases,
            rpm_norm=rpm_norm,
            startup_active=startup_active,
            platter_gain=mode_bank.platter_gain,
            running_gain=drive_profile.platter_gain_scale,
            startup_winding_gain=drive_profile.startup_winding_gain,
            bearing=bearing,
        )

        if plant.ramp_omega is not None and supervisor.power_state == "starting":
            winding = drive_profile.startup_winding_gain * max(0.0, 1.0 - rpm_norm) * (
                math.sin(6 * plant.spindle_phase) + 0.35 * math.sin(12 * plant.spindle_phase)
            )
            spindle_tone += winding * min(1.0, rpm_norm) * (0.012 + 0.040 * rpm_norm**2) * mode_bank.platter_gain
        spindle_tone *= rotor_gain
        windage *= rotor_gain
        bearing *= rotor_gain
        source_forces = physics.route_sources_to_structure(
            startup_active=startup_active,
            torque_structure=torque_structure,
            spindle_tone=spindle_tone,
            bearing=bearing,
            windage=windage,
            wedge_force=wedge_force,
            contact_force=contact_force,
            coil_force=coil_force,
            transfer_activity=0.0 if supervisor.physical_telemetry else supervisor.transfer_activity,
            directory_activity=0.0 if supervisor.physical_telemetry else supervisor.directory_activity,
            fragmentation_activity=0.0 if supervisor.physical_telemetry else supervisor.fragmentation_activity,
            startup_ramp_value=startup_ramp,
            acoustic_profile=acoustic_profile,
            startup_windage_structure_scale=drive_profile.startup_windage_structure_scale,
        )


        plant.base_disp, plant.base_vel, base_signal = _step_modal_bank(
            mode_bank.base,
            plant.base_disp,
            plant.base_vel,
            source_forces.base,
        )
        plant.cover_disp, plant.cover_vel, cover_signal = _step_modal_bank(
            mode_bank.cover,
            plant.cover_disp,
            plant.cover_vel,
            source_forces.cover,
        )
        plant.actuator_disp, plant.actuator_vel_modes, actuator_signal = _step_modal_bank(
            mode_bank.actuator,
            plant.actuator_disp,
            plant.actuator_vel_modes,
            source_forces.actuator,
        )
        plant.enclosure_disp, plant.enclosure_vel, enclosure_signal = _step_modal_bank(
            mode_bank.enclosure,
            plant.enclosure_disp,
            plant.enclosure_vel,
            source_forces.enclosure,
        )
        plant.desk_disp, plant.desk_vel, desk_signal = _step_modal_bank(
            mode_bank.desk,
            plant.desk_disp,
            plant.desk_vel,
            source_forces.desk,
        )

        acoustic_mix = physics.radiate_acoustic_paths(
            startup_active=startup_active,
            rpm_norm=rpm_norm,
            mode_bank=mode_bank,
            spindle_tone=spindle_tone,
            windage=windage,
            bearing=bearing,
            base_signal=base_signal,
            cover_signal=cover_signal,
            actuator_signal=actuator_signal,
            enclosure_signal=enclosure_signal,
            desk_signal=desk_signal,
        )
        final_filter = physics.output_gain_stage_step(
            mixed=acoustic_mix.mixed,
            highpass_prev_input=state.output_highpass_prev_input,
            highpass_state=state.output_highpass_state,
            lowpass_state=state.output_lowpass_state,
            final_highpass_alpha=mode_bank.final_highpass_alpha,
            final_lowpass_alpha=mode_bank.final_lowpass_alpha,
            output_gain=acoustic_profile.output_gain,
        )
        state.output_highpass_prev_input = final_filter.highpass_prev_input
        state.output_highpass_state = final_filter.highpass_state
        state.output_lowpass_state = final_filter.lowpass_state
        shaped = final_filter.output
        samples[index] = shaped

        if with_diagnostics:
            diagnostics.target_rpm[index] = supervisor.target_rpm
            diagnostics.actual_rpm[index] = plant.spindle_omega * 60.0 / TAU
            diagnostics.actuator_pos[index] = plant.actuator_pos
            diagnostics.actuator_torque[index] = plant.actuator_torque
            diagnostics.source_base_force[index] = source_forces.base
            diagnostics.source_cover_force[index] = source_forces.cover
            diagnostics.source_actuator_force[index] = source_forces.actuator
            diagnostics.source_enclosure_force[index] = source_forces.enclosure
            diagnostics.source_desk_force[index] = source_forces.desk
            diagnostics.acoustic_airborne[index] = acoustic_mix.airborne
            diagnostics.acoustic_structure[index] = acoustic_mix.structure
            diagnostics.windage[index] = windage
            diagnostics.bearing[index] = bearing
            diagnostics.spindle_tone[index] = spindle_tone
            diagnostics.wedge_force[index] = wedge_force
            diagnostics.contact_force[index] = contact_force
            diagnostics.structure_base_velocity[index] = base_signal
            diagnostics.structure_cover_velocity[index] = cover_signal
            diagnostics.structure_enclosure_velocity[index] = enclosure_signal
            diagnostics.structure_desk_velocity[index] = desk_signal
            diagnostics.output[index] = shaped

    if acoustic_inputs is not None:
        inputs = _batch_sources(state, mode_bank, drive_profile, acoustic_profile, acoustic_inputs,
                                bearing_noise_raw, windage_noise_raw)
        samples = _finish_acoustic_block(state, mode_bank, acoustic_profile, inputs)
    state.sample_clock += frames
    return RenderBlockResult(state=state, samples=samples, diagnostics=diagnostics)


def _render_block(
    state: AudioRenderState,
    mode_bank: AudioModeBank,
    drive_profile: DriveProfile,
    acoustic_profile: AcousticProfile,
    frames: int,
    *,
    scheduled_events: list[ScheduledEvent],
    bearing_noise_raw: FloatArray,
    windage_noise_raw: FloatArray,
    with_diagnostics: bool,
) -> RenderBlockResult:
    if frames < 0:
        raise ValueError("frames must be nonnegative")
    if state.deferred_events or scheduled_events:
        # Carry offsets across both diagnostic and normal renders. Stable
        # ordering keeps already queued events first at a shared boundary.
        pending = [*state.deferred_events, *scheduled_events]
        scheduled_events = []
        state.deferred_events = []
        for event, offset in pending:
            frame = max(0, int(offset))
            if frame >= frames:
                state.deferred_events.append((event, frame - frames))
            else:
                scheduled_events.append((event, frame))
    if not scheduled_events:
        return _render_segment_internal(
            state,
            mode_bank,
            drive_profile,
            acoustic_profile,
            frames,
            bearing_noise_raw=bearing_noise_raw,
            windage_noise_raw=windage_noise_raw,
            with_diagnostics=with_diagnostics,
        )

    cursor = 0
    chunks: list[FloatArray] = []
    traces: list[AudioDiagnosticTrace] = []
    working_state = state
    for event, frame_offset in sorted(scheduled_events, key=lambda item: item[1]):
        offset = min(max(int(frame_offset), 0), frames)
        if offset > cursor:
            segment = _render_segment_internal(
                working_state,
                mode_bank,
                drive_profile,
                acoustic_profile,
                offset - cursor,
                bearing_noise_raw=bearing_noise_raw[cursor:offset],
                windage_noise_raw=windage_noise_raw[cursor:offset],
                with_diagnostics=with_diagnostics,
            )
            working_state = segment.state
            chunks.append(segment.samples)
            if with_diagnostics:
                traces.append(segment.diagnostics)
        working_state = _apply_command(working_state, command_from_event(event), drive_profile)
        cursor = offset

    if cursor < frames:
        segment = _render_segment_internal(
            working_state,
            mode_bank,
            drive_profile,
            acoustic_profile,
            frames - cursor,
            bearing_noise_raw=bearing_noise_raw[cursor:frames],
            windage_noise_raw=windage_noise_raw[cursor:frames],
            with_diagnostics=with_diagnostics,
        )
        working_state = segment.state
        chunks.append(segment.samples)
        if with_diagnostics:
            traces.append(segment.diagnostics)

    samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
    diagnostics = concatenate_diagnostic_traces(traces) if with_diagnostics else _empty_trace()
    return RenderBlockResult(state=working_state, samples=samples, diagnostics=diagnostics)


def render_diagnostic_chunk(
    state: AudioRenderState,
    mode_bank: AudioModeBank,
    drive_profile: DriveProfile,
    acoustic_profile: AcousticProfile,
    frames: int,
    *,
    scheduled_events: list[ScheduledEvent] | tuple[ScheduledEvent, ...] = (),
    bearing_noise_raw: FloatArray,
    windage_noise_raw: FloatArray,
) -> tuple[AudioRenderState, FloatArray, AudioDiagnosticTrace]:
    result = _render_block(
        state,
        mode_bank,
        drive_profile,
        acoustic_profile,
        frames,
        scheduled_events=list(scheduled_events),
        bearing_noise_raw=bearing_noise_raw,
        windage_noise_raw=windage_noise_raw,
        with_diagnostics=True,
    )
    return result.state, result.samples, result.diagnostics


def render_chunk(
    state: AudioRenderState,
    mode_bank: AudioModeBank,
    drive_profile: DriveProfile,
    acoustic_profile: AcousticProfile,
    frames: int,
    *,
    scheduled_events: list[ScheduledEvent] | tuple[ScheduledEvent, ...] = (),
    bearing_noise_raw: FloatArray,
    windage_noise_raw: FloatArray,
) -> tuple[AudioRenderState, FloatArray]:
    result = _render_block(
        state,
        mode_bank,
        drive_profile,
        acoustic_profile,
        frames,
        scheduled_events=list(scheduled_events),
        bearing_noise_raw=bearing_noise_raw,
        windage_noise_raw=windage_noise_raw,
        with_diagnostics=False,
    )
    return result.state, result.samples
