"""Sampled voice-coil controller and plant. Parameters and sources in docs/firmware.md."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True, slots=True)
class VoiceCoil:
    torque_nm_a: float = 0.026
    inertia_kg_m2: float = 1.309e-6
    radius_m: float = 0.050
    stroke_rad: float = 0.40
    resistance_ohm: float = 4.6
    inductance_h: float = 0.00035
    supply_v: float = 12.0
    limit_a: float = 1.15
    damping_nm_s: float = 0.000023
    wedges: int = 256
    track_pitch_m: float = 52.7e-9


VCM = VoiceCoil()


@dataclass(frozen=True, slots=True)
class ServoTrace:
    tick_s: float
    position: tuple[float, ...]  # fraction of radial stroke relative to start
    velocity: tuple[float, ...]  # strokes/s
    current_a: tuple[float, ...]
    voltage_v: tuple[float, ...]
    copper_loss_j: float
    final_error_nm: float
    locked_samples: int

    @property
    def duration_ms(self) -> float:
        return (len(self.position) - 1) * self.tick_s * 1000.0


@lru_cache(maxsize=512)
def run_servo(
    stroke: float, motion_ms: float, settle_ms: float, rpm: float,
    writing: bool, head_trim: int = 0, motor: VoiceCoil = VCM,
) -> ServoTrace:
    """Follow an S-curve with acceleration feedforward and sampled PES/velocity feedback.

    The reference integrates to the requested displacement. The actual plant
    runs independently, subject to rail, inductance, current and friction limits.
    A head change includes a small inter-surface alignment correction.
    """
    if rpm <= 0 or motion_ms < 0 or settle_ms < 0 or not -1 <= stroke <= 1:
        raise ValueError("invalid spindle speed, seek timing or stroke")
    dt = 60.0 / (rpm * motor.wedges)
    # Retiming protects against asking for an impossible acceleration on
    # very small virtual volumes with just a handful of logical cylinders.
    minimum_s = math.sqrt(6.0 * abs(stroke) * motor.stroke_rad * motor.inertia_kg_m2
                          / (motor.limit_a * motor.torque_nm_a))
    ticks = max(5, math.ceil(max(motion_ms * 0.001, minimum_s) / dt))
    minimum = ticks + math.ceil(settle_ms * 0.001 / dt)
    # Convolve a rectangular acceleration pulse with a short boxcar.
    # Mirroring its negative gives zero final reference velocity.
    ramp = max(2, round(ticks * (0.46 - 0.20 * abs(stroke))))
    edge = min(ramp // 2, max(2, round(0.00016 / dt)))
    plateau = ramp - edge + 1
    trim = head_trim * 1.2e-6 / motor.radius_m
    target = stroke * motor.stroke_rad + trim
    scale = target / (edge * plateau * (ticks - ramp) * dt * dt)
    bandwidth = math.tau * 1350.0
    resistance = motor.resistance_ohm
    kt = motor.torque_nm_a
    tau = motor.inductance_h / resistance
    decay = math.exp(-dt / tau)
    # Mean current of an RL circuit across the sample under a held voltage.
    old_weight = tau / dt * (1.0 - decay)
    gate = (0.10 if writing else 0.20) * motor.track_pitch_m / motor.radius_m
    required = 5 if writing else 3
    pos = speed = current = ref = ref_speed = heat = 0.0
    positions = [0.0]
    velocities = [0.0]
    currents = [0.0]
    voltages = [0.0]
    locked = 0
    for step in range(minimum + math.ceil(0.05 / dt)):
        if step < ticks:
            k = min(step, ticks - 1 - step)
            accel = scale * max(0, min(k + 1, edge, ramp - k))
            if step >= ticks - ramp:
                accel = -accel
        else:
            accel = 0.0
            ref = target
            ref_speed = 0.0

        command = accel + bandwidth * (bandwidth * (ref - pos) + 1.65 * (ref_speed - speed))
        # Controller estimates rigid inertia. Pivot drag and back EMF during
        # the sample are left to the feedback loop to correct.
        demand = VCM.inertia_kg_m2 * command / VCM.torque_nm_a
        # Restrict both rail voltage and end-of-step coil current.
        steady = (demand - old_weight * current) / (1.0 - old_weight)
        predicted = current * decay + (1.0 - decay) * steady
        limited = max(-motor.limit_a, min(motor.limit_a, predicted))
        steady = (limited - current * decay) / (1.0 - decay)
        emf = kt * speed
        voltage = max(-motor.supply_v, min(motor.supply_v, resistance * steady + emf))
        steady = (voltage - emf) / resistance
        delta = current - steady
        mean = steady + delta * old_weight
        heat += resistance * dt * (
            steady * steady + 2 * steady * delta * old_weight
            + delta * delta * old_weight * (1 + decay) / 2
        )
        current = steady + delta * decay
        # Include viscous pivot friction, integrated at the midpoint.
        actual = (kt * mean - motor.damping_nm_s * speed) / (
            motor.inertia_kg_m2 + 0.5 * dt * motor.damping_nm_s
        )
        speed += actual * dt
        pos += (speed - 0.5 * actual * dt) * dt
        ref_speed += accel * dt
        ref += (ref_speed - 0.5 * accel * dt) * dt
        positions.append(pos / motor.stroke_rad)
        velocities.append(speed / motor.stroke_rad)
        currents.append(current)
        voltages.append(voltage)

        if step + 1 >= ticks and abs(target - pos) < gate and abs(speed) * dt < gate / 2:
            locked += 1
        else:
            locked = 0
        if step + 1 >= minimum and locked >= required:
            return ServoTrace(
                dt, tuple(positions), tuple(velocities), tuple(currents), tuple(voltages),
                heat, (target - pos) * motor.radius_m * 1e9, locked,
            )
    raise RuntimeError("voice coil failed to acquire the requested track")
