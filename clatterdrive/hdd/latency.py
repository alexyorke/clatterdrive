from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from collections import deque
from typing import Any

from .core import (
    BackgroundDecision,
    CacheSpan,
    CacheState,
    HDDCoreConfig,
    MechanicalState,
    OperationStats,
    ReadyPollPlan,
    StartupStage,
    StartupTracePoint,
    TransitionState,
    Zone,
    allocate_stage_durations,
    background_decision,
    build_low_rpm_sequence,
    build_resume_sequence,
    build_spindown_sequence,
    build_spindown_trace_from_stages,
    build_startup_sequence,
    build_startup_trace_from_stages,
    build_zones,
    cache_overlap_blocks,
    calculate_position_latency,
    command_overhead_for,
    estimated_lba,
    mean_sqrt_seek_distance,
    remember_cached_write,
    remember_read,
    resolve_startup_plan,
    simulate_rotational_transition,
    startup_trace_step_ms,
    transfer_ms_for_span,
    zone_for_cyl,
    zone_for_lba,
)
from .firmware import CommandPlan, maintenance_motion, plan_command, predict_access_ms, spindle_phase
from ..profiles import DriveProfile, resolve_drive_profile_from_env
from ..runtime.deps import RuntimeDeps
from ..scheduler_core import SchedulerRequest
from ..storage_events import NullStorageEventSink, StorageEvent, StorageEventSink


Stats = OperationStats

def _prefer_profile_value(value: Any, legacy_default: Any, profile_value: Any) -> Any:
    return profile_value if value == legacy_default else value


class HDDLatencyModel:
    def __init__(
        self,
        addressable_blocks: int,
        block_bytes: int = 4096,
        rpm: int = 7200,
        platters: int = 4,
        avg_seek_ms: float = 8.4,
        track_to_track_ms: float = 0.25,
        settle_ms: float = 0.35,
        head_switch_ms: float = 0.35,
        transfer_rate_outer_mbps: float = 210,
        transfer_rate_inner_mbps: float = 120,
        ncq_depth: int = 32,
        read_ahead_kb: int = 512,
        write_cache_mb: int = 32,
        dirty_expire_ms: float = 350,
        standby_after_s: float = 60,
        unload_after_s: float = 12,
        low_rpm_after_s: float = 30,
        spinup_ms: float = 3200,
        latency_scale: float = 1.0,
        start_ready: bool = True,
        standby_to_ready_ms: float | None = None,
        power_on_to_ready_ms: float | None = None,
        unload_to_ready_ms: float | None = None,
        low_rpm_to_ready_ms: float | None = None,
        low_rpm_rpm: int | None = None,
        spin_down_ms: float | None = None,
        ready_poll_ms: float = 24.0,
        identify_poll_ms: float = 0.35,
        test_unit_ready_ms: float = 0.18,
        drive_profile: str | DriveProfile | None = None,
        event_sink: StorageEventSink | None = None,
        deps: RuntimeDeps | None = None,
        enable_retry_recovery: bool = False,
        enable_background_scan: bool = True,
        automatic_maintenance: bool = True,
        weak_sectors: Mapping[int, int] | None = None,
    ) -> None:
        self.deps = deps or RuntimeDeps()
        self.clock = self.deps.clock
        self.sleeper = self.deps.sleeper
        resolved_drive = resolve_drive_profile_from_env(drive_profile, env=self.deps.env)
        rpm = int(_prefer_profile_value(rpm, 7200, resolved_drive.rpm))
        platters = int(_prefer_profile_value(platters, 4, resolved_drive.platters))
        avg_seek_ms = float(_prefer_profile_value(avg_seek_ms, 8.4, resolved_drive.avg_seek_ms))
        track_to_track_ms = float(_prefer_profile_value(track_to_track_ms, 0.25, resolved_drive.track_to_track_ms))
        settle_ms = float(_prefer_profile_value(settle_ms, 0.35, resolved_drive.settle_ms))
        head_switch_ms = float(_prefer_profile_value(head_switch_ms, 0.35, resolved_drive.head_switch_ms))
        transfer_rate_outer_mbps = float(
            _prefer_profile_value(transfer_rate_outer_mbps, 210.0, resolved_drive.transfer_rate_outer_mbps)
        )
        transfer_rate_inner_mbps = float(
            _prefer_profile_value(transfer_rate_inner_mbps, 120.0, resolved_drive.transfer_rate_inner_mbps)
        )
        ncq_depth = int(_prefer_profile_value(ncq_depth, 32, resolved_drive.ncq_depth))
        read_ahead_kb = int(_prefer_profile_value(read_ahead_kb, 512, resolved_drive.read_ahead_kb))
        write_cache_mb = int(_prefer_profile_value(write_cache_mb, 32, resolved_drive.write_cache_mb))
        dirty_expire_ms = float(_prefer_profile_value(dirty_expire_ms, 350.0, resolved_drive.dirty_expire_ms))
        standby_after_s = float(_prefer_profile_value(standby_after_s, 60.0, resolved_drive.standby_after_s))
        unload_after_s = float(_prefer_profile_value(unload_after_s, 12.0, resolved_drive.unload_after_s))
        low_rpm_after_s = float(_prefer_profile_value(low_rpm_after_s, 30.0, resolved_drive.low_rpm_after_s))
        spinup_ms = float(_prefer_profile_value(spinup_ms, 3200.0, resolved_drive.spinup_ms))
        ready_poll_ms = float(_prefer_profile_value(ready_poll_ms, 24.0, resolved_drive.ready_poll_ms))
        identify_poll_ms = float(_prefer_profile_value(identify_poll_ms, 0.35, resolved_drive.identify_poll_ms))
        test_unit_ready_ms = float(
            _prefer_profile_value(test_unit_ready_ms, 0.18, resolved_drive.test_unit_ready_ms)
        )
        if standby_to_ready_ms is None:
            standby_to_ready_ms = resolved_drive.standby_to_ready_ms
        if power_on_to_ready_ms is None:
            power_on_to_ready_ms = resolved_drive.power_on_to_ready_ms
        if unload_to_ready_ms is None:
            unload_to_ready_ms = resolved_drive.unload_to_ready_ms
        if low_rpm_to_ready_ms is None:
            low_rpm_to_ready_ms = resolved_drive.low_rpm_to_ready_ms
        if low_rpm_rpm is None:
            low_rpm_rpm = resolved_drive.low_rpm_rpm
        if spin_down_ms is None:
            spin_down_ms = resolved_drive.spin_down_ms

        self.drive_profile = resolved_drive
        self.block_bytes = block_bytes
        self.addressable_blocks = max(1, addressable_blocks)
        self.target_rpm: float = float(rpm)
        self.current_rpm: float = float(rpm)
        self.num_heads = resolved_drive.active_heads or (platters * 2)
        self.ms_per_rotation = 60000.0 / rpm
        self.ncq_depth = ncq_depth
        self.latency_scale = latency_scale

        self.avg_seek_ms = avg_seek_ms
        self.track_to_track_ms = track_to_track_ms
        self.settle_ms = settle_ms
        self.head_switch_ms = head_switch_ms
        self.spinup_ms = spinup_ms
        self.command_overhead_ms = resolved_drive.command_overhead_ms
        self.command_overhead_by_kind = dict(resolved_drive.command_overheads_by_kind)
        self.queue_depth_penalty_ms = resolved_drive.queue_depth_penalty_ms
        self.read_ahead_blocks = max(8, (read_ahead_kb * 1024) // block_bytes)
        self.write_cache_bytes = write_cache_mb * 1024 * 1024
        self.dirty_expire_s = dirty_expire_ms / 1000.0
        self.standby_after_s = standby_after_s
        self.unload_after_s = unload_after_s
        self.low_rpm_after_s = low_rpm_after_s
        self.track_skew_blocks = 12
        self.cylinder_skew_blocks = 24
        self.aam_seek_penalty = 1.0
        self.low_rpm_rpm: float = float(
            low_rpm_rpm or max(int(self.target_rpm * 0.875), int(self.target_rpm - 900))
        )
        self.unload_to_ready_ms = unload_to_ready_ms or (700.0 if platters <= 2 else 1000.0)
        self.low_rpm_to_ready_ms = low_rpm_to_ready_ms or max(4000.0, self.spinup_ms + 800.0)
        self.standby_to_ready_ms = standby_to_ready_ms or max(self.spinup_ms * 2.5, 6000.0 + platters * 1000.0)
        self.power_on_to_ready_ms = power_on_to_ready_ms or (self.standby_to_ready_ms + 1500.0 + platters * 250.0)
        self.spin_down_ms = spin_down_ms or max(2200.0, self.spinup_ms * 0.65)
        self.ready_poll_ms = ready_poll_ms
        self.identify_poll_ms = identify_poll_ms
        self.test_unit_ready_ms = test_unit_ready_ms

        outer_blocks = max(
            32,
            round((transfer_rate_outer_mbps * 1_000_000 * (self.ms_per_rotation / 1000.0)) / block_bytes),
        )
        inner_blocks = max(
            16,
            round((transfer_rate_inner_mbps * 1_000_000 * (self.ms_per_rotation / 1000.0)) / block_bytes),
        )
        self.blocks_per_track_outer = max(outer_blocks, inner_blocks)
        self.blocks_per_track_inner = min(outer_blocks, inner_blocks)
        self.zones = self._build_zones(transfer_rate_outer_mbps, transfer_rate_inner_mbps)
        self.total_cylinders = self.zones[-1].end_cyl + 1
        mean_seek_factor = mean_sqrt_seek_distance(
            self.zones,
            self.addressable_blocks,
            self.num_heads,
        )
        self.seek_curve_b = (
            (self.avg_seek_ms - self.track_to_track_ms - self.settle_ms)
            / max(mean_seek_factor, 1.0)
        )
        self.core_config = HDDCoreConfig(
            drive_profile=self.drive_profile,
            block_bytes=self.block_bytes,
            addressable_blocks=self.addressable_blocks,
            target_rpm=self.target_rpm,
            num_heads=self.num_heads,
            ms_per_rotation=self.ms_per_rotation,
            avg_seek_ms=self.avg_seek_ms,
            track_to_track_ms=self.track_to_track_ms,
            settle_ms=self.settle_ms,
            head_switch_ms=self.head_switch_ms,
            read_ahead_blocks=self.read_ahead_blocks,
            low_rpm_rpm=self.low_rpm_rpm,
            unload_to_ready_ms=self.unload_to_ready_ms,
            low_rpm_to_ready_ms=self.low_rpm_to_ready_ms,
            standby_to_ready_ms=self.standby_to_ready_ms,
            power_on_to_ready_ms=self.power_on_to_ready_ms,
            spin_down_ms=self.spin_down_ms,
            blocks_per_track_outer=self.blocks_per_track_outer,
            blocks_per_track_inner=self.blocks_per_track_inner,
            total_cylinders=self.total_cylinders,
            seek_curve_b=self.seek_curve_b,
            zones=tuple(self.zones),
            command_overhead_ms=self.command_overhead_ms,
            command_overhead_by_kind=self.command_overhead_by_kind,
            queue_depth_penalty_ms=self.queue_depth_penalty_ms,
            track_skew_blocks=self.track_skew_blocks,
            cylinder_skew_blocks=self.cylinder_skew_blocks,
            aam_seek_penalty=self.aam_seek_penalty,
        )

        self.spindle_phase: float | None = None
        self.current_cyl = 0
        self.current_head = 0
        self.current_sector = 0
        self.last_access_time = self.clock.now()
        self.position_updated_at = self.last_access_time
        self.power_state = "active" if start_ready else "power_on"
        self.load_unload_count = 0
        self.heads_loaded = start_ready
        self.has_completed_power_on = start_ready
        if not start_ready:
            self.current_rpm = 0.0

        self.lookahead: tuple[CacheSpan, int, float, float] | None = None
        self.read_cache: deque[CacheSpan] = deque(maxlen=16)
        self.last_read_end_lba = -1
        self.read_ahead_window_blocks = 0
        self.lock = threading.RLock()
        self.io_lock = threading.Lock()
        self.ready_event = threading.Event()
        if start_ready:
            self.ready_event.set()
        self.transition_thread: threading.Thread | None = None
        self.transition_cancel: threading.Event | None = None
        self.transition_kind: str | None = None
        self.transition_origin: str | None = None
        self.transition_stage: str | None = None
        self.transition_total_ms: float = 0.0
        self.transition_error: Exception | None = None
        self.last_startup_origin: str | None = None
        self.last_startup_total_ms: float = 0.0
        self.last_idle_calibration_time = 0.0
        self.event_sink: StorageEventSink = event_sink or NullStorageEventSink()
        # Fault injection is explicitly opt-in. Recoverable defects are
        # tied to media addresses, independent of request size or tag count.
        self.enable_retry_recovery = enable_retry_recovery or weak_sectors is not None
        if weak_sectors is None:
            self.weak_sectors = {
                lba: count for lba, count in ((9017, 1), (24713, 2), (48329, 3))
                if lba < self.addressable_blocks
            }
        else:
            self.weak_sectors = dict(weak_sectors)
            if any(not 0 <= lba < self.addressable_blocks or not 1 <= count <= 32
                   for lba, count in self.weak_sectors.items()):
                raise ValueError("weak sectors must be in range with 1 to 32 recovery passes")
        self.enable_background_scan = enable_background_scan
        self.background_busy_until = 0.0
        self.background_scan_lba = 0
        self.last_background_scan_time = 0.0
        self.background_scan_interval_s = min(max(self.unload_after_s * 0.12, 0.15), 0.45)
        self.background_scan_activation_s = min(
            max(self.unload_after_s * 0.55, 3.0),
            max(self.unload_after_s - 0.5, 3.0),
        )
        self.background_scan_blocks = max(16, min(self.read_ahead_blocks, 256))
        self.running = True
        self.background_thread = threading.Thread(target=self._background_tasks_loop, daemon=True)
        if automatic_maintenance:
            self.background_thread.start()

    def _build_zones(self, outer_rate: float, inner_rate: float, zone_count: int = 8) -> list[Zone]:
        return list(
            build_zones(
                addressable_blocks=self.addressable_blocks,
                num_heads=self.num_heads,
                blocks_per_track_outer=self.blocks_per_track_outer,
                blocks_per_track_inner=self.blocks_per_track_inner,
                outer_rate=outer_rate,
                inner_rate=inner_rate,
                zone_count=zone_count,
            )
        )

    def stop(self) -> None:
        self.running = False
        transition_thread = None
        with self.lock:
            if self.transition_cancel is not None:
                self.transition_cancel.set()
                transition_thread = self.transition_thread
        if transition_thread is not None and transition_thread is not threading.current_thread():
            transition_thread.join(timeout=2.0)
        if self.background_thread.is_alive():
            self.background_thread.join(timeout=2.0)

    def reset_caches(self) -> None:
        with self.lock:
            self._clear_read_cache_locked()

    def power_on(self) -> None:
        with self.lock:
            if self.transition_cancel is not None:
                self.transition_cancel.set()
            self.spindle_phase = None
            self.power_state = "power_on"
            self.current_rpm = 0.0
            self.heads_loaded = False
            self.has_completed_power_on = False
            self.last_access_time = self.clock.now()
            self.position_updated_at = self.last_access_time
            self.ready_event.clear()
            self._clear_read_cache_locked()
            self.transition_kind = None
            self.transition_origin = None
            self.transition_stage = None
            self.transition_total_ms = 0.0
            self.transition_error = None

    def _clear_read_cache_locked(self) -> None:
        self.lookahead = None
        self.read_cache.clear()
        self.last_read_end_lba = -1
        self.read_ahead_window_blocks = 0

    def _core_mechanical_state(self) -> MechanicalState:
        return MechanicalState(
            current_rpm=self.current_rpm,
            current_cyl=self.current_cyl,
            current_head=self.current_head,
            current_sector=self.current_sector,
            power_state=self.power_state,
            heads_loaded=self.heads_loaded,
            has_completed_power_on=self.has_completed_power_on,
            last_access_time=self.last_access_time,
            position_updated_at=self.position_updated_at,
            load_unload_count=self.load_unload_count,
            spindle_phase=self.spindle_phase,
        )

    def _core_transition_state(self) -> TransitionState:
        return TransitionState(
            kind=self.transition_kind,
            origin=self.transition_origin,
            stage=self.transition_stage,
            total_ms=self.transition_total_ms,
        )

    def _core_cache_state(self) -> CacheState:
        return CacheState(
            spans=tuple(self.read_cache), last_read_end_lba=self.last_read_end_lba,
            read_ahead_window_blocks=self.read_ahead_window_blocks,
        )

    def _apply_cache_state(self, cache_state: CacheState) -> None:
        self.read_cache = deque(cache_state.spans, maxlen=16)
        self.last_read_end_lba = cache_state.last_read_end_lba
        self.read_ahead_window_blocks = cache_state.read_ahead_window_blocks

    def _build_resume_sequence(self, start_rpm: float, heads_loaded: bool) -> list[StartupStage]:
        return build_resume_sequence(self.core_config, start_rpm, heads_loaded)

    def _resolve_startup_plan_locked(self) -> tuple[str | None, list[StartupStage], float]:
        return resolve_startup_plan(self.core_config, self._core_mechanical_state())

    def _build_spindown_sequence_locked(self) -> list[StartupStage]:
        return build_spindown_sequence(self.core_config, self._core_mechanical_state())

    def _build_low_rpm_sequence_locked(self) -> list[StartupStage]:
        return build_low_rpm_sequence(self.core_config, self.current_rpm)

    def _startup_trace_step_ms(self, total_ms: float) -> float:
        return startup_trace_step_ms(total_ms)

    def _rotational_drag_terms(self) -> tuple[float, float]:
        from .core import rotational_drag_terms

        return rotational_drag_terms(self.core_config)

    def _simulate_rotational_transition(
        self,
        start_rpm: float,
        end_rpm: float,
        duration_ms: float,
        step_ms: float,
    ) -> list[float]:
        return simulate_rotational_transition(self.core_config, start_rpm, end_rpm, duration_ms, step_ms)

    def _simulate_spin_ramp(
        self,
        start_rpm: float,
        end_rpm: float,
        duration_ms: float,
        step_ms: float,
    ) -> list[float]:
        return simulate_rotational_transition(self.core_config, start_rpm, end_rpm, duration_ms, step_ms)

    def _simulate_spin_decay(
        self,
        start_rpm: float,
        end_rpm: float,
        duration_ms: float,
        step_ms: float,
    ) -> list[float]:
        return simulate_rotational_transition(self.core_config, start_rpm, end_rpm, duration_ms, step_ms)

    def _build_startup_trace_from_stages(
        self,
        origin: str,
        stages: list[StartupStage],
        *,
        step_ms: float | None = None,
        initial_heads_loaded: bool = False,
    ) -> list[StartupTracePoint]:
        return build_startup_trace_from_stages(
            self.core_config,
            origin,
            stages,
            step_ms=step_ms,
            initial_heads_loaded=initial_heads_loaded,
        )

    def _build_spindown_trace_from_stages(
        self,
        stages: list[StartupStage],
        *,
        step_ms: float | None = None,
        initial_heads_loaded: bool = True,
    ) -> list[StartupTracePoint]:
        return build_spindown_trace_from_stages(
            self.core_config,
            stages,
            step_ms=step_ms,
            initial_heads_loaded=initial_heads_loaded,
        )

    def _run_startup_trace(
        self,
        origin: str,
        stages: list[StartupStage],
        cancel_event: threading.Event,
    ) -> bool:
        with self.lock:
            initial_heads_loaded = self.heads_loaded
        trace = self._build_startup_trace_from_stages(
            origin,
            stages,
            initial_heads_loaded=initial_heads_loaded,
        )
        return self._play_transition("startup", trace, cancel_event)

    def _run_spindown_trace(
        self,
        kind: str,
        stages: list[StartupStage],
        cancel_event: threading.Event,
    ) -> bool:
        with self.lock:
            initial_heads_loaded = self.heads_loaded
        trace = self._build_spindown_trace_from_stages(
            stages,
            initial_heads_loaded=initial_heads_loaded,
        )
        return self._play_transition(kind, trace, cancel_event)

    def _play_transition(
        self, kind: str, trace: Sequence[StartupTracePoint], cancel_event: threading.Event,
    ) -> bool:
        start = self.clock.now()
        previous_ms = 0.0
        for point in trace:
            if self.latency_scale > 0:
                elapsed_ms = (self.clock.now() - start) * 1000.0 / self.latency_scale
                self._sleep_ms(max(point.time_ms - elapsed_ms, 0.0))
            if cancel_event.is_set() or not self.running:
                return False
            with self.lock:
                if self.transition_cancel is not cancel_event:
                    return False
                self.apply_power_sample(kind, point, point.time_ms - previous_ms)
            previous_ms = point.time_ms
        return True

    def _maintenance_motion(self, mode: str, distance: float, setpoint: float) -> None:
        now = self.clock.now()
        self._advance_lookahead(now)
        self.lookahead = None
        self.spindle_phase = spindle_phase(self.core_config, self._core_mechanical_state(), now)
        self.position_updated_at = now
        self.current_cyl, event = maintenance_motion(
            self.core_config, self.current_cyl, mode, distance, at=now, rpm=self.current_rpm,
            power=self.power_state, setpoint=setpoint,
        )
        self.current_head = 0
        self.current_sector = 0
        if self.power_state == "active":
            self.background_busy_until = now + (event.motion_duration_ms + event.settle_duration_ms) / 1000.0
        self.event_sink.publish_event(event)

    def apply_power_sample(self, kind: str, point: StartupTracePoint, interval_ms: float) -> None:
        """Apply one controller speed observation. Offline demos use the same path."""
        with self.lock:
            now = self.clock.now()
            if point.time_ms == 0 or self.spindle_phase is None:
                self.spindle_phase = spindle_phase(self.core_config, self._core_mechanical_state(), now)
            turns = (self.current_rpm + point.rpm) * interval_ms / 120000.0
            self.spindle_phase = (self.spindle_phase + turns) % 1.0
            self.position_updated_at = now
            self.transition_stage = point.stage
            self.current_rpm = point.rpm
            self.power_state = {
                "startup": "starting", "slowdown": "slowing_to_low_rpm", "spindown": "spinning_down",
            }[kind]
            if self.heads_loaded and not point.heads_loaded:
                self.load_unload_count += 1
            self.heads_loaded = point.heads_loaded
            setpoint = self.target_rpm if kind == "startup" else (0.0 if kind == "spindown" else self.low_rpm_rpm)
            if point.park_event:
                self._maintenance_motion("park", 0.0, setpoint)
            elif point.heads_loaded and (point.seek_distance or point.is_calibration):
                mode = "seek" if point.seek_distance else "calibration"
                self._maintenance_motion(mode, point.seek_distance, setpoint)
            else:
                self._publish_event(
                    point.rpm, target_rpm=setpoint, op_kind="background", is_spinup=point.is_spinup,
                )

    def _finish_transition(self, cancel_event: threading.Event, kind: str, origin: str) -> None:
        with self.lock:
            if self.transition_cancel is not cancel_event or cancel_event.is_set():
                return
            if self.transition_cancel is cancel_event:
                self.transition_thread = None
                self.transition_cancel = None
                self.transition_kind = None
                self.transition_origin = None
                self.transition_stage = None
                self.transition_total_ms = 0.0
            if kind == "startup":
                self.power_state = "active"
                self.current_rpm = self.target_rpm
                self.heads_loaded = True
                self.has_completed_power_on = True
                self.last_access_time = self.clock.now()
                self.position_updated_at = self.last_access_time
                self.ready_event.set()
            elif kind == "slowdown":
                self.power_state = "low_rpm_idle"
                self.current_rpm = self.low_rpm_rpm
                self.heads_loaded = False
                self.position_updated_at = self.clock.now()
            else:
                self.power_state = "standby"
                self.current_rpm = 0.0
                self.heads_loaded = False
                self.position_updated_at = self.clock.now()
                self.ready_event.clear()
                self._clear_read_cache_locked()

    def _run_transition_sequence(
        self,
        kind: str,
        origin: str,
        stages: list[StartupStage],
        cancel_event: threading.Event,
    ) -> None:
        try:
            if kind == "startup":
                completed = self._run_startup_trace(origin, stages, cancel_event)
            elif kind in {"spindown", "slowdown"}:
                completed = self._run_spindown_trace(kind, stages, cancel_event)
            else:
                raise ValueError(f"unknown transition {kind}")
            if completed:
                self._finish_transition(cancel_event, kind, origin)
        except Exception as exc:
            with self.lock:
                if self.transition_cancel is cancel_event:
                    self.transition_error = exc
        finally:
            with self.lock:
                if self.transition_cancel is cancel_event:
                    self.transition_thread = None
                    self.transition_cancel = None
                    self.transition_kind = None
                    self.transition_origin = None
                    self.transition_stage = None
                    self.transition_total_ms = 0.0

    def begin_async_startup(self) -> bool:
        thread_to_join = None
        with self.lock:
            self._check_available_locked()
            if self.transition_kind == "startup" and self.transition_thread is not None:
                return False
            if self.ready_event.is_set() and self.power_state == "active":
                return False
            if self.transition_kind is not None and self.transition_kind != "startup" and self.transition_cancel is not None:
                self.transition_cancel.set()
                thread_to_join = self.transition_thread
        if thread_to_join is not None and thread_to_join is not threading.current_thread():
            thread_to_join.join(timeout=2.0)

        with self.lock:
            self._check_available_locked()
            if self.transition_kind == "startup":
                return False
            origin, stages, total_ms = self._resolve_startup_plan_locked()
            if not stages:
                self.power_state = "active"
                self.current_rpm = self.target_rpm
                self.heads_loaded = True
                self.ready_event.set()
                return False
            cancel_event = threading.Event()
            thread = threading.Thread(
                target=self._run_transition_sequence,
                args=("startup", origin, stages, cancel_event),
                daemon=True,
            )
            self.transition_thread = thread
            self.transition_cancel = cancel_event
            self.transition_kind = "startup"
            self.transition_origin = origin
            self.transition_stage = stages[0].name
            self.transition_total_ms = total_ms
            self.last_startup_origin = origin
            self.last_startup_total_ms = total_ms
            self.power_state = "starting"
            self.ready_event.clear()
        thread.start()
        return True

    def begin_async_low_rpm(self) -> bool:
        with self.lock:
            if self.transition_kind is not None or self.power_state != "unloaded_idle":
                return False
            stages = self._build_low_rpm_sequence_locked()
            if not stages:
                self.power_state = "low_rpm_idle"
                self.current_rpm = self.low_rpm_rpm
                return False
            cancel_event = threading.Event()
            thread = threading.Thread(
                target=self._run_transition_sequence,
                args=("slowdown", "low_rpm_idle", stages, cancel_event),
                daemon=True,
            )
            self.transition_thread = thread
            self.transition_cancel = cancel_event
            self.transition_kind = "slowdown"
            self.transition_origin = "low_rpm_idle"
            self.transition_stage = stages[0].name
            self.transition_total_ms = sum(stage.duration_ms for stage in stages)
            self.power_state = "slowing_to_low_rpm"
        thread.start()
        return True

    def begin_async_spindown(self) -> bool:
        with self.lock:
            if self.transition_kind is not None or self.power_state == "standby":
                return False
            stages = self._build_spindown_sequence_locked()
            if not stages:
                return False
            cancel_event = threading.Event()
            thread = threading.Thread(
                target=self._run_transition_sequence,
                args=("spindown", "standby", stages, cancel_event),
                daemon=True,
            )
            self.transition_thread = thread
            self.transition_cancel = cancel_event
            self.transition_kind = "spindown"
            self.transition_origin = "standby"
            self.transition_stage = stages[0].name
            self.transition_total_ms = sum(stage.duration_ms for stage in stages)
            self.power_state = "spinning_down"
            self.ready_event.clear()
        thread.start()
        return True

    def _wait_for_ready_poll(self) -> ReadyPollPlan:
        startup_ms = 0.0
        startup_origin = None
        startup_started_here = self.begin_async_startup()
        with self.lock:
            if self.transition_kind == "startup":
                startup_origin = self.transition_origin
                if startup_started_here:
                    startup_ms = self.transition_total_ms
            elif startup_started_here:
                startup_origin = self.last_startup_origin
                startup_ms = self.last_startup_total_ms

        poll_ms = 0.0
        poll_count = 0
        while not self.ready_event.is_set():
            with self.lock:
                self._check_available_locked()
            probe_ms = self.identify_poll_ms if poll_count == 0 else self.test_unit_ready_ms
            cycle_ms = probe_ms + self.ready_poll_ms
            self._publish_event(
                self.current_rpm,
                target_rpm=self.target_rpm,
                op_kind="metadata",
                is_spinup=self.transition_kind == "startup",
            )
            self._sleep_ms(cycle_ms)
            poll_ms += cycle_ms
            poll_count += 1
            if self.latency_scale <= 0.0:
                self.ready_event.wait(timeout=0.001)

        return ReadyPollPlan(
            startup_ms=startup_ms,
            startup_origin=startup_origin,
            ready_poll_ms=poll_ms,
            ready_poll_count=poll_count,
        )

    def _check_available_locked(self) -> None:
        if not self.running:
            raise RuntimeError("HDD model is stopped")
        if self.transition_error is not None:
            raise RuntimeError("HDD power transition failed") from self.transition_error

    def _sleep_ms(self, latency_ms: float) -> None:
        if self.latency_scale <= 0.0:
            return
        self.sleeper.sleep(max(latency_ms, 0.0) * self.latency_scale / 1000.0)

    def get_estimated_lba(self) -> int:
        return estimated_lba(self.core_config, self._core_mechanical_state())

    def _zone_for_lba(self, lba: int) -> Zone:
        return zone_for_lba(self.core_config, lba)

    def _zone_for_cyl(self, cyl: int) -> Zone:
        return zone_for_cyl(self.core_config, cyl)

    def _lba_to_chs(self, lba: int) -> tuple[int, int, int, Zone]:
        from .core import lba_to_chs

        return lba_to_chs(self.core_config, lba)

    def _cache_overlap_blocks(self, lba: int, blocks: int, now: float) -> int:
        from .core import prune_cache

        pruned = prune_cache(self._core_cache_state(), now)
        self._apply_cache_state(pruned)
        return cache_overlap_blocks(pruned, lba, blocks)

    def _remember_read(self, lba: int, blocks: int) -> None:
        cache_state = remember_read(self.core_config, self._core_cache_state(), lba, blocks, self.clock.now())
        self._apply_cache_state(cache_state)

    def _start_lookahead(self, lba: int, blocks: int, plan: CommandPlan) -> None:
        """Only bytes already under the head are immediately resident."""
        self._remember_read(lba, blocks)
        span = self.read_cache.pop()
        last = plan.steps[-1]
        end = lba + blocks - 1
        self.read_cache.append(CacheSpan(lba, end, span.expires_at))
        limit = min(span.end_lba, last.zone.end_lba, last.lba - last.sector + last.zone.blocks_per_track - 1)
        for fault, _ in self._read_faults(end + 1, limit - end, False, "data"):
            limit = min(limit, fault - 1)
        if limit > end:
            block_s = self.ms_per_rotation / (1000.0 * last.zone.blocks_per_track)
            self.lookahead = (CacheSpan(end + 1, limit, span.expires_at), end, self.clock.now(), block_s)

    def _advance_lookahead(self, now: float) -> None:
        if self.lookahead is None:
            return
        span, previous, start, block_s = self.lookahead
        last = min(span.end_lba, span.start_lba - 1 + int(max(0.0, now - start) / block_s))
        if last > previous and now <= span.expires_at:
            if self.read_cache and self.read_cache[-1].end_lba == previous:
                earlier = self.read_cache.pop()
                self.read_cache.append(CacheSpan(earlier.start_lba, last, min(earlier.expires_at, span.expires_at)))
            else:
                self.read_cache.append(CacheSpan(previous + 1, last, span.expires_at))
        self.lookahead = (span, last, start, block_s) if last < span.end_lba and now <= span.expires_at else None

    def _in_progress_ms(self, lba: int, now: float) -> float | None:
        if self.lookahead is None:
            return None
        span, last, start, block_s = self.lookahead
        if lba != last + 1 or lba > span.end_lba or start > now:
            return None
        return ((now - start) % block_s) * 1000.0

    def note_cached_write(self, lba: int, size_bytes: int) -> None:
        with self.lock:
            cache_state = remember_cached_write(
                self.core_config,
                self._core_cache_state(),
                lba,
                size_bytes,
                self.clock.now(),
            )
            self._apply_cache_state(cache_state)

    def _calculate_position_latency(
        self,
        target_lba: int,
        block_count: int,
    ) -> tuple[float, int, int, int, int, Zone]:
        return calculate_position_latency(
            self.core_config,
            self._core_mechanical_state(),
            target_lba,
            block_count,
            now=self.clock.now(),
        )

    def estimate_tags(self, queue: tuple[SchedulerRequest, ...]) -> dict[str, float]:
        """Score the NCQ window against one snapshot of the platter and cache."""
        with self.lock:
            now = self.clock.now()
            state = self._core_mechanical_state()
            self._advance_lookahead(now)
            costs: dict[str, float] = {}
            for tag in queue:
                lba = tag.lba
                delay = self._command_overhead_for(tag.op_kind, 1)
                if not tag.is_write and tag.op_kind == "data":
                    blocks = max(1, math.ceil(tag.size / self.block_bytes))
                    cached = self._cache_overlap_blocks(lba, blocks, now)
                    if cached >= blocks:
                        costs[tag.id] = 0.03
                        continue
                    if cached:
                        delay += 0.05
                        lba += cached
                    if self._in_progress_ms(lba, now) is not None:
                        costs[tag.id] = delay
                        continue
                start = max(now, self.background_busy_until) + delay / 1000.0
                costs[tag.id] = delay + predict_access_ms(
                    self.core_config, state, lba, start, writing=tag.is_write,
                )
            return costs

    def estimate_positioning_ms(self, target_lba: int, size_bytes: int = 4096) -> float:
        with self.lock:
            if target_lba < 0 or target_lba >= self.addressable_blocks:
                raise ValueError(f"target LBA {target_lba} is outside the addressable range")
            return predict_access_ms(
                self.core_config, self._core_mechanical_state(), target_lba,
                max(self.clock.now(), self.background_busy_until), writing=False,
            )

    def _transfer_ms_for_span(self, start_lba: int, block_count: int) -> float:
        return transfer_ms_for_span(self.core_config, start_lba, block_count)

    def _command_overhead_for(self, op_kind: str, queue_depth: int) -> float:
        return command_overhead_for(self.core_config, op_kind, queue_depth)

    def _allocate_stage_durations(
        self,
        total_ms: float,
        weights: list[float],
        minimums: list[float],
    ) -> list[float]:
        return allocate_stage_durations(total_ms, weights, minimums)

    def _publish_event(
        self, rpm: float, *, target_rpm: float, op_kind: str, is_spinup: bool,
    ) -> None:
        self.event_sink.publish_event(StorageEvent(
            rpm=rpm, emitted_at=self.clock.now(), target_rpm=target_rpm, op_kind=op_kind,
            is_spinup=is_spinup, power_state=self.power_state, heads_loaded=self.heads_loaded,
            rpm_sampled=True, servo_mode="idle",
        ))

    def _read_faults(
        self, lba: int, blocks: int, is_write: bool, op_kind: str,
    ) -> tuple[tuple[int, int], ...]:
        if not self.enable_retry_recovery or is_write or op_kind not in {"data", "metadata"}:
            return ()
        return tuple(
            (block, count) for block, count in self.weak_sectors.items() if lba <= block < lba + blocks
        )

    def _read_recovery_tail(
        self, lba: int, block_count: int, *, is_write: bool, op_kind: str, queue_depth: int,
    ) -> tuple[float, int]:
        retries = sum(count for _, count in self._read_faults(lba, block_count, is_write, op_kind))
        return retries * self.ms_per_rotation, retries

    def _publish_plan(
        self, plan: CommandPlan, start: float, *, op_kind: str, size_bytes: int,
        writing: bool = False, queue_depth: int = 1, flush: bool = False,
        sequential: bool = True, extent_count: int = 0, directory_entry_count: int = 0,
        fragmentation_score: int = 0,
    ) -> None:
        # One timestamp per contiguous media pass. A surface change or
        # retry cannot be represented by a continuous transfer envelope.
        stroke = max(self.total_cylinders - 1, 1)
        for step in plan.steps:
            servo = step.servo
            offset = (step.lba - plan.steps[0].lba) * self.block_bytes
            self.event_sink.publish_event(StorageEvent(
                rpm=self.current_rpm, target_rpm=self.target_rpm,
                emitted_at=start + step.start_ms * 0.001,
                op_kind=op_kind, power_state=self.power_state, heads_loaded=self.heads_loaded,
                is_flush=flush, queue_depth=queue_depth, is_sequential=sequential,
                servo_mode="seek" if servo else "track",
                track_delta=step.stroke, target_track=step.cyl / stroke,
                seek_distance=abs(step.stroke) * stroke,
                motion_duration_ms=step.motion_ms,
                settle_duration_ms=max(0.0, step.acquire_ms - step.motion_ms),
                servo_min_settle_ms=step.settle_ms, head_trim=step.head_trim,
                transfer_activity=1.0, transfer_delay_ms=step.acquire_ms + step.wait_ms,
                transfer_ms=step.transfer_ms, track_phase=step.sector / step.zone.blocks_per_track,
                media_phase=step.phase, rotation_ms=step.wait_ms, media_lba=step.lba,
                surface=step.head, writing=writing, retry_pass=step.attempt,
                command_blocks=math.ceil(size_bytes / self.block_bytes),
                command_offset_ms=step.start_ms,
                block_count=step.count, size_bytes=min(size_bytes - offset, step.count * self.block_bytes),
                extent_count=extent_count, directory_entry_count=directory_entry_count,
                fragmentation_score=fragmentation_score,
                peak_current_a=max(map(abs, servo.current_a)) if servo else 0.0,
                coil_loss_j=servo.copper_loss_j if servo else 0.0,
                position_error_nm=servo.final_error_nm if servo else 0.0,
            ))

    def _complete_plan(self, plan: CommandPlan, at: float, extra_ms: float = 0.0) -> None:
        final = plan.steps[-1]
        self.current_cyl = final.cyl
        self.current_head = final.head
        self.current_sector = (final.sector + final.count) % final.zone.blocks_per_track
        self.position_updated_at = at
        self.spindle_phase = (plan.final_phase + extra_ms / self.ms_per_rotation) % 1.0

    def _background_scan_step(self, now: float) -> None:
        if not self.enable_background_scan:
            return
        if not self.io_lock.acquire(blocking=False):
            return
        try:
            with self.lock:
                if self.transition_kind is not None or self.power_state != "active":
                    return
                idle_s = now - self.last_access_time
                if idle_s < self.background_scan_activation_s or idle_s >= self.unload_after_s:
                    return
                if now - self.last_background_scan_time < self.background_scan_interval_s:
                    return

                scan_lba = min(self.background_scan_lba, self.addressable_blocks - 1)
                block_count = min(self.background_scan_blocks, self.addressable_blocks - scan_lba)
                if block_count <= 0:
                    self.background_scan_lba = 0
                    return

                if now < self.background_busy_until:
                    return
                self._advance_lookahead(now)
                self.lookahead = None
                start = now + self._command_overhead_for("background", 1) / 1000
                plan = plan_command(
                    self.core_config, self._core_mechanical_state(), scan_lba, block_count, now=start,
                )
                self.background_scan_lba = (scan_lba + block_count) % self.addressable_blocks
                self.background_busy_until = start + plan.total_ms / 1000
                self._complete_plan(plan, self.background_busy_until)
                self.last_background_scan_time = now
                self._publish_plan(
                    plan, start, op_kind="background", size_bytes=block_count * self.block_bytes,
                )
        finally:
            self.io_lock.release()

    def _build_startup_sequence(self, origin: str) -> list[StartupStage]:
        return build_startup_sequence(self.core_config, origin)

    def submit_physical_access(
        self,
        lba: int,
        size_bytes: int,
        is_write: bool,
        op_kind: str = "data",
        force_unit_access: bool = False,
        queue_depth: int = 1,
        extent_count: int = 0,
        directory_entry_count: int = 0,
        fragmentation_score: int = 0,
    ) -> Stats:
        if size_bytes <= 0:
            raise ValueError("physical access size must be positive")
        block_count = max(1, math.ceil(size_bytes / self.block_bytes))
        if lba < 0 or lba >= self.addressable_blocks or block_count > self.addressable_blocks - lba:
            raise ValueError("physical access is outside the addressable range")
        requested_size_bytes = max(0, int(size_bytes))
        requested_lba = lba
        requested_blocks = block_count
        reported_extent_count = (
            max(1, int(extent_count))
            if op_kind in {"data", "writeback"}
            else max(0, int(extent_count))
        )
        with self.io_lock:
            if op_kind == "flush":
                # The scheduler drained earlier tags and the raw adapter
                # commits its store. A standalone flush has no LBA payload.
                with self.lock:
                    self._check_available_locked()
                    overhead = self._command_overhead_for("flush", queue_depth)
                self._sleep_ms(overhead)
                return OperationStats(total_ms=overhead, op_type="FLUSH")
            ready_info = self._wait_for_ready_poll()
            # Startup and host polling overlap. With sleeping disabled, the
            # number of real thread yields cannot define the spin-up time.
            ready_wait_ms = max(ready_info.startup_ms, ready_info.ready_poll_ms)
            with self.lock:
                now = self.clock.now()
                cache_latency_ms = 0.0
                cache_hit = False
                partial_hit = False
                maintenance_wait_ms = 0.0
                recovery_ms = 0.0
                retry_count = 0

                if self.background_busy_until > now:
                    maintenance_wait_ms = (self.background_busy_until - now) * 1000.0
                    self.background_busy_until = now

                self._advance_lookahead(now)
                if not is_write and op_kind == "data":
                    overlap = self._cache_overlap_blocks(lba, block_count, now)
                    if overlap >= block_count:
                        self._sleep_ms(maintenance_wait_ms + 0.03)
                        # Controller RAM hits do not move heads or read media.
                        self.last_read_end_lba = lba + block_count - 1
                        self.last_access_time = self.clock.now()
                        return OperationStats(
                            total_ms=0.03 + ready_wait_ms + maintenance_wait_ms,
                            cache_hit=True,
                            partial_hit=False,
                            cyl=self.current_cyl,
                            head=self.current_head,
                            startup_ms=ready_info.startup_ms,
                            startup_origin=ready_info.startup_origin,
                            ready_poll_ms=ready_info.ready_poll_ms,
                            ready_poll_count=ready_info.ready_poll_count,
                            maintenance_wait_ms=maintenance_wait_ms,
                            size_bytes=requested_size_bytes,
                            block_count=block_count,
                            extent_count=reported_extent_count,
                            directory_entry_count=directory_entry_count,
                            fragmentation_score=fragmentation_score,
                        )
                    if overlap > 0:
                        partial_hit = True
                        cache_latency_ms = 0.05
                        lba += overlap
                        block_count -= overlap
                        size_bytes -= overlap * self.block_bytes

                decode_ms = self._command_overhead_for(op_kind, 1) + cache_latency_ms
                completion_ms = self._command_overhead_for(op_kind, queue_depth) - self._command_overhead_for(op_kind, 1)
                recovery_ms, retry_count = self._read_recovery_tail(
                    lba, block_count, is_write=is_write, op_kind=op_kind, queue_depth=queue_depth,
                )
                in_progress = None
                if not is_write and op_kind == "data" and not retry_count and not maintenance_wait_ms:
                    in_progress = self._in_progress_ms(lba, now)
                self.lookahead = None
                # Command processing can run concurrently with a speculative
                # read already under the head. Never miss it by one revolution.
                initial_ms = 0.0 if in_progress is not None else decode_ms
                start = now + (maintenance_wait_ms + initial_ms) / 1000
                plan = plan_command(
                    self.core_config, self._core_mechanical_state(), lba, block_count,
                    now=start, writing=is_write, in_progress_ms=in_progress,
                    weak_sectors=self._read_faults(lba, block_count, is_write, op_kind),
                )
                completion_ms += max(0.0, decode_ms - initial_ms - plan.total_ms)
                first = plan.steps[0]
                total_latency_ms = (
                    ready_wait_ms + maintenance_wait_ms + initial_ms
                    + plan.total_ms + completion_ms
                )
                sequential = op_kind in {"data", "writeback"} and (
                    (op_kind == "data" and first.stroke == 0 and not is_write)
                    or (block_count >= 16 and reported_extent_count <= 1)
                )
                self._publish_plan(
                    plan, start, op_kind=op_kind, size_bytes=size_bytes, writing=is_write,
                    queue_depth=queue_depth, flush=force_unit_access,
                    sequential=sequential, extent_count=reported_extent_count,
                    directory_entry_count=directory_entry_count, fragmentation_score=fragmentation_score,
                )

            # Charge the simulated interval once, including controller computation.
            # A zero scale delegates advancement to the caller's deterministic clock.
            if self.latency_scale > 0:
                spent_ms = max(0.0, self.clock.now() - now) * 1000 / self.latency_scale
                self._sleep_ms(max(0.0, total_latency_ms - ready_wait_ms - spent_ms))

            with self.lock:
                self.last_access_time = self.clock.now()
                self._complete_plan(plan, self.last_access_time, completion_ms)
                self.power_state = "active"
                if not is_write and op_kind == "data":
                    # The cache predictor observes host requests. A partial
                    # hit must not turn a sequential request into a random one.
                    self._start_lookahead(requested_lba, requested_blocks, plan)
                else:
                    self.last_read_end_lba = -1

                return OperationStats(
                    total_ms=total_latency_ms,
                    cyl=first.cyl,
                    head=first.head,
                    cache_hit=cache_hit,
                    partial_hit=partial_hit,
                    transfer_rate_mbps=first.zone.transfer_rate_mbps,
                    startup_ms=ready_info.startup_ms,
                    startup_origin=ready_info.startup_origin,
                    ready_poll_ms=ready_info.ready_poll_ms,
                    ready_poll_count=ready_info.ready_poll_count,
                    retry_count=retry_count,
                    recovery_ms=recovery_ms,
                    maintenance_wait_ms=maintenance_wait_ms,
                    size_bytes=requested_size_bytes,
                    block_count=math.ceil(requested_size_bytes / self.block_bytes),
                    extent_count=reported_extent_count,
                    transfer_ms=sum(step.transfer_ms for step in plan.steps),
                    servo_ms=sum(step.acquire_ms for step in plan.steps),
                    rotation_ms=sum(step.wait_ms for step in plan.steps),
                    media_passes=len(plan.steps),
                    coil_loss_j=sum(step.servo.copper_loss_j for step in plan.steps if step.servo),
                    directory_entry_count=directory_entry_count,
                    fragmentation_score=fragmentation_score,
                )

    def _background_power_step(self) -> None:
        # Idle time is measured since the last completed command. A long
        # transfer is not idle, even when it outlasts the configured timeout.
        if not self.io_lock.acquire(blocking=False):
            return
        try:
            decision = BackgroundDecision(rpm=0.0)
            with self.lock:
                if not self.running or self.clock.now() < self.background_busy_until:
                    return
                decision = background_decision(
                    self.core_config,
                    self._core_mechanical_state(),
                    transition_active=self.transition_kind is not None,
                    now=self.clock.now(),
                    last_idle_calibration_time=self.last_idle_calibration_time,
                    unload_after_s=self.unload_after_s,
                    low_rpm_after_s=self.low_rpm_after_s,
                    standby_after_s=self.standby_after_s,
                )
                if decision.next_power_state is not None:
                    self.power_state = decision.next_power_state
                if decision.next_heads_loaded is not None:
                    self.heads_loaded = decision.next_heads_loaded
                if decision.load_unload_delta:
                    self.load_unload_count += decision.load_unload_delta
                if decision.next_idle_calibration_time is not None:
                    self.last_idle_calibration_time = decision.next_idle_calibration_time

                if decision.park:
                    self._maintenance_motion("park", 0.0, decision.rpm)
                elif decision.calibrate:
                    self._maintenance_motion("calibration", 1.0, decision.rpm)
            if decision.should_low_rpm:
                self.begin_async_low_rpm()
            if decision.should_spindown:
                self.begin_async_spindown()
        finally:
            self.io_lock.release()

    def _background_tasks_loop(self) -> None:
        while self.running:
            self.sleeper.sleep(0.05)
            if not self.running:
                break
            self._background_power_step()
            self._background_scan_step(self.clock.now())
