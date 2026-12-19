"""Bounded producer-consumer runtime for inference and actuator I/O."""

import logging
import math
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Protocol

from pydantic import ValidationError

from .controller import Controller
from .models import Command, Stop
from .telemetry import (
    SensorSafetyError,
    SensorSafetyPolicy,
    TelemetrySnapshot,
    TelemetryStore,
    TelemetryUnavailableError,
)
from .sequences import (
    ActionSequence,
    frame_stops,
    frame_targets,
    interpolation_points,
    parse_action,
)

logger = logging.getLogger(__name__)


class HeartbeatSender(Protocol):
    def start_heartbeat(self, interval_seconds: float = 0.5) -> None: ...

    def stop_heartbeat(self) -> None: ...


class TelemetrySource(Protocol):
    def set_telemetry_handler(
        self,
        handler: Callable[[bytes], None] | None,
    ) -> None: ...


@dataclass(frozen=True)
class SequenceResult:
    name: str
    completed: bool
    interrupted: bool


ActuatorResult = Command | ActionSequence | SequenceResult


@dataclass(frozen=True)
class _Prompt:
    text: str
    future: Future[ActuatorResult]
    submitted_at: float


@dataclass(frozen=True)
class _CommandProposal:
    text: str
    payload: str
    future: Future[ActuatorResult]
    submitted_at: float
    inference_ms: float


class ActuatorRuntime:
    """Run inference and hardware I/O on separate threads with bounded queues.

    ``submit_prompt`` returns a future completed after its validated command or
    full keyframe sequence has been applied and acknowledged by the actuator.
    """

    def __init__(
        self,
        controller: Controller,
        propose_command: Callable[[str], str],
        *,
        queue_size: int = 8,
        heartbeat_sender: HeartbeatSender | None = None,
        heartbeat_interval_seconds: float = 0.5,
        sequence_tick_seconds: float = 0.05,
        telemetry_store: TelemetryStore | None = None,
        telemetry_source: TelemetrySource | None = None,
        telemetry_max_age_seconds: float = 2.5,
        safety_policy: SensorSafetyPolicy | None = None,
        thinking_state_callback: Callable[[bool], None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")
        if heartbeat_interval_seconds <= 0:
            raise ValueError("heartbeat_interval_seconds must be positive")
        if sequence_tick_seconds <= 0:
            raise ValueError("sequence_tick_seconds must be positive")
        if telemetry_max_age_seconds <= 0:
            raise ValueError("telemetry_max_age_seconds must be positive")
        if telemetry_store is not None and telemetry_source is None:
            raise ValueError("telemetry_source is required with telemetry_store")
        if safety_policy is not None and telemetry_store is None:
            raise ValueError("telemetry_store is required with safety_policy")
        self._controller = controller
        self._propose_command = propose_command
        self._prompt_queue: queue.Queue[_Prompt | None] = queue.Queue(queue_size)
        self._command_queue: queue.Queue[_CommandProposal | None] = queue.Queue(
            queue_size
        )
        self._priority_queue: queue.Queue[_CommandProposal] = queue.Queue(queue_size)
        self._heartbeat_sender = heartbeat_sender
        self._heartbeat_interval_seconds = heartbeat_interval_seconds
        self._sequence_tick_seconds = sequence_tick_seconds
        self._telemetry_store = telemetry_store
        self._telemetry_source = telemetry_source
        self._telemetry_max_age_seconds = telemetry_max_age_seconds
        self._safety_policy = safety_policy
        self._thinking_state_callback = thinking_state_callback
        self._monotonic = monotonic
        self._perf_counter = perf_counter
        self._lifecycle_lock = threading.Lock()
        self._sequence_lock = threading.Lock()
        self._active_sequence_cancel: threading.Event | None = None
        self._active_sequence_name: str | None = None
        self._sensor_interlock_lock = threading.Lock()
        self._sensor_interlock_active = False
        self._safety_stop_event = threading.Event()
        self._safety_stop_reason: str | None = None
        self._emergency_stop_event = threading.Event()
        self._emergency_stop_lock = threading.Lock()
        self._emergency_stop_futures: list[Future[ActuatorResult]] = []
        self._running = False
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="actuator-inference",
            daemon=True,
        )
        self._io_thread = threading.Thread(
            target=self._io_loop,
            name="actuator-io",
            daemon=True,
        )

    def start(self) -> None:
        """Start the command consumer, inference producer, and optional heartbeat."""
        with self._lifecycle_lock:
            if self._running:
                raise RuntimeError("actuator runtime is already running")
            self._running = True
        try:
            if self._telemetry_store is not None and self._telemetry_source is not None:
                self._telemetry_source.set_telemetry_handler(
                    self._receive_telemetry
                )
            if self._heartbeat_sender is not None:
                self._heartbeat_sender.start_heartbeat(
                    self._heartbeat_interval_seconds
                )
            self._io_thread.start()
            self._inference_thread.start()
        except Exception:
            with self._lifecycle_lock:
                self._running = False
            if self._heartbeat_sender is not None:
                self._heartbeat_sender.stop_heartbeat()
            if self._telemetry_source is not None:
                self._telemetry_source.set_telemetry_handler(None)
            raise

    def submit_prompt(self, text: str) -> Future[ActuatorResult]:
        """Queue a prompt without blocking; fail explicitly when the queue is full."""
        future: Future[ActuatorResult] = Future()
        submitted_at = self._monotonic()
        logger.info(
            "prompt_queued",
            extra={
                "event": "prompt_queued",
                "timestamp": time.time(),
                "prompt": text,
            },
        )
        with self._lifecycle_lock:
            if not self._running:
                raise RuntimeError("actuator runtime is not running")
            try:
                self._prompt_queue.put_nowait(_Prompt(text, future, submitted_at))
            except queue.Full:
                logger.warning(
                    "prompt_queue_full",
                    extra={
                        "event": "prompt_queue_full",
                        "timestamp": time.time(),
                        "prompt": text,
                    },
                )
                raise
        return future

    def submit_command(
        self,
        command: Command,
        *,
        high_priority: bool = True,
    ) -> Future[ActuatorResult]:
        """Queue a prevalidated command, optionally interrupting active motion."""
        future: Future[ActuatorResult] = Future()
        proposal = _CommandProposal(
            text=f"priority command: {command.kind}",
            payload=command.model_dump_json(),
            future=future,
            submitted_at=self._monotonic(),
            inference_ms=0.0,
        )
        with self._lifecycle_lock:
            if not self._running:
                raise RuntimeError("actuator runtime is not running")
            target_queue = self._priority_queue if high_priority else self._command_queue
            target_queue.put_nowait(proposal)
        if high_priority:
            self.interrupt_sequence(f"high-priority command: {command.kind}")
        return future

    def interrupt_sequence(self, reason: str = "sequence interrupted") -> bool:
        """Interrupt active keyframes without issuing a rollback movement."""
        with self._sequence_lock:
            cancellation = self._active_sequence_cancel
            sequence_name = self._active_sequence_name
            if cancellation is None or cancellation.is_set():
                return False
            cancellation.set()
        logger.info(
            "sequence_interrupted",
            extra={
                "event": "sequence_interrupted",
                "timestamp": time.time(),
                "sequence": sequence_name,
                "reason": reason,
            },
        )
        return True

    def emergency_stop(self) -> Future[ActuatorResult]:
        """Cancel active motion and request a controller fault/stop on the I/O loop."""
        future: Future[ActuatorResult] = Future()
        with self._lifecycle_lock:
            if not self._running:
                raise RuntimeError("actuator runtime is not running")
        with self._emergency_stop_lock:
            self._emergency_stop_futures.append(future)
            self._emergency_stop_event.set()
        self.interrupt_sequence("emergency stop requested")
        return future

    def close(self) -> None:
        """Drain accepted prompts and commands, then stop periodic heartbeats."""
        with self._lifecycle_lock:
            if not self._running:
                return
            self._running = False
        self.interrupt_sequence("runtime closing")
        self._prompt_queue.put(None)
        self._inference_thread.join()
        self._command_queue.put(None)
        self._io_thread.join()
        if self._heartbeat_sender is not None:
            self._heartbeat_sender.stop_heartbeat()
        if self._telemetry_source is not None:
            self._telemetry_source.set_telemetry_handler(None)

    def __enter__(self) -> "ActuatorRuntime":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def _inference_loop(self) -> None:
        while True:
            prompt = self._prompt_queue.get()
            try:
                if prompt is None:
                    return
                if not prompt.future.set_running_or_notify_cancel():
                    continue
                inference_started = self._perf_counter()
                try:
                    self._set_thinking_state(True)
                    try:
                        logger.info(
                            "inference_started",
                            extra={
                                "event": "inference_started",
                                "timestamp": time.time(),
                                "prompt": prompt.text,
                            },
                        )
                        inference_prompt = prompt.text
                        if self._telemetry_store is not None:
                            inference_prompt = self._telemetry_store.prompt_context(
                                prompt.text,
                                max_age_seconds=self._telemetry_max_age_seconds,
                            )
                        payload = self._propose_command(inference_prompt)
                    finally:
                        self._set_thinking_state(False)
                    inference_ms = (self._perf_counter() - inference_started) * 1000
                    logger.info(
                        "inference_completed",
                        extra={
                            "event": "inference_completed",
                            "timestamp": time.time(),
                            "prompt": prompt.text,
                            "telemetry_context": (
                                inference_prompt
                                if self._telemetry_store is not None
                                else None
                            ),
                            "raw_output": payload,
                            "inference_ms": inference_ms,
                        },
                    )
                    self._command_queue.put(
                        _CommandProposal(
                            prompt.text,
                            payload,
                            prompt.future,
                            prompt.submitted_at,
                            inference_ms,
                        )
                    )
                except Exception as error:
                    future_error = error
                    if isinstance(error, TelemetryUnavailableError):
                        stop_error = self._request_safety_stop()
                        if stop_error is not None:
                            future_error = stop_error
                    prompt.future.set_exception(future_error)
                    logger.exception(
                        "inference_failed",
                        extra={
                            "event": "inference_failed",
                            "timestamp": time.time(),
                            "prompt": prompt.text,
                        },
                    )
            finally:
                self._prompt_queue.task_done()

    def _set_thinking_state(self, thinking: bool) -> None:
        if self._thinking_state_callback is None:
            return
        try:
            self._thinking_state_callback(thinking)
        except Exception:
            logger.exception(
                "Thinking-state callback failed",
                extra={
                    "event": "thinking_state_callback_failed",
                    "timestamp": time.time(),
                    "thinking": thinking,
                },
            )

    def _io_loop(self) -> None:
        closing = False
        while True:
            if self._emergency_stop_event.is_set():
                self._emergency_stop_event.clear()
                with self._emergency_stop_lock:
                    futures = self._emergency_stop_futures
                    self._emergency_stop_futures = []
                try:
                    self._controller.emergency_stop()
                except Exception as error:
                    logger.exception(
                        "emergency_stop_failed",
                        extra={
                            "event": "emergency_stop_failed",
                            "timestamp": time.time(),
                        },
                    )
                    for future in futures:
                        future.set_exception(error)
                else:
                    for future in futures:
                        future.set_result(Stop(kind="stop"))
                continue
            if self._safety_stop_event.is_set():
                reason = self._safety_stop_reason or "sensor safety interlock"
                self._safety_stop_event.clear()
                self._safety_stop_reason = None
                try:
                    self._controller.emergency_stop()
                except Exception:
                    logger.exception(
                        "sensor_interlock_stop_failed",
                        extra={
                            "event": "sensor_interlock_stop_failed",
                            "timestamp": time.time(),
                            "reason": reason,
                        },
                    )
                continue
            try:
                proposal = self._priority_queue.get_nowait()
                source_queue = self._priority_queue
            except queue.Empty:
                try:
                    proposal = self._command_queue.get(timeout=0.02)
                    source_queue = self._command_queue
                except queue.Empty:
                    if closing and self._priority_queue.empty():
                        return
                    continue
            try:
                if proposal is None:
                    closing = True
                    if self._priority_queue.empty():
                        return
                    continue
                try:
                    try:
                        action = parse_action(proposal.payload)
                    except ValidationError:
                        command = self._controller.validate_json(proposal.payload)
                        self._apply_safe_command(command)
                        proposal.future.set_result(command)
                        continue
                    if isinstance(action, ActionSequence):
                        result = self._execute_sequence(action)
                        proposal.future.set_result(result)
                    else:
                        self._controller.validate_json(proposal.payload)
                        self._apply_safe_command(action)
                        proposal.future.set_result(action)
                except Exception as error:
                    if isinstance(error, (TelemetryUnavailableError, SensorSafetyError)):
                        stop_error = self._request_safety_stop()
                        self._safety_stop_event.clear()
                        self._safety_stop_reason = None
                        if stop_error is not None:
                            error = stop_error
                    proposal.future.set_exception(error)
                    logger.exception(
                        "command_application_failed",
                        extra={
                            "event": "command_application_failed",
                            "timestamp": time.time(),
                            "prompt": proposal.text,
                            "inference_ms": proposal.inference_ms,
                            "queue_wait_ms": (
                                self._monotonic() - proposal.submitted_at
                            )
                            * 1000,
                        },
                    )
            finally:
                source_queue.task_done()

    def _apply_safe_command(self, command: Command) -> None:
        if not isinstance(command, Stop) and self._telemetry_store is not None:
            snapshot, _ = self._telemetry_store.latest(
                max_age_seconds=self._telemetry_max_age_seconds
            )
        else:
            snapshot = None
        if not isinstance(command, Stop) and self._safety_policy is not None:
            if snapshot is None:
                raise TelemetryUnavailableError(
                    "sensor telemetry is required for this safety policy"
                )
            self._safety_policy.validate(snapshot)
        logger.info(
            "sequence_command",
            extra={
                "event": "sequence_command",
                "timestamp": time.time(),
                "command": command.model_dump(mode="json"),
            },
        )
        self._controller.handle_command(command)

    def _execute_sequence(self, sequence: ActionSequence) -> SequenceResult:
        cancellation = threading.Event()
        with self._sequence_lock:
            self._active_sequence_cancel = cancellation
            self._active_sequence_name = sequence.name
        logger.info(
            "sequence_started",
            extra={
                "event": "sequence_started",
                "timestamp": time.time(),
                "sequence": sequence.name,
                "keyframes": len(sequence.keyframes),
            },
        )
        started_at = self._monotonic()
        previous_frame_at = 0
        previous_targets: dict[str, Command] = {}
        try:
            for frame in sequence.keyframes:
                frame_at = frame.at_ms / 1000
                targets = frame_targets(frame)
                duration = max(0.0, frame_at - previous_frame_at / 1000)
                for stop in frame_stops(frame):
                    if not self._wait_until(started_at + frame_at, cancellation):
                        return self._sequence_cancelled(sequence.name)
                    self._apply_safe_command(stop)
                    logger.info(
                        "sequence_completed",
                        extra={
                            "event": "sequence_completed",
                            "timestamp": time.time(),
                            "sequence": sequence.name,
                            "completed": True,
                        },
                    )
                    return SequenceResult(sequence.name, completed=True, interrupted=False)

                transitions = {
                    kind: (previous_targets[kind], target)
                    for kind, target in targets.items()
                    if kind in previous_targets
                    and type(previous_targets[kind]) is type(target)
                    and duration > 0
                }
                immediate_targets = {
                    kind: target
                    for kind, target in targets.items()
                    if kind not in transitions
                }

                if transitions:
                    steps = max(1, math.ceil(duration / self._sequence_tick_seconds))
                    for step in range(1, steps + 1):
                        deadline = started_at + previous_frame_at / 1000 + (
                            duration * step / steps
                        )
                        if not self._wait_until(deadline, cancellation):
                            return self._sequence_cancelled(sequence.name)
                        for start, target in transitions.values():
                            interpolated = interpolation_points(
                                start,
                                target,
                                step / steps,
                                frame.easing,
                            )
                            self._apply_safe_command(interpolated)

                for target in immediate_targets.values():
                    if not self._wait_until(started_at + frame_at, cancellation):
                        return self._sequence_cancelled(sequence.name)
                    self._apply_safe_command(target)
                previous_targets.update(targets)
                previous_frame_at = frame.at_ms

            logger.info(
                "sequence_completed",
                extra={
                    "event": "sequence_completed",
                    "timestamp": time.time(),
                    "sequence": sequence.name,
                    "completed": True,
                },
            )
            return SequenceResult(sequence.name, completed=True, interrupted=False)
        finally:
            with self._sequence_lock:
                if self._active_sequence_cancel is cancellation:
                    self._active_sequence_cancel = None
                    self._active_sequence_name = None

    def _wait_until(self, deadline: float, cancellation: threading.Event) -> bool:
        remaining = deadline - self._monotonic()
        return not cancellation.wait(max(0.0, remaining))

    def _sequence_cancelled(self, name: str) -> SequenceResult:
        logger.info(
            "sequence_cancelled",
            extra={
                "event": "sequence_cancelled",
                "timestamp": time.time(),
                "sequence": name,
            },
        )
        return SequenceResult(name, completed=False, interrupted=True)

    def _receive_telemetry(self, payload: bytes) -> None:
        if self._telemetry_store is None:
            return
        try:
            snapshot = self._telemetry_store.publish_json(payload)
        except Exception as error:
            logger.exception(
                "telemetry_rejected",
                extra={
                    "event": "telemetry_rejected",
                    "timestamp": time.time(),
                },
            )
            if self._safety_policy is not None:
                self._trigger_sensor_interlock(str(error))
            return
        if self._safety_policy is None:
            return
        try:
            self._safety_policy.validate(snapshot)
        except SensorSafetyError as error:
            self._trigger_sensor_interlock(str(error))
        else:
            with self._sensor_interlock_lock:
                self._sensor_interlock_active = False

    def _trigger_sensor_interlock(self, reason: str) -> None:
        with self._sensor_interlock_lock:
            if self._sensor_interlock_active:
                return
            self._sensor_interlock_active = True
            self._safety_stop_reason = reason
            self._safety_stop_event.set()
        self.interrupt_sequence(f"sensor interlock: {reason}")

    def _request_safety_stop(self) -> Exception | None:
        try:
            self._controller.emergency_stop()
        except Exception as error:
            logger.exception(
                "sensor_interlock_stop_failed",
                extra={
                    "event": "sensor_interlock_stop_failed",
                    "timestamp": time.time(),
                },
            )
            return error
        return None
