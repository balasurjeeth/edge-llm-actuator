"""Bounded producer-consumer runtime for inference and actuator I/O."""

import logging
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Protocol

from .controller import Controller
from .models import Command
from .telemetry import (
    SensorSafetyError,
    SensorSafetyPolicy,
    TelemetrySnapshot,
    TelemetryStore,
    TelemetryUnavailableError,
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
class _Prompt:
    text: str
    future: Future[Command]
    submitted_at: float


@dataclass(frozen=True)
class _CommandProposal:
    text: str
    payload: str
    future: Future[Command]
    submitted_at: float
    inference_ms: float


class ActuatorRuntime:
    """Run inference and hardware I/O on separate threads with bounded queues.

    ``submit_prompt`` returns a future completed only after the hardware command
    has been parsed, applied, and acknowledged by the actuator.
    """

    def __init__(
        self,
        controller: Controller,
        propose_command: Callable[[str], str],
        *,
        queue_size: int = 8,
        heartbeat_sender: HeartbeatSender | None = None,
        heartbeat_interval_seconds: float = 0.5,
        telemetry_store: TelemetryStore | None = None,
        telemetry_source: TelemetrySource | None = None,
        telemetry_max_age_seconds: float = 2.5,
        safety_policy: SensorSafetyPolicy | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")
        if heartbeat_interval_seconds <= 0:
            raise ValueError("heartbeat_interval_seconds must be positive")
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
        self._heartbeat_sender = heartbeat_sender
        self._heartbeat_interval_seconds = heartbeat_interval_seconds
        self._telemetry_store = telemetry_store
        self._telemetry_source = telemetry_source
        self._telemetry_max_age_seconds = telemetry_max_age_seconds
        self._safety_policy = safety_policy
        self._monotonic = monotonic
        self._perf_counter = perf_counter
        self._lifecycle_lock = threading.Lock()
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
                    self._telemetry_store.publish_json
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

    def submit_prompt(self, text: str) -> Future[Command]:
        """Queue a prompt without blocking; fail explicitly when the queue is full."""
        future: Future[Command] = Future()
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

    def close(self) -> None:
        """Drain accepted prompts and commands, then stop periodic heartbeats."""
        with self._lifecycle_lock:
            if not self._running:
                return
            self._running = False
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

    def _io_loop(self) -> None:
        while True:
            proposal = self._command_queue.get()
            try:
                if proposal is None:
                    return
                try:
                    command = self._controller.validate_json(proposal.payload)
                    snapshot: TelemetrySnapshot | None = None
                    if self._telemetry_store is not None:
                        snapshot, _ = self._telemetry_store.latest(
                            max_age_seconds=self._telemetry_max_age_seconds
                        )
                    if self._safety_policy is not None:
                        if snapshot is None:
                            raise TelemetryUnavailableError(
                                "sensor telemetry is required for this safety policy"
                            )
                        self._safety_policy.validate(snapshot)
                    self._controller.handle_command(command)
                    proposal.future.set_result(command)
                except Exception as error:
                    if isinstance(error, (TelemetryUnavailableError, SensorSafetyError)):
                        stop_error = self._request_safety_stop()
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
                self._command_queue.task_done()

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
