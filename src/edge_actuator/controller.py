"""Fail-closed controller state machine with an inactivity watchdog."""

import logging
import time
from enum import Enum
from typing import Callable

from pydantic import ValidationError

from .models import Command, Stop, is_emergency_stop, parse_command
from .transport import BaseActuatorTransport

logger = logging.getLogger(__name__)


class ControllerState(str, Enum):
    SAFE = "safe"
    ARMED = "armed"
    FAULT = "fault"


class Controller:
    def __init__(
        self,
        actuator: BaseActuatorTransport,
        watchdog_seconds: float = 1.5,
    ) -> None:
        if watchdog_seconds <= 0:
            raise ValueError("watchdog_seconds must be positive")
        self._actuator = actuator
        self._watchdog_seconds = watchdog_seconds
        self._state = ControllerState.SAFE
        self._last_command_at = time.monotonic()

    @property
    def state(self) -> ControllerState:
        return self._state

    def arm(self) -> None:
        if self._state is ControllerState.FAULT:
            raise RuntimeError("faulted controller requires an explicit reset")
        self._actuator.stop()
        self._last_command_at = time.monotonic()
        self._state = ControllerState.ARMED
        logger.info("Controller armed after sending a stop")

    def handle_json(self, payload: str) -> Command:
        command = self.validate_json(payload)
        return self.handle_command(command)

    def validate_json(self, payload: str) -> Command:
        """Parse and validate a proposal without sending it to the actuator."""
        if self._state is not ControllerState.ARMED:
            raise RuntimeError(f"controller is {self._state.value}, not armed")
        parse_started = time.perf_counter()
        try:
            command = parse_command(payload)
        except ValidationError:
            logger.warning(
                "command_validation_failed",
                extra={
                    "event": "command_validation_failed",
                    "timestamp": time.time(),
                    "parse_ms": (time.perf_counter() - parse_started) * 1000,
                },
            )
            self._trip("rejected malformed or out-of-range command")
            raise

        logger.info(
            "command_validated",
            extra={
                "event": "command_validated",
                "timestamp": time.time(),
                "command": command.model_dump(mode="json"),
                "parse_ms": (time.perf_counter() - parse_started) * 1000,
            },
        )
        return command

    def handle_command(self, command: Command) -> Command:
        """Apply an already validated command on the hardware I/O thread."""
        if self._state is not ControllerState.ARMED:
            raise RuntimeError(f"controller is {self._state.value}, not armed")
        try:
            if isinstance(command, Stop):
                self._actuator.stop()
            else:
                self._actuator.apply(command)
            self._last_command_at = time.monotonic()
        except Exception:
            self._trip("actuator transport failed")
            raise
        return command

    def handle_input(
        self,
        text: str,
        propose_command: Callable[[str], str],
        *,
        hotkey: str | None = None,
    ) -> Command:
        """Stop immediately on E-STOP input; otherwise validate an LLM proposal."""
        logger.info(
            "prompt_received",
            extra={
                "event": "prompt_received",
                "timestamp": time.time(),
                "prompt": text,
            },
        )
        if is_emergency_stop(text, hotkey):
            self.emergency_stop()
            return Stop(kind="stop")
        if self._state is not ControllerState.ARMED:
            raise RuntimeError(f"controller is {self._state.value}, not armed")
        inference_started = time.perf_counter()
        try:
            payload = propose_command(text)
        except Exception:
            logger.exception(
                "inference_failed",
                extra={
                    "event": "inference_failed",
                    "timestamp": time.time(),
                    "prompt": text,
                    "inference_ms": (time.perf_counter() - inference_started) * 1000,
                },
            )
            self._trip("command proposal failed")
            raise
        logger.info(
            "inference_completed",
            extra={
                "event": "inference_completed",
                "timestamp": time.time(),
                "prompt": text,
                "inference_ms": (time.perf_counter() - inference_started) * 1000,
            },
        )
        return self.handle_json(payload)

    def emergency_stop(self) -> None:
        """Fault and stop without consulting the LLM or requiring an armed state."""
        self._trip("emergency stop requested")

    def check_watchdog(self, now: float | None = None) -> bool:
        """Trip when armed without a valid command for the configured interval."""
        if self._state is not ControllerState.ARMED:
            return False
        current_time = time.monotonic() if now is None else now
        if current_time - self._last_command_at < self._watchdog_seconds:
            return False
        self._trip("command watchdog expired")
        return True

    def _trip(self, reason: str) -> None:
        self._state = ControllerState.FAULT
        logger.error("Controller fault: %s", reason)
        self._actuator.stop()
