"""Fail-closed controller state machine with an inactivity watchdog."""

import logging
import time
from enum import Enum
from typing import Callable, Protocol

from pydantic import ValidationError

from .models import Command, Stop, is_emergency_stop, parse_command

logger = logging.getLogger(__name__)


class ControllerState(str, Enum):
    SAFE = "safe"
    ARMED = "armed"
    FAULT = "fault"


class Actuator(Protocol):
    def apply(self, command: Command) -> None: ...

    def stop(self) -> None: ...


class Controller:
    def __init__(self, actuator: Actuator, watchdog_seconds: float = 1.5) -> None:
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
        if self._state is not ControllerState.ARMED:
            raise RuntimeError(f"controller is {self._state.value}, not armed")
        try:
            command = parse_command(payload)
        except ValidationError:
            self._trip("rejected malformed or out-of-range command")
            raise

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
        if is_emergency_stop(text, hotkey):
            self.emergency_stop()
            return Stop(kind="stop")
        if self._state is not ControllerState.ARMED:
            raise RuntimeError(f"controller is {self._state.value}, not armed")
        try:
            payload = propose_command(text)
        except Exception:
            self._trip("command proposal failed")
            raise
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
