"""Thread-safe dashboard snapshots derived from structured actuator logs."""

import logging
import threading
import time
from copy import deepcopy
from collections import deque
from typing import Any


_EVENT_FIELDS = (
    "command",
    "command_id",
    "sequence",
    "attempt",
    "round_trip_ms",
    "inference_ms",
    "parse_ms",
    "error_code",
    "reason",
    "sequence",
    "completed",
    "interrupted",
    "telemetry",
)


class DashboardState:
    """Keep the current virtual-rig state, recent metrics, and event history."""

    def __init__(self, *, history_size: int = 100) -> None:
        if history_size <= 0:
            raise ValueError("history_size must be positive")
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=history_size)
        self._state: dict[str, Any] = {
            "connected": False,
            "thinking": False,
            "servo_angle_deg": 90,
            "motor_speed_pct": 0,
            "pwm_pct": 0,
            "inference_ms": None,
            "serial_round_trip_ms": None,
            "telemetry": {},
            "updated_at": time.time(),
        }

    def record(self, event: str, **fields: Any) -> None:
        timestamp = fields.pop("timestamp", time.time())
        entry: dict[str, Any] = {"event": event, "timestamp": timestamp}
        entry.update(
            {
                name: fields[name]
                for name in _EVENT_FIELDS
                if name in fields and _is_json_value(fields[name])
            }
        )
        with self._lock:
            self._apply_event(event, fields)
            self._state["updated_at"] = timestamp
            self._events.append(entry)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "telemetry": dict(self._state["telemetry"]),
                "events": deepcopy(list(self._events)),
            }

    def _apply_event(self, event: str, fields: dict[str, Any]) -> None:
        if event == "inference_started":
            self._state["thinking"] = True
        elif event in ("inference_completed", "inference_failed"):
            self._state["thinking"] = False
            if event == "inference_completed" and isinstance(
                fields.get("inference_ms"), (int, float)
            ):
                self._state["inference_ms"] = fields["inference_ms"]
        elif event == "actuator_ack":
            self._state["connected"] = True
            if isinstance(fields.get("round_trip_ms"), (int, float)):
                self._state["serial_round_trip_ms"] = fields["round_trip_ms"]
        elif event == "actuator_nack":
            self._state["connected"] = True
        elif event in ("sensor_telemetry_received", "sensor_telemetry_validated"):
            telemetry = fields.get("telemetry")
            if isinstance(telemetry, dict):
                self._state["telemetry"] = dict(telemetry)
        elif event in ("command_validated", "sequence_command", "mock_actuator_ack"):
            command = fields.get("command")
            if isinstance(command, dict):
                self._apply_command(command)
            if event == "mock_actuator_ack":
                self._state["connected"] = True

    def _apply_command(self, command: dict[str, Any]) -> None:
        kind = command.get("kind")
        if kind == "servo_set" and isinstance(command.get("angle_deg"), int):
            self._state["servo_angle_deg"] = command["angle_deg"]
        elif kind == "motor_set" and isinstance(command.get("speed_pct"), int):
            self._state["motor_speed_pct"] = command["speed_pct"]
        elif kind == "pwm_set" and isinstance(command.get("pwm_pct"), int):
            self._state["pwm_pct"] = command["pwm_pct"]


class DashboardLogHandler(logging.Handler):
    """Adapt actuator structured log records into dashboard events."""

    def __init__(self, state: DashboardState) -> None:
        super().__init__(level=logging.INFO)
        self._state = state

    def emit(self, record: logging.LogRecord) -> None:
        event = getattr(record, "event", None)
        if not isinstance(event, str):
            return
        fields = {
            name: getattr(record, name)
            for name in _EVENT_FIELDS
            if hasattr(record, name)
        }
        timestamp = getattr(record, "timestamp", record.created)
        try:
            self._state.record(event, timestamp=timestamp, **fields)
        except Exception:
            self.handleError(record)


def _is_json_value(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int, float)):
        return True
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_value(item)
            for key, item in value.items()
        )
    return False
