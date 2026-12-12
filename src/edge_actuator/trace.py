"""JSONL flight-recorder support for structured actuator events."""

import json
import logging
import threading
from pathlib import Path
from typing import Any


_TRACE_FIELDS = (
    "prompt",
    "raw_output",
    "command",
    "command_id",
    "sequence",
    "attempt",
    "round_trip_ms",
    "inference_ms",
    "parse_ms",
    "error_code",
    "telemetry",
    "raw_frame_b64",
    "sequence_name",
    "completed",
    "interrupted",
)

_TRACE_EVENTS = frozenset(
    {
        "prompt_queued",
        "inference_started",
        "inference_completed",
        "inference_failed",
        "command_validated",
        "sequence_command",
        "actuator_ack",
        "actuator_nack",
        "mock_actuator_ack",
        "sensor_telemetry_received",
        "sensor_telemetry_validated",
        "telemetry_rejected",
        "sequence_started",
        "sequence_completed",
        "sequence_cancelled",
        "command_application_failed",
        "emergency_stop_failed",
    }
)


class JsonlTraceRecorder(logging.Handler):
    """Append selected structured runtime events to a versioned JSONL trace."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(level=logging.INFO)
        self.path = Path(path)
        self._file = self.path.open("a", encoding="utf-8", newline="\n")
        self._lock = threading.Lock()
        self.previous_logger_level: int | None = None

    def emit(self, record: logging.LogRecord) -> None:
        event = getattr(record, "event", None)
        if not isinstance(event, str) or event not in _TRACE_EVENTS:
            return
        entry: dict[str, Any] = {
            "trace_version": 1,
            "timestamp": getattr(record, "timestamp", record.created),
            "event": event,
        }
        for field in _TRACE_FIELDS:
            if hasattr(record, field):
                value = getattr(record, field)
                try:
                    json.dumps(value, allow_nan=False)
                except (TypeError, ValueError):
                    continue
                entry[field] = value
        encoded = json.dumps(entry, separators=(",", ":"), allow_nan=False)
        with self._lock:
            self._file.write(encoded + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()
        super().close()


def attach_trace_recorder(path: str | Path) -> tuple[logging.Logger, JsonlTraceRecorder]:
    """Attach a recorder to package events and return it for deterministic cleanup."""
    logger = logging.getLogger("edge_actuator")
    recorder = JsonlTraceRecorder(path)
    recorder.previous_logger_level = logger.level
    logger.setLevel(min(logger.level or logging.WARNING, logging.INFO))
    logger.addHandler(recorder)
    return logger, recorder


def detach_trace_recorder(
    logger: logging.Logger,
    recorder: JsonlTraceRecorder,
) -> None:
    logger.removeHandler(recorder)
    if recorder.previous_logger_level is not None:
        logger.setLevel(recorder.previous_logger_level)
    recorder.close()
