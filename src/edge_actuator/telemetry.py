"""Validated sensor snapshots and local sensor-based safety interlocks."""

import json
import logging
import threading
import time
from typing import Annotated, Callable

from pydantic import BaseModel, ConfigDict, Field, model_validator

DistanceCm = Annotated[float, Field(ge=0, le=10000)]
TiltDegrees = Annotated[float, Field(ge=-180, le=180)]
CurrentMa = Annotated[int, Field(ge=0, le=100000)]
LimitSwitchMask = Annotated[int, Field(ge=0, le=65535)]

logger = logging.getLogger(__name__)


class TelemetrySnapshot(BaseModel):
    """A sensor snapshot from the device, with explicit engineering units."""

    model_config = ConfigDict(strict=True, extra="forbid")

    distance_cm: DistanceCm | None = None
    tilt_x_deg: TiltDegrees | None = None
    tilt_y_deg: TiltDegrees | None = None
    current_ma: CurrentMa | None = None
    limit_switches: LimitSwitchMask | None = None

    @model_validator(mode="after")
    def require_sensor_value(self) -> "TelemetrySnapshot":
        if all(value is None for value in self.model_dump().values()):
            raise ValueError("telemetry snapshot must contain at least one reading")
        return self


class TelemetryUnavailableError(RuntimeError):
    """No recent valid telemetry is available for a required safety decision."""


class SensorSafetyError(RuntimeError):
    """A fresh sensor reading violates a configured motion safety limit."""


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate telemetry field: {key}")
        result[key] = value
    return result


def parse_telemetry_json(payload: bytes | str) -> TelemetrySnapshot:
    """Parse strict telemetry JSON and reject duplicate keys."""
    data = json.loads(payload, object_pairs_hook=_unique_json_object)
    if isinstance(data, dict):
        for field in ("distance_cm", "tilt_x_deg", "tilt_y_deg"):
            value = data.get(field)
            if type(value) is int:
                data[field] = float(value)
    return TelemetrySnapshot.model_validate(data, strict=True)


class TelemetryStore:
    """Thread-safe latest valid snapshot store."""

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        wall_time: Callable[[], float] = time.time,
    ) -> None:
        self._monotonic = monotonic
        self._wall_time = wall_time
        self._lock = threading.Lock()
        self._snapshot: TelemetrySnapshot | None = None
        self._received_at: float | None = None
        self._timestamp: float | None = None

    def publish_json(self, payload: bytes | str) -> TelemetrySnapshot:
        """Validate and atomically store one device telemetry JSON payload."""
        snapshot = parse_telemetry_json(payload)
        with self._lock:
            self._snapshot = snapshot
            self._received_at = self._monotonic()
            self._timestamp = self._wall_time()
            timestamp = self._timestamp
        logger.info(
            "sensor_telemetry_validated",
            extra={
                "event": "sensor_telemetry_validated",
                "timestamp": timestamp,
                "telemetry": snapshot.model_dump(mode="json"),
            },
        )
        return snapshot

    def latest(
        self,
        *,
        max_age_seconds: float,
    ) -> tuple[TelemetrySnapshot, float]:
        """Return the last snapshot and its age, rejecting missing or stale data."""
        snapshot, age_seconds, _ = self._latest_record(max_age_seconds)
        return snapshot, age_seconds

    def _latest_record(
        self,
        max_age_seconds: float,
    ) -> tuple[TelemetrySnapshot, float, float]:
        if max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be positive")
        with self._lock:
            snapshot = self._snapshot
            received_at = self._received_at
            timestamp = self._timestamp
        if snapshot is None or received_at is None:
            raise TelemetryUnavailableError("no valid sensor telemetry received")
        age_seconds = self._monotonic() - received_at
        if age_seconds < 0 or age_seconds > max_age_seconds:
            raise TelemetryUnavailableError(
                f"sensor telemetry is stale ({age_seconds:.3f}s old)"
            )
        assert timestamp is not None
        return snapshot, age_seconds, timestamp

    def prompt_context(
        self,
        user_request: str,
        *,
        max_age_seconds: float,
    ) -> str:
        """Serialize a user request with the latest fresh sensor snapshot."""
        snapshot, age_seconds, timestamp = self._latest_record(max_age_seconds)
        return json.dumps(
            {
                "user_request": user_request,
                "telemetry": {
                    **snapshot.model_dump(mode="json"),
                    "received_at_unix": timestamp,
                    "age_ms": round(age_seconds * 1000, 1),
                },
            },
            separators=(",", ":"),
        )


class SensorSafetyPolicy:
    """Fail-closed local guardrails that do not rely on LLM compliance."""

    def __init__(
        self,
        *,
        max_current_ma: int | None = None,
        max_abs_tilt_deg: float | None = None,
        min_distance_cm: float | None = None,
        require_clear_limit_switches: bool = True,
    ) -> None:
        if max_current_ma is not None and max_current_ma < 0:
            raise ValueError("max_current_ma cannot be negative")
        if max_abs_tilt_deg is not None and not 0 <= max_abs_tilt_deg <= 180:
            raise ValueError("max_abs_tilt_deg must be between 0 and 180")
        if min_distance_cm is not None and min_distance_cm < 0:
            raise ValueError("min_distance_cm cannot be negative")
        self.max_current_ma = max_current_ma
        self.max_abs_tilt_deg = max_abs_tilt_deg
        self.min_distance_cm = min_distance_cm
        self.require_clear_limit_switches = require_clear_limit_switches

    def validate(
        self,
        snapshot: TelemetrySnapshot,
    ) -> None:
        """Reject a command if sensor data hits any configured interlock."""
        if self.max_current_ma is not None:
            if snapshot.current_ma is None:
                raise SensorSafetyError("motor current telemetry is required")
            if snapshot.current_ma >= self.max_current_ma:
                raise SensorSafetyError(
                    "motor current is at or above the configured limit"
                )
        if self.max_abs_tilt_deg is not None:
            for axis, value in (
                ("x", snapshot.tilt_x_deg),
                ("y", snapshot.tilt_y_deg),
            ):
                if value is None:
                    raise SensorSafetyError(f"tilt telemetry for {axis} is required")
                if abs(value) >= self.max_abs_tilt_deg:
                    raise SensorSafetyError(
                        f"tilt on {axis} axis is at or above the configured limit"
                    )
        if self.min_distance_cm is not None:
            if snapshot.distance_cm is None:
                raise SensorSafetyError("distance telemetry is required")
            if snapshot.distance_cm <= self.min_distance_cm:
                raise SensorSafetyError(
                    "object distance is at or below the configured minimum"
                )
        if self.require_clear_limit_switches:
            if snapshot.limit_switches is None:
                raise SensorSafetyError("limit switch telemetry is required")
            if snapshot.limit_switches != 0:
                raise SensorSafetyError("one or more limit switches are active")
