import pytest
from pydantic import ValidationError

from edge_actuator import (
    SensorSafetyError,
    SensorSafetyPolicy,
    TelemetrySnapshot,
    TelemetryStore,
    TelemetryUnavailableError,
    parse_telemetry_json,
)


def test_telemetry_store_validates_and_formats_fresh_prompt_context() -> None:
    clock = [10.0]
    wall_clock = [1700000000.0]
    store = TelemetryStore(
        monotonic=lambda: clock[0],
        wall_time=lambda: wall_clock[0],
    )
    snapshot = store.publish_json(
        '{"distance_cm":42.5,"current_ma":250,"limit_switches":0}'
    )

    assert snapshot.distance_cm == 42.5
    context = store.prompt_context(
        "Track the object",
        max_age_seconds=1,
    )
    assert '"user_request":"Track the object"' in context
    assert '"distance_cm":42.5' in context
    assert '"age_ms":0.0' in context

    clock[0] += 1.1
    with pytest.raises(TelemetryUnavailableError, match="stale"):
        store.latest(max_age_seconds=1)


def test_telemetry_accepts_integer_values_for_float_measurements() -> None:
    snapshot = parse_telemetry_json('{"distance_cm":42,"tilt_x_deg":0}')

    assert snapshot.distance_cm == 42.0
    assert snapshot.tilt_x_deg == 0.0


@pytest.mark.parametrize(
    "payload",
    [
        '{"current_ma":-1}',
        '{"distance_cm":"20"}',
        '{"unknown_sensor":1}',
        '{"limit_switches":0,"limit_switches":1}',
        '{}',
    ],
)
def test_telemetry_rejects_malformed_or_unsafe_data(payload: str) -> None:
    with pytest.raises((ValidationError, ValueError)):
        parse_telemetry_json(payload)


@pytest.mark.parametrize(
    ("payload", "policy", "reason"),
    [
        ('{"current_ma":1000}', SensorSafetyPolicy(max_current_ma=1000), "current"),
        ('{"tilt_x_deg":45,"tilt_y_deg":0}', SensorSafetyPolicy(max_abs_tilt_deg=45), "tilt"),
        ('{"distance_cm":5}', SensorSafetyPolicy(min_distance_cm=5), "distance"),
        ('{"limit_switches":1}', SensorSafetyPolicy(), "limit switch"),
    ],
)
def test_sensor_interlocks_reject_threshold_or_active_switch(
    payload: str,
    policy: SensorSafetyPolicy,
    reason: str,
) -> None:
    with pytest.raises(SensorSafetyError, match=reason):
        policy.validate(
            TelemetrySnapshot.model_validate_json(payload, strict=True),
        )


def test_sensor_interlock_fails_closed_when_required_reading_is_missing() -> None:
    policy = SensorSafetyPolicy(max_current_ma=1000)

    with pytest.raises(SensorSafetyError, match="current telemetry is required"):
        policy.validate(
            TelemetrySnapshot(distance_cm=100),
        )
