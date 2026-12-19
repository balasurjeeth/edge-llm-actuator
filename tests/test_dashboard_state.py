import logging

from edge_actuator.dashboard_state import DashboardLogHandler, DashboardState


def test_dashboard_state_tracks_rig_metrics_and_bounded_event_history() -> None:
    state = DashboardState(history_size=2)
    state.record("inference_started", timestamp=99.0)
    state.record(
        "command_validated",
        timestamp=100.0,
        command={"kind": "servo_set", "angle_deg": 120},
    )
    state.record("inference_completed", timestamp=101.0, inference_ms=350.5)
    state.record("actuator_ack", timestamp=102.0, round_trip_ms=14.2)

    snapshot = state.snapshot()

    assert snapshot["servo_angle_deg"] == 120
    assert snapshot["inference_ms"] == 350.5
    assert snapshot["serial_round_trip_ms"] == 14.2
    assert snapshot["connected"] is True
    assert snapshot["thinking"] is False
    assert [event["event"] for event in snapshot["events"]] == [
        "inference_completed",
        "actuator_ack",
    ]


def test_dashboard_state_marks_inference_thinking_until_completion() -> None:
    state = DashboardState()

    state.record("inference_started", timestamp=10.0)
    assert state.snapshot()["thinking"] is True

    state.record("inference_failed", timestamp=11.0)
    assert state.snapshot()["thinking"] is False


def test_dashboard_log_handler_ignores_non_structured_and_private_prompt_data() -> None:
    state = DashboardState()
    handler = DashboardLogHandler(state)
    record = logging.LogRecord(
        name="edge_actuator.controller",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="command_validated",
        args=(),
        exc_info=None,
    )
    record.event = "command_validated"
    record.timestamp = 123.0
    record.prompt = "private prompt content"
    record.command = {"kind": "pwm_set", "pwm_pct": 35}
    handler.emit(record)

    snapshot = state.snapshot()

    assert snapshot["pwm_pct"] == 35
    assert "prompt" not in snapshot["events"][0]


def test_dashboard_state_copies_nested_snapshot_values() -> None:
    state = DashboardState()
    state.record(
        "sensor_telemetry_validated",
        telemetry={"current_ma": 200},
    )

    first = state.snapshot()
    first["telemetry"]["current_ma"] = 9999
    first["events"][0]["telemetry"]["current_ma"] = 8888

    assert state.snapshot()["telemetry"]["current_ma"] == 200
    assert state.snapshot()["events"][0]["telemetry"]["current_ma"] == 200
