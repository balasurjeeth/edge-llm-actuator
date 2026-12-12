import json

import pytest

from edge_actuator.cli import main
from edge_actuator.models import ServoSet
from edge_actuator.replay import load_replay_commands, replay_commands, replay_trace
from edge_actuator.transport import MockTransport


def _trace_line(event, timestamp, **fields):
    return json.dumps(
        {"trace_version": 1, "event": event, "timestamp": timestamp, **fields}
    )


def test_replay_cli_plays_acknowledged_mock_trace(tmp_path, capsys):
    trace = tmp_path / "session.jsonl"
    trace.write_text(
        "\n".join(
            [
                _trace_line(
                    "mock_actuator_ack",
                    10,
                    command={"kind": "servo_set", "angle_deg": 110},
                ),
                _trace_line("inference_completed", 10.1, raw_output="ignored"),
                _trace_line(
                    "actuator_ack",
                    10.2,
                    command_id=5,
                    sequence=3,
                ),
                "",
            ]
        ),
        encoding="utf-8",
    )

    result = main(["replay", "--trace", str(trace), "--speed", "1000"])

    assert result == 0
    assert "Replayed 1 acknowledged commands" in capsys.readouterr().out


def test_recorded_dry_run_trace_can_be_replayed_end_to_end(tmp_path, capsys):
    trace = tmp_path / "roundtrip.jsonl"

    record_result = main(
        [
            "--dry-run",
            "--trace",
            str(trace),
            "--command",
            '{"kind":"servo_set","angle_deg":95}',
        ]
    )
    replay_result = main(
        ["replay", "--trace", str(trace), "--dry-run", "--speed", "1000"]
    )

    assert record_result == 0
    assert replay_result == 0
    assert "Replayed 2 acknowledged commands" in capsys.readouterr().out


def test_replay_uses_recorded_timing_and_only_acknowledged_commands(tmp_path):
    trace = tmp_path / "timed.jsonl"
    trace.write_text(
        "\n".join(
            [
                _trace_line(
                    "mock_actuator_ack",
                    20.0,
                    command={"kind": "servo_set", "angle_deg": 80},
                ),
                _trace_line(
                    "mock_actuator_ack",
                    21.0,
                    command={"kind": "servo_set", "angle_deg": 100},
                ),
            ]
        ),
        encoding="utf-8",
    )
    commands = load_replay_commands(trace)
    delays = []
    transport = MockTransport()

    count = replay_commands(commands, transport, speed=2.0, sleep=delays.append)

    assert count == 2
    assert delays == [0.5]
    assert transport.commands[-2:] == [
        ServoSet(kind="servo_set", angle_deg=80),
        ServoSet(kind="servo_set", angle_deg=100),
    ]


def test_invalid_trace_fails_before_transport_is_touched(tmp_path):
    trace = tmp_path / "invalid.jsonl"
    trace.write_text(
        "\n".join(
            [
                _trace_line(
                    "mock_actuator_ack",
                    1.0,
                    command={"kind": "servo_set", "angle_deg": 90},
                ),
                _trace_line(
                    "mock_actuator_ack",
                    2.0,
                    command={"kind": "servo_set", "angle_deg": 180},
                ),
            ]
        ),
        encoding="utf-8",
    )
    transport = MockTransport()

    with pytest.raises(ValueError, match="canonical form"):
        replay_trace(trace, transport)

    assert transport.commands == []
