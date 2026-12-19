import logging
import json
import sys
import types

import pytest
from pydantic import ValidationError

from edge_actuator import (
    ACK,
    BaseActuatorTransport,
    Controller,
    ControllerState,
    MockTransport,
    SerialTransport,
    ServoSet,
    decode_frame,
    encode_frame,
    parse_command,
)
from edge_actuator.cli import _parser, main


class FakeSerial:
    def __init__(self) -> None:
        self.incoming = bytearray()
        self.pending = bytearray()
        self.timeout = None
        self.write_timeout = None
        self.closed = False

    def read(self, size: int) -> bytes:
        if not self.incoming:
            return b""
        result = bytes(self.incoming[:size])
        del self.incoming[:size]
        return result

    def write(self, data: bytes) -> int:
        self.pending.extend(data)
        if len(self.pending) >= 7:
            length = self.pending[4] + 7
            if len(self.pending) >= length:
                request = decode_frame(bytes(self.pending[:length]))
                del self.pending[:length]
                self.incoming.extend(encode_frame(ACK, request.sequence))
        return len(data)

    def close(self) -> None:
        self.closed = True


def test_mock_transport_is_a_base_transport_and_records_commands() -> None:
    transport = MockTransport()

    assert isinstance(transport, BaseActuatorTransport)
    transport.apply(ServoSet(kind="servo_set", angle_deg=120))
    transport.stop()

    assert transport.commands == [
        ServoSet(kind="servo_set", angle_deg=120),
        parse_command('{"kind":"stop"}'),
    ]


def test_dry_run_cli_clamps_and_acknowledges_without_serial(capsys) -> None:
    result = main(
        [
            "--dry-run",
            "--command",
            '{"kind":"servo_set","angle_deg":180}',
        ]
    )

    assert result == 0
    assert '"angle_deg":165' in capsys.readouterr().out


def test_dry_run_cli_fails_closed_on_malformed_json(caplog, capsys) -> None:
    caplog.set_level(logging.ERROR)

    result = main(["--dry-run", "--command", "{not-json"])

    assert result == 2
    assert "Command failed safely" in caplog.text
    assert capsys.readouterr().out == ""


def test_dry_run_cli_records_validated_command_and_ack(tmp_path, capsys) -> None:
    trace_path = tmp_path / "session.jsonl"

    result = main(
        [
            "--dry-run",
            "--trace",
            str(trace_path),
            "--command",
            '{"kind":"servo_set","angle_deg":90}',
        ]
    )

    entries = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert result == 0
    assert any(entry["event"] == "command_validated" for entry in entries)
    assert any(entry["event"] == "mock_actuator_ack" for entry in entries)
    assert capsys.readouterr().out


def test_voice_cli_defaults_to_dry_run_and_local_resources():
    args = _parser().parse_args(
        [
            "voice",
            "--model",
            "llama3.2:1b",
            "--vosk-model",
            "models/vosk-en",
        ]
    )

    assert args.subcommand == "voice"
    assert args.model == "llama3.2:1b"
    assert args.ollama_url == "http://127.0.0.1:11434"
    assert args.port is None
    assert args.sample_rate == 16000


def test_voice_cli_rejects_non_local_ollama_endpoint(capsys):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "voice",
                "--model",
                "llama3.2:1b",
                "--vosk-model",
                "models/vosk-en",
                "--ollama-url",
                "https://example.com",
            ]
        )

    assert error.value.code == 2
    assert "loopback URL" in capsys.readouterr().err


def test_mock_transport_ack_timeout_is_reported() -> None:
    transport = MockTransport(
        ack_timeout_seconds=0.01,
        response_delay_seconds=0.02,
    )

    with pytest.raises(TimeoutError, match="mock actuator ACK"):
        transport.apply(ServoSet(kind="servo_set", angle_deg=90))
    assert transport.commands == [ServoSet(kind="servo_set", angle_deg=90)]


def test_serial_transport_uses_configured_port_and_ack_timeout(monkeypatch) -> None:
    fake_serial = FakeSerial()
    opened = {}

    def open_serial(**kwargs):
        opened.update(kwargs)
        return fake_serial

    monkeypatch.setitem(
        sys.modules,
        "serial",
        types.SimpleNamespace(Serial=open_serial),
    )
    transport = SerialTransport(
        "COM7",
        baudrate=57600,
        ack_timeout_seconds=0.4,
        max_retries=0,
    )

    transport.stop()
    transport.close()

    assert opened == {
        "port": "COM7",
        "baudrate": 57600,
        "timeout": 0.4,
        "write_timeout": 0.4,
    }
    assert fake_serial.closed


def test_malformed_controller_input_faults_and_requires_explicit_recovery() -> None:
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()

    with pytest.raises(ValidationError):
        controller.handle_json("{not-json")

    assert controller.state is ControllerState.FAULT
    assert transport.commands == [
        parse_command('{"kind":"stop"}'),
        parse_command('{"kind":"stop"}'),
    ]

    # Parsing is stateless, but a faulted controller is not silently re-armed.
    assert parse_command('{"kind":"servo_set","angle_deg":90}') == ServoSet(
        kind="servo_set", angle_deg=90
    )
    with pytest.raises(RuntimeError, match="requires an explicit reset"):
        controller.arm()
