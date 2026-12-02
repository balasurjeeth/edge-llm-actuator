import pytest
from pydantic import ValidationError

from edge_actuator import Controller, ControllerState, parse_command
from edge_actuator.models import ServoSet


class FakeActuator:
    def __init__(self) -> None:
        self.commands = []
        self.stop_count = 0

    def apply(self, command) -> None:
        self.commands.append(command)

    def stop(self) -> None:
        self.stop_count += 1


def test_schema_accepts_bounded_command_and_rejects_bad_payloads() -> None:
    assert parse_command('{"kind":"servo_set","angle_deg":90}') == ServoSet(
        kind="servo_set", angle_deg=90
    )
    for payload in (
        '{"kind":"servo_set","angle_deg":181}',
        '{"kind":"servo_set","angle_deg":90,"extra":true}',
        '{"kind":"motor_set","speed_pct":"10"}',
        '{not json',
    ):
        with pytest.raises(ValidationError):
            parse_command(payload)


def test_controller_requires_arming_and_stops_before_accepting_commands() -> None:
    actuator = FakeActuator()
    controller = Controller(actuator)

    assert controller.state is ControllerState.SAFE
    with pytest.raises(RuntimeError):
        controller.handle_json('{"kind":"stop"}')

    controller.arm()
    assert controller.state is ControllerState.ARMED
    assert actuator.stop_count == 1
    controller.handle_json('{"kind":"servo_set","angle_deg":90}')
    assert len(actuator.commands) == 1


def test_invalid_command_faults_and_requests_stop() -> None:
    actuator = FakeActuator()
    controller = Controller(actuator)
    controller.arm()

    with pytest.raises(ValidationError):
        controller.handle_json('{"kind":"motor_set","speed_pct":101}')

    assert controller.state is ControllerState.FAULT
    assert actuator.stop_count == 2
    with pytest.raises(RuntimeError):
        controller.arm()


def test_watchdog_faults_and_requests_stop() -> None:
    actuator = FakeActuator()
    controller = Controller(actuator, watchdog_seconds=1.0)
    controller.arm()

    assert controller.check_watchdog(now=10**12) is True
    assert controller.state is ControllerState.FAULT
    assert actuator.stop_count == 2
