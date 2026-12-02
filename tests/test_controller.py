import pytest
from pydantic import ValidationError

from edge_actuator import (
    Controller,
    ControllerState,
    MotorSet,
    PwmSet,
    ServoSet,
    Stop,
    command_json_schema,
    parse_command,
)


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
        '{"kind":"servo_set","angle_deg":90,"extra":true}',
        '{"kind":"motor_set","speed_pct":"10"}',
        '{"kind":"lights_on"}',
        '{not json',
    ):
        with pytest.raises(ValidationError):
            parse_command(payload)


def test_safety_validator_clamps_values_to_physical_limits() -> None:
    assert parse_command('{"kind":"servo_set","angle_deg":0}') == ServoSet(
        kind="servo_set", angle_deg=15
    )
    assert parse_command('{"kind":"servo_set","angle_deg":180}') == ServoSet(
        kind="servo_set", angle_deg=165
    )
    assert parse_command('{"kind":"motor_set","speed_pct":120}') == MotorSet(
        kind="motor_set", speed_pct=100
    )
    assert parse_command('{"kind":"pwm_set","pwm_pct":-4}') == PwmSet(
        kind="pwm_set", pwm_pct=0
    )


def test_ollama_schema_advertises_safe_output_ranges() -> None:
    schema = command_json_schema()
    servo = schema["$defs"]["ServoSet"]["properties"]["angle_deg"]
    assert servo["minimum"] == 15
    assert servo["maximum"] == 165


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
        controller.handle_json('{"kind":"unrecognized_action"}')

    assert controller.state is ControllerState.FAULT
    assert actuator.stop_count == 2
    with pytest.raises(RuntimeError):
        controller.arm()


def test_emergency_stop_bypasses_proposal_and_works_when_unarmed() -> None:
    actuator = FakeActuator()
    controller = Controller(actuator)

    def unexpected_proposal(_: str) -> str:
        pytest.fail("the LLM must not be called for E-STOP")

    result = controller.handle_input("Please E-STOP now", unexpected_proposal)

    assert result == Stop(kind="stop")
    assert controller.state is ControllerState.FAULT
    assert actuator.stop_count == 1


def test_llm_proposal_is_validated_before_actuator_application() -> None:
    actuator = FakeActuator()
    controller = Controller(actuator)
    controller.arm()

    command = controller.handle_input(
        "Set servo to zero",
        lambda _: '{"kind":"servo_set","angle_deg":0}',
    )

    assert command == ServoSet(kind="servo_set", angle_deg=15)
    assert actuator.commands == [command]


def test_emergency_stop_hotkey_bypasses_proposal() -> None:
    actuator = FakeActuator()
    controller = Controller(actuator)
    controller.arm()

    def unexpected_proposal(_: str) -> str:
        pytest.fail("the LLM must not be called for an emergency hotkey")

    controller.handle_input("", unexpected_proposal, hotkey="ESC")

    assert controller.state is ControllerState.FAULT
    assert actuator.stop_count == 2


def test_watchdog_faults_and_requests_stop() -> None:
    actuator = FakeActuator()
    controller = Controller(actuator, watchdog_seconds=1.0)
    controller.arm()

    assert controller.check_watchdog(now=10**12) is True
    assert controller.state is ControllerState.FAULT
    assert actuator.stop_count == 2
