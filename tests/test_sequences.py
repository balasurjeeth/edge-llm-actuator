import json

import pytest
from pydantic import ValidationError

from edge_actuator import (
    ActionSequence,
    Easing,
    action_json_schema,
    parse_action,
)


def test_sequence_schema_accepts_timed_eased_multi_actuator_keyframes() -> None:
    payload = json.dumps(
        {
            "kind": "sequence",
            "name": "wave",
            "keyframes": [
                {
                    "at_ms": 0,
                    "actions": [
                        {"kind": "servo_set", "angle_deg": 90},
                        {"kind": "pwm_set", "pwm_pct": 20},
                    ],
                },
                {
                    "at_ms": 500,
                    "easing": "ease_in_out",
                    "actions": [
                        {"kind": "servo_set", "angle_deg": 120},
                        {"kind": "pwm_set", "pwm_pct": 40},
                    ],
                },
            ],
        }
    )

    action = parse_action(payload)

    assert isinstance(action, ActionSequence)
    assert action.keyframes[1].easing is Easing.EASE_IN_OUT
    schema = action_json_schema()
    assert "ActionSequence" in schema["$defs"]


@pytest.mark.parametrize(
    "payload",
    [
        '{"kind":"sequence","name":"bad","keyframes":[]}',
        (
            '{"kind":"sequence","name":"bad","keyframes":['
            '{"at_ms":1,"actions":[{"kind":"servo_set","angle_deg":90}]}]}'
        ),
        (
            '{"kind":"sequence","name":"bad","keyframes":['
            '{"at_ms":0,"actions":[{"kind":"servo_set","angle_deg":0}]}]}'
        ),
        (
            '{"kind":"sequence","name":"bad","keyframes":['
            '{"at_ms":0,"actions":[{"kind":"servo_set","angle_deg":90}]},'
            '{"at_ms":0,"actions":[{"kind":"servo_set","angle_deg":100}]}]}'
        ),
        (
            '{"kind":"sequence","name":"bad","keyframes":['
            '{"at_ms":0,"actions":[{"kind":"stop"}]},'
            '{"at_ms":10,"actions":[{"kind":"servo_set","angle_deg":90}]}]}'
        ),
    ],
)
def test_sequence_schema_rejects_invalid_timing_and_targets(payload: str) -> None:
    with pytest.raises(ValidationError):
        parse_action(payload)
