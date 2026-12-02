"""Strict command schemas and the LLM-to-actuator safety boundary."""

import re
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

SERVO_MIN_DEG = 15
SERVO_MAX_DEG = 165
MOTOR_MAX_SPEED_PCT = 100
PWM_MAX_PCT = 100


class StrictCommand(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class ServoSet(StrictCommand):
    kind: Literal["servo_set"]
    angle_deg: Annotated[int, Field(ge=SERVO_MIN_DEG, le=SERVO_MAX_DEG)]


class MotorSet(StrictCommand):
    kind: Literal["motor_set"]
    speed_pct: Annotated[int, Field(ge=-MOTOR_MAX_SPEED_PCT, le=MOTOR_MAX_SPEED_PCT)]


class PwmSet(StrictCommand):
    kind: Literal["pwm_set"]
    pwm_pct: Annotated[int, Field(ge=0, le=PWM_MAX_PCT)]


class Stop(StrictCommand):
    kind: Literal["stop"]


Command: TypeAlias = Annotated[
    ServoSet | MotorSet | PwmSet | Stop,
    Field(discriminator="kind"),
]
_COMMAND_ADAPTER = TypeAdapter(Command)


class _ServoProposal(StrictCommand):
    kind: Literal["servo_set"]
    angle_deg: int


class _MotorProposal(StrictCommand):
    kind: Literal["motor_set"]
    speed_pct: int


class _PwmProposal(StrictCommand):
    kind: Literal["pwm_set"]
    pwm_pct: int


class _StopProposal(StrictCommand):
    kind: Literal["stop"]


_Proposal: TypeAlias = Annotated[
    _ServoProposal | _MotorProposal | _PwmProposal | _StopProposal,
    Field(discriminator="kind"),
]
_PROPOSAL_ADAPTER = TypeAdapter(_Proposal)


class SafetyValidator:
    """Clamp numeric proposals to supported limits and reject unknown actions."""

    def validate(self, proposal: _Proposal) -> Command:
        if isinstance(proposal, _ServoProposal):
            return ServoSet(
                kind="servo_set",
                angle_deg=max(SERVO_MIN_DEG, min(proposal.angle_deg, SERVO_MAX_DEG)),
            )
        if isinstance(proposal, _MotorProposal):
            return MotorSet(
                kind="motor_set",
                speed_pct=max(
                    -MOTOR_MAX_SPEED_PCT,
                    min(proposal.speed_pct, MOTOR_MAX_SPEED_PCT),
                ),
            )
        if isinstance(proposal, _PwmProposal):
            return PwmSet(
                kind="pwm_set",
                pwm_pct=max(0, min(proposal.pwm_pct, PWM_MAX_PCT)),
            )
        if isinstance(proposal, _StopProposal):
            return Stop(kind="stop")
        raise TypeError(f"unsupported command proposal: {type(proposal).__name__}")


_SAFETY_VALIDATOR = SafetyValidator()
_ESTOP_PATTERN = re.compile(r"(?<!\w)(?:E[\s-]?STOP|EMERGENCY\s+STOP)(?!\w)", re.IGNORECASE)
_ESTOP_HOTKEYS = frozenset({"ESC", "ESCAPE", "F12"})


def is_emergency_stop(text: str, hotkey: str | None = None) -> bool:
    """Recognize emergency-stop language or a designated stop hotkey."""
    return bool(_ESTOP_PATTERN.search(text)) or (
        hotkey is not None and hotkey.strip().upper() in _ESTOP_HOTKEYS
    )


def parse_command(payload: str) -> Command:
    """Parse a JSON proposal strictly, then clamp it to actuator-safe limits."""
    proposal = _PROPOSAL_ADAPTER.validate_json(payload, strict=True)
    return _SAFETY_VALIDATOR.validate(proposal)


def command_json_schema() -> dict[str, object]:
    """Return a bounded JSON schema suitable for Ollama's ``format`` option."""
    return _COMMAND_ADAPTER.json_schema()
