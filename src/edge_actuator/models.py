"""Strict command schemas. Unknown fields and out-of-range values are rejected."""

from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class StrictCommand(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class ServoSet(StrictCommand):
    kind: Literal["servo_set"]
    angle_deg: Annotated[int, Field(ge=0, le=180)]


class MotorSet(StrictCommand):
    kind: Literal["motor_set"]
    speed_pct: Annotated[int, Field(ge=-100, le=100)]


class Stop(StrictCommand):
    kind: Literal["stop"]


Command: TypeAlias = Annotated[ServoSet | MotorSet | Stop, Field(discriminator="kind")]
_COMMAND_ADAPTER = TypeAdapter(Command)


def parse_command(payload: str) -> Command:
    """Parse one JSON command and enforce its exact schema and bounds."""
    return _COMMAND_ADAPTER.validate_json(payload, strict=True)
