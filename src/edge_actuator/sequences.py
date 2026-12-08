"""Validated timed actuator keyframes and easing helpers."""

from enum import StrEnum
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from .models import Command, MotorSet, PwmSet, ServoSet, Stop

MAX_KEYFRAMES = 128
MAX_SEQUENCE_DURATION_MS = 120_000
_MOTION_COMMANDS = (ServoSet, MotorSet, PwmSet)


class Easing(StrEnum):
    LINEAR = "linear"
    EASE_IN_OUT = "ease_in_out"


class ActionKeyframe(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    at_ms: Annotated[int, Field(ge=0, le=MAX_SEQUENCE_DURATION_MS)]
    easing: Easing = Easing.LINEAR
    actions: Annotated[list[Command], Field(min_length=1, max_length=4)]

    @model_validator(mode="after")
    def reject_duplicate_actuators(self) -> "ActionKeyframe":
        kinds = [action.kind for action in self.actions]
        if len(kinds) != len(set(kinds)):
            raise ValueError("a keyframe cannot target an actuator more than once")
        return self


class ActionSequence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    kind: Literal["sequence"] = "sequence"
    name: Annotated[str, Field(min_length=1, max_length=80)]
    keyframes: Annotated[
        list[ActionKeyframe],
        Field(min_length=1, max_length=MAX_KEYFRAMES),
    ]

    @model_validator(mode="after")
    def validate_keyframe_times(self) -> "ActionSequence":
        times = [frame.at_ms for frame in self.keyframes]
        if times[0] != 0:
            raise ValueError("the first keyframe must start at 0 ms")
        if any(later <= earlier for earlier, later in zip(times, times[1:])):
            raise ValueError("keyframe times must be strictly increasing")
        for index, frame in enumerate(self.keyframes):
            has_stop = any(isinstance(action, Stop) for action in frame.actions)
            if has_stop and (
                index != len(self.keyframes) - 1 or len(frame.actions) != 1
            ):
                raise ValueError("stop must be the only action in the final keyframe")
        return self


Action: TypeAlias = Annotated[
    ServoSet | MotorSet | PwmSet | Stop | ActionSequence,
    Field(discriminator="kind"),
]
_ACTION_ADAPTER = TypeAdapter(Action)


def parse_action(payload: str) -> Action:
    """Parse either a single validated command or an action sequence."""
    return _ACTION_ADAPTER.validate_json(payload, strict=True)


def action_json_schema() -> dict[str, object]:
    """Return the JSON schema for single commands and timed action sequences."""
    return _ACTION_ADAPTER.json_schema()


def ease_progress(progress: float, easing: Easing) -> float:
    """Map normalized progress through the selected easing curve."""
    bounded = max(0.0, min(progress, 1.0))
    if easing is Easing.EASE_IN_OUT:
        return bounded * bounded * (3 - 2 * bounded)
    return bounded


def command_value(command: Command) -> int | None:
    if isinstance(command, ServoSet):
        return command.angle_deg
    if isinstance(command, MotorSet):
        return command.speed_pct
    if isinstance(command, PwmSet):
        return command.pwm_pct
    return None


def with_command_value(command: Command, value: int) -> Command:
    if isinstance(command, ServoSet):
        return ServoSet(kind="servo_set", angle_deg=value)
    if isinstance(command, MotorSet):
        return MotorSet(kind="motor_set", speed_pct=value)
    if isinstance(command, PwmSet):
        return PwmSet(kind="pwm_set", pwm_pct=value)
    raise TypeError("stop commands do not have an interpolatable value")


def interpolation_points(
    start: Command,
    end: Command,
    progress: float,
    easing: Easing,
) -> Command:
    """Interpolate command values with the keyframe's easing curve."""
    start_value = command_value(start)
    end_value = command_value(end)
    if start_value is None or end_value is None or type(start) is not type(end):
        raise TypeError("only matching numeric actuator commands can be interpolated")
    eased = ease_progress(progress, easing)
    return with_command_value(
        end,
        round(start_value + (end_value - start_value) * eased),
    )


def frame_targets(frame: ActionKeyframe) -> dict[str, Command]:
    """Return the latest command for each actuator class in a keyframe."""
    return {
        action.kind: action
        for action in frame.actions
        if isinstance(action, _MOTION_COMMANDS)
    }


def frame_stops(frame: ActionKeyframe) -> list[Stop]:
    return [action for action in frame.actions if isinstance(action, Stop)]

