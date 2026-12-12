"""Validated replay of acknowledged commands from a JSONL flight recorder."""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .controller import Controller
from .models import Command, parse_command
from .transport import BaseActuatorTransport, HEARTBEAT


@dataclass(frozen=True)
class ReplayCommand:
    timestamp: float
    command: Command


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field in trace: {key}")
        result[key] = value
    return result


def load_replay_commands(path: str | Path) -> list[ReplayCommand]:
    """Validate an entire trace and return only commands confirmed by an ACK."""
    commands: list[ReplayCommand] = []
    with Path(path).open("r", encoding="utf-8") as trace:
        for line_number, line in enumerate(trace, start=1):
            try:
                entry = json.loads(line, object_pairs_hook=_unique_json_object)
                if not isinstance(entry, dict):
                    raise ValueError("trace entry must be an object")
                if type(entry.get("trace_version")) is not int or entry.get(
                    "trace_version"
                ) != 1:
                    raise ValueError("unsupported trace version")
                timestamp = entry.get("timestamp")
                if (
                    isinstance(timestamp, bool)
                    or not isinstance(timestamp, (int, float))
                    or not math.isfinite(timestamp)
                ):
                    raise ValueError("trace timestamp must be finite")
                event = entry.get("event")
                if not isinstance(event, str):
                    raise ValueError("trace event must be a string")
                if event not in ("actuator_ack", "mock_actuator_ack"):
                    continue
                command_data = entry.get("command")
                if command_data is None:
                    if entry.get("command_id") == HEARTBEAT:
                        continue
                    raise ValueError("ACK event is missing its command")
                if not isinstance(command_data, dict):
                    raise ValueError("ACK command must be an object")
                command = parse_command(
                    json.dumps(command_data, separators=(",", ":"), allow_nan=False)
                )
                if command.model_dump(mode="json") != command_data:
                    raise ValueError("ACK command is not in validated canonical form")
                commands.append(ReplayCommand(float(timestamp), command))
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid trace at line {line_number}: {error}"
                ) from error
    return commands


def replay_commands(
    commands: list[ReplayCommand],
    transport: BaseActuatorTransport,
    *,
    speed: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Apply recorded commands in order, preserving relative ACK timing."""
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("replay speed must be finite and greater than zero")
    controller = Controller(transport)
    transport.start_heartbeat(interval_seconds=0.5)
    try:
        controller.arm()
        previous_timestamp: float | None = None
        for replay_command in commands:
            if previous_timestamp is not None:
                delay = max(0.0, replay_command.timestamp - previous_timestamp) / speed
                if delay:
                    sleep(delay)
            controller.handle_command(replay_command.command)
            previous_timestamp = replay_command.timestamp
        return len(commands)
    finally:
        transport.close()


def replay_trace(
    path: str | Path,
    transport: BaseActuatorTransport,
    *,
    speed: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Load and validate before touching hardware, then replay an acknowledged trace."""
    commands = load_replay_commands(path)
    return replay_commands(commands, transport, speed=speed, sleep=sleep)
