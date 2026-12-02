# edge-llm-actuator

Deterministic middleware for turning local LLM proposals into bounded hardware commands. The LLM is an untrusted proposer: strict Pydantic validation and a fail-closed controller sit between its output and any actuator.

> **Safety:** This repository is an early development scaffold, not a safety-rated controller. The current implementation has no physical hardware driver. Keep actuators disconnected while developing, and use independent physical stops, guards, current limits, and interlocks. Software checks alone cannot make hazardous machinery safe.

## Current behavior

- Accepts exactly three command shapes: `servo_set` (`angle_deg` 0–180), `motor_set` (`speed_pct` -100–100), and `stop`.
- Rejects malformed JSON, unknown fields, wrong types, and out-of-range values.
- Starts in `safe`; commands are accepted only after an explicit `arm()`, which sends a stop first.
- Invalid commands, actuator errors, and watchdog expiry fault the controller and request a stop. A fault requires an explicit future reset implementation; there is no automatic re-arm.
- Includes a hardware-free test suite and an actuator protocol for future transports.

## Development

Requires Python 3.11+.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

Example validation:

```python
from edge_actuator import parse_command

command = parse_command('{"kind":"servo_set","angle_deg":90}')
```

## Planned integration

The initial middleware boundary is intentionally independent of hardware. Ollama prompting, serial/WebSocket transports, a hardware watchdog, and ESP32/Arduino firmware should be added behind this validation and safety boundary, with hardware-free tests and a disconnected bench setup used before connecting actuators.
