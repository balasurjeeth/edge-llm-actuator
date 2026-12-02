# edge-llm-actuator

Deterministic middleware for turning local LLM proposals into bounded hardware commands. The LLM is an untrusted proposer: strict Pydantic validation and a fail-closed controller sit between its output and any actuator.

> **Safety:** This repository is an early development scaffold, not a safety-rated controller. The current implementation has no physical hardware driver. Keep actuators disconnected while developing, and use independent physical stops, guards, current limits, and interlocks. Software checks alone cannot make hazardous machinery safe.

## Current behavior

- Accepts only `servo_set`, `motor_set`, `pwm_set`, and `stop` actions. Unknown actions, fields, malformed JSON, and wrong types are rejected.
- Clamps servo angles to 15°–165°, motor speed to -100%–100%, and PWM duty cycle to 0%–100%. These generic software bounds must be reviewed against the connected hardware before use.
- Exposes `command_json_schema()` for Ollama's structured-output `format` option; every generated response is still parsed strictly with Pydantic and passed through `SafetyValidator`.
- Starts in `safe`; commands are accepted only after an explicit `arm()`, which sends a stop first.
- `Controller.handle_input()` checks E-STOP phrases (`E-STOP`, `ESTOP`, `EMERGENCY STOP`) and designated `ESC`/`F12` hotkeys before invoking the LLM proposal callback. An emergency stop works even before arming.
- Invalid commands, proposal/actuator errors, emergency stop, and watchdog expiry fault the controller and request a stop. A fault requires an explicit future reset implementation; there is no automatic re-arm.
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
import ollama
from edge_actuator import command_json_schema

def propose_command(text: str) -> str:
    response = ollama.chat(
        model="your-model",
        messages=[{"role": "user", "content": text}],
        format=command_json_schema(),
    )
    return response.message.content

# With an initialized, armed controller, E-STOP input bypasses propose_command.
controller.handle_input(user_text, propose_command)
```

## Planned integration

The middleware boundary is intentionally independent of hardware. Serial/WebSocket transports, a hardware watchdog, and ESP32/Arduino firmware should be added behind this validation and safety boundary, with hardware-free tests and a disconnected bench setup used before connecting actuators. Software E-STOP handling is not a substitute for an independent physical emergency stop.
