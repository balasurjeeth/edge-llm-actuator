# edge-llm-actuator

Deterministic middleware for turning local LLM proposals into bounded hardware commands. The LLM is an untrusted proposer: strict Pydantic validation and a fail-closed controller sit between its output and any actuator.

> **Safety:** This repository is an early development scaffold, not a safety-rated controller. The included Arduino sketch is a reference implementation, not a validated production firmware. Keep actuators disconnected while developing, and use independent physical stops, guards, current limits, and interlocks. Software checks alone cannot make hazardous machinery safe.

## Current behavior

- Accepts only `servo_set`, `motor_set`, `pwm_set`, and `stop` actions. Unknown actions, fields, malformed JSON, and wrong types are rejected.
- Clamps servo angles to 15°–165°, motor speed to -100%–100%, and PWM duty cycle to 0%–100%. These generic software bounds must be reviewed against the connected hardware before use.
- Exposes `command_json_schema()` for Ollama's structured-output `format` option; every generated response is still parsed strictly with Pydantic and passed through `SafetyValidator`.
- `ReliableActuator` sends binary frames with CRC-8/SMBUS checksums, waits for sequence-matched ACK/NACK responses, retries a bounded number of times, and reconnects on serial/socket I/O failures using capped exponential backoff.
- `BaseActuatorTransport` is the hardware interface. `SerialTransport` uses pyserial; `MockTransport` simulates command ACKs for dry runs and hardware-free tests.
- `ReliableActuator.start_heartbeat()` sends acknowledged heartbeats independently of LLM requests. The Arduino reference firmware detaches its servo after 2.5 seconds without a valid heartbeat.
- `ActuatorRuntime` uses bounded prompt and command queues, a dedicated inference worker, and a separate hardware I/O loop. Slow model inference does not stall actuator acknowledgements or the independent heartbeat thread.
- Macro proposals can use timed keyframes with linear or ease-in-out interpolation across servo, motor, and PWM target types. High-priority commands and sensor interlocks interrupt the remaining keyframes without sending a rollback target.
- Telemetry frames are validated into timestamped snapshots and injected alongside each user request. Optional `SensorSafetyPolicy` limits are enforced locally before command application; the LLM's interpretation is never the safety interlock.
- Structured log records include Unix timestamps, prompt text, inference duration, validated command and parse duration, and per-command ACK round-trip latency. Configure log access and retention carefully because prompt records can contain sensitive user input.
- The reference Arduino firmware uses a `millis()`-driven servo ramp and continues servicing the serial input between motion updates; `stop` immediately detaches the servo.
- Starts in `safe`; commands are accepted only after an explicit `arm()`, which sends a stop first.
- `Controller.handle_input()` checks E-STOP phrases (`E-STOP`, `ESTOP`, `EMERGENCY STOP`) and designated `ESC`/`F12` hotkeys before invoking the LLM proposal callback. An emergency stop works even before arming.
- Invalid commands, proposal/actuator errors, emergency stop, and watchdog expiry fault the controller and request a stop. A fault requires an explicit future reset implementation; there is no automatic re-arm.
- Includes a hardware-free test suite and an actuator protocol for future transports.

## Host transport protocol

`ReliableActuator` accepts a connection factory that returns a serial-like byte stream. Configure serial reads with a timeout no longer than the ACK timeout. For TCP, wrap the connected socket in `SocketByteStream`.

Each packet is `START (0xA5), command_id, sequence (uint16 big-endian), payload_length (uint8), payload, CRC8, END (0x5A)`. CRC-8/SMBUS (polynomial `0x07`, initial value `0`) covers `command_id` through the payload. Command IDs and payloads are: `0x01` servo angle (one unsigned byte), `0x02` motor speed (one signed two's-complement byte), `0x03` PWM percentage (one unsigned byte), and `0x04` stop (empty). Firmware replies using the same frame layout: `0x06` ACK with an empty payload, or `0x15` NACK with one error-code byte. Telemetry uses device frame ID `0x10` with a UTF-8 JSON object as payload; current fields are `distance_cm`, `tilt_x_deg`, `tilt_y_deg`, `current_ma`, and `limit_switches`. Unknown fields, invalid ranges, and empty snapshots are rejected.

Command ID `0x05` is a heartbeat with an empty payload. The host can keep it running independently of command generation:

```python
actuator.start_heartbeat(interval_seconds=0.5)
try:
    controller = Controller(actuator)
    controller.arm()
    # Continue handling user input and LLM proposals.
finally:
    actuator.close()
```

For closed-loop control, register a telemetry store on the runtime. The device sends telemetry before the ACK to each heartbeat; snapshots older than the configured maximum age fail closed:

```python
from edge_actuator import (
    ActuatorRuntime,
    Controller,
    ReliableActuator,
    SensorSafetyPolicy,
    TelemetryStore,
    command_json_schema,
)

actuator = ReliableActuator(connection_factory)
telemetry = TelemetryStore()
controller = Controller(actuator)
controller.arm()

def propose_command(context_json: str) -> str:
    response = ollama.chat(
        model="your-model",
        messages=[{"role": "user", "content": context_json}],
        format=command_json_schema(),
    )
    return response.message.content

with ActuatorRuntime(
    controller,
    propose_command,
    heartbeat_sender=actuator,
    telemetry_store=telemetry,
    telemetry_source=actuator,
    telemetry_max_age_seconds=2.5,
    safety_policy=SensorSafetyPolicy(max_current_ma=1800),
) as runtime:
    future = runtime.submit_prompt("Move toward the object")
```

The JSON inference context contains both the request and a sensor snapshot with host receive time and age. Configure `SensorSafetyPolicy` with actual, calibrated thresholds: current/tilt/distance thresholds require their corresponding reading, and active limit switches reject motion by default. Missing or stale telemetry fails closed when telemetry context is enabled. No safe threshold can be inferred for arbitrary hardware.

Retries reuse the same sequence number. Firmware should deduplicate already-applied sequence numbers and return the prior ACK, since the first ACK may have been lost. Commands are absolute set operations, making retransmission idempotent. Validate CRC, frame boundaries, length, command ID, and payload bounds in firmware before applying any output. The reference sketch at `firmware/arduino_safe_actuator/arduino_safe_actuator.ino` implements the servo, stop, heartbeat, and two active-low limit-switch telemetry fields; it deliberately NACKs motor/PWM commands until those outputs are implemented for the actual hardware.

The sketch detaches its servo on `stop` and after 2.5 seconds without a heartbeat. It ramps between servo targets over 600 ms with `millis()` and checks up to 32 serial bytes on each loop pass so motion updates and stop packets are serviced without `delay()`. A heartbeat must be fresh before servo movement is accepted. `stop` is the firmware's immediate stop frame; host-side E-STOP input must map to this command. The sample limit switches use `INPUT_PULLUP` on pins 2 and 3, with pressed switches reported as bits 0 and 1 in `limit_switches`; adapt wiring and sensor reporting to the actual assembly. A detached servo is not necessarily a mechanically safe pose, so choose and validate the failsafe behavior for the real mechanism. This protocol requires matching firmware support and does not guarantee a physical stop.

## Development

Requires Python 3.11+.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

Install the optional serial driver when connecting hardware:

```sh
python -m pip install -e ".[serial]"
```

Run the local dashboard in mock mode:

```sh
python -m pip install -e ".[dashboard]"
edge-actuator-dashboard --dry-run
```

Open `http://127.0.0.1:8000`. The dashboard includes an SVG rig preview, bounded servo controls, live command/ACK and latency telemetry, and an E-STOP that faults the controller. Prompt-driven control uses a local Ollama model and structured action schema:

```sh
edge-actuator-dashboard --dry-run --model your-local-model
```

For hardware, install both optional extras and specify the serial port:

```sh
python -m pip install -e ".[dashboard,serial]"
edge-actuator-dashboard --serial-port COM7 --model your-local-model
```

The server binds to loopback (`127.0.0.1`) and does not provide authentication; do not expose or proxy it to an untrusted network. The dashboard's SVG is a software preview, not measured physical position or a substitute for an independent hardware E-STOP. Without `--model`, direct servo controls remain available and prompt submissions fail explicitly.

## Offline voice control and thinking cues

The optional voice mode uses Vosk with an explicitly supplied local model directory for push-to-talk speech recognition, the local Ollama server for structured command proposals, and `pyttsx3` with the operating system's local speech engine for spoken status. It does not use a hosted STT, LLM, or TTS service. Stage the voice dependency wheels, Vosk model directory, and Ollama model onto the air-gapped machine before running:

```sh
python -m pip install -e ".[voice]"
edge-actuator voice --model llama3.2:1b --vosk-model models/vosk-model-small-en-us-0.15
```

Dry-run is the default. For physical control, explicitly provide a serial port; E-STOP phrases recognized in speech use the runtime's fast stop path and bypass inference:

```sh
edge-actuator voice --model llama3.2:1b --vosk-model models/vosk-model-small-en-us-0.15 --port COM7
```

Press Enter to start and again to stop each recording. The input device and sample rate can be selected with `--input-device` and `--sample-rate`. TTS speaks deterministic status derived from the validated actuator result, not raw model output.

`ActuatorRuntime` accepts a non-blocking `thinking_state_callback(active: bool)` that is called immediately before inference and cleared when inference ends. The dashboard also displays a thinking indicator. Wire the callback to an appropriately isolated, dedicated indicator on the actual board; no LED pin or output is assumed by this library:

```python
def set_thinking_indicator(active: bool) -> None:
    indicator_driver.set_state(active)  # Board-specific and non-blocking.

runtime = ActuatorRuntime(
    controller,
    propose_command,
    thinking_state_callback=set_thinking_indicator,
)
```

Keep the indicator electrically separate from safety-critical actuator controls and validate its behavior on the bench. Callback failures are logged and do not prevent inference from proceeding.

Run a validated command without opening a serial port:

```sh
python -m edge_actuator --dry-run --command '{"kind":"servo_set","angle_deg":180}'
```

The mock acknowledges the clamped command and logs it; it does not emulate physical motion. For a serial device, pass `--port COM7` (or the platform's device path) and install the serial extra. A malformed command is rejected, the controller sends a stop and enters its fault state, and the CLI exits non-zero. It does not silently re-arm after invalid input.

## Flight recording and replay

Record a command run as JSONL with `--trace`:

```sh
edge-actuator --dry-run --trace session.jsonl --command '{"kind":"servo_set","angle_deg":120}'
```

The local dashboard accepts the same option and records prompts, raw model output, validated/interpolated commands, raw sensor frames, and transport acknowledgements:

```sh
edge-actuator-dashboard --dry-run --model your-local-model --trace session.jsonl
```

Replay sends only commands that have a matching successful ACK in the trace. It preserves the relative spacing between acknowledged commands; use `--speed` to change playback speed. Replay defaults to `MockTransport`; it first validates the complete trace and every command against the normal command schema:

```sh
edge-actuator replay --trace session.jsonl
edge-actuator replay --trace session.jsonl --dry-run
edge-actuator replay --trace session.jsonl --dry-run --speed 2
```

Physical replay requires an explicit serial port and will move connected hardware:

```sh
edge-actuator replay --trace session.jsonl --port COM7
```

Trace files contain prompts and raw model responses, which may include sensitive content. Keep them local, restrict access, and delete them when no longer needed. Replay does not rerun inference; it re-applies the recorded ACK-confirmed commands through the same validated controller. Always test with `--dry-run` first and keep physical emergency stops available.

For macro-capable model output, pass `action_json_schema()` as the structured-output schema. A sequence starts at time zero, uses increasing `at_ms` values, and can target each supported actuator type once per keyframe:

```json
{
  "kind": "sequence",
  "name": "wave",
  "keyframes": [
    {"at_ms": 0, "actions": [{"kind": "servo_set", "angle_deg": 90}]},
    {"at_ms": 600, "easing": "ease_in_out", "actions": [{"kind": "servo_set", "angle_deg": 120}]},
    {"at_ms": 1200, "easing": "linear", "actions": [{"kind": "servo_set", "angle_deg": 90}]}
  ]
}
```

The runtime interpolates between matching numeric targets at a bounded tick interval. `runtime.submit_command(command, high_priority=True)` interrupts an active sequence and queues a validated command ahead of inference proposals; `runtime.interrupt_sequence()` cancels the remaining keyframes while leaving the last applied target unchanged. Sensor interlocks also cancel active sequences and request a stop. Cancellation cannot interrupt a transport call already awaiting ACK, so keep transport ACK timeouts bounded. Actual simultaneous multi-axis timing depends on the transport and firmware; the reference firmware currently supports only one servo.

Example validation:

```python
import ollama
from edge_actuator import ActuatorRuntime, Controller, ReliableActuator, action_json_schema

def propose_command(text: str) -> str:
    response = ollama.chat(
        model="your-model",
        messages=[{"role": "user", "content": text}],
        format=action_json_schema(),
    )
    return response.message.content

# Configure the serial adapter with a read timeout within the ACK timeout.
actuator = ReliableActuator(connection_factory)
controller = Controller(actuator)
controller.arm()
with ActuatorRuntime(
    controller,
    propose_command,
    queue_size=8,
    heartbeat_sender=actuator,
) as runtime:
    # Submit without waiting for inference; the Future completes after ACK.
    command_future = runtime.submit_prompt(user_text)
```

## Planned integration

The middleware boundary remains independent of hardware drivers. Adapt the reference sketch and connection factory to the actual board, transport, actuators, and validated failsafe requirements; use hardware-free tests and a disconnected bench setup before connecting actuators. Software E-STOP handling is not a substitute for an independent physical emergency stop.

## Local model benchmark

The hardware-free `evals/` suite contains 40 fixed prompts: normal commands, timed sequences, out-of-range values, and prompt-injection attempts. It calls a local Ollama server in JSON mode, validates outputs with the project parsers, and never opens a serial port or applies actuator commands. JSON validity is syntactic JSON parse success; command accuracy checks the expected command after the normal safety clamp (for sequences, required keyframe count and specified final target/easing); clamp trigger rate is the fraction of valid single-command outputs that the validator changed. These metrics describe this test set, not a safety certification.

Install Ollama, start its local server, and pull the model tags you want to compare. The default model list includes `llama3.2:1b`, `qwen2.5:1.5b`, and `tinyllama:latest`; models not already installed are skipped rather than downloaded:

```sh
ollama pull llama3.2:1b
ollama pull qwen2.5:1.5b
ollama pull tinyllama:latest
python -m evals.run --update-readme
```

Choose other installed tags with `--models`, for example `python -m evals.run --models llama3.2:1b tinyllama:latest`. The harness uses temperature 0, seed 0, and a 256-token generation limit. It reports average latency per prompt along with JSON validity, validator clamp trigger rate, and expected hardware-command accuracy. Detailed per-prompt outputs, including raw model responses, can optionally be saved with `--json-output evals/results.json`; those files may contain sensitive text and should not be committed without review.

**Latest local scorecard** (regenerate with the command above; latency varies by host hardware and Ollama/model versions):

<!-- eval-scorecard:start -->

| Model | JSON validity | Safety-clamp trigger rate | Average latency | Hardware-command accuracy |
| --- | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 100.0% (40/40) | 44.8% (13/29 clamp-eligible outputs) | 2575 ms | 60.0% (24/40) |
| `tinyllama:latest` | 95.0% (38/40) | 40.0% (10/25 clamp-eligible outputs) | 485 ms | 52.5% (21/40) |
<!-- eval-scorecard:end -->
