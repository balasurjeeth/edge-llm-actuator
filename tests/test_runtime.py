import json
import logging
import queue
import threading
import time

import pytest

from edge_actuator import (
    ACK,
    HEARTBEAT,
    TELEMETRY,
    Controller,
    ControllerState,
    MockTransport,
    ReliableActuator,
    SensorSafetyPolicy,
    SensorSafetyError,
    SequenceResult,
    ServoSet,
    Stop,
    TelemetryStore,
    TelemetryUnavailableError,
    decode_frame,
    encode_frame,
)
from edge_actuator.runtime import ActuatorRuntime


class FakeStream:
    def __init__(self, on_packet=None) -> None:
        self.on_packet = on_packet
        self.incoming = bytearray()
        self.pending = bytearray()
        self.packets = []
        self.timeout = None

    def read(self, size: int) -> bytes:
        if not self.incoming:
            return b""
        data = bytes(self.incoming[:size])
        del self.incoming[:size]
        return data

    def write(self, data: bytes) -> int:
        self.pending.extend(data)
        if len(self.pending) >= 7:
            packet_length = self.pending[4] + 7
            if len(self.pending) >= packet_length:
                packet = bytes(self.pending[:packet_length])
                del self.pending[:packet_length]
                self.packets.append(packet)
                if self.on_packet is not None:
                    self.on_packet(self, packet)
        return len(data)

    def close(self) -> None:
        pass


def respond(stream: FakeStream, packet: bytes) -> None:
    request = decode_frame(packet)
    stream.incoming.extend(encode_frame(ACK, request.sequence))


def test_slow_inference_does_not_block_heartbeat_or_hardware_io() -> None:
    inference_started = threading.Event()
    release_inference = threading.Event()
    heartbeat_seen = threading.Event()

    def reply_and_signal_heartbeat(stream: FakeStream, packet: bytes) -> None:
        request = decode_frame(packet)
        respond(stream, packet)
        if request.command_id == HEARTBEAT:
            heartbeat_seen.set()

    stream = FakeStream(on_packet=reply_and_signal_heartbeat)
    actuator = ReliableActuator(lambda: stream)
    controller = Controller(actuator)
    controller.arm()

    def slow_inference(_: str) -> str:
        inference_started.set()
        assert release_inference.wait(timeout=1)
        return '{"kind":"servo_set","angle_deg":90}'

    runtime = ActuatorRuntime(
        controller,
        slow_inference,
        heartbeat_sender=actuator,
        heartbeat_interval_seconds=0.01,
    )
    runtime.start()
    future = runtime.submit_prompt("Move to midpoint")
    try:
        assert inference_started.wait(timeout=1)
        assert heartbeat_seen.wait(timeout=1)
        assert future.done() is False
        release_inference.set()
        assert future.result(timeout=1) == ServoSet(
            kind="servo_set", angle_deg=90
        )
    finally:
        release_inference.set()
        runtime.close()

    assert any(decode_frame(packet).command_id == HEARTBEAT for packet in stream.packets)
    assert any(decode_frame(packet).command_id == 0x01 for packet in stream.packets)


def test_runtime_logs_prompt_validation_and_ack_timings(caplog) -> None:
    stream = FakeStream(on_packet=respond)
    actuator = ReliableActuator(lambda: stream)
    controller = Controller(actuator)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: '{"kind":"servo_set","angle_deg":90}',
    )
    caplog.set_level(logging.INFO)

    runtime.start()
    future = runtime.submit_prompt("Move to midpoint")
    try:
        future.result(timeout=1)
    finally:
        runtime.close()

    records = {record.event: record for record in caplog.records if hasattr(record, "event")}
    assert records["prompt_queued"].prompt == "Move to midpoint"
    assert records["prompt_queued"].timestamp > 0
    assert records["inference_completed"].inference_ms >= 0
    assert records["inference_completed"].raw_output == (
        '{"kind":"servo_set","angle_deg":90}'
    )
    assert records["command_validated"].parse_ms >= 0
    assert records["actuator_ack"].round_trip_ms >= 0
    assert records["actuator_ack"].timestamp > 0
    assert records["command_validated"].command == {
        "kind": "servo_set",
        "angle_deg": 90,
    }


def test_thinking_state_callback_brackets_inference_without_blocking_result() -> None:
    states = []
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: '{"kind":"servo_set","angle_deg":90}',
        thinking_state_callback=states.append,
    )
    runtime.start()
    try:
        result = runtime.submit_prompt("Move to midpoint").result(timeout=1)
    finally:
        runtime.close()
        transport.close()

    assert result == ServoSet(kind="servo_set", angle_deg=90)
    assert states == [True, False]


def test_thinking_state_callback_failure_does_not_skip_inference(caplog) -> None:
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()

    def broken_callback(_: bool) -> None:
        raise RuntimeError("indicator unavailable")

    runtime = ActuatorRuntime(
        controller,
        lambda _: '{"kind":"servo_set","angle_deg":90}',
        thinking_state_callback=broken_callback,
    )
    runtime.start()
    try:
        result = runtime.submit_prompt("Move to midpoint").result(timeout=1)
    finally:
        runtime.close()
        transport.close()

    assert result == ServoSet(kind="servo_set", angle_deg=90)
    assert "Thinking-state callback failed" in caplog.text


def test_runtime_rejects_prompts_when_bounded_queue_is_full() -> None:
    inference_started = threading.Event()
    release_inference = threading.Event()

    def slow_inference(_: str) -> str:
        inference_started.set()
        assert release_inference.wait(timeout=1)
        return '{"kind":"servo_set","angle_deg":90}'

    stream = FakeStream(on_packet=respond)
    actuator = ReliableActuator(lambda: stream)
    controller = Controller(actuator)
    controller.arm()
    runtime = ActuatorRuntime(controller, slow_inference, queue_size=1)
    runtime.start()
    first = runtime.submit_prompt("first")
    try:
        assert inference_started.wait(timeout=1)
        second = runtime.submit_prompt("second")
        with pytest.raises(queue.Full):
            runtime.submit_prompt("third")
        release_inference.set()
        assert first.result(timeout=1).angle_deg == 90
        assert second.result(timeout=1).angle_deg == 90
    finally:
        release_inference.set()
        runtime.close()


def test_fresh_telemetry_is_injected_into_inference_context() -> None:
    store = TelemetryStore()
    store.publish_json(
        '{"distance_cm":23.5,"current_ma":320,"limit_switches":0}'
    )
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    seen_context = []
    runtime = ActuatorRuntime(
        controller,
        lambda context: (
            seen_context.append(json.loads(context))
            or '{"kind":"servo_set","angle_deg":90}'
        ),
        telemetry_store=store,
        telemetry_source=transport,
    )
    runtime.start()
    future = runtime.submit_prompt("Track the nearby object")
    try:
        assert future.result(timeout=1) == ServoSet(
            kind="servo_set", angle_deg=90
        )
    finally:
        runtime.close()

    assert seen_context[0]["user_request"] == "Track the nearby object"
    assert seen_context[0]["telemetry"]["distance_cm"] == 23.5
    assert seen_context[0]["telemetry"]["current_ma"] == 320


def test_framed_device_telemetry_flows_into_runtime_context() -> None:
    telemetry_received = threading.Event()

    def telemetry_then_ack(stream: FakeStream, packet: bytes) -> None:
        request = decode_frame(packet)
        if request.command_id == HEARTBEAT:
            stream.incoming.extend(
                encode_frame(
                    TELEMETRY,
                    request.sequence,
                    b'{"distance_cm":18.0,"limit_switches":0}',
                )
            )
        respond(stream, packet)

    stream = FakeStream(on_packet=telemetry_then_ack)
    actuator = ReliableActuator(lambda: stream)

    class SignalingTelemetryStore(TelemetryStore):
        def publish_json(self, payload):
            snapshot = super().publish_json(payload)
            telemetry_received.set()
            return snapshot

    store = SignalingTelemetryStore()
    controller = Controller(actuator)
    controller.arm()
    observed = threading.Event()
    contexts = []

    def propose(context: str) -> str:
        contexts.append(json.loads(context))
        observed.set()
        return '{"kind":"servo_set","angle_deg":90}'

    runtime = ActuatorRuntime(
        controller,
        propose,
        heartbeat_sender=actuator,
        heartbeat_interval_seconds=0.01,
        telemetry_store=store,
        telemetry_source=actuator,
    )
    runtime.start()
    try:
        assert telemetry_received.wait(timeout=1)
        future = runtime.submit_prompt("Move toward the object")
        assert observed.wait(timeout=1)
        future.result(timeout=1)
    finally:
        runtime.close()

    assert contexts[0]["telemetry"]["distance_cm"] == 18.0
    assert contexts[0]["telemetry"]["limit_switches"] == 0


def test_sensor_safety_interlock_stops_when_load_exceeds_limit() -> None:
    store = TelemetryStore()
    store.publish_json(
        '{"current_ma":1500,"limit_switches":0}'
    )
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: '{"kind":"servo_set","angle_deg":90}',
        telemetry_store=store,
        telemetry_source=transport,
        safety_policy=SensorSafetyPolicy(max_current_ma=1000),
    )
    runtime.start()
    future = runtime.submit_prompt("Continue moving")
    try:
        with pytest.raises(SensorSafetyError, match="current"):
            future.result(timeout=1)
    finally:
        runtime.close()

    assert controller.state is ControllerState.FAULT
    assert transport.commands[-1].kind == "stop"


@pytest.mark.parametrize(
    ("publish_snapshot", "age_seconds", "error_message"),
    [
        (False, 0.0, "no valid sensor telemetry"),
        (True, 3.0, "stale"),
    ],
)
def test_runtime_fails_closed_when_telemetry_is_missing_or_stale(
    publish_snapshot: bool,
    age_seconds: float,
    error_message: str,
) -> None:
    clock = [0.0]
    store = TelemetryStore(monotonic=lambda: clock[0])
    if publish_snapshot:
        store.publish_json('{"limit_switches":0}')
        clock[0] += age_seconds
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: '{"kind":"servo_set","angle_deg":90}',
        telemetry_store=store,
        telemetry_source=transport,
    )
    runtime.start()
    missing = runtime.submit_prompt("Move")
    try:
        with pytest.raises(
            TelemetryUnavailableError,
            match=error_message,
        ):
            missing.result(timeout=1)
    finally:
        runtime.close()

    assert controller.state is ControllerState.FAULT
    assert transport.commands[-1].kind == "stop"


def test_runtime_executes_eased_sequence_and_reports_completion() -> None:
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: (
            '{"kind":"sequence","name":"wave","keyframes":['
            '{"at_ms":0,"actions":[{"kind":"servo_set","angle_deg":90},'
            '{"kind":"pwm_set","pwm_pct":20}]},'
            '{"at_ms":120,"easing":"ease_in_out","actions":['
            '{"kind":"servo_set","angle_deg":120},'
            '{"kind":"pwm_set","pwm_pct":40}]}]}'
        ),
        sequence_tick_seconds=0.02,
    )
    runtime.start()
    future = runtime.submit_prompt("Wave hello")
    try:
        result = future.result(timeout=2)
    finally:
        runtime.close()

    assert result == SequenceResult(
        name="wave",
        completed=True,
        interrupted=False,
    )
    servo_values = [
        command.angle_deg
        for command in transport.commands
        if isinstance(command, ServoSet)
    ]
    assert servo_values[0] == 90
    assert servo_values[-1] == 120
    assert servo_values[1] == 92
    assert any(90 < value < 120 for value in servo_values)
    assert any(command.kind == "pwm_set" for command in transport.commands)


def test_runtime_preserves_single_command_clamping() -> None:
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: '{"kind":"servo_set","angle_deg":180}',
    )
    runtime.start()
    future = runtime.submit_prompt("Move to the upper limit")
    try:
        result = future.result(timeout=1)
    finally:
        runtime.close()

    assert result == ServoSet(kind="servo_set", angle_deg=165)


def test_high_priority_command_interrupts_sequence_without_rollback() -> None:
    first_motion_sent = threading.Event()
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: (
            '{"kind":"sequence","name":"long_move","keyframes":['
            '{"at_ms":0,"actions":[{"kind":"servo_set","angle_deg":90}]},'
            '{"at_ms":5000,"actions":[{"kind":"servo_set","angle_deg":150}]}]}'
        ),
        sequence_tick_seconds=0.02,
    )
    runtime.start()
    sequence_future = runtime.submit_prompt("Start long move")

    def wait_for_motion() -> bool:
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if any(isinstance(command, ServoSet) for command in transport.commands):
                first_motion_sent.set()
                return True
            first_motion_sent.wait(timeout=0.01)
        return False

    try:
        assert wait_for_motion()
        high_priority_future = runtime.submit_command(
            ServoSet(kind="servo_set", angle_deg=110),
            high_priority=True,
        )
        result = sequence_future.result(timeout=1)
        applied = high_priority_future.result(timeout=1)
    finally:
        runtime.close()

    assert result == SequenceResult(
        name="long_move",
        completed=False,
        interrupted=True,
    )
    assert applied == ServoSet(kind="servo_set", angle_deg=110)
    servo_values = [
        command.angle_deg
        for command in transport.commands
        if isinstance(command, ServoSet)
    ]
    assert servo_values[-1] == 110
    assert 150 not in servo_values


def test_high_priority_stop_bypasses_telemetry_interlocks() -> None:
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: '{"kind":"servo_set","angle_deg":90}',
        telemetry_store=TelemetryStore(),
        telemetry_source=transport,
        safety_policy=SensorSafetyPolicy(max_current_ma=1000),
    )
    runtime.start()
    future = runtime.submit_command(
        Stop(kind="stop"),
        high_priority=True,
    )
    try:
        result = future.result(timeout=1)
    finally:
        runtime.close()

    assert result.kind == "stop"
    assert controller.state is ControllerState.ARMED


def test_emergency_stop_interrupts_sequence_and_faults_controller() -> None:
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: (
            '{"kind":"sequence","name":"long_move","keyframes":['
            '{"at_ms":0,"actions":[{"kind":"servo_set","angle_deg":90}]},'
            '{"at_ms":5000,"actions":[{"kind":"servo_set","angle_deg":150}]}]}'
        ),
        sequence_tick_seconds=0.02,
    )
    runtime.start()
    sequence_future = runtime.submit_prompt("Start movement")
    try:
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and not any(
            isinstance(command, ServoSet) for command in transport.commands
        ):
            time.sleep(0.01)
        assert any(isinstance(command, ServoSet) for command in transport.commands)
        stop_future = runtime.emergency_stop()
        assert sequence_future.result(timeout=1).interrupted
        assert stop_future.result(timeout=1).kind == "stop"
    finally:
        runtime.close()

    assert controller.state is ControllerState.FAULT
    assert transport.commands[-1].kind == "stop"


def test_sensor_trigger_interrupts_active_sequence_and_stops() -> None:
    first_motion_sent = threading.Event()
    transport = MockTransport()
    store = TelemetryStore()
    controller = Controller(transport)
    controller.arm()
    store.publish_json('{"current_ma":100}')
    runtime = ActuatorRuntime(
        controller,
        lambda _: (
            '{"kind":"sequence","name":"sensor_guarded","keyframes":['
            '{"at_ms":0,"actions":[{"kind":"servo_set","angle_deg":90}]},'
            '{"at_ms":5000,"actions":[{"kind":"servo_set","angle_deg":150}]}]}'
        ),
        telemetry_store=store,
        telemetry_source=transport,
        safety_policy=SensorSafetyPolicy(
            max_current_ma=1000,
            require_clear_limit_switches=False,
        ),
        sequence_tick_seconds=0.02,
    )
    runtime.start()
    sequence_future = runtime.submit_prompt("Begin guarded motion")

    def motion_started() -> bool:
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if any(isinstance(command, ServoSet) for command in transport.commands):
                first_motion_sent.set()
                return True
            first_motion_sent.wait(timeout=0.01)
        return False

    try:
        assert motion_started()
        transport.emit_telemetry('{"current_ma":1200}')
        result = sequence_future.result(timeout=1)
        stop_applied = False
        for _ in range(100):
            if transport.commands[-1].kind == "stop":
                stop_applied = True
                break
            threading.Event().wait(0.01)
    finally:
        runtime.close()

    assert result.interrupted
    assert stop_applied
    assert controller.state is ControllerState.FAULT
