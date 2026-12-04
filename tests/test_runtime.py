import logging
import queue
import threading

import pytest

from edge_actuator import (
    ACK,
    HEARTBEAT,
    Controller,
    ReliableActuator,
    ServoSet,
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
    assert records["command_validated"].parse_ms >= 0
    assert records["actuator_ack"].round_trip_ms >= 0
    assert records["actuator_ack"].timestamp > 0
    assert records["command_validated"].command == {
        "kind": "servo_set",
        "angle_deg": 90,
    }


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
