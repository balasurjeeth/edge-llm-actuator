import threading

import pytest

from edge_actuator import (
    ACK,
    HEARTBEAT,
    NACK,
    AckTimeoutError,
    CommandRejectedError,
    MotorSet,
    ReliableActuator,
    ServoSet,
    TELEMETRY,
    crc8,
    decode_frame,
    encode_frame,
)


class FakeStream:
    def __init__(self, *, on_packet=None, max_read=1, max_write=3) -> None:
        self.on_packet = on_packet
        self.max_read = max_read
        self.max_write = max_write
        self.incoming = bytearray()
        self.pending_write = bytearray()
        self.packets = []
        self.closed = False
        self.timeout = None
        self.read_error = None

    def read(self, size: int) -> bytes:
        if self.read_error is not None:
            error, self.read_error = self.read_error, None
            raise error
        if not self.incoming:
            return b""
        count = min(size, self.max_read, len(self.incoming))
        result = bytes(self.incoming[:count])
        del self.incoming[:count]
        return result

    def write(self, data: bytes) -> int:
        count = min(len(data), self.max_write)
        self.pending_write.extend(data[:count])
        if len(self.pending_write) >= 7:
            expected_length = self.pending_write[4] + 7
            if len(self.pending_write) >= expected_length:
                packet = bytes(self.pending_write[:expected_length])
                del self.pending_write[:expected_length]
                self.packets.append(packet)
                if self.on_packet is not None:
                    self.on_packet(self, packet)
        return count

    def close(self) -> None:
        self.closed = True


def respond(stream: FakeStream, packet: bytes, *, response_id=ACK, payload=b"") -> None:
    command = decode_frame(packet)
    stream.incoming.extend(encode_frame(response_id, command.sequence, payload))


def test_crc8_and_frame_round_trip() -> None:
    assert crc8(b"123456789") == 0xF4
    encoded = encode_frame(0x10, 0x1234, b"\x01\x02")
    assert decode_frame(encoded).command_id == 0x10
    assert decode_frame(encoded).sequence == 0x1234
    assert decode_frame(encoded).payload == b"\x01\x02"

    with pytest.raises(ValueError, match="CRC"):
        decode_frame(encoded[:-2] + bytes((encoded[-2] ^ 0x01,)) + encoded[-1:])


def test_reliable_actuator_handles_partial_reads_and_writes() -> None:
    stream = FakeStream(on_packet=respond, max_read=1, max_write=2)
    actuator = ReliableActuator(lambda: stream)

    actuator.apply(ServoSet(kind="servo_set", angle_deg=90))

    command = decode_frame(stream.packets[0])
    assert command.command_id == 0x01
    assert command.sequence == 0
    assert command.payload == b"\x5a"
    assert stream.timeout == 0.25


def test_reliable_ack_record_contains_the_acknowledged_command(caplog) -> None:
    caplog.set_level("INFO")
    stream = FakeStream(on_packet=respond)
    actuator = ReliableActuator(lambda: stream)

    actuator.apply(ServoSet(kind="servo_set", angle_deg=90))

    acknowledgements = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "actuator_ack"
    ]
    assert acknowledgements[0].command == {
        "kind": "servo_set",
        "angle_deg": 90,
    }


def test_corrupt_response_is_discarded_before_valid_ack() -> None:
    def send_corrupt_then_valid(stream: FakeStream, packet: bytes) -> None:
        command = decode_frame(packet)
        corrupt = bytearray(encode_frame(ACK, command.sequence))
        corrupt[-2] ^= 0x80
        stream.incoming.extend(corrupt)
        stream.incoming.extend(encode_frame(ACK, command.sequence))

    stream = FakeStream(on_packet=send_corrupt_then_valid)
    actuator = ReliableActuator(lambda: stream)

    actuator.stop()

    assert len(stream.packets) == 1


def test_retry_reuses_sequence_and_stops_after_acknowledgement() -> None:
    writes = 0
    delays = []

    def reply_after_retry(stream: FakeStream, packet: bytes) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            respond(stream, packet)

    stream = FakeStream(on_packet=reply_after_retry)
    actuator = ReliableActuator(
        lambda: stream,
        max_retries=2,
        sleep=delays.append,
    )

    actuator.apply(MotorSet(kind="motor_set", speed_pct=-12))

    assert len(stream.packets) == 2
    assert [decode_frame(packet).sequence for packet in stream.packets] == [0, 0]
    assert [decode_frame(packet).payload for packet in stream.packets] == [b"\xf4", b"\xf4"]
    assert delays == [0.05]


def test_ack_timeout_has_bounded_retries() -> None:
    stream = FakeStream()
    delays = []
    actuator = ReliableActuator(
        lambda: stream,
        max_retries=1,
        sleep=delays.append,
    )

    with pytest.raises(AckTimeoutError):
        actuator.stop()

    assert len(stream.packets) == 2
    assert delays == [0.05]


def test_disconnect_reconnects_with_backoff() -> None:
    first = FakeStream()
    first.read_error = ConnectionResetError("connection dropped")
    second = FakeStream(on_packet=respond)
    streams = iter((first, second))
    delays = []
    actuator = ReliableActuator(
        lambda: next(streams),
        max_retries=1,
        sleep=delays.append,
    )

    actuator.stop()

    assert first.closed
    assert len(second.packets) == 1
    assert decode_frame(second.packets[0]).sequence == 0
    assert delays == [0.05]


def test_nack_reports_device_error_without_retrying() -> None:
    stream = FakeStream(
        on_packet=lambda stream, packet: respond(
            stream, packet, response_id=NACK, payload=b"\x03"
        )
    )
    actuator = ReliableActuator(lambda: stream, max_retries=3)

    with pytest.raises(CommandRejectedError) as error:
        actuator.stop()

    assert error.value.error_code == 3
    assert len(stream.packets) == 1


def test_periodic_heartbeat_sender_sends_framed_heartbeats() -> None:
    two_heartbeats_sent = threading.Event()
    packet_count = 0

    def reply_and_count(stream: FakeStream, packet: bytes) -> None:
        nonlocal packet_count
        packet_count += 1
        respond(stream, packet)
        if packet_count >= 2:
            two_heartbeats_sent.set()

    stream = FakeStream(on_packet=reply_and_count)
    actuator = ReliableActuator(lambda: stream)

    actuator.start_heartbeat(interval_seconds=0.01)
    try:
        assert two_heartbeats_sent.wait(timeout=1)
    finally:
        actuator.stop_heartbeat()

    commands = [decode_frame(packet) for packet in stream.packets]
    assert len(commands) >= 2
    assert all(command.command_id == HEARTBEAT for command in commands)
    assert all(command.payload == b"" for command in commands)


def test_periodic_heartbeat_interval_must_be_positive() -> None:
    actuator = ReliableActuator(lambda: FakeStream())

    with pytest.raises(ValueError, match="interval_seconds"):
        actuator.start_heartbeat(interval_seconds=0)


def test_sensor_telemetry_frames_are_dispatched_before_command_ack() -> None:
    telemetry_payloads = []

    def telemetry_then_ack(stream: FakeStream, packet: bytes) -> None:
        request = decode_frame(packet)
        if request.command_id == 0x05:
            stream.incoming.extend(
                encode_frame(
                    TELEMETRY,
                    request.sequence,
                    b'{"limit_switches":0}',
                )
            )
        respond(stream, packet)

    stream = FakeStream(on_packet=telemetry_then_ack)
    actuator = ReliableActuator(lambda: stream)
    actuator.set_telemetry_handler(telemetry_payloads.append)

    actuator.heartbeat()

    assert telemetry_payloads == [b'{"limit_switches":0}']
