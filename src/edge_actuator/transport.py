"""Framed, acknowledged host-to-actuator transport."""

import base64
import logging
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Protocol

from .models import Command, MotorSet, PwmSet, ServoSet, Stop

logger = logging.getLogger(__name__)

FRAME_START = 0xA5
FRAME_END = 0x5A
ACK = 0x06
NACK = 0x15
SERVO_SET = 0x01
MOTOR_SET = 0x02
PWM_SET = 0x03
STOP = 0x04
HEARTBEAT = 0x05
TELEMETRY = 0x10
MAX_PAYLOAD_LENGTH = 255


class ByteStream(Protocol):
    """Serial-like byte stream. Configure reads to time out within the ACK deadline."""

    def read(self, size: int) -> bytes: ...

    def write(self, data: bytes) -> int: ...

    def close(self) -> None: ...


class BaseActuatorTransport(ABC):
    """Common lifecycle and command interface for hardware transports."""

    @abstractmethod
    def apply(self, command: Command) -> None:
        """Apply one validated actuator command."""

    @abstractmethod
    def stop(self) -> None:
        """Request the actuator's immediate stop behavior."""

    @abstractmethod
    def heartbeat(self) -> None:
        """Send one watchdog heartbeat."""

    @abstractmethod
    def start_heartbeat(self, interval_seconds: float = 0.5) -> None:
        """Start periodic watchdog heartbeats."""

    @abstractmethod
    def stop_heartbeat(self) -> None:
        """Stop the periodic heartbeat sender."""

    @abstractmethod
    def close(self) -> None:
        """Release transport resources."""

    @abstractmethod
    def set_telemetry_handler(self, handler: Callable[[bytes], None] | None) -> None:
        """Register a callback for telemetry frames received from the device."""


@dataclass(frozen=True)
class Frame:
    command_id: int
    sequence: int
    payload: bytes


class FrameError(ValueError):
    """Raised when a packet has invalid framing, length, or checksum."""


class AckTimeoutError(TimeoutError):
    """No matching ACK arrived before the bounded retries were exhausted."""


class CommandRejectedError(RuntimeError):
    """The device returned a NACK and its error code."""

    def __init__(self, sequence: int, error_code: int) -> None:
        self.sequence = sequence
        self.error_code = error_code
        super().__init__(
            f"device rejected command sequence {sequence} with error code {error_code}"
        )


def crc8(data: bytes) -> int:
    """Compute CRC-8/SMBUS (polynomial 0x07, initial value 0)."""
    checksum = 0
    for value in data:
        checksum ^= value
        for _ in range(8):
            checksum = (
                ((checksum << 1) ^ 0x07) & 0xFF
                if checksum & 0x80
                else (checksum << 1) & 0xFF
            )
    return checksum


def encode_frame(command_id: int, sequence: int, payload: bytes = b"") -> bytes:
    """Encode a frame: START, command ID, sequence, length, payload, CRC8, END."""
    if not 0 <= command_id <= 0xFF:
        raise ValueError("command_id must fit in one byte")
    if not 0 <= sequence <= 0xFFFF:
        raise ValueError("sequence must fit in two bytes")
    if len(payload) > MAX_PAYLOAD_LENGTH:
        raise ValueError("payload exceeds the one-byte frame length")
    body = bytes((command_id,)) + sequence.to_bytes(2, "big")
    body += bytes((len(payload),)) + payload
    return bytes((FRAME_START,)) + body + bytes((crc8(body), FRAME_END))


def decode_frame(packet: bytes) -> Frame:
    """Validate a complete frame and return its command ID, sequence, and payload."""
    if len(packet) < 7 or packet[0] != FRAME_START or packet[-1] != FRAME_END:
        raise FrameError("invalid frame boundaries or minimum length")
    payload_length = packet[4]
    if len(packet) != payload_length + 7:
        raise FrameError("frame length does not match payload length")
    body = packet[1:-2]
    if crc8(body) != packet[-2]:
        raise FrameError("frame CRC mismatch")
    return Frame(
        command_id=packet[1],
        sequence=int.from_bytes(packet[2:4], "big"),
        payload=packet[5:-2],
    )


def _encode_command(command: Command) -> tuple[int, bytes]:
    if isinstance(command, ServoSet):
        return SERVO_SET, bytes((command.angle_deg,))
    if isinstance(command, MotorSet):
        return MOTOR_SET, command.speed_pct.to_bytes(1, "big", signed=True)
    if isinstance(command, PwmSet):
        return PWM_SET, bytes((command.pwm_pct,))
    if isinstance(command, Stop):
        return STOP, b""
    raise TypeError(f"unsupported command type: {type(command).__name__}")


class SocketByteStream:
    """Adapt a connected socket to the byte-stream interface."""

    def __init__(self, connection: socket.socket, timeout_seconds: float) -> None:
        self._connection = connection
        self._connection.settimeout(timeout_seconds)

    def read(self, size: int) -> bytes:
        return self._connection.recv(size)

    def write(self, data: bytes) -> int:
        self._connection.sendall(data)
        return len(data)

    def close(self) -> None:
        self._connection.close()


class ReliableActuator(BaseActuatorTransport):
    """Send bounded command frames and reconnect after stream failures.

    Retries reuse the same sequence so firmware can acknowledge duplicates
    without applying a command twice.
    """

    def __init__(
        self,
        connection_factory: Callable[[], ByteStream],
        *,
        ack_timeout_seconds: float = 0.25,
        max_retries: int = 3,
        reconnect_initial_backoff: float = 0.05,
        reconnect_max_backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if ack_timeout_seconds <= 0:
            raise ValueError("ack_timeout_seconds must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if reconnect_initial_backoff < 0 or reconnect_max_backoff < 0:
            raise ValueError("reconnect backoff values cannot be negative")
        if reconnect_initial_backoff > reconnect_max_backoff:
            raise ValueError("initial reconnect backoff cannot exceed maximum")
        self._connection_factory = connection_factory
        self._ack_timeout_seconds = ack_timeout_seconds
        self._max_retries = max_retries
        self._initial_backoff = reconnect_initial_backoff
        self._max_backoff = reconnect_max_backoff
        self._sleep = sleep
        self._monotonic = monotonic
        self._stream: ByteStream | None = None
        self._sequence = 0
        self._lock = threading.Lock()
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_stop = threading.Event()
        self._telemetry_handler: Callable[[bytes], None] | None = None

    def apply(self, command: Command) -> None:
        if isinstance(command, Stop):
            self.stop()
            return
        command_id, payload = _encode_command(command)
        self._transact(command_id, payload, command=command.model_dump(mode="json"))

    def stop(self) -> None:
        self._transact(STOP, b"", command={"kind": "stop"})

    def heartbeat(self) -> None:
        """Send one heartbeat to reset the device-side watchdog."""
        self._transact(HEARTBEAT, b"")

    def set_telemetry_handler(
        self,
        handler: Callable[[bytes], None] | None,
    ) -> None:
        self._telemetry_handler = handler

    def start_heartbeat(self, interval_seconds: float = 0.5) -> None:
        """Start periodic heartbeats on a daemon thread."""
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            raise RuntimeError("heartbeat sender is already running")
        self._heartbeat_stop.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            args=(interval_seconds,),
            name="actuator-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def stop_heartbeat(self) -> None:
        """Stop the periodic sender and wait for an in-flight heartbeat."""
        thread = self._heartbeat_thread
        if thread is None:
            return
        self._heartbeat_stop.set()
        if thread is not threading.current_thread():
            thread.join()
        self._heartbeat_thread = None

    def close(self) -> None:
        """Close the current stream; the next command lazily reconnects."""
        self.stop_heartbeat()
        self._drop_connection()

    def _heartbeat_loop(self, interval_seconds: float) -> None:
        while not self._heartbeat_stop.is_set():
            try:
                self.heartbeat()
            except (OSError, TimeoutError, CommandRejectedError):
                logger.exception("Actuator heartbeat failed")
            if self._heartbeat_stop.wait(interval_seconds):
                break

    def _transact(
        self,
        command_id: int,
        payload: bytes,
        *,
        command: dict[str, object] | None = None,
    ) -> None:
        with self._lock:
            sequence = self._sequence
            self._sequence = (self._sequence + 1) & 0xFFFF
            packet = encode_frame(command_id, sequence, payload)

            for attempt in range(self._max_retries + 1):
                attempt_started = self._monotonic()
                try:
                    stream = self._get_connection()
                    self._write_all(stream, packet)
                    self._wait_for_ack(stream, sequence)
                    logger.info(
                        "actuator_ack",
                        extra={
                            "event": "actuator_ack",
                            "timestamp": time.time(),
                            "command_id": command_id,
                            "sequence": sequence,
                            "attempt": attempt + 1,
                            "round_trip_ms": (
                                self._monotonic() - attempt_started
                            )
                            * 1000,
                            **({"command": command} if command is not None else {}),
                        },
                    )
                    return
                except CommandRejectedError as error:
                    logger.warning(
                        "actuator_nack",
                        extra={
                            "event": "actuator_nack",
                            "timestamp": time.time(),
                            "command_id": command_id,
                            "sequence": sequence,
                            "error_code": error.error_code,
                            "attempt": attempt + 1,
                            "round_trip_ms": (
                                self._monotonic() - attempt_started
                            )
                            * 1000,
                        },
                    )
                    raise
                except (OSError, TimeoutError) as error:
                    if isinstance(error, OSError):
                        self._drop_connection()
                    if attempt >= self._max_retries:
                        if isinstance(error, AckTimeoutError):
                            raise error
                        raise
                    self._sleep(min(self._initial_backoff * (2**attempt), self._max_backoff))
            raise AssertionError("retry loop exited unexpectedly")

    def _get_connection(self) -> ByteStream:
        if self._stream is None:
            stream = self._connection_factory()
            settimeout = getattr(stream, "settimeout", None)
            if callable(settimeout):
                settimeout(self._ack_timeout_seconds)
            elif hasattr(stream, "timeout"):
                stream.timeout = self._ack_timeout_seconds
            self._stream = stream
        return self._stream

    def _drop_connection(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                logger.warning("Failed to close actuator connection", exc_info=True)

    @staticmethod
    def _write_all(stream: ByteStream, packet: bytes) -> None:
        offset = 0
        while offset < len(packet):
            written = stream.write(packet[offset:])
            if written <= 0:
                raise OSError("actuator transport made no write progress")
            offset += written

    def _read_byte(self, stream: ByteStream, deadline: float) -> int:
        while self._monotonic() < deadline:
            chunk = stream.read(1)
            if chunk:
                return chunk[0]
            raise AckTimeoutError("timed out waiting for actuator ACK")
        raise AckTimeoutError("timed out waiting for actuator ACK")

    def _read_frame(self, stream: ByteStream, deadline: float) -> Frame:
        while True:
            if self._read_byte(stream, deadline) != FRAME_START:
                continue
            header = bytes(self._read_byte(stream, deadline) for _ in range(4))
            payload_length = header[3]
            remainder = bytes(
                self._read_byte(stream, deadline) for _ in range(payload_length + 2)
            )
            try:
                return decode_frame(bytes((FRAME_START,)) + header + remainder)
            except FrameError:
                logger.debug("Ignoring invalid actuator response frame", exc_info=True)

    def _wait_for_ack(self, stream: ByteStream, sequence: int) -> None:
        deadline = self._monotonic() + self._ack_timeout_seconds
        while True:
            frame = self._read_frame(stream, deadline)
            if frame.command_id == TELEMETRY:
                handler = self._telemetry_handler
                if handler is not None:
                    try:
                        handler(frame.payload)
                        logger.info(
                            "sensor_telemetry_received",
                            extra={
                                "event": "sensor_telemetry_received",
                                "timestamp": time.time(),
                                "sequence": frame.sequence,
                                "raw_frame_b64": base64.b64encode(
                                    frame.payload
                                ).decode("ascii"),
                            },
                        )
                    except Exception:
                        logger.exception(
                            "Invalid telemetry frame payload",
                            extra={
                                "event": "telemetry_rejected",
                                "timestamp": time.time(),
                                "sequence": frame.sequence,
                            },
                        )
                continue
            if frame.sequence != sequence:
                continue
            if frame.command_id == ACK and not frame.payload:
                return
            if frame.command_id == NACK and len(frame.payload) == 1:
                raise CommandRejectedError(sequence, frame.payload[0])


class SerialTransport(ReliableActuator):
    """Reliable framed transport over a pyserial-compatible serial port."""

    def __init__(
        self,
        port: str,
        *,
        baudrate: int = 115200,
        ack_timeout_seconds: float = 0.25,
        max_retries: int = 3,
        reconnect_initial_backoff: float = 0.05,
        reconnect_max_backoff: float = 1.0,
    ) -> None:
        if not port:
            raise ValueError("port must not be empty")
        if baudrate <= 0:
            raise ValueError("baudrate must be positive")

        def connect() -> ByteStream:
            try:
                import serial
            except ImportError as error:
                raise RuntimeError(
                    "SerialTransport requires pyserial; install edge-llm-actuator[serial]"
                ) from error
            return serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=ack_timeout_seconds,
                write_timeout=ack_timeout_seconds,
            )

        super().__init__(
            connect,
            ack_timeout_seconds=ack_timeout_seconds,
            max_retries=max_retries,
            reconnect_initial_backoff=reconnect_initial_backoff,
            reconnect_max_backoff=reconnect_max_backoff,
        )


class MockTransport(BaseActuatorTransport):
    """Hardware-free acknowledged transport for dry runs and integration tests."""

    def __init__(
        self,
        *,
        ack_timeout_seconds: float = 0.25,
        response_delay_seconds: float = 0.0,
    ) -> None:
        if ack_timeout_seconds <= 0:
            raise ValueError("ack_timeout_seconds must be positive")
        if response_delay_seconds < 0:
            raise ValueError("response_delay_seconds cannot be negative")
        self.ack_timeout_seconds = ack_timeout_seconds
        self.response_delay_seconds = response_delay_seconds
        self.commands: list[Command] = []
        self.heartbeat_count = 0
        self._lock = threading.Lock()
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_stop = threading.Event()
        self._telemetry_handler: Callable[[bytes], None] | None = None

    def apply(self, command: Command) -> None:
        if isinstance(command, Stop):
            self.stop()
            return
        with self._lock:
            self.commands.append(command)
        self._acknowledge()
        logger.info(
            "mock_actuator_ack",
            extra={
                "event": "mock_actuator_ack",
                "timestamp": time.time(),
                "command": command.model_dump(mode="json"),
            },
        )

    def stop(self) -> None:
        with self._lock:
            self.commands.append(Stop(kind="stop"))
        self._acknowledge()
        logger.info(
            "mock_actuator_ack",
            extra={
                "event": "mock_actuator_ack",
                "timestamp": time.time(),
                "command": {"kind": "stop"},
            },
        )

    def heartbeat(self) -> None:
        with self._lock:
            self.heartbeat_count += 1
        self._acknowledge()

    def set_telemetry_handler(
        self,
        handler: Callable[[bytes], None] | None,
    ) -> None:
        self._telemetry_handler = handler

    def emit_telemetry(self, payload: bytes | str) -> None:
        """Deliver a mock device telemetry frame to the registered receiver."""
        if self._telemetry_handler is None:
            raise RuntimeError("no telemetry handler is registered")
        encoded = payload.encode("utf-8") if isinstance(payload, str) else payload
        self._telemetry_handler(encoded)

    def start_heartbeat(self, interval_seconds: float = 0.5) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            raise RuntimeError("heartbeat sender is already running")
        self._heartbeat_stop.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            args=(interval_seconds,),
            name="mock-actuator-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def stop_heartbeat(self) -> None:
        thread = self._heartbeat_thread
        if thread is None:
            return
        self._heartbeat_stop.set()
        if thread is not threading.current_thread():
            thread.join()
        self._heartbeat_thread = None

    def close(self) -> None:
        self.stop_heartbeat()

    def _heartbeat_loop(self, interval_seconds: float) -> None:
        while not self._heartbeat_stop.is_set():
            try:
                self.heartbeat()
            except AckTimeoutError:
                logger.exception("Mock actuator heartbeat failed")
            if self._heartbeat_stop.wait(interval_seconds):
                break

    def _acknowledge(self) -> None:
        if self.response_delay_seconds:
            time.sleep(min(self.response_delay_seconds, self.ack_timeout_seconds))
        if self.response_delay_seconds >= self.ack_timeout_seconds:
            raise AckTimeoutError("mock actuator ACK timed out")
