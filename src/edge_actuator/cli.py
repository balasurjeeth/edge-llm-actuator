"""Command-line dry-run and serial command entry point."""

import argparse
import logging
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from .controller import Controller
from .trace import attach_trace_recorder, detach_trace_recorder
from .transport import BaseActuatorTransport, MockTransport, SerialTransport


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Send validated commands to an actuator or replay a flight trace."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use MockTransport; no physical hardware or serial port is opened",
    )
    parser.add_argument(
        "--port",
        help="serial device path (required unless --dry-run is selected)",
    )
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument(
        "--trace",
        help="append structured runtime events to this JSONL flight-recorder file",
    )
    subparsers = parser.add_subparsers(dest="subcommand")
    replay_parser = subparsers.add_parser(
        "replay",
        help="replay acknowledged commands from a JSONL flight-recorder trace",
    )
    replay_parser.add_argument("--trace", required=True, help="JSONL trace path")
    replay_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="explicitly select MockTransport (the default when --port is omitted)",
    )
    replay_parser.add_argument("--port", help="serial device path for physical replay")
    replay_parser.add_argument("--baudrate", type=int, default=115200)
    replay_parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="playback speed multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--command",
        help="JSON command; if omitted, read one JSON line from stdin",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    if args.subcommand == "replay":
        from .replay import load_replay_commands, replay_commands

        try:
            commands = load_replay_commands(args.trace)
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).error("Trace rejected: %s", error)
            return 2
        if args.dry_run and args.port:
            parser.error("--port cannot be combined with --dry-run")
        if args.speed <= 0:
            parser.error("--speed must be greater than zero")
        dry_run = not args.port
        transport = (
            MockTransport()
            if dry_run
            else SerialTransport(args.port, baudrate=args.baudrate)
        )
        try:
            count = replay_commands(commands, transport, speed=args.speed)
            print(f"Replayed {count} acknowledged commands (dry-run={dry_run}).")
            return 0
        except (RuntimeError, OSError, TimeoutError, ValueError) as error:
            logging.getLogger(__name__).error("Replay failed safely: %s", error)
            return 2

    if args.dry_run and args.port:
        parser.error("--port cannot be combined with --dry-run")
    if not args.dry_run and not args.port:
        parser.error("--port is required unless --dry-run is selected")

    transport: BaseActuatorTransport
    if args.dry_run:
        transport = MockTransport()
    else:
        transport = SerialTransport(args.port, baudrate=args.baudrate)

    payload = args.command if args.command is not None else sys.stdin.readline()
    if not payload.strip():
        parser.error("provide a JSON command with --command or stdin")

    controller = Controller(transport)
    trace_logger = None
    trace_recorder = None
    try:
        if args.trace:
            trace_logger, trace_recorder = attach_trace_recorder(args.trace)
        transport.start_heartbeat(interval_seconds=0.5)
        controller.arm()
        command = controller.handle_json(payload)
        print(f"ACK (dry-run={args.dry_run}): {command.model_dump_json()}")
        return 0
    except (ValidationError, RuntimeError, OSError, TimeoutError) as error:
        logging.getLogger(__name__).error("Command failed safely: %s", error)
        return 2
    finally:
        transport.close()
        if trace_logger is not None and trace_recorder is not None:
            detach_trace_recorder(trace_logger, trace_recorder)


if __name__ == "__main__":
    raise SystemExit(main())
