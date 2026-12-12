"""Local FastAPI dashboard for actuator state, metrics, and emergency stop."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .dashboard_state import DashboardLogHandler, DashboardState
from .models import ServoSet
from .runtime import ActuatorRuntime, SequenceResult
from .trace import attach_trace_recorder, detach_trace_recorder

_DASHBOARD_HTML = Path(__file__).parent / "static" / "dashboard.html"


class ServoRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    angle_deg: Annotated[int, Field(ge=15, le=165)]


class PromptRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    prompt: Annotated[str, Field(min_length=1, max_length=4000)]


def create_app(
    runtime: ActuatorRuntime,
    *,
    state: DashboardState | None = None,
):
    """Create the local dashboard ASGI app around an existing runtime."""
    try:
        from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
        from fastapi.responses import HTMLResponse
    except ImportError as error:
        raise RuntimeError(
            "The dashboard requires FastAPI; install edge-llm-actuator[dashboard]"
        ) from error

    dashboard_state = state or DashboardState()
    handler = DashboardLogHandler(dashboard_state)
    package_logger = logging.getLogger("edge_actuator")
    previous_level = package_logger.level
    package_logger.setLevel(min(previous_level or logging.WARNING, logging.INFO))
    package_logger.addHandler(handler)

    @asynccontextmanager
    async def lifespan(app):
        dashboard_state.record("dashboard_started", timestamp=time.time())
        try:
            yield
        finally:
            package_logger.removeHandler(handler)
            package_logger.setLevel(previous_level)

    app = FastAPI(title="Edge Actuator Dashboard", lifespan=lifespan)
    app.state.dashboard_state = dashboard_state

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _DASHBOARD_HTML.read_text(encoding="utf-8")

    @app.get("/api/state")
    async def get_state() -> dict:
        return dashboard_state.snapshot()

    @app.post("/api/servo")
    async def set_servo(request: ServoRequest) -> dict:
        try:
            future = runtime.submit_command(
                ServoSet(kind="servo_set", angle_deg=request.angle_deg),
                high_priority=True,
            )
            result = await asyncio.wrap_future(future)
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return {"ok": True, "result": result.model_dump(mode="json")}

    @app.post("/api/prompt")
    async def submit_prompt(request: PromptRequest) -> dict:
        try:
            future = runtime.submit_prompt(request.prompt)
            result = await asyncio.wrap_future(future)
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        if isinstance(result, SequenceResult):
            serialized = asdict(result)
        else:
            serialized = result.model_dump(mode="json")
        return {"ok": True, "result": serialized}

    @app.post("/api/estop")
    async def emergency_stop() -> dict:
        try:
            future = runtime.emergency_stop()
            result = await asyncio.wrap_future(future)
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        serialized = (
            asdict(result)
            if isinstance(result, SequenceResult)
            else result.model_dump(mode="json")
        )
        return {"ok": True, "result": serialized}

    @app.websocket("/ws")
    async def websocket_state(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                await websocket.send_json(dashboard_state.snapshot())
                await asyncio.sleep(0.25)
        except WebSocketDisconnect:
            return

    return app


def main() -> None:
    """Launch a standalone dry-run dashboard on loopback."""
    import argparse

    parser = argparse.ArgumentParser(description="Run the local actuator dashboard.")
    parser.add_argument("--dry-run", action="store_true", help="use mock hardware")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--serial-port",
        help="serial device path; omit with --dry-run",
    )
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument(
        "--trace",
        help="append prompts, model output, telemetry, commands, and ACKs to JSONL",
    )
    parser.add_argument(
        "--model",
        help="optional Ollama model name for prompt-driven dashboard control",
    )
    args = parser.parse_args()
    if args.dry_run == bool(args.serial_port):
        parser.error("select exactly one of --dry-run or --serial-port")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError(
            "The dashboard requires Uvicorn; install edge-llm-actuator[dashboard]"
        ) from error

    from .controller import Controller
    from .runtime import ActuatorRuntime
    from .sequences import action_json_schema
    from .transport import MockTransport, SerialTransport

    transport = (
        MockTransport()
        if args.dry_run
        else SerialTransport(args.serial_port, baudrate=args.baudrate)
    )
    trace_logger = None
    trace_recorder = None
    runtime = None
    try:
        if args.trace:
            trace_logger, trace_recorder = attach_trace_recorder(args.trace)
        controller = Controller(transport)
        controller.arm()

        def propose_command(prompt: str) -> str:
            if not args.model:
                raise RuntimeError(
                    "prompt control requires --model; direct servo controls work without an LLM"
                )
            try:
                import ollama
            except ImportError as error:
                raise RuntimeError(
                    "prompt control requires Ollama; install edge-llm-actuator[dashboard]"
                ) from error
            response = ollama.chat(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                format=action_json_schema(),
            )
            return response.message.content

        runtime = ActuatorRuntime(
            controller,
            propose_command,
            heartbeat_sender=transport,
        )
        runtime.start()
        app = create_app(runtime)
        uvicorn.run(app, host="127.0.0.1", port=args.port)
    finally:
        if runtime is not None:
            runtime.close()
        transport.close()
        if trace_logger is not None and trace_recorder is not None:
            detach_trace_recorder(trace_logger, trace_recorder)


if __name__ == "__main__":
    main()
