import json
import logging

from edge_actuator.trace import JsonlTraceRecorder


def test_trace_recorder_writes_versioned_structured_events(tmp_path):
    path = tmp_path / "session.jsonl"
    recorder = JsonlTraceRecorder(path)
    record = logging.LogRecord(
        "edge_actuator.runtime",
        logging.INFO,
        __file__,
        1,
        "inference completed",
        (),
        None,
    )
    record.event = "inference_completed"
    record.timestamp = 123.5
    record.prompt = "move the servo"
    record.raw_output = '{"kind":"servo_set","angle_deg":90}'
    record.inference_ms = 24.0
    record.secret_internal_field = "must not be recorded"

    recorder.handle(record)
    recorder.close()

    entry = json.loads(path.read_text(encoding="utf-8"))
    assert entry == {
        "trace_version": 1,
        "timestamp": 123.5,
        "event": "inference_completed",
        "prompt": "move the servo",
        "raw_output": '{"kind":"servo_set","angle_deg":90}',
        "inference_ms": 24.0,
    }


def test_trace_recorder_ignores_unstructured_and_unselected_events(tmp_path):
    path = tmp_path / "session.jsonl"
    recorder = JsonlTraceRecorder(path)
    plain = logging.LogRecord("edge_actuator", logging.INFO, __file__, 1, "hello", (), None)
    irrelevant = logging.LogRecord(
        "edge_actuator", logging.INFO, __file__, 1, "hello", (), None
    )
    irrelevant.event = "dashboard_started"

    recorder.handle(plain)
    recorder.handle(irrelevant)
    recorder.close()

    assert path.read_text(encoding="utf-8") == ""
