import pytest
from fastapi.testclient import TestClient

from edge_actuator.controller import Controller, ControllerState
from edge_actuator.dashboard import create_app
from edge_actuator.runtime import ActuatorRuntime
from edge_actuator.transport import MockTransport


@pytest.fixture
def dashboard():
    transport = MockTransport()
    controller = Controller(transport)
    controller.arm()
    runtime = ActuatorRuntime(
        controller,
        lambda _: '{"kind":"servo_set","angle_deg":120}',
    )
    runtime.start()
    try:
        with TestClient(create_app(runtime)) as client:
            yield client, controller
    finally:
        runtime.close()
        transport.close()


def test_dashboard_serves_preview_and_validates_servo_range(dashboard):
    client, _ = dashboard

    page = client.get("/")
    assert page.status_code == 200
    assert 'id="thinking-state"' in page.text
    assert client.get("/api/state").json()["servo_angle_deg"] == 90
    assert client.post("/api/servo", json={"angle_deg": 166}).status_code == 422

    response = client.post("/api/servo", json={"angle_deg": 125})

    assert response.status_code == 200
    assert client.get("/api/state").json()["servo_angle_deg"] == 125


def test_prompt_route_uses_runtime_and_reports_inference_latency(dashboard):
    client, _ = dashboard

    response = client.post("/api/prompt", json={"prompt": "Move safely"})

    assert response.status_code == 200
    assert response.json()["result"]["angle_deg"] == 120
    state = client.get("/api/state").json()
    assert isinstance(state["inference_ms"], float)
    assert state["servo_angle_deg"] == 120


def test_emergency_stop_faults_controller(dashboard):
    client, controller = dashboard

    response = client.post("/api/estop")

    assert response.status_code == 200
    assert controller.state is ControllerState.FAULT


def test_websocket_streams_dashboard_state(dashboard):
    client, _ = dashboard

    with client.websocket_connect("/ws") as websocket:
        state = websocket.receive_json()

    assert state["servo_angle_deg"] == 90
