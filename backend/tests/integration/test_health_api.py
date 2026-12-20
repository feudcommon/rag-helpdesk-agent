from fastapi.testclient import TestClient

from tests.conftest import FakeLLM


def test_health_ok(client: TestClient) -> None:
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["database"] == "ok"


def test_response_has_request_id_header(client: TestClient) -> None:
    r = client.get("/api/v1/health")
    assert r.headers["X-Request-ID"]


def test_request_id_is_echoed_when_supplied(client: TestClient) -> None:
    r = client.get("/api/v1/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"


def test_llm_health_ok(client: TestClient) -> None:
    r = client.get("/api/v1/health/llm")
    assert r.json()["status"] == "ok"


def test_llm_health_reports_unreachable(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.reachable = False
    assert client.get("/api/v1/health/llm").json()["status"] == "unreachable"


def test_unknown_route_uses_standard_error_shape(client: TestClient) -> None:
    r = client.get("/api/v1/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


def test_wrong_method_uses_standard_error_shape(client: TestClient) -> None:
    r = client.post("/api/v1/health")
    assert r.status_code == 405
    assert r.json()["error"]["code"] == "method_not_allowed"
