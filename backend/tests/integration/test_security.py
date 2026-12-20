"""Tests the admin API-key dependency using a throwaway protected route."""

from collections.abc import Iterator

import pytest
from fastapi import Depends
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.security import require_admin
from app.main import create_app


@pytest.fixture
def protected_client() -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        admin_api_key="secret",  # type: ignore[call-arg]
    )

    @app.post("/_protected", dependencies=[Depends(require_admin)])
    def protected() -> dict[str, bool]:
        return {"ok": True}

    with TestClient(app) as c:
        yield c


def test_missing_key_rejected(protected_client: TestClient) -> None:
    r = protected_client.post("/_protected")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_wrong_key_rejected(protected_client: TestClient) -> None:
    assert protected_client.post("/_protected", headers={"X-API-Key": "nope"}).status_code == 401


def test_correct_key_accepted(protected_client: TestClient) -> None:
    assert protected_client.post("/_protected", headers={"X-API-Key": "secret"}).status_code == 200
