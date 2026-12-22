"""Every write needs X-API-Token; reads do not (auth.py)."""
import pytest
from fastapi.testclient import TestClient

import auth
from main import app

WRITES = sorted(
    (method.upper(), path)
    for path, ops in app.openapi()["paths"].items() for method in ops
    if method.upper() not in auth.SAFE_METHODS and path not in auth.OWN_AUTH)


@pytest.fixture
def anonymous():
    return TestClient(app)


def test_there_are_writes_to_check():
    assert ("DELETE", "/targets/picks") in WRITES and ("POST", "/chat/") in WRITES


@pytest.mark.parametrize("method,path", WRITES)
@pytest.mark.parametrize("headers", [{}, {"X-API-Token": "wrong"}, {"X-API-Token": ""}])
def test_write_is_refused_without_the_token(anonymous, method, path, headers):
    r = anonymous.request(method, path.replace("{slate_id}", "1"), headers=headers)
    assert r.status_code == 401


def test_the_right_token_reaches_the_endpoint(anonymous):
    r = anonymous.delete("/targets/picks", headers={"X-API-Token": "test-admin-token"})
    assert r.status_code == 422  # past the gate: the route wants season and week


def test_reads_stay_public(anonymous):
    assert anonymous.get("/openapi.json").status_code == 200


def test_writes_are_off_when_no_token_is_configured(anonymous, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN")
    r = anonymous.delete("/targets/picks", headers={"X-API-Token": ""})
    assert r.status_code == 503


def test_browsers_can_read_the_refusal(anonymous):
    r = anonymous.post("/chat/", headers={"Origin": "https://example.com"})
    assert r.status_code == 401 and "access-control-allow-origin" in r.headers
