"""Optional API-key auth: off by default, enforced when configured."""
from fastapi.testclient import TestClient

from app.auth import resolve_api_key
from app.main import create_app

KEY = "test-key-123"


def client(api_key=KEY):
    return TestClient(create_app(seed=True, api_key=api_key))


def test_auth_disabled_by_default():
    c = TestClient(create_app(seed=True, api_key=""))
    assert c.get("/traces").status_code == 200
    assert c.get("/health").json()["auth"] == "disabled"


def test_missing_and_wrong_key_rejected():
    c = client()
    assert c.get("/traces").status_code == 401
    assert c.get("/traces", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/traces", json={"agent_name": "a", "input": "x"}
                  ).status_code == 401
    res = c.get("/metrics")
    assert res.status_code == 401
    assert res.headers["www-authenticate"] == "Bearer"
    assert KEY not in res.text  # never echo the configured key


def test_correct_key_via_both_headers():
    c = client()
    assert c.get("/traces", headers={"X-API-Key": KEY}).status_code == 200
    assert c.get("/traces", headers={"Authorization": f"Bearer {KEY}"}
                 ).status_code == 200
    created = c.post("/traces", json={"agent_name": "a", "input": "x"},
                     headers={"X-API-Key": KEY})
    assert created.status_code == 201


def test_health_and_dashboard_stay_public():
    c = client()
    health = c.get("/health")
    assert health.status_code == 200
    assert health.json()["auth"] == "api-key"
    assert c.get("/").status_code == 200


def test_resolve_api_key_env_wins_and_empty_disables(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("REPLAYLENS_API_KEY=from-file\n")
    assert resolve_api_key({}, env_file) == "from-file"
    assert resolve_api_key({"REPLAYLENS_API_KEY": "from-env"},
                           env_file) == "from-env"
    assert resolve_api_key({"REPLAYLENS_API_KEY": ""}, env_file) is None
    assert resolve_api_key({}, tmp_path / "missing") is None
