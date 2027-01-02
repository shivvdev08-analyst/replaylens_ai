"""The Next.js frontend (localhost:3000) must be allowed to call the API."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app


def test_cors_allows_nextjs_dev_origin():
    client = TestClient(create_app(seed=False))
    res = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert res.status_code == 200
    assert res.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert res.json()["version"] == __version__


def test_cors_preflight_for_judge_post():
    client = TestClient(create_app(seed=False))
    res = client.options(
        "/traces/abc/judge",
        headers={
            "Origin": "http://127.0.0.1:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert res.status_code == 200
    assert res.headers["access-control-allow-origin"] == "http://127.0.0.1:3000"
