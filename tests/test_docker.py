"""Docker / Compose configuration invariants.

These tests pin the deployment contract that cannot be exercised without
a Docker daemon: unprivileged containers, health checks the compose
``depends_on`` condition relies on, persistent SQLite volume, secrets
never copied into an image, and empty-string compose defaults behaving
as "not configured" in the app itself.
"""
from pathlib import Path

from app.auth import resolve_api_key
from app.llm_judge import build_judge

ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_backend_dockerfile_is_unprivileged_with_healthcheck_and_volume():
    dockerfile = _read("Dockerfile")
    assert "FROM python:3.12-slim" in dockerfile
    assert "USER replaylens" in dockerfile
    assert "HEALTHCHECK" in dockerfile and "/health" in dockerfile
    assert "REPLAYLENS_DB_PATH=/data/replaylens.db" in dockerfile
    assert 'VOLUME ["/data"]' in dockerfile
    assert '"uvicorn", "app.main:app", "--host", "0.0.0.0"' in dockerfile
    # PostgreSQL driver ships in the image so DATABASE_URL needs no rebuild.
    assert "requirements-postgres.txt" in dockerfile
    # Secrets / local state must never be copied into the image.
    assert "COPY .env" not in dockerfile
    assert "COPY . " not in dockerfile


def test_frontend_dockerfile_builds_and_runs_unprivileged():
    dockerfile = _read("frontend/Dockerfile")
    assert "npm ci" in dockerfile
    assert "npm run build" in dockerfile
    assert "USER nextjs" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    # Browser-reachable default matching the compose-published backend port.
    assert "ARG NEXT_PUBLIC_API_URL=http://127.0.0.1:8000" in dockerfile


def test_compose_wires_both_services_with_persistence_and_health_gate():
    compose = _read("docker-compose.yml")
    assert "backend:" in compose and "frontend:" in compose
    assert '"8000:8000"' in compose and '"3000:3000"' in compose
    assert "replaylens-data:/data" in compose
    assert "condition: service_healthy" in compose
    # Optional config is passed through, never hard-coded.
    for var in ("REPLAYLENS_API_KEY", "REPLAYLENS_DATABASE_URL",
                "REPLAYLENS_LLM_API_KEY"):
        assert f"{var}: ${{{var}:-}}" in compose


def test_dockerignore_excludes_secrets_and_local_state():
    backend_ignore = _read(".dockerignore")
    for entry in (".env", "*.db", ".venv", "frontend"):
        assert entry in backend_ignore
    frontend_ignore = _read("frontend/.dockerignore")
    for entry in ("node_modules", ".next", ".env*.local"):
        assert entry in frontend_ignore


def test_empty_compose_defaults_mean_not_configured():
    """Compose passes unset optionals as empty strings; the app must treat
    them as disabled auth / rule-based judge, not half-configured."""
    empty = {
        "REPLAYLENS_API_KEY": "",
        "REPLAYLENS_JUDGE": "",
        "REPLAYLENS_LLM_BASE_URL": "",
        "REPLAYLENS_LLM_MODEL": "",
        "REPLAYLENS_LLM_API_KEY": "",
    }
    assert resolve_api_key(empty) is None
    assert build_judge(empty).name == "rule-based-v4"
