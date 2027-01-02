"""Release version has one source of truth: app.__version__.

Before v1.191.0 every test file repeated the version as a literal, so a
bump rewrote 181 test files. Tests now import __version__; the only
places that cannot import Python — frontend/package.json and README.md —
are guarded here so they cannot drift from the backend version.
"""
import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app

ROOT = Path(__file__).resolve().parent.parent


def test_health_and_openapi_report_package_version():
    app = create_app(seed=False)
    assert app.version == __version__
    client = TestClient(app)
    assert client.get("/health").json()["version"] == __version__


def test_frontend_package_version_matches_backend():
    package = json.loads((ROOT / "frontend" / "package.json").read_text())
    assert package["version"] == __version__


def test_readme_status_version_matches_backend():
    readme = (ROOT / "README.md").read_text()
    match = re.search(r"Honest status:\*\* v(\d+\.\d+\.\d+)", readme)
    assert match is not None
    assert match.group(1) == __version__
