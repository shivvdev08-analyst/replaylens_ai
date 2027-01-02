"""ReplayLens AI — black-box recorder for AI agents."""

# Single source of truth for the release version. The FastAPI app and
# /health read it from here, and tests import it instead of repeating a
# literal, so a version bump touches this file plus the two places that
# cannot import Python: frontend/package.json and README.md (guarded by
# tests/test_version.py).
__version__ = "1.192.0"
