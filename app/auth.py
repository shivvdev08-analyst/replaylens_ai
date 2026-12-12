"""Optional API-key authentication.

Auth is OFF by default so local development is unchanged. Set
``REPLAYLENS_API_KEY`` (process environment, or a gitignored ``.env``;
the real environment wins) to require that key on every API route.
Clients send it as ``X-API-Key: <key>`` or ``Authorization: Bearer
<key>``. ``GET /health``, the static dashboard, and the API docs stay
public so health checks and first-load work; they expose no trace data
(the dashboard's own API calls still need the key). Comparison is
constant-time. This is a single shared key for a single-operator
deployment -- not user accounts, roles, or multi-tenancy.
"""
from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Mapping, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from .llm_judge import load_env_file

PUBLIC_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json"}


def resolve_api_key(environ: Optional[Mapping[str, str]] = None,
                    env_file: str | Path = ".env") -> Optional[str]:
    """Return the configured API key, or None when auth is disabled.

    An empty value disables auth, which is also how tests pin it off
    even if a developer's ``.env`` sets a key (environment wins).
    """
    merged = load_env_file(env_file, os.environ if environ is None else environ)
    key = (merged.get("REPLAYLENS_API_KEY") or "").strip()
    return key or None


def _presented_key(request: Request) -> Optional[str]:
    header = request.headers.get("x-api-key")
    if header:
        return header.strip()
    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    return None


class ApiKeyMiddleware(BaseHTTPMiddleware):
    """Require the configured API key on non-public routes."""

    def __init__(self, app, api_key: str):
        super().__init__(app)
        self._api_key = api_key

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if (request.method == "OPTIONS" or path in PUBLIC_PATHS
                or path.startswith("/static/")):
            return await call_next(request)
        presented = _presented_key(request)
        if presented is None or not hmac.compare_digest(
                presented, self._api_key):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid API key. Send it "
                                   "as X-API-Key or Authorization: Bearer."},
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)
