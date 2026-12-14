"""Optional webhook alerts when judging flags a trace.

Recording and judging a failure is only useful if someone hears about it.
When ``REPLAYLENS_ALERT_WEBHOOK_URL`` is set (environment or gitignored
``.env``; the real environment wins), every judging run that leaves a trace
flagged POSTs one JSON event to that URL -- Slack/Discord-style incoming
webhooks, a PagerDuty/Opsgenie bridge, or any small receiver script can
consume it. Unset (the local default) means no alerts and no network calls.

Honest scope: best-effort, synchronous delivery with a short timeout
(default 5s, ``REPLAYLENS_ALERT_TIMEOUT_SECONDS``, max 30). A webhook that
is down, slow, or returns non-2xx is logged and swallowed -- alerting must
never break judging or lose the verdict, which is already persisted before
the alert fires. There is no retry queue and no deduplication: re-judging a
flagged trace (or batch-judging a backlog) sends one event per flagged
judging run, so point this at a receiver that tolerates repeats.

The payload carries the flagged claims (already secret/PII-redacted at
ingestion when redaction is on). If redaction is off, claims go verbatim --
only send alerts to an endpoint you trust. ``GET /health`` reports
``alerts: webhook|disabled`` and never the URL, which often embeds a token.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional
from urllib.parse import urlparse

from .llm_judge import load_env_file
from .models import Trace

logger = logging.getLogger(__name__)

# transport(url, payload_dict, timeout_seconds) -> HTTP status code.
# Injectable so tests never touch the network.
Transport = Callable[[str, dict, float], int]


@dataclass(frozen=True)
class AlertConfig:
    url: str
    timeout_seconds: float = 5.0


def _validate_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            "REPLAYLENS_ALERT_WEBHOOK_URL must be an http(s) URL with a "
            f"host, got {url!r}"
        )
    return url


def resolve_alert_config(
    environ: Optional[Mapping[str, str]] = None,
    env_file: str | Path = ".env",
) -> Optional[AlertConfig]:
    """Alert config from env/.env, or None when alerts are disabled.

    An invalid URL or timeout fails fast naming the variable, rather than
    silently never alerting because of a typo.
    """
    merged = load_env_file(
        env_file, os.environ if environ is None else environ)
    url = (merged.get("REPLAYLENS_ALERT_WEBHOOK_URL") or "").strip()
    if not url:
        return None
    _validate_url(url)
    raw_timeout = (
        merged.get("REPLAYLENS_ALERT_TIMEOUT_SECONDS") or "").strip()
    timeout = 5.0
    if raw_timeout:
        try:
            timeout = float(raw_timeout)
        except ValueError:
            raise ValueError(
                "REPLAYLENS_ALERT_TIMEOUT_SECONDS must be a number of "
                f"seconds, got {raw_timeout!r}"
            ) from None
        if not 0 < timeout <= 30:
            raise ValueError(
                "REPLAYLENS_ALERT_TIMEOUT_SECONDS must be > 0 and <= 30, "
                f"got {timeout}"
            )
    return AlertConfig(url=url, timeout_seconds=timeout)


def build_alert_payload(trace: Trace) -> Optional[dict]:
    """The ``trace_flagged`` event for a judged trace, or None if it passed."""
    flagged_steps = [
        s for s in trace.steps
        if s.judge_result and s.judge_result.passed is False
    ]
    if not flagged_steps:
        return None
    claims = [
        {
            "step_id": step.id,
            "claim": flag.claim,
            "kind": flag.kind,
            "reason": flag.reason,
        }
        for step in flagged_steps
        for flag in step.judge_result.flagged_claims
    ]
    return {
        "event": "trace_flagged",
        "event_version": 1,
        "service": "replaylens-ai",
        "trace_id": trace.id,
        "agent_name": trace.agent_name,
        "status": trace.status,
        "trace_created_at": trace.created_at.isoformat(),
        "judge": flagged_steps[0].judge_result.judge,
        "flagged_steps": len(flagged_steps),
        "flagged_claims": claims,
        "flagged_claim_count": len(claims),
    }


def _urllib_transport(url: str, payload: dict, timeout: float) -> int:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def send_flagged_alert(
    config: Optional[AlertConfig],
    trace: Trace,
    transport: Optional[Transport] = None,
) -> bool:
    """POST the flagged event if configured; True only on a 2xx delivery.

    Never raises: judging already succeeded and persisted, so a broken
    webhook is a log line, not a failed request. The URL is never logged
    (webhook URLs commonly embed a secret token).
    """
    if config is None:
        return False
    payload = build_alert_payload(trace)
    if payload is None:
        return False
    try:
        status = (transport or _urllib_transport)(
            config.url, payload, config.timeout_seconds)
    except Exception as exc:  # noqa: BLE001 - alerting must not break judging
        logger.warning(
            "ReplayLens alert webhook delivery failed for trace %s: %s",
            trace.id, type(exc).__name__)
        return False
    if not 200 <= status < 300:
        logger.warning(
            "ReplayLens alert webhook returned HTTP %s for trace %s",
            status, trace.id)
        return False
    return True
