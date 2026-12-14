"""Secret/PII redaction applied before anything is stored.

An observability tool records prompts, tool calls, retrieved documents and
model outputs verbatim -- exactly the text most likely to contain an API
key a user pasted into a prompt, an email address, or a card number in a
retrieved chunk. Storing that verbatim turns the trace database into a
second copy of every secret the agent ever saw, and trace export then
ships it around in bug reports.

So ingestion redacts first: trace input, step content/evidence, imported
traces, and regression candidates are scrubbed before they reach the
store. Each match is replaced with a typed placeholder such as
``[redacted:api_key]`` (lowercase on purpose: a capitalised placeholder
would look like a proper noun to the judge's invented-entity heuristic).
The placeholder keeps the *shape* of the run readable -- you can still see
that a key was passed -- without keeping the value.

Honest scope: this is pattern matching, not a DLP product. It catches
well-known key formats, ``label = value`` assignments, bearer tokens, JWTs,
URL credentials, emails, Luhn-valid card numbers, and international-format
phone numbers. It will miss a secret with no recognisable shape, and a
determined false positive is possible. It is a safety net, not a guarantee
that stored traces are secret-free.

On by default. Set ``REPLAYLENS_REDACTION=off`` (environment or gitignored
``.env``; the real environment wins) to store text verbatim, e.g. for a
fully local demo. ``GET /health`` reports the active mode.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping, Optional

from .llm_judge import load_env_file

# Ordered: most specific first, so a known key format is labelled api_key
# rather than being swallowed by a generic assignment pattern, and a
# bearer token is not half-eaten by the JWT pattern.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # PEM private key blocks (whole block, including the base64 body).
    ("private_key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        re.DOTALL)),
    # Authorization: Bearer <token> -- keep the scheme, drop the token.
    ("bearer_token", re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{8,}")),
    # Credentials embedded in a URL: https://user:password@host
    ("url_password", re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^\s/:@]+:)[^\s/@]+(@)")),
    # Well-known provider key formats.
    ("api_key", re.compile(
        r"\b(?:"
        r"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{16,}"          # OpenAI / Anthropic
        r"|gsk_[A-Za-z0-9]{16,}"                          # Groq
        r"|gh[pousr]_[A-Za-z0-9]{20,}"                    # GitHub tokens
        r"|github_pat_[A-Za-z0-9_]{20,}"
        r"|AKIA[0-9A-Z]{16}"                              # AWS access key id
        r"|xox[baprs]-[A-Za-z0-9\-]{10,}"                 # Slack
        r"|AIza[A-Za-z0-9_\-]{20,}"                       # Google API key
        r")\b")),
    # JWTs: three base64url segments, header always starts eyJ.
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{4,}\b")),
    # label = value / label: value assignments for secret-ish labels.
    # The label stays (it explains the run); only the value goes.
    ("secret_assignment", re.compile(
        r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|secret)"
        r"(\s*[:=]\s*[\"']?)[^\s\"',}\]]+")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    # International phone: +<country> then grouped digits. The leading +
    # and grouping keep plain quantities ("30 days", order ids) untouched.
    ("phone", re.compile(r"\+\d{1,3}[\s\-]?(?:\(?\d{2,5}\)?[\s\-]?){2,4}\d{2,5}\b")),
]

# Card numbers are checked separately: 13-19 digits (optionally grouped by
# spaces/dashes) that also pass the Luhn checksum, so order numbers and
# timestamps that merely look long are left alone. The leading digit is
# restricted to card-network ranges (2-6: Mastercard 2/5, Amex/JCB 3,
# Visa 4, Discover/RuPay 6) -- a Luhn-valid tracking number starting
# with 9 is not a card.
_CARD_CANDIDATE = re.compile(r"\b[2-6](?:[ \-]?\d){12,18}\b")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def _placeholder(kind: str) -> str:
    return f"[redacted:{kind}]"


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Return (scrubbed text, {kind: count}) for one string."""
    counts: dict[str, int] = {}

    def _count(kind: str) -> None:
        counts[kind] = counts.get(kind, 0) + 1

    for kind, pattern in _PATTERNS:
        def _sub(match: re.Match[str], kind: str = kind) -> str:
            _count(kind)
            if kind == "bearer_token":
                return match.group(1) + _placeholder(kind)
            if kind == "url_password":
                return match.group(1) + _placeholder(kind) + match.group(2)
            if kind == "secret_assignment":
                return match.group(1) + match.group(2) + _placeholder(kind)
            return _placeholder(kind)

        text = pattern.sub(_sub, text)

    def _card_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            _count("card_number")
            return _placeholder("card_number")
        return match.group(0)

    text = _CARD_CANDIDATE.sub(_card_sub, text)
    return text, counts


def redact_many(texts: list[str]) -> list[str]:
    return [redact_text(t)[0] for t in texts]


def resolve_redaction(environ: Optional[Mapping[str, str]] = None,
                      env_file: str | Path = ".env") -> bool:
    """True unless REPLAYLENS_REDACTION is explicitly off/false/0/no.

    An unrecognised value fails fast naming the variable, rather than
    silently storing secrets because of a typo like ``of``.
    """
    merged = load_env_file(
        env_file, os.environ if environ is None else environ)
    value = (merged.get("REPLAYLENS_REDACTION") or "").strip().lower()
    if value in ("", "on", "true", "1", "yes"):
        return True
    if value in ("off", "false", "0", "no"):
        return False
    raise ValueError(
        f"REPLAYLENS_REDACTION={value!r} is not recognised; "
        "use 'on' (default) or 'off'"
    )
