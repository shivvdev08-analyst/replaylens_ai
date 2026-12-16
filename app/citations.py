"""Citation-integrity audit: references that point at nothing.

A RAG answer that cites ``[1]`` looks trustworthy. Two things can make
that trust fake, and neither is a claim about the world, so the judge
(which checks claim content against evidence) is the wrong tool:

- ``dangling_citation`` -- the marker names a chunk that was never
  retrieved (``[3]`` when only one evidence chunk is attached, or
  ``[0]``). Before this audit the rule judge misnamed it
  ``unsupported_number`` -- and false-flagged even a *valid* ``[1]``
  the same way, because the marker's digit is not a claim number.
  The judge now strips citation markers before checking claims
  (``strip_citations``, rule-based-v6); this audit owns whether the
  markers themselves resolve.
- ``citation_without_evidence`` -- markers present but no evidence
  chunks attached at all: the citation decorates an ungrounded answer.
- ``unsupported_url`` -- a URL in the answer that appears nowhere in
  the evidence, the trace input, or prompt steps. It may be a real
  page the model memorised, but nothing retrieved supports sending
  the user there, and invented URLs are a classic hallucination shape
  that groundedness cannot see (a grounded sentence plus an invented
  link passed judging cleanly before this audit).

Markers recognised: ``[n]``, ``[n, m]``, ``[Source n]``, ``(Source n)``
with 1-3 digit numbers. Array indexing (``items[1]``) and 4-digit
years (``[2024]``) are not citations. A URL counts as supported when
its normalised form appears in the searched text, or when it is a
bare host root whose host appears there (a deep path on a known host
still needs the path itself in evidence).

Honest scope: this checks that references resolve, not that the cited
chunk actually supports the sentence it hangs off -- that remains the
judge's overlap check over the union of chunks. Citation styles
outside the recognised markers (footnotes, author-year) are invisible.
The issue rate is null when no output steps were recorded.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

from .models import StepType

_PREVIEW_CHARS = 160
CITATION_KINDS = ("dangling_citation", "citation_without_evidence",
                  "unsupported_url")

# Not preceded by a word char / ] / ) so items[1] and f(x)[0] stay code.
_MARKER_RE = re.compile(
    r"(?<![\w\])])\[\s*(?:source\s+)?(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\]"
    r"|\(\s*source\s+(\d{1,3})\s*\)",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)


def citation_numbers(content: str) -> list[int]:
    """Citation marker numbers in order, duplicates kept."""
    numbers: list[int] = []
    for match in _MARKER_RE.finditer(content or ""):
        group = match.group(1) or match.group(2)
        numbers.extend(int(n) for n in group.split(","))
    return numbers


def strip_citations(content: str) -> str:
    """Remove citation markers so claim checks see only the claim."""
    return _MARKER_RE.sub("", content or "")


def _normalise_url(url: str) -> str:
    url = url.rstrip(".,;:!?")
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{host}{path}{query}"


def _urls(content: str) -> list[str]:
    return [m.group(0).rstrip(".,;:!?")
            for m in _URL_RE.finditer(content or "")]


def _preview(text: str) -> str:
    text = " ".join((text or "").split())
    return text[:_PREVIEW_CHARS].rstrip() + "…" \
        if len(text) > _PREVIEW_CHARS else text


def citations(traces, *, agent_name: str | None = None,
              tag: str | None = None, limit: int = 10) -> dict:
    """Audit output-step citations and URLs against attached evidence."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_citations = 0
    citations_total = 0
    citations_valid = 0
    urls_total = 0
    urls_supported = 0
    by_kind = {kind: 0 for kind in CITATION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_issues": 0, "issues": 0,
        })
        # A URL the user or prompt supplied is legitimate to repeat.
        supplied = " ".join(
            [trace.input or ""]
            + [s.content or "" for s in trace.steps
               if s.type == StepType.prompt])
        for step in trace.steps:
            if step.type != StepType.output:
                continue
            steps_checked += 1
            agent["steps_checked"] += 1
            chunks = len(step.evidence_chunks)
            numbers = citation_numbers(step.content)
            urls = _urls(step.content)
            if numbers:
                steps_with_citations += 1
            citations_total += len(numbers)
            urls_total += len(urls)

            found: list[dict] = []
            for number in numbers:
                if chunks == 0:
                    found.append({
                        "kind": "citation_without_evidence",
                        "detail": f"[{number}] cited with no evidence "
                                  "chunks attached"})
                elif number < 1 or number > chunks:
                    found.append({
                        "kind": "dangling_citation",
                        "detail": f"[{number}] cited but only {chunks} "
                                  "evidence chunk(s) attached"})
                else:
                    citations_valid += 1

            haystack = " ".join(step.evidence_chunks + [supplied])
            normalised_haystack = " ".join(
                _normalise_url(u) for u in _urls(haystack))
            hosts = {_normalise_url(u).split("/")[0]
                     for u in _urls(haystack)}
            # Bare host mentions in evidence ("see example.com") also
            # support a root URL for that host.
            hosts |= {h[4:] if h.startswith("www.") else h
                      for h in re.findall(
                          r"\b(?:www\.)?[a-z0-9-]+\.[a-z]{2,}\b",
                          haystack.lower())}
            for url in urls:
                normalised = _normalise_url(url)
                is_root = "/" not in normalised and "?" not in normalised
                if normalised in normalised_haystack or (
                        is_root and normalised in hosts):
                    urls_supported += 1
                else:
                    found.append({
                        "kind": "unsupported_url",
                        "detail": f"{url} not found in evidence, input, "
                                  "or prompt steps"})

            if found:
                agent["steps_with_issues"] += 1
                agent["issues"] += len(found)
                traces_affected.add(trace.id)
                for item in found:
                    by_kind[item["kind"]] += 1
                worst.append({
                    "trace_id": trace.id, "step_id": step.id,
                    "agent_name": trace.agent_name,
                    "input_preview": _preview(trace.input),
                    "output_preview": _preview(step.content),
                    "evidence_chunks": chunks,
                    "citations": numbers,
                    "issue_count": len(found),
                    "kinds": sorted({f["kind"] for f in found}),
                    # Passed judging with a fake reference is the point.
                    "judge_passed": (step.judge_result.passed
                                     if step.judge_result else None),
                    "examples": found,
                })

    steps_with_issues = sum(a["steps_with_issues"]
                            for a in per_agent.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["steps_checked"]
        by_agent.append({**agent, "issue_rate": (
            round(agent["steps_with_issues"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (a["issue_rate"] is None,
                                 -(a["issue_rate"] or 0),
                                 -a["issues"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["issue_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif steps_with_issues:
        verdict = "issues_found"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_issues": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_citations": steps_with_citations,
        "citations_total": citations_total,
        "citations_valid": citations_valid,
        "urls_total": urls_total,
        "urls_supported": urls_supported,
        "steps_with_issues": steps_with_issues,
        "issue_rate": (round(steps_with_issues / steps_checked, 3)
                       if steps_checked else None),
        "total_issues": sum(by_kind.values()),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Citation markers ([n], [n, m], [Source n], (Source n)) are "
            "checked against the number of evidence chunks attached to "
            "the output step; URLs must appear in evidence, input, or "
            "prompt steps (a bare host root needs only its host there, "
            "a deep path needs the path). The judge strips markers "
            "before claim checks, so a dangling citation can pass "
            "judging -- judge_passed=true on a worst step is exactly "
            "that case. This verifies references resolve, not that the "
            "cited chunk supports its sentence. Rate is null when no "
            "output steps were recorded."),
    }
