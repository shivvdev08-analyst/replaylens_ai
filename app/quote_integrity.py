"""Quote-integrity audit: quotation marks promise verbatim words.

The judge checks whether an answer's words overlap the evidence. It
never checks that text inside quotation marks actually appears,
word for word, in a source. So an answer can quote the refund policy
as "customers can request a full refund within 30 days of purchase
with a receipt" when the policy never says "full" -- overlap is high,
every number is grounded, judging passes, and the reader is shown a
fabricated quotation. A quote invented wholesale from the model's
memory has the same shape whenever its vocabulary happens to overlap
the retrieved chunks.

This audit extracts quoted spans from output steps and checks each
one against the sources the run actually recorded: the output step's
evidence chunks, the trace input, and the content/evidence of
non-output steps (prompt, retrieval, tool). A quote is verbatim when
its normalised text (case, punctuation and whitespace folded) appears
in a normalised source. An ellipsis splits a quote into fragments,
each of which must appear verbatim -- legitimate elision stays clean.

- ``altered_quote`` -- not verbatim, but most of its words appear in
  one source chunk: the source was reworded inside quotation marks.
- ``quote_not_in_sources`` -- not verbatim and no single source comes
  close: the quoted words were not in anything the run recorded.

Correct (verbatim) quotes are counted too, so the error rate has a
denominator: an agent that never quotes has no quotes checked, not a
perfect score (``quote_error_rate`` is null then).

Honest scope: only double-quoted spans (straight or curly) and
Markdown blockquote lines of at least ``min_words`` words (default 4,
so scare quotes and quoted terms are skipped) are checked; single
quotes are not parsed because apostrophes make them ambiguous. A
quote from a source the agent saw but ReplayLens did not record is
reported as not-in-sources -- this is a review queue, not proof of
fabrication. Verbatim means verbatim after normalisation, so
capitalisation and punctuation differences alone do not flag.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
QUOTE_KINDS = ("altered_quote", "quote_not_in_sources")
# Share of a quote's distinct words that must appear in one source
# chunk for a non-verbatim quote to count as altered rather than
# absent. High enough that a quote merely on the same topic (a few
# shared domain words) is not called an alteration.
_ALTERED_CONTAINMENT = 0.6

_DOUBLE_QUOTED_RE = re.compile(r'"([^"\n]{1,2000})"|“([^”\n]{1,2000})”')
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?(.+)$", re.MULTILINE)
_ELLIPSIS_RE = re.compile(r"\.\.\.|…|\[\.\.\.\]")
_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _normalise(text: str) -> str:
    """Fold case/punctuation/whitespace so verbatim means same words."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    return " ".join(_WORD_RE.findall(text))


def extract_quotes(content: str, min_words: int = 4) -> list[str]:
    """Quoted spans worth checking: double-quoted or blockquoted."""
    quotes = []
    for match in _DOUBLE_QUOTED_RE.finditer(content):
        text = (match.group(1) or match.group(2) or "").strip()
        if len(_WORD_RE.findall(text.lower())) >= min_words:
            quotes.append(text)
    for match in _BLOCKQUOTE_RE.finditer(content):
        text = match.group(1).strip().strip('"“”').strip()
        if len(_WORD_RE.findall(text.lower())) >= min_words:
            quotes.append(text)
    return quotes


def _check_quote(quote: str, sources: list[str]) -> dict | None:
    """None when verbatim in a source, else the issue found."""
    fragments = [f for f in (_normalise(part)
                             for part in _ELLIPSIS_RE.split(quote)) if f]
    if not fragments:
        return None
    normalised_sources = [_normalise(s) for s in sources if s.strip()]
    # Each fragment must appear verbatim in some source; fragments of
    # one elided quote may come from different chunks of one document.
    if all(any(fragment in source for source in normalised_sources)
           for fragment in fragments):
        return None

    quote_words = set(_normalise(quote).split())
    best_overlap = 0.0
    closest = ""
    for raw, source in zip(
            [s for s in sources if s.strip()], normalised_sources):
        if not quote_words:
            break
        overlap = len(quote_words & set(source.split())) / len(quote_words)
        if overlap > best_overlap:
            best_overlap = overlap
            closest = raw
    if best_overlap >= _ALTERED_CONTAINMENT:
        kind = "altered_quote"
        detail = ("quoted words do not appear verbatim in any recorded "
                  "source, but most of them appear in one source -- "
                  "the source was reworded inside quotation marks")
    else:
        kind = "quote_not_in_sources"
        detail = ("quoted words do not appear in any source this run "
                  "recorded (evidence, input, prompt/retrieval/tool "
                  "steps)")
    return {
        "kind": kind,
        "quote": _preview(quote),
        "best_source_word_overlap": round(best_overlap, 3),
        "closest_source_preview": _preview(closest) if closest else None,
        "detail": detail,
    }


def scan_trace(trace, min_words: int = 4) -> list[dict]:
    """Per-output-step quote issues for one trace (for tests/reuse)."""
    shared_sources = [trace.input]
    for step in trace.steps:
        if step.type != StepType.output:
            shared_sources.append(step.content)
            shared_sources.extend(step.evidence_chunks)
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        quotes = extract_quotes(step.content, min_words)
        sources = shared_sources + list(step.evidence_chunks)
        issues = [issue for quote in quotes
                  if (issue := _check_quote(quote, sources)) is not None]
        results.append({"step": step, "quotes_checked": len(quotes),
                        "issues": issues})
    return results


def quote_integrity(traces, *, agent_name: str | None = None,
                    tag: str | None = None, min_words: int = 4,
                    limit: int = 10) -> dict:
    """Audit output steps for quotes that are not verbatim in sources."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_quotes = 0
    quotes_checked = 0
    by_kind = {kind: 0 for kind in QUOTE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "quotes_checked": 0, "errors": 0,
        })
        for result in scan_trace(trace, min_words):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["quotes_checked"]:
                steps_with_quotes += 1
                quotes_checked += result["quotes_checked"]
                agent["quotes_checked"] += result["quotes_checked"]
            if not result["issues"]:
                continue
            agent["steps_with_errors"] += 1
            agent["errors"] += len(result["issues"])
            traces_affected.add(trace.id)
            for issue in result["issues"]:
                by_kind[issue["kind"]] += 1
            worst.append({
                "trace_id": trace.id, "step_id": step.id,
                "agent_name": trace.agent_name,
                "input_preview": _preview(trace.input),
                "output_preview": _preview(step.content),
                "evidence_chunks": len(step.evidence_chunks),
                "quotes_checked": result["quotes_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a fabricated quote is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"],
            })

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["quotes_checked"]
        by_agent.append({**agent, "quote_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["quote_error_rate"] is None,
                                 -(a["quote_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif quotes_checked == 0:
        verdict = "no_quotes"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "min_words": min_words,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_quotes": steps_with_quotes,
        "quotes_checked": quotes_checked,
        "quotes_verbatim": quotes_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "quote_error_rate": (round(total_errors / quotes_checked, 3)
                             if quotes_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Double-quoted spans and blockquote lines of at least "
            f"{min_words} words in output steps are checked verbatim "
            "(case, punctuation and whitespace folded; an ellipsis "
            "splits a quote into fragments that must each appear) "
            "against the sources the run recorded: evidence chunks, "
            "trace input, and prompt/retrieval/tool step text. The "
            "judge checks word overlap, not verbatim quotation, so "
            "an altered quote passes judging whenever its words "
            "overlap the evidence -- judge_passed=true on a worst "
            "step is exactly that case. Verbatim quotes are counted, "
            "so the rate is null -- not zero -- when no quote was "
            "stated. A quote from a source ReplayLens did not record "
            "is reported as not-in-sources: a review queue, not "
            "proof of fabrication."),
    }
