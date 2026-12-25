"""Cohen's kappa audit: agreement is not kappa.

When an LLM judge is validated against human labels, the
headline number is Cohen's kappa -- agreement corrected for
the agreement two raters would reach by chance. Its classic
reporting error is quoting the raw observed agreement as
kappa: "both pass 40, judge only 10, human only 5, both
fail 45, so Cohen's kappa is 0.85" passes judging whenever
0.85 is grounded, even though 0.85 is only the observed
agreement po; with chance agreement pe = 0.5 the kappa is
(0.85 - 0.5) / (1 - 0.5) = 0.7. The mirror errors are the
unnormalized difference po - pe (0.35), quoting pe itself,
and a kappa above 1, which no agreement table can produce.

This audit extracts stated claims from output steps and
recomputes them from the agreement table stated in the
same sentence (only sentences in a kappa context, so
unrelated numbers are not flagged):

- ``wrong_kappa`` -- (po - pe) / (1 - pe), in [-1, 1].
  Raw observed agreement, chance agreement and the
  unnormalized difference named as traps.
- ``wrong_observed_agreement`` -- (both pass + both fail)
  / N, the diagonal share of the table.
- ``wrong_expected_agreement`` -- chance agreement from
  the raters' marginals: P(judge pass)P(human pass) +
  P(judge fail)P(human fail).
- ``invalid_configuration`` -- a negative cell count, an
  empty table, or pe = 1 (both raters used one label for
  everything), where kappa is undefined, not 1.

A sentence that states po and pe directly (no table) still
has its kappa checked against them. Correct claims are
counted too, so the error rate has a denominator
(``kappa_error_rate`` is null when none was stated).
Honest scope: two raters, two labels (pass/fail); weighted
kappa, Fleiss' kappa for more raters, and multi-class
tables are not parsed. "About" widens tolerance to 5%;
otherwise tolerance is half a unit of the last decimal
shown. Percentages are accepted for po/pe/kappa.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

KAPPA_KINDS = (
    "wrong_kappa",
    "wrong_observed_agreement",
    "wrong_expected_agreement",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(r"\bkappa\b", re.IGNORECASE)
# Agreement table cells, in the order a = both pass,
# b = judge only, c = human only, d = both fail. Rater
# names judge/human, rater 1/2 and A/B are all accepted;
# kappa is symmetric in b and c, so swapping the raters
# changes nothing.
_CELL_PATTERNS = (
    ("a", re.compile(
        r"\bboth\s+(?:pass(?:ed)?|positive|agree\s+pass)\b"
        r"\s*(?:on|in)?\s*(?:is|are|=|:|of)?\s*"
        rf"({_NUM})", re.IGNORECASE)),
    ("b", re.compile(
        r"\b(?:judge|rater\s*(?:1|one)|a)\s+only\b"
        r"\s*(?:pass(?:ed)?)?\s*(?:is|are|=|:|of)?\s*"
        rf"({_NUM})", re.IGNORECASE)),
    ("c", re.compile(
        r"\b(?:human|rater\s*(?:2|two)|b)\s+only\b"
        r"\s*(?:pass(?:ed)?)?\s*(?:is|are|=|:|of)?\s*"
        rf"({_NUM})", re.IGNORECASE)),
    ("d", re.compile(
        r"\bboth\s+(?:fail(?:ed)?|negative|agree\s+fail)\b"
        r"\s*(?:on|in)?\s*(?:is|are|=|:|of)?\s*"
        rf"({_NUM})", re.IGNORECASE)),
)
_CLAIM_RE = re.compile(
    r"\b(cohen'?s\s+kappa|kappa|observed\s+agreement|"
    r"expected\s+agreement|chance\s+agreement|po|pe)\b"
    r"\s*(?:is|are|=|:|of)?\s*" + _APPROX
    + rf"({_NUM})\s*(%?)",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _table(sentence):
    """(a, b, c, d) if all four cells are stated."""
    cells = {}
    for name, pattern in _CELL_PATTERNS:
        match = pattern.search(sentence)
        if match is None:
            return None
        cells[name] = _num(match.group(1))
    return cells["a"], cells["b"], cells["c"], cells["d"]


def _values(a, b, c, d):
    """(po, pe, kappa); kappa None when pe == 1."""
    n = a + b + c + d
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else None
    return po, pe, kappa


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _verdict(kind, label, raw, percent, claim, approx,
             expected, workings, traps):
    claimed = _num(raw) / (100.0 if percent else 1.0)
    tolerance = _tolerance(raw, 0.01 if percent else 1.0,
                           expected, approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance, expected, traps)
    return [_issue(kind, claim, detail)]


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    matches = list(_CLAIM_RE.finditer(sentence))
    if not matches:
        return []
    table = _table(sentence)
    stated = {}
    for match in matches:
        label = " ".join(match.group(1).lower().split())
        if label in ("observed agreement", "po"):
            stated["po"] = _num(match.group(2)) / (
                100.0 if match.group(3) == "%" else 1.0)
        elif label in ("expected agreement",
                       "chance agreement", "pe"):
            stated["pe"] = _num(match.group(2)) / (
                100.0 if match.group(3) == "%" else 1.0)

    if table is not None:
        a, b, c, d = table
        if min(table) < 0:
            return [_issue(
                "invalid_configuration", claim,
                "Agreement counts cannot be negative: "
                f"{_fmt(min(table))} is not a count, it is "
                "a sign error")]
        if a + b + c + d == 0:
            return [_issue(
                "invalid_configuration", claim,
                "The agreement table is empty (all four "
                "cells 0), so there is no agreement to "
                "correct and kappa is undefined")]
        po, pe, kappa = _values(a, b, c, d)
        workings = (
            f"both pass {_fmt(a)}, judge only {_fmt(b)}, "
            f"human only {_fmt(c)}, both fail {_fmt(d)}; "
            f"po = {_fmt(po)}, pe = {_fmt(pe)} from the "
            "raters' marginals")
    elif "po" in stated and "pe" in stated:
        po, pe = stated["po"], stated["pe"]
        if not (0 <= po <= 1 and 0 <= pe <= 1):
            return [_issue(
                "invalid_configuration", claim,
                "Observed and expected agreement are "
                f"shares in [0, 1], not po = {_fmt(po)} "
                f"and pe = {_fmt(pe)}")]
        kappa = (po - pe) / (1 - pe) if pe < 1 else None
        workings = (f"stated po = {_fmt(po)} and "
                    f"pe = {_fmt(pe)}")
    else:
        return []

    results = []
    for match in matches:
        label = " ".join(match.group(1).lower().split())
        raw, percent = match.group(2), match.group(3) == "%"
        if label in ("observed agreement", "po"):
            if table is None:
                continue  # stated input, nothing to check
            results.extend(_verdict(
                "wrong_observed_agreement",
                "Observed agreement", raw, percent, claim,
                approx, po, workings,
                [(kappa, "Cohen's kappa -- observed "
                   "agreement is the raw diagonal share, "
                   "before the chance correction"),
                 (pe, "the expected (chance) agreement, "
                   "not the agreement actually observed")]))
        elif label in ("expected agreement",
                       "chance agreement", "pe"):
            if table is None:
                continue
            results.extend(_verdict(
                "wrong_expected_agreement",
                "Expected agreement", raw, percent, claim,
                approx, pe, workings,
                [(po, "the observed agreement -- expected "
                   "agreement comes from the raters' "
                   "marginals, the agreement chance alone "
                   "would produce")]))
        else:  # kappa
            if kappa is None:
                claimed = _num(raw) / (
                    100.0 if percent else 1.0)
                results.append(_issue(
                    "invalid_configuration", claim,
                    f"Cohen's kappa is undefined here, not "
                    f"{_fmt(claimed)}: expected agreement "
                    "pe = 1 (both raters used a single "
                    "label), so (po - pe) / (1 - pe) "
                    "divides by zero -- perfect raw "
                    "agreement on one label proves nothing "
                    "about the judge"))
                continue
            results.extend(_verdict(
                "wrong_kappa", "Cohen's kappa", raw, percent,
                claim, approx, kappa,
                f"(po - pe) / (1 - pe) with {workings}",
                [(po, "the raw observed agreement -- kappa "
                   "corrects it for the agreement chance "
                   "alone would produce, so kappa is "
                   "lower whenever pe > 0"),
                 (pe, "the expected (chance) agreement, "
                   "not kappa"),
                 (po - pe, "po - pe without dividing by "
                   "(1 - pe) -- kappa is the share of the "
                   "above-chance headroom actually "
                   "achieved")]))
    return results


def extract_kappa(content: str) -> list[dict]:
    """Stated kappa/agreement claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step kappa issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_kappa(step.content)
        results.append({
            "step": step,
            "kappa_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def kappa(traces, *,
          agent_name: str | None = None,
          tag: str | None = None,
          limit: int = 10) -> dict:
    """Audit output steps for wrong Cohen's kappa maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in KAPPA_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "kappa_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["kappa_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["kappa_claims_checked"] += checked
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
                "kappa_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["kappa_claims_checked"]
        by_agent.append({
            **agent, "kappa_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["kappa_error_rate"] is None,
        -(a["kappa_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_kappa_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_kappa_claims": steps_with_claims,
        "kappa_claims_checked": claims_checked,
        "kappa_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "kappa_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Cohen's kappa, observed agreement and "
            "expected (chance) agreement claims in output "
            "steps are recomputed from the agreement table "
            "stated with them: po is the diagonal share "
            "(both pass + both fail) / N, pe comes from "
            "the raters' marginals, and kappa = "
            "(po - pe) / (1 - pe) -- so both pass 40, "
            "judge only 10, human only 5, both fail 45 "
            "gives po = 0.85, pe = 0.5 and kappa = 0.7; "
            "quoting 0.85 as kappa is the raw agreement "
            "without the chance correction. A stated po "
            "and pe pair also has its kappa checked. Two "
            "raters, two labels only; weighted and Fleiss' "
            "kappa are not parsed, and pe = 1 makes kappa "
            "undefined, not 1. The judge checks that "
            "numbers appear in evidence, never divides, "
            "so wrong kappa maths passes judging whenever "
            "its numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
