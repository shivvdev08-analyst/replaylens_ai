"""KL-divergence audit: grounded numbers, wrong divergence maths.

The judge checks whether an answer's numbers appear in the
evidence. It never takes a logarithm or a ratio. So with
p = [0.5, 0.5] and q = [0.9, 0.1], "the KL divergence is
0.5 bits" passes judging whenever those numbers are grounded
-- even though D_KL(p || q) = sum(p * log2(p / q)) is about
0.737 bits. KL divergence is the number an AI answer quotes
for "how far the model drifted from the truth", and the
classic errors are treating it as symmetric (D(p||q) is not
D(q||p) -- here the reverse is about 0.531 bits), quoting a
negative value (Gibbs' inequality: it is never below 0, and
0 only when p = q), and stating a finite value when q
assigns probability 0 to an outcome p says can happen (the
divergence is infinite, not large).

This audit extracts stated claims from output steps and
recomputes them from the first two bracketed distributions
stated in the same sentence (p first, then q; a claim that
says "reverse KL" is checked as D_KL(q || p)):

- ``wrong_kl_divergence`` -- D_KL(p || q) = sum(p log(p/q));
  bits by default (log base 2), nats when the claim says
  nats. Zero-probability p outcomes contribute 0. When the
  claimed value is exactly the reverse divergence, the
  detail says so: KL is not symmetric.
- ``invalid_distribution`` -- a negative probability, one
  above 1, or probabilities that do not sum to 1 (a sum
  within 0.01 is read as rounding and normalised).
- ``infinite_kl_divergence`` -- q assigns probability 0 to
  an outcome p says can happen.
- ``dimension_mismatch`` -- distributions with different
  numbers of outcomes.
- ``impossible_value`` -- negative KL divergence.

Percent distributions ([50%, 50%]) are read. Rounding to the
decimal places stated is honoured; an explicitly approximate
claim ("about 0.74 bits") gets a 5% tolerance. Correct claims
are counted too, so the error rate has a denominator: an
agent that never states a checkable claim has none checked,
not a perfect score (``kl_error_rate`` is null then).

Honest scope: only explicit forms ("KL divergence",
"relative entropy", "D_KL") stating both bracketed
distributions and the claimed value in one sentence are
recomputed (distributions inside the claim phrase itself,
"KL divergence between [..] and [..] is ..", are not).
Conditional KL and spelled-out numbers are not parsed
(Jensen-Shannon has its own audit).
"""
from __future__ import annotations

import math
import re

from .entropy import (
    _distributions, _fmt, _fmt_dist, _matches, _preview,
    _validate)
from .models import StepType

KL_KINDS = (
    "wrong_kl_divergence", "invalid_distribution",
    "infinite_kl_divergence", "dimension_mismatch",
    "impossible_value")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"

_CLAIM_RE = re.compile(
    r"(?P<reverse>reverse\s+)?"
    r"(?:\bkl\s+divergence\b|\brelative\s+entropy\b|"
    r"\bd_?kl\b\s*(?:\([^)]*\))?)"
    r"[^0-9.\-\[]*?"
    r"(?:=|is|equals?|of|:)?\s*"
    rf"(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})\s*"
    r"(?P<unit>bits?|nats?)?",
    re.IGNORECASE)


def _kl(p: list[float], q: list[float], base: float) -> float:
    return sum(pi * math.log(pi / qi, base)
               for pi, qi in zip(p, q) if pi > 0)


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    distributions = _distributions(sentence)
    results: list[dict] = []
    for match in _CLAIM_RE.finditer(sentence):
        raw = match.group("claimed")
        approx = bool(match.group("approx"))
        claimed = float(raw.replace(",", ""))
        unit = (match.group("unit") or "bits").lower()
        in_nats = unit.startswith("nat")
        base = math.e if in_nats else 2.0
        unit_label = "nats" if in_nats else "bits"
        reverse = bool(match.group("reverse"))
        label = ("Reverse KL divergence" if reverse
                 else "KL divergence")

        if claimed < 0:
            results.append({
                "kind": "impossible_value", "claim": claim,
                "detail": f"{label} is never negative "
                          f"(Gibbs' inequality; 0 only when "
                          f"the distributions are identical); "
                          f"{_fmt(claimed)} {unit_label} is "
                          f"impossible"})
            continue
        if len(distributions) < 2:
            continue
        first, second = distributions[0], distributions[1]
        if len(first) != len(second):
            results.append({
                "kind": "dimension_mismatch", "claim": claim,
                "detail": f"KL divergence needs the same "
                          f"outcomes on both sides, but "
                          f"{_fmt_dist(first)} has "
                          f"{len(first)} and "
                          f"{_fmt_dist(second)} has "
                          f"{len(second)}"})
            continue
        p, problem = _validate(first)
        if problem:
            results.append({
                "kind": "invalid_distribution", "claim": claim,
                "detail": f"{label} cannot be computed: "
                          f"{problem}"})
            continue
        q, problem = _validate(second)
        if problem:
            results.append({
                "kind": "invalid_distribution", "claim": claim,
                "detail": f"{label} cannot be computed: "
                          f"{problem}"})
            continue
        if reverse:
            p, q = q, p
            first, second = second, first
        if any(pi > 0 and qi == 0 for pi, qi in zip(p, q)):
            results.append({
                "kind": "infinite_kl_divergence",
                "claim": claim,
                "detail": f"{label} is infinite, not "
                          f"{_fmt(claimed)} {unit_label}: "
                          f"q = {_fmt_dist(second)} assigns "
                          f"probability 0 to an outcome that "
                          f"p = {_fmt_dist(first)} says can "
                          f"happen"})
            continue

        expected = _kl(p, q, base)
        if _matches(raw, claimed, expected, approx):
            results.append({"kind": None, "claim": claim})
            continue
        detail = (
            f"{label} D_KL(p || q) = sum(p log(p/q)) for "
            f"p = {_fmt_dist(first)}, q = "
            f"{_fmt_dist(second)} is {_fmt(expected)} "
            f"{unit_label}, not {_fmt(claimed)} {unit_label}")
        # The symmetry trap: claimed value is the reverse.
        if not any(qi > 0 and pi == 0
                   for pi, qi in zip(p, q)):
            reverse_value = _kl(q, p, base)
            # Stricter than rounding tolerance: 0.5 must not
            # be called the reverse value 0.531.
            if abs(claimed - reverse_value) <= 0.01:
                detail += (
                    f" -- {_fmt(claimed)} {unit_label} is "
                    f"D_KL(q || p); KL divergence is not "
                    f"symmetric, direction matters")
        if claimed == 0:
            detail += (
                " -- KL divergence is 0 only when p and q "
                "are identical")
        results.append({
            "kind": "wrong_kl_divergence", "claim": claim,
            "detail": detail})
    return results


def extract_kl(content: str) -> list[dict]:
    """Stated KL-divergence claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step KL issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_kl(step.content)
        results.append({
            "step": step,
            "kl_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def kl_divergence(traces, *, agent_name: str | None = None,
                  tag: str | None = None,
                  limit: int = 10) -> dict:
    """Audit output steps for wrong stated KL divergence."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in KL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "kl_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["kl_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["kl_claims_checked"]
                agent["kl_claims_checked"] += result[
                    "kl_claims_checked"]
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
                "kl_claims_checked": result[
                    "kl_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong KL is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["kl_claims_checked"]
        by_agent.append({**agent, "kl_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["kl_error_rate"] is None,
        -(a["kl_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_kl_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_kl_claims": steps_with_claims,
        "kl_claims_checked": claims_checked,
        "kl_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "kl_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated KL-divergence claims in output steps are "
            "recomputed from the two bracketed distributions "
            "stated with them: D_KL(p || q) = sum(p log(p/q)), "
            "so p = [0.5, 0.5], q = [0.9, 0.1] gives about "
            "0.737 bits, not 0.5. KL divergence is not "
            "symmetric (the reverse D_KL(q || p) is about "
            "0.531 bits here), is never negative, is 0 only "
            "when p = q, and is infinite when q assigns "
            "probability 0 to an outcome p says can happen. "
            "The judge checks that numbers appear in "
            "evidence, never takes a logarithm or a ratio, "
            "so wrong KL maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true on a "
            "worst step is exactly that case. Rounding to "
            "the stated decimal places is honoured. Correct "
            "claims are counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
