"""Jensen-Shannon audit: grounded numbers, wrong divergence.

The judge checks whether an answer's numbers appear in the
evidence. It never averages two distributions or takes a
logarithm. So with p = [0.5, 0.5] and q = [0.9, 0.1], "the
Jensen-Shannon divergence is 0.74 bits" passes judging
whenever those numbers are grounded -- even though 0.74 bits
is roughly the KL divergence D_KL(p || q); the
Jensen-Shannon divergence, JSD = (KL(p||m) + KL(q||m)) / 2
with m the average distribution [0.7, 0.3], is about
0.147 bits. JSD is the symmetric, bounded fix for KL's
asymmetry, and the classic errors are quoting a KL value as
the JSD, quoting the Jensen-Shannon *distance* (the square
root, here about 0.383) as the divergence or the reverse,
and stating a value above the maximum: in bits JSD lies
between 0 and 1 (1 only for disjoint distributions, 0 only
when p = q), in nats between 0 and ln 2. Unlike KL it is
always finite -- q assigning 0 to a possible outcome is
fine, because m never assigns 0 where either side is
positive.

This audit extracts stated claims from output steps and
recomputes them from the first two bracketed distributions
stated in the same sentence:

- ``wrong_js_divergence`` -- JSD(p, q) as above; bits by
  default (log base 2), nats when the claim says nats. When
  the claimed value is a KL divergence in either direction,
  or the JS distance, the detail says so.
- ``wrong_js_distance`` -- sqrt(JSD), the actual metric;
  when the claimed value is the divergence itself, the
  detail says so.
- ``invalid_distribution`` -- a negative probability, one
  above 1, or probabilities that do not sum to 1 (a sum
  within 0.01 is read as rounding and normalised).
- ``dimension_mismatch`` -- distributions with different
  numbers of outcomes.
- ``impossible_value`` -- negative, or above the maximum
  (1 bit / ln 2 nats for the divergence, 1 for the
  distance).

Percent distributions ([50%, 50%]) are read. Rounding to the
decimal places stated is honoured; an explicitly approximate
claim ("about 0.15 bits") gets a 5% tolerance. Correct
claims are counted too, so the error rate has a denominator:
an agent that never states a checkable claim has none
checked, not a perfect score (``js_error_rate`` is null
then).

Honest scope: only explicit forms ("Jensen-Shannon
divergence/distance", "JS divergence/distance", "JSD")
stating both bracketed distributions and the claimed value
in one sentence are recomputed (distributions inside the
claim phrase itself, "Jensen-Shannon divergence between
[..] and [..] is ..", are not). Weighted/generalised JSD
and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import (
    _distributions, _fmt, _fmt_dist, _matches, _preview,
    _validate)
from .models import StepType

JS_KINDS = (
    "wrong_js_divergence", "wrong_js_distance",
    "invalid_distribution", "dimension_mismatch",
    "impossible_value")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"

_CLAIM_RE = re.compile(
    r"(?:\bjensen[-\s]shannon\b|\bjs\b|\bjsd\b)"
    r"\s*(?P<metric>divergence|distance)?"
    r"[^0-9.\-\[]*?"
    r"(?:=|is|equals?|of|:)?\s*"
    rf"(?P<approx>{_APPROX})?\s*"
    rf"(?P<claimed>{_NUM})\s*"
    r"(?P<unit>bits?|nats?)?",
    re.IGNORECASE)


def _kl(p: list[float], q: list[float], base: float) -> float:
    return sum(pi * math.log(pi / qi, base)
               for pi, qi in zip(p, q) if pi > 0)


def _jsd(p: list[float], q: list[float], base: float) -> float:
    m = [(pi + qi) / 2 for pi, qi in zip(p, q)]
    return (_kl(p, m, base) + _kl(q, m, base)) / 2


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    distributions = _distributions(sentence)
    results: list[dict] = []
    for match in _CLAIM_RE.finditer(sentence):
        metric = (match.group("metric") or "divergence").lower()
        is_distance = metric == "distance"
        label = ("Jensen-Shannon distance" if is_distance
                 else "Jensen-Shannon divergence")
        raw = match.group("claimed")
        approx = bool(match.group("approx"))
        claimed = float(raw.replace(",", ""))
        unit = (match.group("unit") or "bits").lower()
        in_nats = unit.startswith("nat")
        base = math.e if in_nats else 2.0
        unit_label = "nats" if in_nats else "bits"
        # Distance is a square root, so its unit is the root
        # of the divergence unit; the bound is 1 either way
        # in bits, sqrt(ln 2) in nats.
        maximum = (math.sqrt(math.log(2)) if in_nats else 1.0) \
            if is_distance else \
            (math.log(2) if in_nats else 1.0)

        if claimed < 0 or claimed > maximum + 1e-9:
            results.append({
                "kind": "impossible_value", "claim": claim,
                "detail": f"{label} lies between 0 and "
                          f"{_fmt(maximum)} {unit_label} "
                          f"(0 only when the distributions "
                          f"are identical"
                          + ("" if is_distance else
                             ", the maximum only when they "
                             "are disjoint")
                          + f"); {_fmt(claimed)} "
                          f"{unit_label} is impossible"})
            continue
        if len(distributions) < 2:
            continue
        first, second = distributions[0], distributions[1]
        if len(first) != len(second):
            results.append({
                "kind": "dimension_mismatch", "claim": claim,
                "detail": f"{label} needs the same outcomes "
                          f"on both sides, but "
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

        divergence = _jsd(p, q, base)
        expected = (math.sqrt(divergence) if is_distance
                    else divergence)
        if _matches(raw, claimed, expected, approx):
            results.append({"kind": None, "claim": claim})
            continue
        m = [(pi + qi) / 2 for pi, qi in zip(p, q)]
        detail = (
            f"{label} for p = {_fmt_dist(first)}, "
            f"q = {_fmt_dist(second)} (average "
            f"m = {_fmt_dist(m)}) is {_fmt(expected)} "
            f"{unit_label}, not {_fmt(claimed)} {unit_label}")
        # Stricter than rounding tolerance for trap naming.
        def _is(value: float) -> bool:
            return abs(claimed - value) <= 0.01

        if is_distance and _is(divergence):
            detail += (
                f" -- {_fmt(claimed)} {unit_label} is the "
                f"Jensen-Shannon divergence; the distance "
                f"is its square root")
        elif not is_distance and _is(math.sqrt(divergence)):
            detail += (
                f" -- {_fmt(claimed)} {unit_label} is the "
                f"Jensen-Shannon distance (the square "
                f"root), not the divergence")
        elif not is_distance:
            # The KL trap, either direction, when finite.
            for name, a, b in (("D_KL(p || q)", p, q),
                               ("D_KL(q || p)", q, p)):
                if any(ai > 0 and bi == 0
                       for ai, bi in zip(a, b)):
                    continue
                if _is(_kl(a, b, base)):
                    detail += (
                        f" -- {_fmt(claimed)} {unit_label} "
                        f"is {name}; Jensen-Shannon "
                        f"averages both sides against m "
                        f"and is symmetric and bounded")
                    break
        if claimed == 0:
            detail += (
                " -- it is 0 only when p and q are "
                "identical")
        results.append({
            "kind": ("wrong_js_distance" if is_distance
                     else "wrong_js_divergence"),
            "claim": claim, "detail": detail})
    return results


def extract_js(content: str) -> list[dict]:
    """Stated Jensen-Shannon claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step Jensen-Shannon issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_js(step.content)
        results.append({
            "step": step,
            "js_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def jensen_shannon(traces, *, agent_name: str | None = None,
                   tag: str | None = None,
                   limit: int = 10) -> dict:
    """Audit output steps for wrong stated Jensen-Shannon."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in JS_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "js_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["js_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["js_claims_checked"]
                agent["js_claims_checked"] += result[
                    "js_claims_checked"]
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
                "js_claims_checked": result[
                    "js_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong JSD is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["js_claims_checked"]
        by_agent.append({**agent, "js_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["js_error_rate"] is None,
        -(a["js_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_js_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_js_claims": steps_with_claims,
        "js_claims_checked": claims_checked,
        "js_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "js_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Jensen-Shannon claims in output steps "
            "are recomputed from the two bracketed "
            "distributions stated with them: with "
            "m = (p + q) / 2, JSD = (KL(p||m) + "
            "KL(q||m)) / 2, so p = [0.5, 0.5], "
            "q = [0.9, 0.1] gives about 0.147 bits, not "
            "0.74 (that is roughly the KL divergence). "
            "JSD is symmetric, always finite, 0 only when "
            "p = q, and at most 1 bit (ln 2 nats), reached "
            "only by disjoint distributions; the "
            "Jensen-Shannon distance is its square root "
            "(about 0.383 here), not the divergence. The "
            "judge checks that numbers appear in evidence, "
            "never averages distributions or takes a "
            "logarithm, so wrong Jensen-Shannon maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst step "
            "is exactly that case. Rounding to the stated "
            "decimal places is honoured. Correct claims "
            "are counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
