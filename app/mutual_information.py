"""Mutual-information audit: grounded numbers, wrong shared info.

The judge checks whether an answer's numbers appear in the
evidence. It never sums a joint distribution into marginals
or takes a logarithm. So with the joint distribution
[[0.4, 0.1], [0.1, 0.4]] (rows X, columns Y), "the mutual
information is 0.72 bits" passes judging whenever those
numbers are grounded -- even though 0.72 bits is the
conditional entropy H(X|Y); the mutual information,
I(X;Y) = H(X) + H(Y) - H(X,Y) = 1 + 1 - 1.722, is about
0.278 bits. Mutual information is how much knowing one
variable reduces uncertainty about the other (the number
behind feature selection), and the classic errors are
quoting the conditional entropy, a marginal entropy, or the
joint entropy as the mutual information, and forgetting it
is 0 exactly when X and Y are independent and never above
either marginal entropy.

This audit extracts stated claims from output steps and
recomputes them from the first bracketed joint distribution
stated in the same sentence:

- ``wrong_mutual_information`` -- I(X;Y) as above; bits by
  default (log base 2), nats when the claim says nats. When
  the claimed value is H(X|Y), H(Y|X), H(X), H(Y) or
  H(X,Y), the detail says so.
- ``wrong_conditional_entropy`` -- H(X|Y) = H(X,Y) - H(Y)
  (or H(Y|X) when stated that way); when the claimed value
  is the mutual information or the other direction, the
  detail says so.
- ``invalid_joint_distribution`` -- ragged rows, a negative
  probability, one above 1, or probabilities that do not
  sum to 1 (a sum within 0.01 is read as rounding and
  normalised).
- ``impossible_value`` -- negative: neither quantity is
  ever negative.

Percent entries ([[40%, 10%], [10%, 40%]]) are read.
Rounding to the decimal places stated is honoured; an
explicitly approximate claim ("about 0.28 bits") gets a 5%
tolerance. Correct claims are counted too, so the error
rate has a denominator: an agent that never states a
checkable claim has none checked, not a perfect score
(``mi_error_rate`` is null then).

Honest scope: only explicit forms ("mutual information",
"I(X;Y)", "conditional entropy", "H(X|Y)") stating the
bracketed joint distribution and the claimed value in one
sentence are recomputed. Plain "conditional entropy" is
read as H(X|Y) with rows X. Continuous/differential
mutual information, normalised MI variants, and spelled-out
numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

MI_KINDS = (
    "wrong_mutual_information", "wrong_conditional_entropy",
    "invalid_joint_distribution", "impossible_value")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"
_JOINT_RE = re.compile(
    r"\[\s*(?:\[[-\d.,%\s]+\]\s*,?\s*)+\]")
_ROW_RE = re.compile(r"\[([-\d.,%\s]+)\]")

_CLAIM_RES = (
    ("mutual_information", re.compile(
        r"(?:\bmutual\s+information\b|\bI\s*\(\s*X\s*[;,]\s*Y\s*\))"
        r"\s*(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*"
        r"(?P<unit>bits?|nats?)?",
        re.IGNORECASE)),
    ("conditional_xy", re.compile(
        r"(?:\bconditional\s+entropy\b"
        r"|\bH\s*\(\s*X\s*\|\s*Y\s*\))"
        r"\s*(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*"
        r"(?P<unit>bits?|nats?)?",
        re.IGNORECASE)),
    ("conditional_yx", re.compile(
        r"\bH\s*\(\s*Y\s*\|\s*X\s*\)"
        r"\s*(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*"
        r"(?P<unit>bits?|nats?)?",
        re.IGNORECASE)),
)

_LABEL = {"mutual_information": "Mutual information",
          "conditional_xy": "Conditional entropy H(X|Y)",
          "conditional_yx": "Conditional entropy H(Y|X)"}
_KIND = {"mutual_information": "wrong_mutual_information",
         "conditional_xy": "wrong_conditional_entropy",
         "conditional_yx": "wrong_conditional_entropy"}


def _joint(sentence: str) -> list[list[float]] | None:
    match = _JOINT_RE.search(sentence)
    if not match:
        return None
    rows = []
    for row in _ROW_RE.finditer(match.group(0)):
        parts = [p for p in re.split(r"[,\s]+", row.group(1).strip())
                 if p]
        try:
            rows.append([
                float(p[:-1]) / 100 if p.endswith("%")
                else float(p) for p in parts])
        except ValueError:
            return None
    return rows or None


def _fmt_joint(rows: list[list[float]]) -> str:
    return "[" + ", ".join(
        "[" + ", ".join(_fmt(v) for v in row) + "]"
        for row in rows) + "]"


def _validate(rows):
    """Normalised joint, or why it is not one."""
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        return None, (
            f"rows of {_fmt_joint(rows)} have different "
            f"lengths, so it is not a joint distribution "
            f"table")
    for row in rows:
        for value in row:
            if value < 0 or value > 1:
                return None, (
                    f"{_fmt(value)} in {_fmt_joint(rows)} is "
                    f"not a probability (probabilities lie "
                    f"between 0 and 1)")
    total = sum(sum(r) for r in rows)
    if total == 0 or abs(total - 1) > 0.01:
        return None, (
            f"probabilities in {_fmt_joint(rows)} sum to "
            f"{_fmt(total)}, not 1, so it is not a joint "
            f"distribution")
    return [[v / total for v in r] for r in rows], None


def _entropy(p: list[float], base: float) -> float:
    return -sum(v * math.log(v, base) for v in p if v > 0)


def _quantities(rows, base):
    px = [sum(r) for r in rows]
    py = [sum(rows[i][j] for i in range(len(rows)))
          for j in range(len(rows[0]))]
    hx, hy = _entropy(px, base), _entropy(py, base)
    hxy = _entropy([v for r in rows for v in r], base)
    return {
        "H(X)": hx, "H(Y)": hy, "H(X,Y)": hxy,
        "H(X|Y)": hxy - hy, "H(Y|X)": hxy - hx,
        "I(X;Y)": hx + hy - hxy,
    }


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    joint = _joint(sentence)
    results: list[dict] = []
    for metric, pattern in _CLAIM_RES:
        for match in pattern.finditer(sentence):
            label = _LABEL[metric]
            raw = match.group("claimed")
            approx = bool(match.group("approx"))
            claimed = float(raw.replace(",", ""))
            unit = (match.group("unit") or "bits").lower()
            in_nats = unit.startswith("nat")
            base = math.e if in_nats else 2.0
            unit_label = "nats" if in_nats else "bits"

            if claimed < 0:
                results.append({
                    "kind": "impossible_value", "claim": claim,
                    "detail": f"{label} is never negative "
                              f"(0 means no shared "
                              f"information / no remaining "
                              f"uncertainty); "
                              f"{_fmt(claimed)} {unit_label} "
                              f"is impossible"})
                continue
            if joint is None:
                continue
            rows, problem = _validate(joint)
            if problem:
                results.append({
                    "kind": "invalid_joint_distribution",
                    "claim": claim,
                    "detail": f"{label} cannot be computed: "
                              f"{problem}"})
                continue

            q = _quantities(rows, base)
            expected = q[{"mutual_information": "I(X;Y)",
                          "conditional_xy": "H(X|Y)",
                          "conditional_yx": "H(Y|X)"}[metric]]
            if _matches(raw, claimed, expected, approx):
                results.append({"kind": None, "claim": claim})
                continue
            detail = (
                f"{label} for joint {_fmt_joint(joint)} is "
                f"{_fmt(expected)} {unit_label}, not "
                f"{_fmt(claimed)} {unit_label} "
                f"(H(X) = {_fmt(q['H(X)'])}, "
                f"H(Y) = {_fmt(q['H(Y)'])}, "
                f"H(X,Y) = {_fmt(q['H(X,Y)'])})")

            def _is(value: float) -> bool:
                return abs(claimed - value) <= 0.01

            traps = (
                ("H(X|Y)", "the conditional entropy H(X|Y)"),
                ("H(Y|X)", "the conditional entropy H(Y|X)"),
                ("I(X;Y)", "the mutual information I(X;Y)"),
                ("H(X,Y)", "the joint entropy H(X,Y)"),
                ("H(X)", "the marginal entropy H(X)"),
                ("H(Y)", "the marginal entropy H(Y)"),
            )
            own = {"mutual_information": "I(X;Y)",
                   "conditional_xy": "H(X|Y)",
                   "conditional_yx": "H(Y|X)"}[metric]
            for name, description in traps:
                if name != own and _is(q[name]):
                    detail += (
                        f" -- {_fmt(claimed)} {unit_label} "
                        f"is {description}, not {label}")
                    break
            if metric == "mutual_information":
                if claimed == 0:
                    detail += (
                        " -- mutual information is 0 only "
                        "when X and Y are independent")
                elif claimed > min(q["H(X)"], q["H(Y)"]) + 0.01:
                    detail += (
                        " -- mutual information can never "
                        "exceed either marginal entropy")
            results.append({
                "kind": _KIND[metric], "claim": claim,
                "detail": detail})
    return results


def extract_mi(content: str) -> list[dict]:
    """Stated mutual-information claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step mutual-information issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_mi(step.content)
        results.append({
            "step": step,
            "mi_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def mutual_information(traces, *, agent_name: str | None = None,
                       tag: str | None = None,
                       limit: int = 10) -> dict:
    """Audit output steps for wrong stated mutual information."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in MI_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "mi_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["mi_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["mi_claims_checked"]
                agent["mi_claims_checked"] += result[
                    "mi_claims_checked"]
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
                "mi_claims_checked": result[
                    "mi_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong MI is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["mi_claims_checked"]
        by_agent.append({**agent, "mi_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["mi_error_rate"] is None,
        -(a["mi_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_mi_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_mi_claims": steps_with_claims,
        "mi_claims_checked": claims_checked,
        "mi_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "mi_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated mutual-information and conditional-"
            "entropy claims in output steps are recomputed "
            "from the bracketed joint distribution stated "
            "with them (rows X, columns Y): I(X;Y) = "
            "H(X) + H(Y) - H(X,Y), so [[0.4, 0.1], "
            "[0.1, 0.4]] gives about 0.278 bits, not 0.72 "
            "(that is the conditional entropy H(X|Y)). "
            "Mutual information is 0 only when X and Y are "
            "independent and never exceeds either marginal "
            "entropy. The judge checks that numbers appear "
            "in evidence, never sums marginals or takes a "
            "logarithm, so wrong mutual-information maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst step "
            "is exactly that case. Rounding to the stated "
            "decimal places is honoured. Correct claims "
            "are counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
