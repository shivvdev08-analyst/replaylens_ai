"""Effect-size audit: divide by the pooled SD, not variance.

Cohen's d claims divide by whichever spread is nearest:
"means 10 and 8, SDs 4 and 4, so Cohen's d is 0.125"
passes judging whenever 0.125 is grounded, even though
the mean difference is 2 and the pooled SD is
sqrt((4^2 + 4^2)/2) = 4, so d = 2/4 = 0.5 -- 0.125 is
2/16, the difference divided by the pooled VARIANCE
(the square root was forgotten). The same sentence
family hides the other traps: dividing by only one
group's SD, dividing by the sum (or plain average) of
the two SDs instead of the root-mean-square pooled SD,
flipping the sign against the stated mean order, and
calling d = 0.2 a "large" effect when Cohen's
conventions put 0.2 at small, 0.5 at medium, 0.8 large.

This audit extracts stated Cohen's d claims from output
steps and recomputes them from the two group means and
SDs stated in the same sentence:

- ``wrong_effect_size`` -- d = (M1 - M2) / pooled SD,
  pooled SD = sqrt((s1^2 + s2^2)/2) for equal groups,
  or the df-weighted sqrt(((n1-1)s1^2 + (n2-1)s2^2) /
  (n1+n2-2)) when both group sizes are stated. The
  variance, one-SD, sum/average-of-SDs, equal-group
  pooling despite unequal n, and sign-flipped values
  are named as traps. A clearly wrong qualitative
  label ("small/medium/large effect") is flagged here
  too, conservatively: large below 0.5, small at or
  above 0.8, medium below 0.15.
- ``invalid_configuration`` -- a stated SD of zero or
  below (d would divide by a spread that cannot
  exist), or a stated group size below 2.

Correct claims are counted too, so the error rate has
a denominator (``effect_size_error_rate`` is null when
none was stated). Honest scope: two independent groups
with means and SDs in one sentence; paired d_z,
Glass's delta and Hedges' g are not parsed (a sentence
mentioning them is skipped, since their denominators
and corrections differ). "About" widens tolerance
to 5%.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

EFFECT_SIZE_KINDS = (
    "wrong_effect_size",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"hedges|glass'?s|paired|d_z|d\(z\)|\bdz\b",
    re.IGNORECASE)
_CLAIM_RES = [
    re.compile(r"\bcohen'?s\s+d\s*"
               r"(?:is|was|=|:|of)?\s*"
               rf"{_APPROX}(?P<value>{_NUM})",
               re.IGNORECASE),
    re.compile(r"\beffect\s+size\s*(?:d\s*)?"
               r"(?:is|was|=|:|of)\s*"
               rf"{_APPROX}(?P<value>{_NUM})",
               re.IGNORECASE),
    re.compile(r"\bd\s*=\s*"
               rf"{_APPROX}(?P<value>{_NUM})",
               re.IGNORECASE),
]
# Paired forms first: "means 10 and 8", "SDs of 4 and 4".
_MEANS_PAIR_RE = re.compile(
    r"\bmeans?\s*(?:scores?\s*)?(?:are|were|is|was|of|:|=)?\s*"
    rf"(?P<first>{_NUM})\s*(?:and|vs\.?|versus|,)\s*"
    rf"(?P<second>{_NUM})", re.IGNORECASE)
_SDS_PAIR_RE = re.compile(
    r"\b(?:sds?|standard\s+deviations?)\s*"
    r"(?:are|were|is|was|of|:|=)?\s*"
    rf"(?P<first>{_NUM})\s*(?:and|vs\.?|versus|,)\s*"
    rf"(?P<second>{_NUM})", re.IGNORECASE)
_MEAN_ONE_RE = re.compile(
    r"\b(?:mean\s*(?:is|was|=|:|of)?|m\s*(?:is|was|=|:))\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_SD_ONE_RE = re.compile(
    r"\b(?:sd|standard\s+deviation)\s*"
    r"(?:is|was|=|:|of)?\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_LABEL_RE = re.compile(
    r"\b(?P<label>small|medium|large)\s+effect\b",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _pair(pair_re, one_re, sentence):
    match = pair_re.search(sentence)
    if match:
        return (_num(match.group("first")),
                _num(match.group("second")))
    values = [_num(m.group("value"))
              for m in one_re.finditer(sentence)]
    if len(values) >= 2:
        return values[0], values[1]
    return None


def _group_sizes(sentence):
    labelled = {}
    for match in re.finditer(
            r"\bn\s*([12])\s*=\s*(\d[\d,]*)",
            sentence, re.IGNORECASE):
        labelled[int(match.group(1))] = _num(match.group(2))
    if 1 in labelled and 2 in labelled:
        return labelled[1], labelled[2]
    values = [_num(m.group(1)) for m in re.finditer(
        r"\bn\s*=\s*(\d[\d,]*)", sentence, re.IGNORECASE)]
    if len(values) >= 2:
        return values[0], values[1]
    return None


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None and math.isfinite(value) \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _label_issue(label, expected):
    """Clearly-wrong qualitative label, or None."""
    size = abs(expected)
    wrong = (
        (label == "large" and size < 0.5)
        or (label == "small" and size >= 0.8)
        or (label == "medium" and size < 0.15))
    if not wrong:
        return None
    band = ("small" if size < 0.35 else
            "medium" if size < 0.65 else "large")
    return (f"d = {_fmt(expected)} is a {band} effect by "
            "Cohen's conventions (0.2 small, 0.5 medium, "
            f"0.8 large), not a {label} one")


def _sentence_claims(sentence: str) -> list[dict]:
    if _SKIP_RE.search(sentence):
        return []
    claim_match = None
    for pattern in _CLAIM_RES:
        claim_match = pattern.search(sentence)
        if claim_match:
            break
    if claim_match is None:
        return []
    means = _pair(_MEANS_PAIR_RE, _MEAN_ONE_RE, sentence)
    sds = _pair(_SDS_PAIR_RE, _SD_ONE_RE, sentence)
    if means is None or sds is None:
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    m1, m2 = means
    s1, s2 = sds
    sizes = _group_sizes(sentence)

    if s1 <= 0 or s2 <= 0:
        bad = s1 if s1 <= 0 else s2
        return [_issue(
            "invalid_configuration", claim,
            f"a standard deviation of {_fmt(bad)} is "
            "impossible: spread cannot be zero or "
            "negative, so Cohen's d has no denominator")]
    if sizes is not None and min(sizes) < 2:
        return [_issue(
            "invalid_configuration", claim,
            f"a group of {_fmt(min(sizes))} cannot "
            "estimate a standard deviation, so Cohen's "
            "d is undefined: each group needs at "
            "least 2")]

    diff = m1 - m2
    if sizes is not None:
        n1, n2 = sizes
        pooled_var = (((n1 - 1) * s1 ** 2
                       + (n2 - 1) * s2 ** 2)
                      / (n1 + n2 - 2))
        workings = (
            f"means {_fmt(m1)} and {_fmt(m2)}, SDs "
            f"{_fmt(s1)} (n {_fmt(n1)}) and {_fmt(s2)} "
            f"(n {_fmt(n2)}): df-weighted pooled SD = "
            f"sqrt((({_fmt(n1)}-1)x{_fmt(s1)}^2 + "
            f"({_fmt(n2)}-1)x{_fmt(s2)}^2)/"
            f"({_fmt(n1)}+{_fmt(n2)}-2)) = "
            f"{_fmt(math.sqrt(pooled_var))}, d = "
            f"({_fmt(m1)} - {_fmt(m2)})/"
            f"{_fmt(math.sqrt(pooled_var))}")
    else:
        pooled_var = (s1 ** 2 + s2 ** 2) / 2
        workings = (
            f"means {_fmt(m1)} and {_fmt(m2)}, SDs "
            f"{_fmt(s1)} and {_fmt(s2)}: pooled SD = "
            f"sqrt(({_fmt(s1)}^2 + {_fmt(s2)}^2)/2) = "
            f"{_fmt(math.sqrt(pooled_var))}, d = "
            f"({_fmt(m1)} - {_fmt(m2)})/"
            f"{_fmt(math.sqrt(pooled_var))}")
    pooled_sd = math.sqrt(pooled_var)
    expected = diff / pooled_sd

    raw = claim_match.group("value")
    claimed = _num(raw)
    tolerance = _tolerance(raw, 1.0, expected, approx)
    label_match = _LABEL_RE.search(sentence)
    label_text = (_label_issue(
        label_match.group("label").lower(), expected)
        if label_match else None)

    if abs(claimed - expected) <= tolerance:
        if label_text is not None:
            return [_issue("wrong_effect_size", claim,
                           label_text)]
        return [{"kind": None, "claim": claim}]

    detail = (f"Cohen's d is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    equal_pooled = math.sqrt((s1 ** 2 + s2 ** 2) / 2)
    traps = [
        (diff / pooled_var,
         "the mean difference divided by the pooled "
         "VARIANCE -- the square root that turns "
         "variance back into a standard deviation "
         "was forgotten"),
        (diff / s1,
         "the difference divided by only the first "
         "group's SD -- d pools both groups' spread"),
        (diff / s2,
         "the difference divided by only the second "
         "group's SD -- d pools both groups' spread"),
        (diff / (s1 + s2),
         "the difference divided by the SUM of the "
         "two SDs -- pooling is root-mean-square, "
         "not addition"),
        (diff / ((s1 + s2) / 2),
         "the difference divided by the plain "
         "average of the two SDs -- pooling averages "
         "the variances first, then takes the root"),
        (-expected,
         "the sign flipped against the stated mean "
         "order -- d is (first mean - second mean) "
         "over the pooled SD"),
        (diff,
         "the raw mean difference, never divided by "
         "any spread at all"),
    ]
    if sizes is not None:
        traps.append((
            diff / equal_pooled,
            "the equal-group pooled SD used despite "
            "the unequal stated group sizes -- the "
            "larger group must weigh more"))
    detail += _trap_text(claimed, max(tolerance, 0.005),
                         expected, traps)
    if label_text is not None:
        detail += f"; also, {label_text}"
    return [_issue("wrong_effect_size", claim, detail)]


def extract_effect_size(content: str) -> list[dict]:
    """Stated Cohen's d claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step effect-size issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_effect_size(step.content)
        results.append({
            "step": step,
            "effect_size_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def effect_size(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong Cohen's d maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in EFFECT_SIZE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "effect_size_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["effect_size_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["effect_size_claims_checked"] += checked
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
                "effect_size_claims_checked": checked,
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
        checked = agent["effect_size_claims_checked"]
        by_agent.append({
            **agent, "effect_size_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["effect_size_error_rate"] is None,
        -(a["effect_size_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_effect_size_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_effect_size_claims": steps_with_claims,
        "effect_size_claims_checked": claims_checked,
        "effect_size_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "effect_size_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Cohen's d claims in output steps are "
            "recomputed from the two group means and SDs "
            "stated with them -- so means 10 and 8 with "
            "SDs 4 and 4 give d = 2/4 = 0.5, not 0.125 "
            "(2/16 divides by the pooled variance, the "
            "forgotten square root), not one group's SD "
            "alone, not the sum or plain average of the "
            "SDs, and not the sign flipped against the "
            "stated mean order; stated group sizes switch "
            "pooling to the df-weighted form, and a "
            "clearly wrong small/medium/large label is "
            "flagged against Cohen's 0.2/0.5/0.8 "
            "conventions. Paired d_z, Glass's delta and "
            "Hedges' g are not parsed. The judge checks "
            "that numbers appear in evidence, never "
            "recomputes d, so wrong effect-size maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims "
            "are counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
