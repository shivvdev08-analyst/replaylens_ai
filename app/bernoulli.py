"""Bernoulli audit: variance is p(1-p), not p.

A Bernoulli variable is one trial: X = 1
with probability p, X = 0 with probability
1 - p. The mean is p, but the variance is
p(1-p) -- not p (that is the Poisson
variance, and it is also the mean quoted
again), not p^2, and never above 0.25,
reached only at p = 0.5. For p = 0.3:
mean 0.3, variance 0.21, sd 0.4583,
P(X = 1) = 0.3, P(X = 0) = P(X <= 0) =
0.7. The median and mode are not p either:
both are 0 when p < 0.5 and 1 when
p > 0.5 (at p = 0.5 any point in [0, 1]
is a median and both 0 and 1 are modes),
because more than half the mass sits on
one outcome. "Bernoulli distribution with
p = 0.3, so the variance is 0.3" passes
judging whenever 0.3 is grounded. Bounded
support {0, 1} also means every moment
exists: claiming an infinite mean/variance
is always wrong here.

This audit extracts stated tail/point-
probability, mean, variance, standard-
deviation, median and mode claims and
recomputes them from p stated in the same
sentence. Kinds: wrong_probability,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration (p
outside [0, 1], probability outside
[0, 1], mean/median/mode outside [0, 1],
variance above 0.25 or sd above 0.5 -- the
maxima on {0, 1} -- negative variance/sd).
Correct claims are counted, so the rate is
null when none stated. Honest scope:
sentence must say "Bernoulli distribution"
(or Bernoulli-distributed / Bernoulli
trial / Bernoulli variable) and state p
with the claim -- a bare Bernoulli(p) is
not parsed and conditional sentences are
not parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

BERNOULLI_KINDS = (
    "wrong_probability", "wrong_mean",
    "wrong_variance", "wrong_standard_deviation",
    "wrong_median", "wrong_mode",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\bbernoulli[-\s]*(?:distribution|distributed|trial|variable)",
    re.IGNORECASE)
_P_RES = (
    re.compile(
        rf"\bsuccess\s+probability\s+p\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
    re.compile(
        rf"\bp\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_INFINITE = (
    r"(?:infinite|infinity|undefined|"
    r"does\s+not\s+exist|doesn't\s+exist|"
    r"not\s+finite|no\s+finite\s+\w+)")
_MEAN_RE = re.compile(
    r"\bmean\s*(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_VARIANCE_RE = re.compile(
    r"\bvariance\s*(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_SD_RE = re.compile(
    r"(?:standard\s+deviation|(?-i:\bSD\b))\s*"
    r"(?:(?:is|was|=|:)\s*)?"
    rf"(?:{_APPROX}(?P<value>{_NUM})|(?P<infinite>{_INFINITE}))",
    re.IGNORECASE)
_MEDIAN_RE = re.compile(
    r"\bmedian\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_MODE_RE = re.compile(
    r"\bmode\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _check(results, kind, label, raw, expected, claim,
           approx, workings, traps, percent=False):
    claimed = _num(raw.replace("%", "").strip())
    if percent:
        claimed /= 100.0
    tolerance = _tolerance(
        raw.replace("%", "").strip(), 1.0,
        expected * 100.0 if percent else expected, approx)
    if percent:
        tolerance /= 100.0
    if abs(claimed - expected) <= tolerance:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(tolerance, 0.000001), expected, traps)
    results.append(_issue(kind, claim, detail))


def _prob(op, x, p):
    """Exact P(X op x) for X in {0, 1}."""
    if op == "=":
        if x == 1:
            return p
        if x == 0:
            return 1.0 - p
        return 0.0
    if op in ("<=", "≤"):
        if x < 0:
            return 0.0
        if x < 1:
            return 1.0 - p
        return 1.0
    if op == "<":
        if x <= 0:
            return 0.0
        if x <= 1:
            return 1.0 - p
        return 1.0
    if op in (">=", "≥"):
        if x <= 0:
            return 1.0
        if x <= 1:
            return p
        return 0.0
    # ">"
    if x < 0:
        return 1.0
    if x < 1:
        return p
    return 0.0


def _median(p):
    return 0.0 if p < 0.5 else 1.0


def _mode(p):
    return 0.0 if p < 0.5 else 1.0


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    p_match = _first(_P_RES, sentence)
    if p_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    p = _num(p_match.group("value"))
    if not 0.0 <= p <= 1.0:
        return [_issue(
            "invalid_configuration", claim,
            f"p = {_fmt(p)} is impossible: p is the "
            "success probability of one trial, so it "
            "lies between 0 and 1")]

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, p)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"a Bernoulli variable takes only the "
            f"values 0 (probability 1-p = "
            f"{_fmt(1.0 - p)}) and 1 (probability "
            f"p = {_fmt(p)}), so every tail is a "
            "step function of those two masses",
            [(1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event; the two masses p and 1-p "
              "sum to 1"),
             (0.5 if expected != 0.5 else None,
              "0.5 quoted -- that assumes a fair "
              "coin; the masses here are p and "
              "1-p, equal only when p = 0.5")],
            percent="%" in raw)
    # Bounded support {0, 1}: every moment exists,
    # so an infinite claim is always wrong.
    for match, kind, label, finite in (
            (mean_match, "wrong_mean", "mean",
             lambda: p),
            (variance_match, "wrong_variance",
             "variance", lambda: p * (1.0 - p)),
            (sd_match, "wrong_standard_deviation",
             "standard deviation",
             lambda: math.sqrt(p * (1.0 - p)))):
        if match is None:
            continue
        if match.group("infinite"):
            results.append(_issue(
                kind, claim,
                f"the {label} is not infinite: a "
                "Bernoulli variable lives on {0, 1}, "
                "so every moment exists and the "
                f"{label} equals {_fmt(finite())}"))
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind == "wrong_mean" and not 0.0 <= claimed <= 1.0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mean of {_fmt(claimed)} is "
                "impossible: the support is {0, 1}, "
                "so the mean lies inside [0, 1] "
                f"(here {_fmt(finite())})"))
            continue
        if kind == "wrong_variance" and (
                claimed < 0 or (claimed > 0.25
                                and abs(claimed - p) > 1e-9)):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(claimed)} is "
                "impossible: p(1-p) peaks at 0.25 "
                f"(p = 0.5; here {_fmt(finite())})"))
            continue
        if kind == "wrong_standard_deviation" and (
                claimed < 0 or (claimed > 0.5
                                and abs(claimed - math.sqrt(p)) > 0.001)):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(claimed)} is impossible: "
                "sqrt(p(1-p)) peaks at 0.5 "
                f"(p = 0.5; here {_fmt(finite())})"))
            continue
        workings = {
            "wrong_mean": (
                "a Bernoulli mean is p -- the "
                "success probability itself"),
            "wrong_variance": (
                "a Bernoulli variance is p(1-p)"),
            "wrong_standard_deviation": (
                "a Bernoulli sd is sqrt(p(1-p))"),
        }[kind]
        _check(
            results, kind, f"the {label}", raw,
            finite(), claim, approx, workings,
            [(1.0 - p if kind == "wrong_mean" else None,
              "1-p quoted as the mean -- that is "
              "P(X = 0), the failure probability; "
              "the mean is p"),
             (p if kind == "wrong_variance" else None,
              "p quoted as the variance -- that is "
              "the mean (and the Poisson variance); "
              "a Bernoulli variance is p(1-p), "
              "always below p unless p is 0 or 1"),
             (p * p if kind == "wrong_variance" else None,
              "p^2 quoted as the variance -- that "
              "is E[X]^2; the variance is "
              "E[X^2] - E[X]^2 = p - p^2 = p(1-p)"),
             (math.sqrt(p * (1.0 - p))
              if kind == "wrong_variance" else None,
              "the standard deviation quoted as "
              "the variance -- the variance is "
              "its square"),
             (p * (1.0 - p)
              if kind == "wrong_standard_deviation"
              else None,
              "the variance quoted as the "
              "standard deviation -- the sd is "
              "its square root"),
             (math.sqrt(p)
              if kind == "wrong_standard_deviation"
              else None,
              "sqrt(p) quoted as the sd -- that "
              "is the Poisson sd for mean p; a "
              "Bernoulli sd is sqrt(p(1-p))")])
    if median_match is not None:
        raw = median_match.group("value")
        claimed = _num(raw)
        if not 0.0 <= claimed <= 1.0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(claimed)} is "
                "impossible: the support is {0, 1}, "
                "so the median lies inside [0, 1] "
                f"(here {_fmt(_median(p))})"))
        elif p == 0.5 and 0.0 <= claimed <= 1.0:
            # At p = 0.5 every point in [0, 1] is a
            # median; never flag it.
            results.append({"kind": None, "claim": claim})
        else:
            _check(
                results, "wrong_median", "the median",
                raw, _median(p), claim, approx,
                "a Bernoulli median is 0 when p < 0.5 "
                "and 1 when p > 0.5 -- more than half "
                "the mass sits on that outcome",
                [(p,
                  "p quoted as the median -- that is "
                  "the mean; the median is the "
                  "outcome carrying more than half "
                  "the mass, 0 or 1"),
                 (1.0 - _median(p),
                  "the less likely outcome quoted as "
                  "the median -- it carries under "
                  "half the mass")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if claimed not in (0.0, 1.0):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: the only outcomes are "
                "0 and 1, so the mode is one of "
                f"them (here {_fmt(_mode(p))})"))
        elif p == 0.5:
            # Both outcomes are modes at p = 0.5.
            results.append({"kind": None, "claim": claim})
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, _mode(p), claim, approx,
                "a Bernoulli mode is the more likely "
                "outcome: 0 when p < 0.5, 1 when "
                "p > 0.5",
                [(1.0 - _mode(p),
                  "the less likely outcome quoted as "
                  "the mode -- the mode is whichever "
                  "of 0 and 1 has the larger mass, "
                  "1-p versus p")])
    return results


def extract_bernoulli(content: str) -> list[dict]:
    """Stated Bernoulli-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_bernoulli(step.content)
        results.append({
            "step": step,
            "bernoulli_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def bernoulli(traces, *,
              agent_name: str | None = None,
              tag: str | None = None,
              limit: int = 10) -> dict:
    """Audit output steps for wrong Bernoulli maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in BERNOULLI_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "bernoulli_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["bernoulli_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["bernoulli_claims_checked"] += checked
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
                "bernoulli_claims_checked": checked,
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
        checked = agent["bernoulli_claims_checked"]
        by_agent.append({
            **agent, "bernoulli_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["bernoulli_error_rate"] is None,
        -(a["bernoulli_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_bernoulli_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_bernoulli_claims": steps_with_claims,
        "bernoulli_claims_checked": claims_checked,
        "bernoulli_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "bernoulli_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Bernoulli tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from p stated with "
            "them -- so a Bernoulli "
            "distribution with p = 0.3 has "
            "mean 0.3, variance 0.21, sd "
            "0.4583, median and mode 0, "
            "P(X = 1) = 0.3 and P(X <= 0) = "
            "0.7, not a variance of p = 0.3 "
            "(the Poisson variance), a median "
            "at p, or a fair-coin 0.5; "
            "bounded support {0, 1} means an "
            "infinite mean/variance claim is "
            "always wrong. Conditional "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes "
            "p(1-p), so wrong Bernoulli maths "
            "passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst "
            "step is exactly that case. "
            "Correct claims are counted, so "
            "the rate is null -- not zero -- "
            "when none was stated."),
    }
