"""Half-Cauchy audit: folded Cauchy, X = |Cauchy(0, gamma)|.

Scale gamma > 0, support x >= 0.
Median gamma (gamma = 2: 2, not 0),
mode 0, CDF P(X <= x) =
(2/pi) arctan(x/gamma), so
P(X <= 2) = 0.5 at gamma = 2, not the
unfolded Cauchy CDF 0.5 + arctan(1)/pi
= 0.75. Mean and variance do not exist
(folding keeps the Cauchy 1/x^2 tail, so
E[X] diverges logarithmically) -- any
finite mean/variance/sd is wrong, and
"infinite/undefined" is correct.
Continuous: P(X = x) = 0; density
2/(pi gamma (1 + (x/gamma)^2)) (0.3183
at x = 0, gamma = 2) is not a point
probability. Sentence must say
half-Cauchy distribution/variable/
distributed and state gamma (or scale);
bare HalfCauchy(2), plain Cauchy and
conditional not parsed; density claims
not checked. "About" widens tolerance
to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

HALF_CAUCHY_KINDS = (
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
    r"\bhalf[-\s]*cauchy(?:ally)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_GAMMA_RE = re.compile(
    rf"(?:\bgamma\b|γ|\bscale\b)\s*"
    rf"(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*\+?"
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
    if not approx and kind in (
            "wrong_probability", "wrong_median",
            "wrong_mode"):
        tolerance = min(tolerance, 0.05)
    trap_hit = not approx and any(
        value is not None and math.isfinite(value)
        and abs(value - expected) > 1e-9
        and abs(claimed - value) <= 0.001
        and abs(claimed - value)
        < abs(claimed - expected)
        for value, _ in traps)
    if abs(claimed - expected) <= tolerance \
            and not trap_hit:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(min(tolerance, 0.01), 0.000001),
        expected, traps)
    results.append(_issue(kind, claim, detail))


def _cdf(x: float, gamma: float) -> float:
    """P(X <= x) = (2/pi) arctan(x/gamma), x >= 0."""
    if x <= 0:
        return 0.0
    return (2.0 / math.pi) * math.atan(x / gamma)


def _density(x: float, gamma: float) -> float:
    if x < 0:
        return 0.0
    return 2.0 / (math.pi * gamma
                  * (1.0 + (x / gamma) ** 2))


def _unfolded_cdf(x: float, gamma: float) -> float:
    """Unfolded Cauchy CDF, the trap."""
    return 0.5 + math.atan(x / gamma) / math.pi


def _prob(op, x, gamma):
    if op == "=":
        return 0.0
    if op in ("<=", "≤", "<"):
        return _cdf(x, gamma)
    return 1.0 - _cdf(x, gamma)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    gamma_match = _GAMMA_RE.search(sentence)
    if gamma_match is None:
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
    gamma = _num(gamma_match.group("value"))
    if gamma <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"gamma = {_fmt(gamma)} is impossible: "
            "a half-Cauchy scale gamma must be "
            "positive")]
    median = gamma
    mode = 0.0

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, gamma)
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
            "a half-Cauchy CDF is the folded "
            "Cauchy (2/pi) arctan(x/gamma) "
            "for x >= 0, here "
            f"gamma = {_fmt(gamma)}",
            [(_density(x, gamma) if op == "=" else None,
              "the density quoted as a point "
              "probability -- half-Cauchy is "
              "continuous, so P(X = x) = 0 however "
              "tall the density is"),
             (_unfolded_cdf(x, gamma)
              if op in ("<=", "≤", "<") and x > 0
              else None,
              "the unfolded Cauchy CDF "
              "0.5 + arctan(x/gamma)/pi quoted -- "
              "folding counts the Cauchy mass "
              "between -x and x, so the CDF is "
              "(2/pi) arctan(x/gamma)"),
             (1.0 - _unfolded_cdf(x, gamma)
              if op in (">=", "≥", ">") and x > 0
              else None,
              "the unfolded Cauchy upper tail "
              "quoted -- the folded tail also "
              "collects the mass below -x, so it "
              "is 1 - (2/pi) arctan(x/gamma)"),
             (0.0 if expected > 0 else None,
              "0 quoted -- every x > 0 carries "
              "some half-Cauchy mass below it, so "
              "this event has positive "
              "probability"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    # No finite moments: folding keeps the
    # Cauchy 1/x^2 tail, so E[X] diverges.
    for match, kind, label in (
            (mean_match, "wrong_mean", "mean"),
            (variance_match, "wrong_variance",
             "variance"),
            (sd_match, "wrong_standard_deviation",
             "standard deviation")):
        if match is None:
            continue
        if match.group("infinite"):
            results.append({"kind": None, "claim": claim})
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if kind in ("wrong_variance",
                    "wrong_standard_deviation") \
                and claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {label} of {_fmt(claimed)} is "
                "impossible: it is never negative, "
                "and for a half-Cauchy it does "
                "not exist at all"))
            continue
        trap = ""
        if kind == "wrong_mean" and claimed == 0:
            trap = (" -- 0 quoted as the mean is "
                    "the unfolded Cauchy centre; "
                    "folding |Cauchy(0, gamma)| "
                    "does not create a mean, the "
                    "heavy tail still makes E[X] "
                    "diverge")
        elif kind == "wrong_mean" \
                and abs(claimed - gamma) <= 0.001:
            trap = (" -- gamma quoted as the mean "
                    "is the median; the mean "
                    "itself does not exist")
        elif kind in ("wrong_variance",
                      "wrong_standard_deviation") \
                and abs(claimed - gamma ** 2) <= 0.001:
            trap = (" -- gamma^2 quoted is a "
                    "scale squared, not a "
                    "variance; no finite variance "
                    "exists")
        results.append(_issue(
            kind, claim,
            f"the {label} does not exist for a "
            f"half-Cauchy (gamma = {_fmt(gamma)}), "
            f"so {_fmt(claimed)} cannot be it: "
            "folding keeps the Cauchy 1/x^2 "
            "tail and E[X] diverges "
            f"logarithmically{trap}"))
    if median_match is not None:
        raw = median_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(claimed)} is "
                "impossible: half-Cauchy support "
                "starts at 0"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, median, claim, approx,
                "a half-Cauchy median is gamma -- "
                "the folded CDF (2/pi) arctan(x/gamma) "
                "reaches 0.5 at x = gamma -- here "
                f"gamma = {_fmt(gamma)}",
                [(0.0,
                  "0 quoted as the median -- that "
                  "is the unfolded Cauchy median "
                  "(and the half-Cauchy mode); "
                  "half the folded mass sits above "
                  "gamma")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(claimed)} is "
                "impossible: half-Cauchy support "
                "starts at 0"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, mode, claim, approx,
                "a half-Cauchy mode is 0 -- the "
                "density peaks at the fold and "
                "falls from there -- here "
                f"gamma = {_fmt(gamma)}",
                [(median,
                  "the median (gamma) quoted as "
                  "the mode -- the density peaks "
                  "at 0, below the median")])
    return results


def extract_half_cauchy(content: str) -> list[dict]:
    """Stated half-Cauchy claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_half_cauchy(step.content)
        results.append({
            "step": step,
            "half_cauchy_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def half_cauchy(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong half-Cauchy maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in HALF_CAUCHY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "half_cauchy_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["half_cauchy_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["half_cauchy_claims_checked"] += checked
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
                "half_cauchy_claims_checked": checked,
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
        checked = agent["half_cauchy_claims_checked"]
        by_agent.append({
            **agent, "half_cauchy_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["half_cauchy_error_rate"] is None,
        -(a["half_cauchy_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_half_cauchy_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_half_cauchy_claims": steps_with_claims,
        "half_cauchy_claims_checked": claims_checked,
        "half_cauchy_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "half_cauchy_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated half-Cauchy tail/point-"
            "probability, mean, variance, "
            "standard-deviation, median and "
            "mode claims in output steps are "
            "recomputed from gamma stated with "
            "them -- a half-Cauchy is a folded "
            "Cauchy, X = |Cauchy(0, gamma)|, so "
            "gamma = 2 has median gamma = 2, "
            "mode 0 and P(X <= 2) = "
            "(2/pi) arctan(1) = 0.5, not the "
            "unfolded Cauchy median 0 or CDF "
            "0.75, and its mean and variance "
            "do not exist -- folding keeps the "
            "1/x^2 tail, so any finite mean is "
            "wrong however grounded. "
            "Conditional sentences are not "
            "parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes (2/pi) arctan(x/gamma), "
            "so wrong half-Cauchy maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on "
            "a worst step is exactly that "
            "case. Correct claims are counted, "
            "so the rate is null -- not zero "
            "-- when none was stated."),
    }
