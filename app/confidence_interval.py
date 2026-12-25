"""Confidence-interval audit: SE is not SD.

Interval readouts confuse spread of the data with
uncertainty of the mean: "mean 50, standard deviation
10, sample size 100, so the 95% confidence interval is
[40, 60]" passes judging whenever 40 and 60 are
grounded, even though [40, 60] is mean +/- one standard
deviation. The standard error is 10/sqrt(100) = 1, the
95% margin of error is 1.96 x 1 = 1.96, and the interval
is [48.04, 51.96] (a margin of 1 is one standard error,
roughly a 68% interval; 19.6 multiplies 1.96 by the SD
instead of the SE; 3.92 is the full width, not the
margin).

This audit extracts stated claims from output steps and
recomputes them from the mean, standard deviation and
sample size stated in the same sentence, using the
normal (z) interval mean +/- z x SD/sqrt(n):

- ``wrong_standard_error`` -- SD / sqrt(n). The SD
  itself and SD / n named as traps.
- ``wrong_margin_of_error`` -- z x SE at the stated
  confidence level (95% unless stated). One SE, z x SD
  and the full interval width named as traps.
- ``wrong_confidence_interval`` -- a stated [lower,
  upper] pair or lower/upper bound. Mean +/- SD and
  mean +/- SE named as traps.
- ``invalid_configuration`` -- negative SD/SE/margin,
  sample size below 1, a confidence level outside
  (0%, 100%), or a lower bound above the upper bound.

Correct claims are counted too, so the error rate has a
denominator (``confidence_interval_error_rate`` is null
when none was stated). Honest scope: normal/z interval
for a mean with mean, SD and n in one sentence;
t-intervals (wider for small n), proportion intervals
and bootstrap intervals are not parsed. "About" widens
tolerance to 5%; otherwise tolerance is half a unit of
the last decimal shown.
"""
from __future__ import annotations

import math
import re
from statistics import NormalDist

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

CONFIDENCE_INTERVAL_KINDS = (
    "wrong_standard_error",
    "wrong_margin_of_error",
    "wrong_confidence_interval",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"confidence\s+interval|standard\s+error|"
    r"margin\s+of\s+error|\bCI\b|lower\s+bound|"
    r"upper\s+bound|±|\+/-",
    re.IGNORECASE)
_MEAN_RE = re.compile(
    r"\b(?:sample\s+)?mean\s*(?:is|was|=|:|of)?\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_SD_RE = re.compile(
    r"\b(?:standard\s+deviation|std\.?\s*dev\.?|sd)\s*"
    rf"(?:is|was|=|:|of)?\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_N_RES = [
    re.compile(r"\bsample\s+size\s*(?:is|was|=|:|of)?\s*"
               r"(?P<value>\d[\d,]*)", re.IGNORECASE),
    re.compile(r"\bn\s*=\s*(?P<value>\d[\d,]*)",
               re.IGNORECASE),
    re.compile(r"\bsample\s+of\s+(?P<value>\d[\d,]*)",
               re.IGNORECASE),
    re.compile(r"\b(?P<value>\d[\d,]*)\s+"
               r"(?:observations|samples|respondents|"
               r"participants)\b", re.IGNORECASE),
]
_SE_RE = re.compile(
    r"\b(?:standard\s+error(?:\s+of\s+the\s+mean)?|SE)\s*"
    rf"(?:is|was|=|:|of)?\s*{_APPROX}(?P<value>{_NUM})",
    re.IGNORECASE)
_MARGIN_RE = re.compile(
    r"\bmargin\s+of\s+error\s*(?:is|was|=|:|of)?\s*"
    rf"{_APPROX}(?:±|\+/-)?\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_PM_RE = re.compile(
    rf"(?P<centre>{_NUM})\s*(?:±|\+/-)\s*"
    rf"(?P<value>{_NUM})")
_CI_RE = re.compile(
    r"\b(?:(?P<level>\d+(?:\.\d+)?)\s*%\s*)?"
    r"(?:confidence\s+interval|CI)\s*"
    r"(?:is|was|=|:)?\s*(?:\[|\(|from\s+)?\s*"
    rf"(?P<lower>{_NUM})\s*(?:,|to|–|—|-)\s*"
    rf"(?P<upper>{_NUM})\s*(?:\]|\))?",
    re.IGNORECASE)
_BOUND_RE = re.compile(
    r"\b(?P<which>lower|upper)\s+bound\s*"
    rf"(?:is|was|=|:|of)?\s*{_APPROX}(?P<value>{_NUM})",
    re.IGNORECASE)
_LEVEL_RE = re.compile(
    r"\b(?P<level>\d+(?:\.\d+)?)\s*%\s*"
    r"(?:confidence|CI\b|margin)", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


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


def _verdict(kind, label, raw, claim, approx, expected,
             workings, traps):
    claimed = _num(raw)
    tolerance = _tolerance(raw, 1.0, expected, approx)
    if abs(claimed - expected) <= tolerance:
        return {"kind": None, "claim": claim}
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance, expected, traps)
    return _issue(kind, claim, detail)


def _inputs(sentence):
    mean = _MEAN_RE.search(sentence)
    sd = _SD_RE.search(sentence)
    n = None
    for pattern in _N_RES:
        match = pattern.search(sentence)
        if match:
            n = int(_num(match.group("value")))
            break
    if not (mean and sd and n is not None):
        return None
    return _num(mean.group("value")), \
        _num(sd.group("value")), n


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    level_match = _LEVEL_RE.search(sentence)
    level = (_num(level_match.group("level")) / 100.0
             if level_match else 0.95)

    matches = []
    for pattern, kind in ((_SE_RE, "se"),
                          (_MARGIN_RE, "margin"),
                          (_CI_RE, "ci"),
                          (_BOUND_RE, "bound")):
        matches.extend((m.start(), kind, m)
                       for m in pattern.finditer(sentence))
    # A bare "mean +/- x" is a margin claim only when no
    # explicit margin/CI claim already covers it.
    if not any(kind in ("margin", "ci")
               for _, kind, _ in matches):
        matches.extend((m.start(), "pm", m)
                       for m in _PM_RE.finditer(sentence))
    if not matches:
        return []

    inputs = _inputs(sentence)
    invalid = None
    values = None
    workings = ""
    if not 0.0 < level < 1.0:
        invalid = (f"a confidence level of "
                   f"{_fmt(level * 100)}% is impossible: "
                   "it must lie between 0% and 100%")
    elif inputs is not None:
        mean, sd, n = inputs
        if sd < 0:
            invalid = (f"the standard deviation cannot "
                       f"be {_fmt(sd)}: spread is never "
                       "negative")
        elif n < 1:
            invalid = (f"a sample size of {_fmt(n)} "
                       "cannot give a standard error: "
                       "there is nothing to average")
        else:
            z = NormalDist().inv_cdf((1 + level) / 2)
            se = sd / math.sqrt(n)
            margin = z * se
            values = {
                "mean": mean, "sd": sd, "n": n, "z": z,
                "se": se, "margin": margin,
                "lower": mean - margin,
                "upper": mean + margin,
                "sd_over_n": sd / n,
                "z_sd": z * sd, "width": 2 * margin,
                "lower_sd": mean - sd,
                "upper_sd": mean + sd,
                "lower_se": mean - se,
                "upper_se": mean + se,
            }
            workings = (
                f"mean {_fmt(mean)}, SD {_fmt(sd)}, "
                f"n {_fmt(n)}: SE = {_fmt(sd)}/sqrt"
                f"({_fmt(n)}) = {_fmt(se)}, "
                f"{_fmt(level * 100)}% margin = "
                f"{_fmt(z)} x SE = {_fmt(margin)}")

    found = []
    for pos, kind, match in sorted(matches):
        if kind == "ci":
            lower_raw, upper_raw = (match.group("lower"),
                                    match.group("upper"))
            lower, upper = _num(lower_raw), _num(upper_raw)
            if lower > upper:
                found.append((pos, _issue(
                    "invalid_configuration", claim,
                    f"the interval [{_fmt(lower)}, "
                    f"{_fmt(upper)}] has its lower bound "
                    "above its upper bound")))
                continue
            if invalid:
                found.append((pos, _issue(
                    "invalid_configuration", claim, invalid)))
                continue
            if values is None:
                continue
            results = [
                _verdict(
                    "wrong_confidence_interval",
                    "the lower bound", lower_raw, claim,
                    approx, values["lower"], workings,
                    [(values["lower_sd"],
                      "mean - SD, not the interval bound "
                      "-- the interval uses the standard "
                      "error, SD/sqrt(n), not the SD"),
                     (values["lower_se"],
                      "mean - one standard error (roughly "
                      "a 68% interval), not the stated "
                      "confidence bound")]),
                _verdict(
                    "wrong_confidence_interval",
                    "the upper bound", upper_raw, claim,
                    approx, values["upper"], workings,
                    [(values["upper_sd"],
                      "mean + SD, not the interval bound "
                      "-- the interval uses the standard "
                      "error, SD/sqrt(n), not the SD"),
                     (values["upper_se"],
                      "mean + one standard error (roughly "
                      "a 68% interval), not the stated "
                      "confidence bound")]),
            ]
            bad = [r for r in results if r["kind"]]
            # One claim, one verdict: correct pair counts
            # once, a wrong pair is one error naming both.
            if not bad:
                found.append((pos, {"kind": None,
                                    "claim": claim}))
            else:
                found.append((pos, _issue(
                    "wrong_confidence_interval", claim,
                    "; ".join(r["detail"] for r in bad))))
            continue

        raw = match.group("value")
        claimed = _num(raw)
        if kind == "se":
            name, key = "the standard error", "se"
            error_kind = "wrong_standard_error"
            traps = []
            if values:
                traps = [
                    (values["sd"],
                     "the standard deviation itself -- "
                     "the standard error divides it by "
                     "sqrt(n)"),
                    (values["sd_over_n"],
                     "SD / n -- the standard error "
                     "divides by sqrt(n), not n")]
            neg = claimed < 0
        elif kind in ("margin", "pm"):
            name, key = "the margin of error", "margin"
            error_kind = "wrong_margin_of_error"
            traps = []
            if values:
                traps = [
                    (values["se"],
                     "one standard error (roughly a 68% "
                     "interval), not the stated "
                     "confidence margin -- multiply the "
                     "SE by z"),
                    (values["z_sd"],
                     "z x SD -- the margin multiplies z "
                     "by the standard error, SD/sqrt(n), "
                     "not by the SD"),
                    (values["width"],
                     "the full interval width -- the "
                     "margin of error is the half-width, "
                     "mean +/- margin"),
                    (values["sd"],
                     "the standard deviation itself, "
                     "not the margin of error")]
            neg = claimed < 0
        else:  # bound
            which = match.group("which").lower()
            name, key = f"the {which} bound", which
            error_kind = "wrong_confidence_interval"
            traps = []
            if values:
                sign = "-" if which == "lower" else "+"
                traps = [
                    (values[f"{which}_sd"],
                     f"mean {sign} SD, not the interval "
                     "bound -- the interval uses the "
                     "standard error, SD/sqrt(n)"),
                    (values[f"{which}_se"],
                     f"mean {sign} one standard error "
                     "(roughly a 68% interval), not the "
                     "stated confidence bound")]
            neg = False
        if neg:
            found.append((pos, _issue(
                "invalid_configuration", claim,
                f"{name} cannot be {_fmt(claimed)}: "
                "it is a magnitude, never negative")))
        elif invalid:
            found.append((pos, _issue(
                "invalid_configuration", claim, invalid)))
        elif values is not None:
            found.append((pos, _verdict(
                error_kind, name, raw, claim, approx,
                values[key], workings, traps)))
    return [result for _, result in sorted(found)]


def extract_confidence_interval(content: str) -> list[dict]:
    """Stated confidence-interval claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step confidence-interval issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_confidence_interval(step.content)
        results.append({
            "step": step,
            "confidence_interval_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def confidence_interval(traces, *,
                        agent_name: str | None = None,
                        tag: str | None = None,
                        limit: int = 10) -> dict:
    """Audit output steps for wrong interval maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in CONFIDENCE_INTERVAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "confidence_interval_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "confidence_interval_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["confidence_interval_claims_checked"] \
                    += checked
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
                "confidence_interval_claims_checked": checked,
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
        checked = agent["confidence_interval_claims_checked"]
        by_agent.append({
            **agent, "confidence_interval_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["confidence_interval_error_rate"] is None,
        -(a["confidence_interval_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_confidence_interval_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_confidence_interval_claims":
            steps_with_claims,
        "confidence_interval_claims_checked": claims_checked,
        "confidence_interval_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "confidence_interval_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated confidence-interval claims in output "
            "steps are recomputed from the mean, standard "
            "deviation and sample size stated with them, "
            "using the normal interval mean +/- z x "
            "SD/sqrt(n) -- so mean 50, SD 10, n 100 has "
            "standard error 1, 95% margin of error 1.96 "
            "and interval [48.04, 51.96] ([40, 60] is "
            "mean +/- SD, a margin of 1 is one standard "
            "error, 19.6 is z x SD and 3.92 is the full "
            "width, not the margin). t-intervals, "
            "proportion intervals and bootstrap intervals "
            "are not parsed. The judge checks that numbers "
            "appear in evidence, never divides by sqrt(n), "
            "so wrong interval maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly "
            "that case. Correct claims are counted, so "
            "the rate is null -- not zero -- when none "
            "was stated."),
    }
