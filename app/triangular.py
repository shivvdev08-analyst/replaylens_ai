"""Triangular-distribution audit: mean is not midpoint.

A triangular variable on [a, b] with mode c
(a <= c <= b) has a density that rises linearly
from 0 at a to 2/(b-a) at c, then falls linearly
to 0 at b. Its mean is (a+b+c)/3, variance is
(a^2+b^2+c^2-ab-ac-bc)/18, mode is c, and the
median is piecewise -- none of them is the
midpoint (a+b)/2 unless c is the midpoint
(symmetric case). "Triangular distribution with
a = 0, b = 10, c = 2, so the mean is 5" passes
judging whenever 5 is grounded, even though the
mean is 4, the variance 4.6667, the sd 2.1602,
the median 3.6754, the mode 2, P(X <= 2) = 0.2,
P(X <= 5) = 0.6875 and f(2) = 0.2; quoting the
uniform density 1/(b-a) = 0.1 or uniform variance
(b-a)^2/12 confuses it with a uniform variable,
and any mass outside [a, b] is invented.

This audit extracts stated tail/point-
probability, density, mean, variance,
standard-deviation, median and mode claims and
recomputes them from a, b and c stated in the
same sentence (named a/b/c, minimum/maximum/
peak, or Triangular(a, b, c) = min, max, mode
after the name). CDF and median are the exact
piecewise-quadratic forms (stdlib only).

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration (a >= b,
c outside [a, b], probability outside [0, 1],
negative variance/sd/density, median/mode
outside [a, b]).

Correct claims are counted, so the error rate
is null when none stated. Honest scope: sentence
must say "triangular distribution" (etc.) and
state all of a, b, c with the claim; conditional
sentences are not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

TRIANGULAR_KINDS = (
    "wrong_probability", "wrong_density",
    "wrong_mean", "wrong_variance",
    "wrong_standard_deviation", "wrong_median",
    "wrong_mode", "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"\btriangular[-\s]*(?:distribution|distributed)\b",
    re.IGNORECASE)
_TRIPLE_RE = re.compile(
    rf"\btriangular\(\s*(?P<a>{_NUM})\s*,\s*"
    rf"(?P<b>{_NUM})\s*,\s*(?P<c>{_NUM})\s*\)",
    re.IGNORECASE)


def _param_res(names):
    alt = "|".join(names)
    return (
        re.compile(
            rf"(?:{alt})\s*(?:is|=|:)\s*(?P<value>{_NUM})",
            re.IGNORECASE),
        re.compile(
            rf"(?P<value>{_NUM})\s+(?:{alt})\b",
            re.IGNORECASE),
    )


_A_RES = _param_res((
    r"\ba\b", r"minimum", r"lower\s+(?:bound|limit|endpoint)"))
_B_RES = _param_res((
    r"\bb\b", r"maximum", r"upper\s+(?:bound|limit|endpoint)"))
_C_RES = _param_res((
    r"\bc\b", r"peak", r"most\s+likely\s+value"))
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_DENSITY_RES = (
    re.compile(
        rf"\bf\(\s*(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"density\s+(?:at\s+)?(?:x\s*=\s*)?(?P<x>{_NUM})"
        rf"\s*(?:is|was|=|:)\s*{_APPROX}(?P<value>{_NUM})",
        re.IGNORECASE),
)
_MEAN_RE = re.compile(
    r"\bmean\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_VARIANCE_RE = re.compile(
    r"\bvariance\s*(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_SD_RE = re.compile(
    r"(?:standard\s+deviation|(?-i:\bSD\b))\s*"
    r"(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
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


def _cdf(x, a, b, c):
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    if x <= c:
        return (x - a) ** 2 / ((b - a) * (c - a)) if c > a else 0.0
    return 1.0 - (b - x) ** 2 / ((b - a) * (b - c)) if b > c else 1.0


def _density(x, a, b, c):
    if x < a or x > b:
        return 0.0
    if x <= c:
        return (2.0 * (x - a) / ((b - a) * (c - a))
                if c > a else 2.0 / (b - a))
    return (2.0 * (b - x) / ((b - a) * (b - c))
            if b > c else 2.0 / (b - a))


def _mean(a, b, c):
    return (a + b + c) / 3.0


def _variance(a, b, c):
    return (a * a + b * b + c * c
            - a * b - a * c - b * c) / 18.0


def _median(a, b, c):
    if c >= (a + b) / 2.0:
        return a + math.sqrt((b - a) * (c - a) / 2.0)
    return b - math.sqrt((b - a) * (b - c) / 2.0)


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    triple = _TRIPLE_RE.search(sentence)
    a_match = _first(_A_RES, sentence)
    b_match = _first(_B_RES, sentence)
    c_match = _first(_C_RES, sentence)
    if triple is not None and a_match is None:
        a, b, c = (_num(triple.group("a")),
                   _num(triple.group("b")),
                   _num(triple.group("c")))
    elif a_match and b_match and c_match:
        a, b, c = (_num(a_match.group("value")),
                   _num(b_match.group("value")),
                   _num(c_match.group("value")))
    else:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    density_matches = [
        m for pat in _DENSITY_RES
        for m in pat.finditer(sentence)]
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and not density_matches
            and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    if a >= b or not (a <= c <= b):
        return [_issue(
            "invalid_configuration", claim,
            f"a = {_fmt(a)}, b = {_fmt(b)}, "
            f"c = {_fmt(c)} is impossible: a triangular "
            "distribution needs a < b and the mode c "
            "between a and b inclusive")]
    midpoint = (a + b) / 2.0
    symmetric = abs(c - midpoint) < 1e-12
    base = (f"triangular distribution on "
            f"[{_fmt(a)}, {_fmt(b)}] with mode "
            f"c = {_fmt(c)}")

    for m in px_matches:
        op, raw_x, raw = (m.group("op"), m.group("x"),
                          m.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if op == "=":
            expected = 0.0
        elif op in ("<=", "≤", "<"):
            expected = _cdf(x, a, b, c)
        else:
            expected = 1.0 - _cdf(x, a, b, c)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        dens = _density(x, a, b, c)
        uniform_cdf = min(1.0, max(0.0, (x - a) / (b - a)))
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"{base}: the CDF is piecewise quadratic "
            "(area under a tent peaking at c), so "
            "P(X <= c) = (c-a)/(b-a) and no mass lies "
            f"outside [{_fmt(a)}, {_fmt(b)}]",
            [(dens if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (uniform_cdf if op in ("<=", "≤", "<")
              and not symmetric else None,
              "the uniform CDF (x-a)/(b-a) quoted -- "
              "that is a flat density; the triangular "
              "tent puts more area near the mode c"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x")],
            percent="%" in raw)
    for m in density_matches:
        x, raw = _num(m.group("x")), m.group("value")
        label = f"the density f({_fmt(x)})"
        expected = _density(x, a, b, c)
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never "
                "negative"))
            continue
        _check(
            results, "wrong_density", label, raw,
            expected, claim, approx,
            "a triangular density rises linearly from "
            "0 at a to 2/(b-a) at the mode c, then "
            "falls linearly to 0 at b",
            [(1.0 / (b - a) if not symmetric else None,
              "the uniform density 1/(b-a) quoted -- "
              "the tent peaks at twice that, 2/(b-a), "
              "so its area is 1"),
             (_cdf(x, a, b, c),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x")])
    for what, match, kind in (
            ("mean", mean_match, "wrong_mean"),
            ("variance", variance_match, "wrong_variance"),
            ("standard deviation", sd_match,
             "wrong_standard_deviation")):
        if match is None:
            continue
        raw = match.group("value")
        claimed = _num(raw)
        if what != "mean" and claimed < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a {what} of {_fmt(claimed)} is "
                f"impossible: {what}s are never "
                "negative"))
            continue
        var = _variance(a, b, c)
        value = {"mean": _mean(a, b, c),
                 "variance": var,
                 "standard deviation": math.sqrt(var)}[what]
        if what == "mean":
            workings = ("a triangular mean is "
                        "(a+b+c)/3 -- the mode pulls it "
                        "away from the midpoint")
            traps = [(midpoint if not symmetric else None,
                      "the midpoint (a+b)/2 quoted as "
                      "the mean -- that holds only when "
                      "c is the midpoint (symmetric); "
                      "here the mean is (a+b+c)/3"),
                     (c, "the mode c quoted as the mean -- "
                      "the peak is not the balance point"),
                     (_median(a, b, c),
                      "the median quoted as the mean -- "
                      "they differ unless symmetric")]
        elif what == "variance":
            workings = ("a triangular variance is "
                        "(a^2+b^2+c^2-ab-ac-bc)/18")
            traps = [((b - a) ** 2 / 12.0,
                      "the uniform variance (b-a)^2/12 "
                      "quoted -- the tent is more "
                      "concentrated than a flat density"),
                     (math.sqrt(var),
                      "the sd quoted as the variance -- "
                      "square it")]
        else:
            workings = ("a triangular sd is the square "
                        "root of (a^2+b^2+c^2-ab-ac-bc)/18")
            traps = [(var,
                      "the variance quoted as the sd -- "
                      "take its square root"),
                     ((b - a) / math.sqrt(12.0),
                      "the uniform sd (b-a)/sqrt(12) "
                      "quoted -- the tent is more "
                      "concentrated")]
        _check(results, kind, f"the {what}", raw, value,
               claim, approx, workings, traps)
    if median_match is not None:
        raw = median_match.group("value")
        if not (a <= _num(raw) <= b):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a median of {_fmt(_num(raw))} is "
                f"impossible: it must lie in "
                f"[{_fmt(a)}, {_fmt(b)}]"))
        else:
            _check(
                results, "wrong_median", "the median",
                raw, _median(a, b, c), claim, approx,
                "a triangular median is piecewise: "
                "a+sqrt((b-a)(c-a)/2) when c is in the "
                "upper half, else b-sqrt((b-a)(b-c)/2)",
                [(midpoint if not symmetric else None,
                  "the midpoint (a+b)/2 quoted as the "
                  "median -- that holds only when c "
                  "is the midpoint (symmetric)"),
                 (c, "the mode c quoted as the median -- "
                  "half the area lies on each side of "
                  "the median, not of the peak"),
                 (_mean(a, b, c),
                  "the mean (a+b+c)/3 quoted as the "
                  "median -- they differ unless "
                  "symmetric")])
    if mode_match is not None:
        raw = mode_match.group("value")
        if not (a <= _num(raw) <= b):
            results.append(_issue(
                "invalid_configuration", claim,
                f"a mode of {_fmt(_num(raw))} is "
                f"impossible: it must lie in "
                f"[{_fmt(a)}, {_fmt(b)}]"))
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, c, claim, approx,
                "a triangular mode is c by definition "
                "-- the peak of the tent",
                [(midpoint if not symmetric else None,
                  "the midpoint (a+b)/2 quoted as the "
                  "mode -- the peak is at c, the "
                  "midpoint only when symmetric"),
                 (_mean(a, b, c),
                  "the mean quoted as the mode -- the "
                  "peak is at c")])
    return results


def extract_triangular(content: str) -> list[dict]:
    """Stated triangular-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_triangular(step.content)
        results.append({
            "step": step,
            "triangular_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def triangular(traces, *,
               agent_name: str | None = None,
               tag: str | None = None,
               limit: int = 10) -> dict:
    """Audit output steps for wrong triangular maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in TRIANGULAR_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "triangular_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["triangular_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["triangular_claims_checked"] += checked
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
                "triangular_claims_checked": checked,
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
        checked = agent["triangular_claims_checked"]
        by_agent.append({
            **agent, "triangular_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["triangular_error_rate"] is None,
        -(a["triangular_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_triangular_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_triangular_claims": steps_with_claims,
        "triangular_claims_checked": claims_checked,
        "triangular_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "triangular_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated triangular-distribution tail/point-"
            "probability, density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from a, b and c stated with them -- so "
            "a triangular distribution with a = 0, "
            "b = 10, c = 2 has mean (a+b+c)/3 = 4, "
            "variance 4.6667, sd 2.1602, median "
            "3.6754, mode 2, P(X <= 2) = 0.2, "
            "P(X <= 5) = 0.6875 and f(2) = 0.2, not "
            "mean/median 5 (the midpoint (a+b)/2, "
            "correct only when c is the midpoint) "
            "or the uniform density/variance. No "
            "mass lies outside [a, b]. Conditional "
            "sentences are not parsed. The judge "
            "checks that numbers appear in evidence, "
            "never recomputes (a+b+c)/3 or the "
            "piecewise CDF, so wrong triangular "
            "maths passes judging whenever its "
            "numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
