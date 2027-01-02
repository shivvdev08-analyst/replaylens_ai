"""Student's t audit: variance is nu/(nu-2), not 1.

A Student's t variable with nu degrees of freedom
is symmetric about 0 with polynomial tails
|x|^-(nu+1) -- heavier than the normal it
approaches as nu grows. Median = mode = 0 always;
the mean is 0 only for nu > 1 (undefined for
nu <= 1; nu = 1 is exactly Cauchy), and the
variance is nu/(nu-2) only for nu > 2 (infinite
for 1 < nu <= 2, undefined for nu <= 1), so the
sd is sqrt(nu/(nu-2)) > 1, never the normal 1.
"Student's t distribution with nu = 5 degrees of
freedom, so the variance is 1" passes judging
whenever 1 is grounded, even though the variance
is 5/3 = 1.6667, the sd 1.2910, P(X <= 1) =
0.8184 (not the normal 0.8413), P(X <= 0) = 0.5,
and f(0) = 0.3796 (not the normal peak 0.3989);
quoting that density as P(X = 0) confuses a
density with a point probability (always 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation,
median and mode claims (numeric, or
undefined/infinite) and recomputes them from nu
stated in the same sentence. The CDF uses the
regularised incomplete beta function
(continued fraction, stdlib only).

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(nu <= 0, probability outside [0, 1],
negative variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "student's t distribution" (etc.) and state nu
with the claim -- a bare t(a) pair is not parsed,
because t also names a test statistic, and
location/scale (noncentral) forms are not
distinguished; conditional sentences are not
parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

STUDENT_T_KINDS = (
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
    r"memoryless|given\s+that|conditional", re.IGNORECASE)
_NAME_RE = re.compile(
    r"(?<!half )(?<!half-)"
    r"student'?s?\s+t[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_NU_RES = (
    re.compile(
        rf"degrees\s+of\s+freedom\s*(?:nu|ν|df)?\s*"
        rf"(?:is|=|:)\s*(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bnu\b|ν)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?P<value>{_NUM})\s+degrees\s+of\s+freedom",
        re.IGNORECASE),
    re.compile(
        rf"\bdf\s*(?:is|=|:)\s*(?P<value>{_NUM})",
        re.IGNORECASE),
)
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
_UNDEFINED_RE = re.compile(
    r"\b(?P<what>mean|variance|standard\s+deviation)"
    r"\s+(?:is\s+)?(?P<word>undefined|infinite|"
    r"does\s+not\s+exist|doesn't\s+exist)",
    re.IGNORECASE)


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


def _betacf(a, b, x):
    # Continued fraction for incomplete beta (NR).
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = (-(a + m) * (qab + m) * x
              / ((a + m2) * (qap + m2)))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a)
        - math.lgamma(b) + a * math.log(x)
        + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _cdf(x, nu):
    if x == 0:
        return 0.5
    xb = nu / (nu + x * x)
    ib = _betainc(nu / 2.0, 0.5, xb)
    return 1.0 - 0.5 * ib if x > 0 else 0.5 * ib


def _density(x, nu):
    return math.exp(
        math.lgamma((nu + 1.0) / 2.0)
        - math.lgamma(nu / 2.0)
        - 0.5 * math.log(nu * math.pi)
        - ((nu + 1.0) / 2.0)
        * math.log1p(x * x / nu))


def _variance(nu):
    return nu / (nu - 2.0)


def _normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _moment_state(what, nu):
    """(state, value): finite/infinite/undefined."""
    if what == "mean":
        return ("finite", 0.0) if nu > 1 else ("undefined", None)
    if nu > 2:
        var = _variance(nu)
        return ("finite", var if what == "variance"
                else math.sqrt(var))
    if nu > 1:
        return ("infinite", None)
    return ("undefined", None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    nu_match = _first(_NU_RES, sentence)
    if nu_match is None:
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
    undefined_matches = list(
        _UNDEFINED_RE.finditer(sentence))
    if (not px_matches and not density_matches
            and mean_match is None
            and variance_match is None and sd_match is None
            and median_match is None and mode_match is None
            and not undefined_matches):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    nu = _num(nu_match.group("value"))
    if nu <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"nu = {_fmt(nu)} is impossible: degrees "
            "of freedom must be positive")]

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
            expected = _cdf(x, nu)
        else:
            expected = 1.0 - _cdf(x, nu)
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
            f"Student's t distribution with nu = "
            f"{_fmt(nu)}: symmetric about 0 with "
            "polynomial tails, so P(X <= 0) = 0.5 "
            "and more mass sits in the tails than "
            "a standard normal (P(X <= 1) = 0.8184 "
            "at nu = 5, not 0.8413)",
            [(_density(x, nu) if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             ((_normal_cdf(x) if op in ("<=", "≤", "<")
               else 1.0 - _normal_cdf(x))
              if op != "=" else None,
              "the standard normal CDF quoted as the "
              "t CDF -- the t tails are heavier, so "
              "less mass lies within any finite "
              "distance of 0; the normal is only the "
              "nu -> infinity limit"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "by symmetry P(X <= x) = P(X >= -x)")],
            percent="%" in raw)
    for m in density_matches:
        x, raw = _num(m.group("x")), m.group("value")
        label = f"the density f({_fmt(x)})"
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a density of {_fmt(_num(raw))} is "
                "impossible: densities are never negative "
                f"(here {label} = "
                f"{_fmt(_density(x, nu))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, nu), claim, approx,
            "a Student's t density is "
            "Gamma((nu+1)/2)/(sqrt(nu pi) "
            "Gamma(nu/2)) (1 + x^2/nu)^(-(nu+1)/2), "
            "peaking at x = 0 below the normal peak",
            [(_cdf(x, nu),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (1.0 / math.sqrt(2.0 * math.pi)
              * math.exp(-x * x / 2.0),
              "the standard normal density quoted as "
              "the t density -- the t peak is lower "
              "and its tails heavier; the normal is "
              "only the nu -> infinity limit")])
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
        state, value = _moment_state(what, nu)
        if state != "finite":
            detail = (
                f"the {what} is {state}, not "
                f"{_fmt(claimed)} (nu = {_fmt(nu)}: "
                "the mean exists only for nu > 1 and "
                "the variance only for nu > 2 -- "
                "nu = 1 is exactly Cauchy, whose mean "
                "is undefined; symmetry about 0 does "
                "not create a mean)")
            if claimed == 1.0 and what != "mean":
                detail += (
                    "; that is 1, the standard normal "
                    f"{what}, quoted for a t variable "
                    "whose spread is larger -- and "
                    "here not even finite")
            results.append(_issue(kind, claim, detail))
            continue
        traps = []
        if what == "mean":
            workings = (
                "a Student's t mean is 0 for nu > 1: "
                "symmetry about 0 with tails thin "
                "enough for the integral to converge")
            traps = [(nu,
                      "nu quoted as the mean -- nu is "
                      "the degrees of freedom (tail "
                      "weight), not a location; the "
                      "centre is 0")]
        elif what == "variance":
            workings = (
                "a Student's t variance is "
                "nu/(nu-2) for nu > 2, always above "
                "the normal 1 and falling to it as "
                "nu grows")
            traps = [(1.0,
                      "1 quoted as the variance -- "
                      "that is the standard normal "
                      "variance; the heavier t tails "
                      "give nu/(nu-2) > 1"),
                     (math.sqrt(value),
                      "the sd sqrt(nu/(nu-2)) quoted "
                      "as the variance -- square it")]
        else:
            workings = (
                "a Student's t sd is "
                "sqrt(nu/(nu-2)) for nu > 2, always "
                "above the normal 1")
            traps = [(1.0,
                      "1 quoted as the sd -- that is "
                      "the standard normal sd; the "
                      "heavier t tails give "
                      "sqrt(nu/(nu-2)) > 1"),
                     (value * value,
                      "the variance nu/(nu-2) quoted "
                      "as the sd -- take its square "
                      "root")]
        _check(results, kind, f"the {what}", raw, value,
               claim, approx, workings, traps)
    for m in undefined_matches:
        what = " ".join(m.group("what").lower().split())
        word = " ".join(m.group("word").lower().split())
        kind = {"mean": "wrong_mean",
                "variance": "wrong_variance",
                "standard deviation":
                    "wrong_standard_deviation"}[what]
        state, value = _moment_state(what, nu)
        claimed_state = ("infinite" if word == "infinite"
                         else "undefined")
        if claimed_state == state:
            results.append({"kind": None, "claim": claim})
        elif state == "finite":
            results.append(_issue(
                kind, claim,
                f"the {what} is {_fmt(value)}, not "
                f"{claimed_state} (nu = {_fmt(nu)}: "
                "the mean exists for nu > 1 and the "
                "variance for nu > 2)"))
        else:
            results.append(_issue(
                kind, claim,
                f"the {what} is {state}, not "
                f"{claimed_state} (nu = {_fmt(nu)}: "
                "undefined for nu <= 1, infinite "
                "variance for 1 < nu <= 2 -- the "
                "words are not interchangeable)"))
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), 0.0, claim,
            approx,
            "a Student's t median is 0 for every nu: "
            "half the mass lies on each side, even "
            "when the mean does not exist",
            [(nu,
              "nu quoted as the median -- nu is the "
              "degrees of freedom; the distribution "
              "is centred at 0")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), 0.0, claim,
            approx,
            "a Student's t density peaks at x = 0 "
            "for every nu",
            [(nu,
              "nu quoted as the mode -- nu is the "
              "degrees of freedom; the density peaks "
              "at 0")])
    return results


def extract_student_t(content: str) -> list[dict]:
    """Stated Student's t-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_student_t(step.content)
        results.append({
            "step": step,
            "student_t_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def student_t(traces, *,
              agent_name: str | None = None,
              tag: str | None = None,
              limit: int = 10) -> dict:
    """Audit output steps for wrong Student's t maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in STUDENT_T_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "student_t_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["student_t_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["student_t_claims_checked"] += checked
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
                "student_t_claims_checked": checked,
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
        checked = agent["student_t_claims_checked"]
        by_agent.append({
            **agent, "student_t_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["student_t_error_rate"] is None,
        -(a["student_t_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_student_t_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_student_t_claims": steps_with_claims,
        "student_t_claims_checked": claims_checked,
        "student_t_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "student_t_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Student's t tail/point-"
            "probability, density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from nu stated with them -- so a "
            "Student's t distribution with nu = 5 "
            "degrees of freedom has mean/median/"
            "mode 0, variance nu/(nu-2) = 1.6667, "
            "sd 1.2910, P(X <= 1) = 0.8184 and "
            "f(0) = 0.3796, not variance 1 or "
            "P(X <= 1) = 0.8413 (those are the "
            "standard normal, the nu -> infinity "
            "limit). The mean exists only for "
            "nu > 1 and the variance only for "
            "nu > 2 (nu = 1 is Cauchy). A bare "
            "t(a) pair is not parsed, because t "
            "also names a test statistic, and "
            "location/scale forms are not "
            "distinguished; conditional sentences "
            "are not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes nu/(nu-2) or the t CDF, "
            "so wrong Student's t maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when "
            "none was stated."),
    }
