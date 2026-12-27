"""Laplace audit: variance is 2b^2, not b^2.

A Laplace variable with location mu and scale b has
density exp(-|x - mu| / b) / (2b) -- two exponential
tails back to back. "Laplace distribution with
location mu = 2, scale b = 3, so the variance is 9"
passes judging whenever 9 is grounded, even though
the variance is 2b^2 = 18 (each tail contributes
b^2), the sd is b*sqrt(2) = 4.2426 (not b = 3; b is
the mean absolute deviation), mean = median = mode
= mu = 2, P(X <= 5) = 1 - 0.5 exp(-1) = 0.8161 (not
the normal Phi((5 - 2) / 3) = 0.8413), and quoting
the density f(2) = 1 / (2b) = 0.1667 as P(X = 2)
confuses a density with a point probability
(always 0).

This audit extracts stated tail/point-probability,
density, mean, variance, standard-deviation, median
and mode claims and recomputes them from mu and b
stated in the same sentence.

Kinds: wrong_probability, wrong_density,
wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median,
wrong_mode, invalid_configuration
(b <= 0, probability outside [0, 1], negative
variance/sd/density).

Correct claims are counted, so the error rate is
null when none stated. Honest scope: sentence must
say "laplace distribution"/"laplace-distributed"
(etc.) and state location plus scale with the
claim -- a bare Laplace(a, b) pair is not parsed,
because some texts give the scale first;
conditional sentences are not parsed. "About"
widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

LAPLACE_KINDS = (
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
    r"laplace[-\s]*(?:distribution|distributed)",
    re.IGNORECASE)
_MU_RES = (
    re.compile(
        rf"location\s*(?:mu|μ)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_B_RES = (
    re.compile(
        rf"scale\s*(?:b)?\s*(?:is|=|:)\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"\bb\s*(?:is|=|:)\s*(?P<value>{_NUM})",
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


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _cdf(x, mu, b):
    if x < mu:
        return 0.5 * math.exp((x - mu) / b)
    return 1.0 - 0.5 * math.exp(-(x - mu) / b)


def _density(x, mu, b):
    return math.exp(-abs(x - mu) / b) / (2.0 * b)


def _first(patterns, sentence):
    return next(
        (m for pat in patterns
         if (m := pat.search(sentence))), None)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _first(_MU_RES, sentence)
    b_match = _first(_B_RES, sentence)
    if mu_match is None or b_match is None:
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
    mu = _num(mu_match.group("value"))
    b = _num(b_match.group("value"))
    if b <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"mu = {_fmt(mu)}, b = {_fmt(b)} "
            "is impossible: b is the scale "
            "(mean absolute deviation) and must "
            "be positive")]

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
            expected = _cdf(x, mu, b)
        else:
            expected = 1.0 - _cdf(x, mu, b)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        density = _density(x, mu, b)
        normal_trap = _phi((x - mu) / b)
        if op in (">", ">=", "≥"):
            normal_trap = 1.0 - normal_trap
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"Laplace distribution with mu = "
            f"{_fmt(mu)}, b = {_fmt(b)}: "
            "P(X <= x) = 1 - 0.5 exp(-(x - mu) / b) "
            "above mu, 0.5 exp((x - mu) / b) below",
            [(density if op == "=" else None,
              "the density f(x) quoted as P(X = x) -- "
              "a density is a height, not a "
              "probability; a continuous variable hits "
              "any single point with probability 0"),
             (normal_trap if op != "=" else None,
              "the normal answer Phi((x - mu) / "
              "b) -- b is not an sd (the sd is "
              "b*sqrt(2)); the Laplace CDF is "
              "exponential in |x - mu| / b, with "
              "heavier tails than the normal"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of x; "
              "the two tails sum to 1")],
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
                f"{_fmt(_density(x, mu, b))})"))
            continue
        _check(
            results, "wrong_density", label, raw,
            _density(x, mu, b), claim, approx,
            "a Laplace density is "
            "exp(-|x - mu| / b) / (2b), peaking at "
            "1 / (2b) at x = mu",
            [(_cdf(x, mu, b),
              "the CDF P(X <= x) quoted as the density "
              "-- the density is the height at x, the "
              "CDF is the area up to x"),
             (math.exp(-0.5 * ((x - mu) / b) ** 2)
              / (b * math.sqrt(2.0 * math.pi)),
              "the normal density quoted as the "
              "Laplace density -- the Laplace peak is "
              "1 / (2b) and its tails fall like "
              "exp(-|x|), not exp(-x^2)")])
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mu, claim,
            approx,
            "a Laplace mean is the location mu: "
            "the two exponential tails are symmetric "
            "about mu",
            [(b if b != mu else None,
              "b quoted as the mean -- b is the scale "
              "(mean absolute deviation); the mean "
              "is mu")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here it is 2b^2 = "
                f"{_fmt(2.0 * b * b)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, 2.0 * b * b, claim, approx,
                "a Laplace variance is 2b^2: each "
                "exponential tail contributes b^2",
                [(b * b,
                  "b^2 quoted as the variance -- that "
                  "is one tail only; both tails give "
                  "2b^2"),
                 (b * math.sqrt(2.0),
                  "the sd b*sqrt(2) quoted as the "
                  "variance -- square it to get 2b^2")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "standard deviations are never "
                f"negative (here it is b*sqrt(2) = "
                f"{_fmt(b * math.sqrt(2.0))})"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, b * math.sqrt(2.0), claim, approx,
                "a Laplace sd is b*sqrt(2), the square "
                "root of the variance 2b^2",
                [(b,
                  "b quoted as the sd -- b is the mean "
                  "absolute deviation; the sd is "
                  "b*sqrt(2)"),
                 (2.0 * b * b,
                  "the variance 2b^2 quoted as the sd "
                  "-- take its square root, b*sqrt(2)")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), mu, claim,
            approx,
            "a Laplace median is the location mu: "
            "half the mass lies on each side, "
            "P(X <= mu) = 0.5",
            [(b if b != mu else None,
              "b quoted as the median -- b is the "
              "scale (mean absolute deviation); the "
              "median is mu"),
             (mu + b * math.log(2.0),
              "mu + b ln 2 quoted as the median -- "
              "that is the third quartile (75% lies "
              "below it); the median is mu")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), mu, claim,
            approx,
            "a Laplace density peaks at the location "
            "mu, where f(mu) = 1 / (2b)",
            [(b if b != mu else None,
              "b quoted as the mode -- b is the "
              "scale; the density peaks at mu")])
    return results


def extract_laplace(content: str) -> list[dict]:
    """Stated Laplace-distribution claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_laplace(step.content)
        results.append({
            "step": step,
            "laplace_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def laplace(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong Laplace maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in LAPLACE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "laplace_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["laplace_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["laplace_claims_checked"] += checked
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
                "laplace_claims_checked": checked,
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
        checked = agent["laplace_claims_checked"]
        by_agent.append({
            **agent, "laplace_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["laplace_error_rate"] is None,
        -(a["laplace_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_laplace_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_laplace_claims": steps_with_claims,
        "laplace_claims_checked": claims_checked,
        "laplace_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "laplace_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Laplace tail/point-probability, "
            "density, mean, variance, "
            "standard-deviation, median and mode "
            "claims in output steps are recomputed "
            "from mu and b stated with them -- "
            "so a Laplace distribution with mu = 2, "
            "b = 3 has mean, median and mode mu = 2, "
            "variance 2b^2 = 18, sd b*sqrt(2) = "
            "4.2426, P(X <= 5) = 0.8161 and "
            "f(2) = 0.1667, not variance b^2 = 9 "
            "or sd b = 3 (b is the mean absolute "
            "deviation). A bare Laplace(a, b) pair "
            "is not parsed, because some texts give "
            "the scale first; conditional sentences "
            "are not parsed. The judge checks that "
            "numbers appear in evidence, never "
            "recomputes 1 - 0.5 exp(-(x - mu) / b) "
            "or 2b^2, so wrong Laplace maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when none "
            "was stated."),
    }
