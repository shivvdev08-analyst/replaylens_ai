"""Two-piece normal audit: mu is the mode, not the mean.

A two-piece (split) normal joins two
half-normals at mu: scale sigma_left
below mu, sigma_right above it, density
sqrt(2/pi)/(sigma_left + sigma_right) *
exp(-(x-mu)^2/(2 sigma_side^2)). The
join is the mode, but mass splits in
proportion to the scales, so
P(X <= mu) = sigma_left /
(sigma_left + sigma_right), not 0.5
unless the scales match. Mean
mu + sqrt(2/pi)*(sigma_right -
sigma_left), variance
(1 - 2/pi)*(sigma_right - sigma_left)^2
+ sigma_left*sigma_right, median from
the piecewise CDF (closed form via the
normal quantile). mu = 1, sigma_left =
1, sigma_right = 3: mean 2.5958 (not
mu = 1), variance 4.4535 (not the
averaged-scale 4, not sigma_right^2 =
9), sd 2.1103, median 2.2922 (not mu),
mode 1, P(X <= 1) = 0.25 (not 0.5),
P(X <= 4) = 0.7620. Sentence must say
two-piece/split normal distribution/
variable/distributed and state mu,
sigma_left (or sigma_1) and
sigma_right (or sigma_2); bare
TwoPieceNormal(1, 1, 3), plain normal,
skew-normal and conditional not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re
from statistics import NormalDist

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

TWO_PIECE_NORMAL_KINDS = (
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
    r"\b(?:two[-\s]*piece|split)[-\s]*normal(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_MU_RE = re.compile(
    rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_LEFT_RE = re.compile(
    rf"(?:\bsigma[_\s-]?(?:left|1)\b|σ[_\s-]?(?:left|1)|"
    rf"\bleft\s+(?:sigma|scale)\b)\s*(?:is|=|:)\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_RIGHT_RE = re.compile(
    rf"(?:\bsigma[_\s-]?(?:right|2)\b|σ[_\s-]?(?:right|2)|"
    rf"\bright\s+(?:sigma|scale)\b)\s*(?:is|=|:)\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)

_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*\+?"
    rf"(?P<x>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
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
    if not approx and kind == "wrong_probability":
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


def _Phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _mean(mu, left, right):
    return mu + math.sqrt(2.0 / math.pi) * (right - left)


def _variance(left, right):
    return ((1.0 - 2.0 / math.pi) * (right - left) ** 2
            + left * right)


def _cdf(x, mu, left, right):
    total = left + right
    if x < mu:
        return 2.0 * left / total * _Phi((x - mu) / left)
    return (left / total + 2.0 * right / total
            * (_Phi((x - mu) / right) - 0.5))


def _median(mu, left, right):
    # Mass left of mu is left/(left+right); invert
    # the relevant piece with the normal quantile.
    total = left + right
    share = left / total
    if share >= 0.5:
        z = NormalDist().inv_cdf(0.5 * total / (2.0 * left))
        return mu + left * z
    z = NormalDist().inv_cdf(
        0.5 + (0.5 - share) * total / (2.0 * right))
    return mu + right * z


def _density(x, mu, left, right):
    side = left if x < mu else right
    return (math.sqrt(2.0 / math.pi) / (left + right)
            * math.exp(-(x - mu) ** 2 / (2.0 * side ** 2)))


def _prob(op, x, mu, left, right):
    if op == "=":
        return 0.0
    cdf = _cdf(x, mu, left, right)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _MU_RE.search(sentence)
    left_match = _LEFT_RE.search(sentence)
    right_match = _RIGHT_RE.search(sentence)
    if (mu_match is None or left_match is None
            or right_match is None):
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
    mu = _num(mu_match.group("value"))
    left = _num(left_match.group("value"))
    right = _num(right_match.group("value"))
    if left <= 0 or right <= 0:
        bad = "sigma_left" if left <= 0 else "sigma_right"
        value = left if left <= 0 else right
        return [_issue(
            "invalid_configuration", claim,
            f"{bad} = {_fmt(value)} is impossible: "
            "two-piece normal scales must be positive")]
    mean = _mean(mu, left, right)
    variance = _variance(left, right)
    sd = math.sqrt(max(variance, 0.0))
    median = _median(mu, left, right)
    params = (f"mu = {_fmt(mu)}, sigma_left = {_fmt(left)}, "
              f"sigma_right = {_fmt(right)}")

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, mu, left, right)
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
            "a two-piece normal CDF is piecewise -- "
            "mass left of mu is sigma_left / "
            "(sigma_left + sigma_right), each side "
            f"scaled by its own sigma, here {params}",
            [(_density(x, mu, left, right)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- a two-piece normal is "
              "continuous, so P(X = x) = 0 at "
              "every point"),
             (0.5 if x == mu and op != "=" and left != right
              else None,
              "0.5 quoted as if mu were the "
              "midpoint -- mass splits in "
              "proportion to the scales, so "
              "P(X <= mu) = sigma_left / "
              "(sigma_left + sigma_right)"),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        direction = "above" if right > left else "below"
        _check(
            results, "wrong_mean", "the mean",
            raw, mean, claim, approx,
            "a two-piece normal mean is mu + "
            "sqrt(2/pi)*(sigma_right - sigma_left), "
            f"here {params}",
            [(mu if left != right else None,
              "mu quoted as the mean -- mu is "
              "only the join (the mode); the "
              f"wider side pulls the mean {direction} "
              "mu"),
             (median,
              "the median quoted as the mean"),
             (variance,
              "the variance quoted as the mean")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variance is never "
                "negative"))
        else:
            averaged = ((left + right) / 2.0) ** 2
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "a two-piece normal variance is "
                "(1 - 2/pi)*(sigma_right - sigma_left)^2 "
                f"+ sigma_left*sigma_right, here {params}",
                [(averaged if left != right else None,
                  "the averaged scale squared quoted "
                  "as the variance -- averaging the "
                  "two sigmas first is not the "
                  "two-piece variance"),
                 (right * right if left != right else None,
                  "sigma_right^2 quoted as the "
                  "variance -- that is only the "
                  "right piece's scale squared"),
                 (left * left if left != right else None,
                  "sigma_left^2 quoted as the "
                  "variance -- that is only the "
                  "left piece's scale squared"),
                 (sd,
                  "the standard deviation quoted "
                  "as the variance -- square it")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: "
                "it is never negative"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation",
                raw, sd, claim, approx,
                "a two-piece normal sd is the square "
                "root of (1 - 2/pi)*(sigma_right - "
                "sigma_left)^2 + sigma_left*sigma_right, "
                f"here {params}",
                [((left + right) / 2.0 if left != right
                  else None,
                  "the averaged scale quoted as the "
                  "sd -- the two sigmas do not "
                  "average into the sd"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "a two-piece normal median inverts the "
            "piecewise CDF -- mass left of mu is "
            "sigma_left/(sigma_left + sigma_right), "
            f"here {params}",
            [(mu if left != right else None,
              "mu quoted as the median -- mu is "
              "the mode; unequal scales put the "
              "median on the wider side of mu"),
             (mean,
              "the mean quoted as the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mu, claim, approx,
            "a two-piece normal mode is the join "
            f"mu itself, here {params}",
            [(mean if left != right else None,
              "the mean quoted as the mode -- "
              "the density peaks at the join mu, "
              "the mean is pulled to the wider "
              "side"),
             (median if left != right else None,
              "the median quoted as the mode")])
    return results


def extract_two_piece_normal(content: str) -> list[dict]:
    """Stated two-piece normal claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_two_piece_normal(step.content)
        results.append({
            "step": step,
            "two_piece_normal_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def two_piece_normal(traces, *,
                     agent_name: str | None = None,
                     tag: str | None = None,
                     limit: int = 10) -> dict:
    """Audit output steps for wrong two-piece normal maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in TWO_PIECE_NORMAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "two_piece_normal_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["two_piece_normal_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["two_piece_normal_claims_checked"] += checked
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
                "two_piece_normal_claims_checked": checked,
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
        checked = agent["two_piece_normal_claims_checked"]
        by_agent.append({
            **agent, "two_piece_normal_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["two_piece_normal_error_rate"] is None,
        -(a["two_piece_normal_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_two_piece_normal_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_two_piece_normal_claims": steps_with_claims,
        "two_piece_normal_claims_checked": claims_checked,
        "two_piece_normal_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "two_piece_normal_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated two-piece normal probability, "
            "mean, variance, standard-deviation, "
            "median and mode claims in output "
            "steps are recomputed from mu, "
            "sigma_left and sigma_right stated "
            "with them -- mu is only the join "
            "(the mode), so mu = 1, sigma_left "
            "= 1, sigma_right = 3 has mean "
            "2.5958, variance 4.4535, sd 2.1103, "
            "median 2.2922, mode 1 and "
            "P(X <= 1) = 0.25, not mu = 1 as "
            "mean/median, the averaged-scale "
            "variance 4, sigma_right^2 = 9 or "
            "0.5 however grounded. Conditional "
            "sentences are not parsed. The "
            "judge checks that numbers appear "
            "in evidence, never recomputes the "
            "piecewise CDF, so wrong two-piece "
            "normal maths passes judging "
            "whenever its numbers are grounded "
            "-- judge_passed=true on a worst "
            "step is exactly that case. Correct "
            "claims are counted, so the rate "
            "is null -- not zero -- when none "
            "was stated."),
    }
