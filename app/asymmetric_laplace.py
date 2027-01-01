"""Asymmetric Laplace audit: mu is the mode.

An asymmetric Laplace variable has location
mu, scale sigma and asymmetry kappa, with
density sqrt(2)/(sigma*(kappa + 1/kappa))
times exp(-sqrt(2)*kappa*(x-mu)/sigma) on
the right of mu and exp(sqrt(2)*(x-mu)/
(sigma*kappa)) on the left. The density
peaks at mu, so mode = mu, but kappa tilts
the mass: P(X <= mu) = kappa^2/(1+kappa^2),
mean = mu + sigma/sqrt(2)*(1/kappa - kappa)
and variance = sigma^2*(1+kappa^4)/
(2*kappa^2). kappa = 1 is the symmetric
Laplace with b = sigma/sqrt(2) (variance
sigma^2, mean/median/mode mu). mu = 1,
sigma = 2, kappa = 2: mean -1.1213 (not
mu = 1), variance 8.5 (not sigma^2 = 4),
sd 2.9155 (not sigma = 2), median
-0.3294, mode 1, P(X <= 1) = 0.8 (not the
symmetric 0.5), P(X <= 3) = 0.9882.
Sentence must say asymmetric Laplace
distribution/variable/distributed and
state mu, sigma and kappa; bare
AsymmetricLaplace(1, 2, 2), plain Laplace
and conditional not parsed. "About"
widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

ASYMMETRIC_LAPLACE_KINDS = (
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
    r"\basymmetric[-\s]*laplace(?:ly)?[-\s]*"
    r"(?:distribution|distributed|variable)",
    re.IGNORECASE)
_MU_RE = re.compile(
    rf"(?:\bmu\b|μ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_SIGMA_RE = re.compile(
    rf"(?:\bsigma\b|σ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)
_KAPPA_RE = re.compile(
    rf"(?:\bkappa\b|κ)\s*(?:is|=|:)\s*(?P<value>{_NUM})",
    re.IGNORECASE)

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


def _mean(mu, sigma, kappa):
    return mu + sigma / math.sqrt(2.0) * (1.0 / kappa - kappa)


def _variance(sigma, kappa):
    return sigma * sigma * (1.0 + kappa ** 4) / (2.0 * kappa * kappa)


def _median(mu, sigma, kappa):
    if kappa >= 1.0:
        return (mu + sigma * kappa / math.sqrt(2.0)
                * math.log((1.0 + kappa * kappa)
                           / (2.0 * kappa * kappa)))
    return (mu - sigma / (math.sqrt(2.0) * kappa)
            * math.log((1.0 + kappa * kappa) / 2.0))


def _cdf(x, mu, sigma, kappa):
    if x < mu:
        return (kappa * kappa / (1.0 + kappa * kappa)
                * math.exp(math.sqrt(2.0) * (x - mu)
                           / (sigma * kappa)))
    return (1.0 - 1.0 / (1.0 + kappa * kappa)
            * math.exp(-math.sqrt(2.0) * kappa * (x - mu)
                       / sigma))


def _density(x, mu, sigma, kappa):
    prefactor = math.sqrt(2.0) / (sigma * (kappa + 1.0 / kappa))
    if x >= mu:
        return prefactor * math.exp(
            -math.sqrt(2.0) * kappa * (x - mu) / sigma)
    return prefactor * math.exp(
        math.sqrt(2.0) * (x - mu) / (sigma * kappa))


def _prob(op, x, mu, sigma, kappa):
    if op == "=":
        return 0.0
    cdf = _cdf(x, mu, sigma, kappa)
    if op in ("<=", "≤", "<"):
        return cdf
    return 1.0 - cdf


def _symmetric_cdf(x, mu, sigma):
    # kappa = 1: Laplace with b = sigma/sqrt(2).
    b = sigma / math.sqrt(2.0)
    if x < mu:
        return 0.5 * math.exp((x - mu) / b)
    return 1.0 - 0.5 * math.exp(-(x - mu) / b)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _NAME_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    mu_match = _MU_RE.search(sentence)
    sigma_match = _SIGMA_RE.search(sentence)
    kappa_match = _KAPPA_RE.search(sentence)
    if (mu_match is None or sigma_match is None
            or kappa_match is None):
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
    sigma = _num(sigma_match.group("value"))
    kappa = _num(kappa_match.group("value"))
    if sigma <= 0 or kappa <= 0:
        bad = "sigma" if sigma <= 0 else "kappa"
        value = sigma if sigma <= 0 else kappa
        return [_issue(
            "invalid_configuration", claim,
            f"{bad} = {_fmt(value)} is impossible: "
            "asymmetric Laplace scale sigma and "
            "asymmetry kappa must be positive")]
    mean = _mean(mu, sigma, kappa)
    variance = _variance(sigma, kappa)
    sd = math.sqrt(max(variance, 0.0))
    median = _median(mu, sigma, kappa)
    params = (f"mu = {_fmt(mu)}, sigma = {_fmt(sigma)}, "
              f"kappa = {_fmt(kappa)}")

    for match in px_matches:
        op, raw_x, raw = (match.group("op"),
                          match.group("x"),
                          match.group("value"))
        x = _num(raw_x)
        label = f"P(X {op} {_fmt(x)})"
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, x, mu, sigma, kappa)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        # Symmetric trap: kappa = 1 CDF (b =
        # sigma/sqrt(2)); at x = mu that is the
        # 0.5 split, wrong whenever kappa != 1
        # because P(X <= mu) = kappa^2/(1+kappa^2).
        symmetric = _symmetric_cdf(x, mu, sigma)
        if op in (">=", "≥", ">"):
            symmetric = 1.0 - symmetric
        if x == mu and kappa != 1.0:
            symmetric_trap = (
                symmetric,
                "the symmetric 0.5 split quoted -- "
                "kappa tilts the mass, so P(X <= mu) "
                "= kappa^2/(1+kappa^2), not 1/2 "
                "(that is only the kappa = 1 case)")
        elif kappa != 1.0:
            symmetric_trap = (
                symmetric,
                "the symmetric Laplace CDF (kappa = 1, "
                "b = sigma/sqrt(2)) quoted -- kappa "
                "tilts the two tails at different "
                "rates")
        else:
            symmetric_trap = (None, "")
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            "an asymmetric Laplace CDF splits at mu "
            "with P(X <= mu) = kappa^2/(1+kappa^2) "
            "and exponential tails at rates "
            f"sqrt(2)/(sigma*kappa) and sqrt(2)*kappa/sigma, here {params}",
            [(_density(x, mu, sigma, kappa)
              if op == "=" else None,
              "the density quoted as a point "
              "probability -- an asymmetric Laplace "
              "is continuous, so P(X = x) = 0 at "
              "every point"),
             symmetric_trap if op != "=" else (None, ""),
             (1.0 - expected,
              "the wrong tail -- that is the "
              "probability of the complementary "
              "event")],
            percent="%" in raw)
    if mean_match is not None:
        raw = mean_match.group("value")
        _check(
            results, "wrong_mean", "the mean",
            raw, mean, claim, approx,
            "an asymmetric Laplace mean is mu + "
            "sigma/sqrt(2)*(1/kappa - kappa) -- mu "
            f"is the mode, not the mean, here {params}",
            [(mu if kappa != 1.0 else None,
              "mu quoted as the mean -- mu is the "
              "mode; kappa pulls the mean to "
              "mu + sigma/sqrt(2)*(1/kappa - kappa)"),
             (kappa if kappa != mean else None,
              "kappa quoted as the mean -- kappa "
              "is the asymmetry, not a centre"),
             (median if median != mean else None,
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
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                "an asymmetric Laplace variance is "
                "sigma^2*(1+kappa^4)/(2*kappa^2), "
                f"here {params}",
                [(sigma * sigma if kappa != 1.0 else None,
                  "sigma^2 quoted as the variance -- "
                  "that is only the kappa = 1 "
                  "(symmetric Laplace, b = "
                  "sigma/sqrt(2)) case; kappa != 1 "
                  "inflates it by (1+kappa^4)/"
                  "(2*kappa^2)"),
                 (sigma if sigma != variance else None,
                  "sigma quoted as the variance -- "
                  "sigma is the scale, not a variance"),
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
                "an asymmetric Laplace sd is sigma * "
                "sqrt((1+kappa^4)/(2*kappa^2)), "
                f"here {params}",
                [(sigma if kappa != 1.0 else None,
                  "sigma quoted as the sd -- that "
                  "is only the kappa = 1 (symmetric "
                  "Laplace) case; kappa != 1 widens "
                  "the spread"),
                 (kappa if kappa != sd else None,
                  "kappa quoted as the sd -- kappa "
                  "is the asymmetry, not a spread"),
                 (variance,
                  "the variance quoted as the sd -- "
                  "take the square root")])
    if median_match is not None:
        raw = median_match.group("value")
        _check(
            results, "wrong_median", "the median",
            raw, median, claim, approx,
            "an asymmetric Laplace median solves "
            "the CDF = 1/2 on whichever side of mu "
            f"holds half the mass, here {params}",
            [(mu if kappa != 1.0 else None,
              "mu quoted as the median -- mu is "
              "the mode; P(X <= mu) = "
              "kappa^2/(1+kappa^2), so the median "
              "sits off mu whenever kappa != 1"),
             (kappa if kappa != median else None,
              "kappa quoted as the median -- "
              "kappa is the asymmetry, not a centre"),
             (mean if mean != median else None,
              "the mean quoted as the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        _check(
            results, "wrong_mode", "the mode",
            raw, mu, claim, approx,
            "an asymmetric Laplace density peaks "
            f"at mu itself, here {params}",
            [(kappa if kappa != mu else None,
              "kappa quoted as the mode -- kappa "
              "is the asymmetry, the mode is mu"),
             (sigma if sigma != mu else None,
              "sigma quoted as the mode -- sigma "
              "is the scale, the mode is mu"),
             (mean if mean != mu else None,
              "the mean quoted as the mode"),
             (median if median != mu else None,
              "the median quoted as the mode")])
    return results


def extract_asymmetric_laplace(content: str) -> list[dict]:
    """Stated asymmetric Laplace claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_asymmetric_laplace(step.content)
        results.append({
            "step": step,
            "asymmetric_laplace_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def asymmetric_laplace(traces, *,
                       agent_name: str | None = None,
                       tag: str | None = None,
                       limit: int = 10) -> dict:
    """Audit output steps for wrong asymmetric Laplace maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in ASYMMETRIC_LAPLACE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "asymmetric_laplace_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["asymmetric_laplace_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["asymmetric_laplace_claims_checked"] += checked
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
                "asymmetric_laplace_claims_checked": checked,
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
        checked = agent["asymmetric_laplace_claims_checked"]
        by_agent.append({
            **agent, "asymmetric_laplace_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["asymmetric_laplace_error_rate"] is None,
        -(a["asymmetric_laplace_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_asymmetric_laplace_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_asymmetric_laplace_claims": steps_with_claims,
        "asymmetric_laplace_claims_checked": claims_checked,
        "asymmetric_laplace_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "asymmetric_laplace_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated asymmetric Laplace probability, "
            "mean, variance, standard-deviation, "
            "median and mode claims in output steps "
            "are recomputed from mu, sigma and kappa "
            "stated with them -- mu is the mode, not "
            "the mean, so mu = 1, sigma = 2, "
            "kappa = 2 has mean -1.1213, median "
            "-0.3294, mode 1, variance 8.5, sd "
            "2.9155, P(X <= 1) = 0.8 and "
            "P(X <= 3) = 0.9882, not mu as the mean "
            "or median, sigma^2 = 4 as the variance, "
            "sigma = 2 as the sd or the symmetric "
            "0.5 split however grounded. kappa = 1 "
            "is the symmetric Laplace with "
            "b = sigma/sqrt(2). Conditional "
            "sentences are not parsed. The judge "
            "checks that numbers appear in evidence, "
            "never recomputes the tilted CDF, so "
            "wrong asymmetric Laplace maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a "
            "worst step is exactly that case. "
            "Correct claims are counted, so the "
            "rate is null -- not zero -- when none "
            "was stated."),
    }
