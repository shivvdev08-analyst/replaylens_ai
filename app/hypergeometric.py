"""Hypergeometric audit: sampling without replacement.

Hypergeometric counts successes in n draws without
replacement from a population of N containing K
successes. Its classic trap is treating the draws as
independent (binomial): "hypergeometric with N = 20,
K = 5, n = 4, so the variance is 0.75" passes judging
whenever 0.75 is grounded, even though 0.75 =
n p (1 - p) is the binomial variance and drawing
without replacement shrinks it by the finite
population correction (N - n) / (N - 1) = 16/19, so
variance = 0.632. The mean n K / N = 1 does match the
binomial mean -- only the spread changes. Quoting
P(X = 1) from the binomial formula C(n, k) p^k
(1 - p)^(n - k) = 0.422 instead of
C(K, k) C(N - K, n - k) / C(N, n) = 0.4696 is the
same slip, as is quoting the variance as the sd.

This audit extracts stated point/tail-probability,
mean, variance, standard-deviation, median and mode
claims and recomputes them from N, K and n stated in
the same sentence. Median/mode are found by summing
the pmf over its finite support; a tied mode accepts
either maximiser.

Kinds: wrong_probability, wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median, wrong_mode,
invalid_configuration (N/K/n not whole numbers,
K or n outside [0, N], probability outside [0, 1],
negative variance/sd, non-integer k).

Correct claims are counted, so the error rate is null
when none stated. Honest scope: sentence must say
"hypergeometric" and state N, K and n with the claim;
conditional sentences are not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

HYPERGEOMETRIC_KINDS = (
    "wrong_probability", "wrong_mean", "wrong_variance",
    "wrong_standard_deviation", "wrong_median",
    "wrong_mode", "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"memoryless|given\s+that|conditional", re.IGNORECASE)
_N_RES = (
    re.compile(rf"(?-i:\bN\b)\s*=\s*(?P<value>{_NUM})"),
    re.compile(
        rf"(?:population(?:\s+size)?\s*(?:of|is|=|:)?\s*)"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
)
_K_RES = (
    re.compile(rf"(?-i:\bK\b)\s*=\s*(?P<value>{_NUM})"),
    re.compile(
        rf"(?P<value>{_NUM})\s+successes?\s+in\s+(?:the\s+)?"
        r"population", re.IGNORECASE),
)
_n_RES = (
    re.compile(rf"(?-i:\bn\b)\s*=\s*(?P<value>{_NUM})"),
    re.compile(
        rf"(?:draws?|sample(?:\s+size)?)\s*(?:of|is|=|:)?\s*"
        rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?P<value>{_NUM})\s+draws?\b", re.IGNORECASE),
)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*"
    rf"(?P<k>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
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
    if abs(claimed - expected) <= tolerance:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(tolerance, 0.000001), expected, traps)
    results.append(_issue(kind, claim, detail))


def _pmf(k, N, K, n):
    """P(X = k): C(K,k) C(N-K,n-k) / C(N,n)."""
    if k < max(0, n - (N - K)) or k > min(n, K):
        return 0.0
    return (math.comb(K, k) * math.comb(N - K, n - k)
            / math.comb(N, n))


def _prob(op, k, N, K, n):
    if op == "=":
        return _pmf(k, N, K, n)
    if op in ("<=", "≤"):
        return sum(_pmf(i, N, K, n) for i in range(0, k + 1))
    if op == "<":
        return sum(_pmf(i, N, K, n) for i in range(0, k))
    if op == ">":
        return 1.0 - _prob("<=", k, N, K, n)
    return 1.0 - _prob("<", k, N, K, n)  # >=


def _median_mode(N, K, n):
    cdf, best, modes, median = 0.0, -1.0, [], None
    for k in range(0, min(n, K) + 1):
        mass = _pmf(k, N, K, n)
        cdf += mass
        if median is None and cdf >= 0.5:
            median = k
        if mass > best + 1e-15:
            best, modes = mass, [k]
        elif abs(mass - best) <= 1e-15:
            modes.append(k)
    return float(median), modes


def _sentence_claims(sentence: str) -> list[dict]:
    if "hypergeometric" not in sentence.lower():
        return []
    if _SKIP_RE.search(sentence):
        return []
    N_match = next((m for pat in _N_RES
                    if (m := pat.search(sentence))), None)
    K_match = next((m for pat in _K_RES
                    if (m := pat.search(sentence))), None)
    n_match = next((m for pat in _n_RES
                    if (m := pat.search(sentence))), None)
    if N_match is None or K_match is None or n_match is None:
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
    values = {}
    for name, match in (("N", N_match), ("K", K_match),
                        ("n", n_match)):
        value = _num(match.group("value"))
        if value != int(value):
            return [_issue(
                "invalid_configuration", claim,
                f"{name} = {_fmt(value)} is impossible: "
                "a hypergeometric counts whole items, so "
                "N, K and n must be integers")]
        values[name] = int(value)
    N, K, n = values["N"], values["K"], values["n"]
    if N < 1 or K < 0 or K > N or n < 0 or n > N:
        return [_issue(
            "invalid_configuration", claim,
            f"N = {N}, K = {K}, n = {n} is impossible: "
            "a hypergeometric needs N >= 1 with K "
            "successes in the population and n draws, "
            "both between 0 and N")]
    p = K / N
    mean = n * p
    fpc = (N - n) / (N - 1) if N > 1 else 0.0
    variance = n * p * (1.0 - p) * fpc
    binomial_variance = n * p * (1.0 - p)
    sd = math.sqrt(variance)
    median, modes = _median_mode(N, K, n)

    for m in px_matches:
        op, raw_k, raw = m.group("op"), m.group("k"), m.group("value")
        k_float = _num(raw_k)
        label = f"P(X {op} {_fmt(k_float)})"
        if k_float != int(k_float):
            results.append(_issue(
                "invalid_configuration", claim,
                f"{label} is impossible as stated: a "
                "hypergeometric X counts whole successes, "
                "so k must be an integer"))
            continue
        k = int(k_float)
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, k, N, K, n)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        binomial_pmf = (
            math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)
            if op == "=" and 0 <= k <= n else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"hypergeometric with N = {N}, K = {K}, "
            f"n = {n}: P(X = k) = C(K, k) C(N - K, "
            "n - k) / C(N, n), sampling without "
            "replacement",
            [(binomial_pmf,
              "the binomial probability C(n, k) p^k "
              "(1 - p)^(n - k) -- that treats draws as "
              "independent (with replacement); without "
              "replacement each draw changes the odds, "
              "C(K, k) C(N - K, n - k) / C(N, n)"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of k; "
              "the two tails sum to 1")],
            percent="%" in raw)
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mean, claim, approx,
            f"a hypergeometric mean is n K / N = "
            f"{n} x {K} / {N} (the same mean as the "
            "binomial -- only the spread shrinks)",
            [(float(K) if K != mean else None,
              "K quoted as the mean -- K is the "
              "successes in the whole population; "
              "n draws expect the share n K / N of them"),
             (p if p != mean else None,
              "the success share K / N quoted as the "
              "mean -- that is one draw's expectation; "
              "n draws give n K / N")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here variance = n p (1 - p) "
                f"(N - n) / (N - 1) = {_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                f"a hypergeometric variance is "
                f"n p (1 - p) (N - n) / (N - 1) with "
                f"p = K / N = {_fmt(p)} -- the finite "
                "population correction (N - n) / (N - 1) "
                "shrinks the binomial spread",
                [(binomial_variance
                  if binomial_variance != variance else None,
                  "the binomial variance n p (1 - p) -- "
                  "that assumes independent draws (with "
                  "replacement); without replacement the "
                  "finite population correction "
                  "(N - n) / (N - 1) shrinks it")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is sqrt(n p (1 - p) (N - n) / (N - 1)) "
                f"= {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd,
                claim, approx,
                "the sd of a hypergeometric is "
                "sqrt(n p (1 - p) (N - n) / (N - 1))",
                [(variance if variance != sd else None,
                  "the variance quoted as the standard "
                  "deviation -- the sd is its square root"),
                 (math.sqrt(binomial_variance)
                  if binomial_variance != variance else None,
                  "the binomial sd sqrt(n p (1 - p)) -- "
                  "without replacement the finite "
                  "population correction shrinks it")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), median, claim,
            approx,
            "a hypergeometric median is the smallest "
            "k with CDF >= 0.5, found by summing the pmf",
            [(mean if mean != median else None,
              "the mean quoted as the median -- they "
              "coincide only by accident here")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if claimed in modes:
            results.append({"kind": None, "claim": claim})
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, float(modes[0]), claim, approx,
                "a hypergeometric pmf peaks at "
                + " and ".join(_fmt(float(m)) for m in modes),
                [(mean if mean not in modes else None,
                  "the mean quoted as the mode -- the "
                  "mode is the most likely count, "
                  "floor((n + 1)(K + 1) / (N + 2))")])
    return results


def extract_hypergeometric(content: str) -> list[dict]:
    """Stated hypergeometric claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_hypergeometric(step.content)
        results.append({
            "step": step,
            "hypergeometric_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def hypergeometric(traces, *,
                   agent_name: str | None = None,
                   tag: str | None = None,
                   limit: int = 10) -> dict:
    """Audit output steps for wrong hypergeometric maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in HYPERGEOMETRIC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "hypergeometric_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["hypergeometric_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["hypergeometric_claims_checked"] += checked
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
                "hypergeometric_claims_checked": checked,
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
        checked = agent["hypergeometric_claims_checked"]
        by_agent.append({
            **agent, "hypergeometric_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["hypergeometric_error_rate"] is None,
        -(a["hypergeometric_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_hypergeometric_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_hypergeometric_claims": steps_with_claims,
        "hypergeometric_claims_checked": claims_checked,
        "hypergeometric_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "hypergeometric_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated hypergeometric point/tail-"
            "probability, mean, variance, standard-"
            "deviation, median and mode claims in output "
            "steps are recomputed from N, K and n stated "
            "with them -- so hypergeometric with "
            "N = 20, K = 5, n = 4 gives mean n K / N = 1, "
            "variance n p (1 - p) (N - n) / (N - 1) = "
            "0.632, not 0.75 (0.75 = n p (1 - p) is the "
            "binomial variance; sampling without "
            "replacement shrinks it by the finite "
            "population correction), and P(X = 1) = "
            "C(5, 1) C(15, 3) / C(20, 4) = 0.4696. "
            "Conditional sentences are not parsed. The "
            "judge checks that numbers appear in "
            "evidence, never recomputes C(K, k) "
            "C(N - K, n - k) / C(N, n), so wrong "
            "hypergeometric maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
