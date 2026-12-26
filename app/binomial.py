"""Binomial audit: the choose term is not optional.

Binomial claims drop pieces of P(X = k) = C(n, k) *
p^k * (1 - p)^(n - k): "binomial with n = 10 and
p = 0.3, so P(X = 3) = 0.0022" passes judging whenever
0.0022 is grounded, even though 0.0022 is just
p^3 * (1 - p)^7 with the C(10, 3) = 120 ways to choose
which trials succeed forgotten. The true value is
120 * 0.027 * 0.0824 = 0.267. The same family of slips
quotes p^k alone, swaps p and 1 - p, gives variance =
np (that is the Poisson variance; binomial variance is
np(1 - p)) and standard deviation = variance instead of
its square root.

This audit extracts stated binomial probability, mean,
variance and standard-deviation claims from output
steps and recomputes them from the n and p stated in
the same sentence:

- ``wrong_probability`` -- C(n, k) p^k (1 - p)^(n - k);
  dropping the choose term, quoting p^k alone and
  swapping p with 1 - p are named traps.
- ``wrong_mean`` -- the mean is np; n itself and
  n(1 - p) (the expected failures) quoted as the mean
  are named traps.
- ``wrong_variance`` -- np(1 - p); np (the Poisson
  variance / the mean) and sqrt(np(1 - p)) (the sd)
  are named traps.
- ``wrong_standard_deviation`` -- sqrt(np(1 - p));
  the variance itself and sqrt(np) are named traps.
- ``invalid_configuration`` -- n not a positive
  integer, p outside [0, 1], k > n, probability
  outside [0, 1], negative variance/sd.

Correct claims are counted too, so the error rate has
a denominator (``binomial_error_rate`` is null when
none was stated). Honest scope: the sentence must say
"binomial" and state n and p with the claim; cumulative
claims (at most / at least / P(X <= k)), Poisson and
normal approximations are not parsed. "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

BINOMIAL_KINDS = (
    "wrong_probability",
    "wrong_mean",
    "wrong_variance",
    "wrong_standard_deviation",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"at\s+most|at\s+least|cumulative|poisson|"
    r"normal\s+approximation|≤|≥|P\(\s*X\s*[<>]",
    re.IGNORECASE)
_N_RE = re.compile(
    r"(?-i:\bn\b)\s*(?:is|was|=|:)?\s*"
    rf"(?P<value>{_NUM})")
_N_TRIALS_RE = re.compile(
    rf"(?P<value>{_NUM})\s+(?:independent\s+)?trials?\b",
    re.IGNORECASE)
_P_RE = re.compile(
    r"(?:(?-i:\bp\b)|success\s+probability)\s*"
    r"(?:is|was|=|:)?\s*"
    rf"(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_PROB_PX_RE = re.compile(
    r"P\(\s*X\s*=\s*(?P<k>\d+)\s*\)\s*"
    r"(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_PROB_EXACTLY_RE = re.compile(
    r"probability\s+of\s+exactly\s+(?P<k>\d+)\b"
    r"[^=]{0,40}?\b(?:is|was|=|:)\s*"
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


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _pmf(n, p, k):
    if p == 0:
        return 1.0 if k == 0 else 0.0
    if p == 1:
        return 1.0 if k == n else 0.0
    # Log form stays finite for large n.
    log_choose = (math.lgamma(n + 1) - math.lgamma(k + 1)
                  - math.lgamma(n - k + 1))
    return math.exp(log_choose + k * math.log(p)
                    + (n - k) * math.log1p(-p))


def _check(results, kind, label, raw, expected, claim,
           approx, workings, traps, percent=False):
    claimed = _num(raw.replace("%", "").strip())
    if percent:
        claimed /= 100.0
    tolerance = _tolerance(
        raw.replace("%", "").strip(), 1.0, expected, approx)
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


def _sentence_claims(sentence: str) -> list[dict]:
    if "binomial" not in sentence.lower():
        return []
    if _SKIP_RE.search(sentence):
        return []
    n_match = _N_RE.search(sentence) or _N_TRIALS_RE.search(sentence)
    p_match = _P_RE.search(sentence)
    if n_match is None or p_match is None:
        return []
    prob_matches = (list(_PROB_PX_RE.finditer(sentence))
                    + list(_PROB_EXACTLY_RE.finditer(sentence)))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    if (not prob_matches and mean_match is None
            and variance_match is None and sd_match is None):
        return []
    n_raw = _num(n_match.group("value"))
    p_raw = p_match.group("value")
    p = _num(p_raw.replace("%", "").strip())
    if "%" in p_raw:
        p /= 100.0
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    if n_raw <= 0 or n_raw != int(n_raw):
        results.append(_issue(
            "invalid_configuration", claim,
            f"a binomial n of {_fmt(n_raw)} is "
            "impossible: n counts trials and must be "
            "a positive integer"))
        return results
    n = int(n_raw)
    if p < 0 or p > 1:
        results.append(_issue(
            "invalid_configuration", claim,
            f"a binomial p of {_fmt(p)} is "
            "impossible: p is a success probability "
            "and must lie between 0 and 1"))
        return results
    mean = n * p
    variance = n * p * (1 - p)
    sd = math.sqrt(variance)

    for match in prob_matches:
        k = int(match.group("k"))
        raw = match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if k > n:
            results.append(_issue(
                "invalid_configuration", claim,
                f"P(X = {k}) with n = {n} trials is "
                f"impossible: successes cannot exceed "
                f"trials, so this probability is 0, "
                f"not {_fmt(claimed)}"))
            continue
        expected = _pmf(n, p, k)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 (P(X = {k}) = C({n}, {k}) * "
                f"{_fmt(p)}^{k} * {_fmt(1 - p)}^{n - k} "
                f"= {_fmt(expected)})"))
            continue
        choose = math.comb(n, k)
        _check(
            results, "wrong_probability",
            f"P(X = {k})", raw, expected, claim, approx,
            f"P(X = k) = C(n, k) p^k (1 - p)^(n - k) "
            f"with n = {n}, p = {_fmt(p)}, k = {k}, "
            f"C({n}, {k}) = {choose}",
            [(p ** k * (1 - p) ** (n - k),
              "p^k (1 - p)^(n - k) with the C(n, k) "
              "choose term dropped -- there are "
              f"{choose} ways to choose which trials "
              "succeed"),
             (p ** k if k else None,
              "p^k alone -- the (1 - p)^(n - k) "
              "failure factor and the choose term "
              "are both missing"),
             (_pmf(n, 1 - p, k) if p != 0.5 else None,
              "p and 1 - p swapped -- successes use "
              "p, failures use 1 - p")],
            percent="%" in raw)
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mean, claim, approx,
            f"a binomial mean is np = {n} * {_fmt(p)}",
            [(float(n),
              "n itself -- the mean is np, not the "
              "number of trials"),
             (n * (1 - p) if p != 0.5 else None,
              "n(1 - p), the expected failures, "
              "quoted as the mean successes")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here variance = np(1 - p) "
                f"= {_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                f"a binomial variance is np(1 - p) = "
                f"{n} * {_fmt(p)} * {_fmt(1 - p)}",
                [(mean if p not in (0, 1) else None,
                  "np -- that is the mean (and the "
                  "Poisson variance); the binomial "
                  "variance also multiplies by (1 - p)"),
                 (sd,
                  "sqrt(np(1 - p)), the standard "
                  "deviation, quoted as the variance")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is sqrt(np(1 - p)) = {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd, claim,
                approx,
                f"sd = sqrt(variance) = "
                f"sqrt(np(1 - p)) = sqrt({_fmt(variance)})",
                [(variance,
                  "the variance itself -- the sd is "
                  "its square root"),
                 (math.sqrt(mean) if p not in (0, 1) else None,
                  "sqrt(np) -- the (1 - p) factor is "
                  "missing inside the root")])
    return results


def extract_binomial(content: str) -> list[dict]:
    """Stated binomial probabilities/means/variances/sds."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step binomial issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_binomial(step.content)
        results.append({
            "step": step,
            "binomial_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def binomial(traces, *,
             agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong binomial maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in BINOMIAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "binomial_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["binomial_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["binomial_claims_checked"] += checked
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
                "binomial_claims_checked": checked,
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
        checked = agent["binomial_claims_checked"]
        by_agent.append({
            **agent, "binomial_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["binomial_error_rate"] is None,
        -(a["binomial_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_binomial_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_binomial_claims": steps_with_claims,
        "binomial_claims_checked": claims_checked,
        "binomial_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "binomial_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated binomial probability, mean, "
            "variance and standard-deviation claims "
            "in output steps are recomputed from the "
            "n and p stated with them -- so n = 10, "
            "p = 0.3 gives P(X = 3) = C(10, 3) * "
            "0.3^3 * 0.7^7 = 0.267, not 0.0022 (that "
            "drops the choose term), mean = np = 3, "
            "variance = np(1 - p) = 2.1 and sd = "
            "sqrt(2.1) = 1.449, not variance = 3. "
            "Cumulative, Poisson and normal-"
            "approximation sentences are not parsed. "
            "The judge checks that numbers appear in "
            "evidence, never recomputes the pmf, so "
            "wrong binomial maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
