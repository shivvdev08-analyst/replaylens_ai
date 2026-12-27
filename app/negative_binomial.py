"""Negative-binomial audit: r successes, two conventions.

Negative binomial generalises geometric (r = 1) to the
wait for the r-th success, and inherits its off-by-r
trap: "negative binomial with r = 3, p = 0.5, so the
mean is 3" passes judging whenever 3 is grounded, even
though 3 = r(1 - p) / p is the mean *failures before*
the 3rd success and the mean *trials until* it
(counting the successes) is r / p = 6. The same shift
quotes P(X = 5) from the failures formula, drops a p
from variance r(1 - p) / p^2 = 6, or quotes the
variance as the standard deviation. Forgetting the
combinatorial factor C(k - 1, r - 1) -- treating it
like a geometric -- is the other classic slip:
P(X = 5) = 0.1875, not p^r q^(k - r) = 0.03125.

This audit extracts stated point/tail-probability,
mean, variance, standard-deviation, median and mode
claims and recomputes them from r and p stated in the
same sentence. Trials convention (support r, r+1, ...)
is the default, matching the geometric audit; a
sentence saying "failures before" switches to failures
(support 0, 1, ...), and the other convention's value
is named as the trap either way. Median/mode are found
by summing the pmf (no closed form); a tied mode
accepts either maximiser.

Kinds: wrong_probability, wrong_mean, wrong_variance,
wrong_standard_deviation, wrong_median, wrong_mode,
invalid_configuration (p outside (0, 1], r not a
positive integer, probability outside [0, 1], negative
variance/sd, non-integer k).

Correct claims are counted, so the error rate is null
when none stated. Honest scope: sentence must say
"negative binomial" and state r and p with the claim;
conditional/memoryless sentences are not parsed.
"About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

NEGATIVE_BINOMIAL_KINDS = (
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
_FAILURES_RE = re.compile(
    r"failures?\s+before|number\s+of\s+failures",
    re.IGNORECASE)
_P_RES = (
    re.compile(rf"(?-i:\bp\b)\s*=\s*(?P<value>{_NUM}\s*%?)"),
    re.compile(
        r"(?:success\s+probability|probability\s+of\s+"
        r"success)\s*(?:is|was|=|:)?\s*"
        rf"(?P<value>{_NUM}\s*%?)", re.IGNORECASE),
)
_R_RES = (
    re.compile(rf"(?-i:\br\b)\s*=\s*(?P<value>{_NUM})"),
    re.compile(
        rf"(?:until|for|to\s+get|getting)\s+(?:the\s+)?"
        rf"(?P<value>{_NUM})(?:st|nd|rd|th)?\s+success",
        re.IGNORECASE),
    re.compile(
        rf"(?P<value>{_NUM})\s+successes\b", re.IGNORECASE),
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


def _pmf_failures(k, r, p):
    """P(k failures before r-th success)."""
    if k < 0:
        return 0.0
    return (math.comb(k + r - 1, r - 1)
            * p ** r * (1.0 - p) ** k)


def _prob(op, k, r, p, failures):
    """P(X op k); trials X = failures + r."""
    f = k if failures else k - r
    if op == "=":
        return _pmf_failures(f, r, p)
    if op in ("<=", "≤"):
        return sum(_pmf_failures(i, r, p)
                   for i in range(0, f + 1)) if f >= 0 else 0.0
    if op == "<":
        return sum(_pmf_failures(i, r, p)
                   for i in range(0, f)) if f > 0 else 0.0
    if op == ">":
        return 1.0 - _prob("<=", k, r, p, failures)
    return 1.0 - _prob("<", k, r, p, failures)  # >=


def _median_mode(r, p, failures):
    cdf, best, modes, median = 0.0, -1.0, [], None
    # Scan failures support; cap keeps tiny p bounded --
    # median/mode are far inside mean + 20 sd.
    mean_f = r * (1.0 - p) / p
    cap = int(mean_f + 20 * math.sqrt(r * (1 - p)) / p) + 100
    for f in range(0, max(cap, 10)):
        mass = _pmf_failures(f, r, p)
        cdf += mass
        if median is None and cdf >= 0.5:
            median = f
        if mass > best + 1e-15:
            best, modes = mass, [f]
        elif abs(mass - best) <= 1e-15:
            modes.append(f)
        if median is not None and f > mean_f and mass < best:
            break
    shift = 0 if failures else r
    return float(median + shift), [m + shift for m in modes]


def _sentence_claims(sentence: str) -> list[dict]:
    if "negative binomial" not in sentence.lower():
        return []
    if _SKIP_RE.search(sentence):
        return []
    p_match = next((m for pat in _P_RES
                    if (m := pat.search(sentence))), None)
    r_match = next((m for pat in _R_RES
                    if (m := pat.search(sentence))), None)
    if p_match is None or r_match is None:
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
    raw_p = p_match.group("value")
    p = _num(raw_p.replace("%", "").strip())
    if "%" in raw_p:
        p /= 100.0
    r_float = _num(r_match.group("value"))
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    if p <= 0 or p > 1:
        return [_issue(
            "invalid_configuration", claim,
            f"a success probability p = {_fmt(p)} is "
            "impossible: p must lie in (0, 1] for a "
            "negative binomial distribution")]
    if r_float != int(r_float) or r_float < 1:
        return [_issue(
            "invalid_configuration", claim,
            f"r = {_fmt(r_float)} is impossible: a "
            "negative binomial waits for a positive "
            "whole number of successes")]
    r = int(r_float)
    failures = bool(_FAILURES_RE.search(sentence))
    convention = ("failures before the r-th success"
                  if failures else
                  "trials until the r-th success")
    other = "trials" if failures else "failures"
    q = 1.0 - p
    mean = r * q / p if failures else r / p
    other_mean = r / p if failures else r * q / p
    variance = r * q / (p * p)
    sd = math.sqrt(variance)
    median, modes = _median_mode(r, p, failures)

    for m in px_matches:
        op, raw_k, raw = m.group("op"), m.group("k"), m.group("value")
        k_float = _num(raw_k)
        label = f"P(X {op} {_fmt(k_float)})"
        if k_float != int(k_float):
            results.append(_issue(
                "invalid_configuration", claim,
                f"{label} is impossible as stated: a "
                "negative binomial X counts whole trials "
                "or failures, so k must be an integer"))
            continue
        k = int(k_float)
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, k, r, p, failures)
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({label} = {_fmt(expected)})"))
            continue
        no_comb = (p ** r * q ** (k - r if not failures else k)
                   if op == "=" and (k >= r if not failures
                                     else k >= 0) else None)
        _check(
            results, "wrong_probability", label, raw,
            expected, claim, approx,
            f"negative binomial ({convention}) with "
            f"r = {r}, p = {_fmt(p)}: P(X = k) = "
            + ("C(k + r - 1, r - 1) p^r (1 - p)^k"
               if failures else
               "C(k - 1, r - 1) p^r (1 - p)^(k - r)"),
            [(_prob(op, k, r, p, not failures),
              f"the {other} convention -- counting "
              f"{other} shifts X by r = {r}; this "
              f"sentence counts {convention}"),
             (no_comb,
              "the combinatorial factor dropped -- "
              "that is p^r (1 - p)^(k - r) alone, as if "
              "geometric; the r-th success can land "
              "after any arrangement of the first "
              "r - 1 successes, C(k - 1, r - 1) ways"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of k; "
              "the two tails sum to 1")],
            percent="%" in raw)
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mean, claim, approx,
            f"a negative binomial mean ({convention}) is "
            + ("r(1 - p) / p" if failures else "r / p")
            + f" with r = {r}, p = {_fmt(p)}",
            [(other_mean,
              f"the {other} mean -- "
              + ("r(1 - p) / p counts failures before "
                 "the r-th success; trials until it add "
                 "the r successes, r / p"
                 if not failures else
                 "r / p counts trials including the r "
                 "successes; failures before them are "
                 "r(1 - p) / p")),
             (r * q if r * q != mean else None,
              "r(1 - p) with the division by p dropped "
              "-- the mean wait divides by p")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here variance = "
                f"r(1 - p) / p^2 = {_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                f"a negative binomial variance is "
                f"r(1 - p) / p^2 = {r} x {_fmt(q)} / "
                f"{_fmt(p)}^2 under either convention",
                [(r * q / p,
                  "r(1 - p) / p with a p dropped -- the "
                  "variance is r(1 - p) / p^2"),
                 (r * p * q,
                  "the binomial variance r p (1 - p) -- "
                  "that counts successes in r fixed "
                  "trials; here trials are random and "
                  "variance r(1 - p) / p^2 exceeds the "
                  "mean (over-dispersed)")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is sqrt(r(1 - p)) / p = {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd,
                claim, approx,
                "the sd of a negative binomial is "
                "sqrt(r(1 - p)) / p",
                [(variance if variance != sd else None,
                  "the variance r(1 - p) / p^2 quoted as "
                  "the standard deviation -- the sd is "
                  "its square root")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), median, claim,
            approx,
            "a negative binomial median is the smallest "
            "k with CDF >= 0.5, found by summing the pmf",
            [(mean if mean != median else None,
              "the mean quoted as the median -- the "
              "long right tail pulls the mean above "
              "the median")])
    if mode_match is not None:
        raw = mode_match.group("value")
        claimed = _num(raw)
        if claimed in modes:
            results.append({"kind": None, "claim": claim})
        else:
            _check(
                results, "wrong_mode", "the mode",
                raw, float(modes[0]), claim, approx,
                f"a negative binomial ({convention}) "
                f"pmf peaks at "
                + " and ".join(_fmt(float(m)) for m in modes),
                [(float(modes[0] - r if not failures
                        else modes[0] + r),
                  f"the {other} mode -- counting "
                  f"{other} shifts the mode by r = {r}")])
    return results


def extract_negative_binomial(content: str) -> list[dict]:
    """Stated negative-binomial claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_negative_binomial(step.content)
        results.append({
            "step": step,
            "negative_binomial_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def negative_binomial(traces, *,
                      agent_name: str | None = None,
                      tag: str | None = None,
                      limit: int = 10) -> dict:
    """Audit output steps for wrong negative-binomial maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = steps_with_claims = claims_checked = 0
    by_kind = {k: 0 for k in NEGATIVE_BINOMIAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "negative_binomial_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["negative_binomial_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["negative_binomial_claims_checked"] += checked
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
                "negative_binomial_claims_checked": checked,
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
        checked = agent["negative_binomial_claims_checked"]
        by_agent.append({
            **agent, "negative_binomial_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["negative_binomial_error_rate"] is None,
        -(a["negative_binomial_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_negative_binomial_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_negative_binomial_claims": steps_with_claims,
        "negative_binomial_claims_checked": claims_checked,
        "negative_binomial_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "negative_binomial_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated negative-binomial point/tail-"
            "probability, mean, variance, standard-"
            "deviation, median and mode claims in output "
            "steps are recomputed from r and p stated "
            "with them -- so negative binomial with "
            "r = 3, p = 0.5 gives mean r / p = 6 trials "
            "until the 3rd success, not 3 (3 = "
            "r(1 - p) / p is the mean failures before "
            "it), variance r(1 - p) / p^2 = 6 and "
            "P(X = 5) = C(4, 2) p^3 (1 - p)^2 = 0.1875. "
            "A sentence saying \"failures before\" is "
            "checked under that convention instead. "
            "Conditional sentences are not parsed. The "
            "judge checks that numbers appear in "
            "evidence, never recomputes C(k - 1, r - 1) "
            "p^r (1 - p)^(k - r), so wrong negative-"
            "binomial maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. "
            "Correct claims are counted, so the rate is "
            "null -- not zero -- when none was stated."),
    }
