"""Geometric-distribution audit: trials are not failures.

Geometric claims mix up the two conventions: "geometric
with p = 0.25, so the mean is 3" passes judging whenever
3 is grounded, even though 3 = (1 - p) / p is the mean
number of *failures before* the first success and the
mean number of *trials until* it (counting the success)
is 1 / p = 4. The same off-by-one quotes
P(X = 3) = (1 - p)^3 p = 0.105 for trials (the failures
formula; trials give (1 - p)^2 p = 0.141), the wrong
tail, variance = (1 - p) / p with a p dropped (variance
is (1 - p) / p^2 = 12 under either convention), and the
variance quoted as the standard deviation.

This audit extracts stated point/tail-probability, mean,
variance, standard-deviation, median and mode claims
from output steps and recomputes them from the success
probability p stated in the same sentence. The trials
convention (support 1, 2, ...) is the default; a sentence
saying "failures before" switches to the failures
convention (support 0, 1, ...), and the other
convention's value is named as the trap either way:

- ``wrong_probability`` -- P(X = k), P(X <= k),
  P(X < k), P(X > k), P(X >= k) from q = 1 - p; the
  other convention and the swapped tail are named.
- ``wrong_mean`` -- 1 / p trials, (1 - p) / p failures;
  the other convention and p itself are named traps.
- ``wrong_variance`` -- (1 - p) / p^2 both conventions;
  (1 - p) / p with a p dropped is named.
- ``wrong_standard_deviation`` -- sqrt((1 - p)) / p;
  the variance quoted as sd is named.
- ``wrong_median`` -- smallest k with CDF >= 0.5;
  the mean quoted as median is named.
- ``wrong_mode`` -- 1 for trials, 0 for failures.
- ``invalid_configuration`` -- p outside (0, 1],
  probability outside [0, 1], negative variance/sd,
  non-integer k.

Correct claims are counted too, so the error rate has
a denominator (``geometric_error_rate`` is null when
none was stated). Honest scope: the sentence must say
"geometric" and state p (p = .., success probability
..) with the claim; memoryless, conditional and
negative-binomial sentences are not parsed. "About"
widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

GEOMETRIC_KINDS = (
    "wrong_probability",
    "wrong_mean",
    "wrong_variance",
    "wrong_standard_deviation",
    "wrong_median",
    "wrong_mode",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"memoryless|given\s+that|conditional|"
    r"negative\s+binomial",
    re.IGNORECASE)
_FAILURES_RE = re.compile(
    r"failures?\s+before|number\s+of\s+failures",
    re.IGNORECASE)
_P_RES = (
    re.compile(
        rf"(?-i:\bp\b)\s*=\s*(?P<value>{_NUM}\s*%?)"),
    re.compile(
        r"(?:success\s+probability|probability\s+of\s+"
        r"success)\s*(?:is|was|=|:)?\s*"
        rf"(?P<value>{_NUM}\s*%?)", re.IGNORECASE),
)
_PX_RE = re.compile(
    r"P\(\s*X\s*(?P<op><=|>=|≤|≥|<|>|=)\s*"
    rf"(?P<k>{_NUM})\s*\)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_WORDS_RE = re.compile(
    r"probability\s+(?:that\s+)?(?:the\s+)?first\s+"
    r"success\s+(?:is\s+)?(?:on|at|in)\s+(?:trial\s+)?"
    rf"(?P<k>{_NUM})\b[^=]{{0,30}}?\b(?:is|was|=|:)\s*"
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


def _prob(op, k, p, failures):
    """P(X op k) for integer k under one convention."""
    q = 1.0 - p
    if failures:
        if op == "=":
            return q ** k * p if k >= 0 else 0.0
        if op in ("<=", "≤"):
            return 1.0 - q ** (k + 1) if k >= 0 else 0.0
        if op == "<":
            return 1.0 - q ** k if k > 0 else 0.0
        if op == ">":
            return q ** (k + 1) if k >= 0 else 1.0
        return q ** k if k > 0 else 1.0  # >=
    if op == "=":
        return q ** (k - 1) * p if k >= 1 else 0.0
    if op in ("<=", "≤"):
        return 1.0 - q ** k if k >= 1 else 0.0
    if op == "<":
        return 1.0 - q ** (k - 1) if k > 1 else 0.0
    if op == ">":
        return q ** k if k >= 0 else 1.0
    return q ** (k - 1) if k >= 1 else 1.0  # >=


def _sentence_claims(sentence: str) -> list[dict]:
    if "geometric" not in sentence.lower():
        return []
    if _SKIP_RE.search(sentence):
        return []
    p_match = None
    for pattern in _P_RES:
        p_match = pattern.search(sentence)
        if p_match is not None:
            break
    if p_match is None:
        return []
    px_matches = list(_PX_RE.finditer(sentence))
    word_matches = list(_WORDS_RE.finditer(sentence))
    mean_match = _MEAN_RE.search(sentence)
    variance_match = _VARIANCE_RE.search(sentence)
    sd_match = _SD_RE.search(sentence)
    median_match = _MEDIAN_RE.search(sentence)
    mode_match = _MODE_RE.search(sentence)
    if (not px_matches and not word_matches
            and mean_match is None
            and variance_match is None
            and sd_match is None and median_match is None
            and mode_match is None):
        return []
    raw_p = p_match.group("value")
    p = _num(raw_p.replace("%", "").strip())
    if "%" in raw_p:
        p /= 100.0
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    if p <= 0 or p > 1:
        results.append(_issue(
            "invalid_configuration", claim,
            f"a success probability p = {_fmt(p)} is "
            "impossible: p must lie in (0, 1] for a "
            "geometric distribution"))
        return results
    failures = bool(_FAILURES_RE.search(sentence))
    convention = ("failures before the first success"
                  if failures else
                  "trials until the first success")
    other = ("trials" if failures else "failures")
    q = 1.0 - p
    mean = q / p if failures else 1.0 / p
    other_mean = 1.0 / p if failures else q / p
    variance = q / (p * p)
    sd = math.sqrt(variance)
    if p == 1.0:
        median = 0.0 if failures else 1.0
    else:
        trials_median = math.ceil(
            math.log(0.5) / math.log(q))
        median = float(trials_median - 1 if failures
                       else trials_median)
    mode = 0.0 if failures else 1.0

    prob_claims = [(m.group("op"), m.group("k"),
                    m.group("value")) for m in px_matches]
    prob_claims += [("=", m.group("k"), m.group("value"))
                    for m in word_matches]
    for op, raw_k, raw in prob_claims:
        k_float = _num(raw_k)
        label = f"P(X {op} {_fmt(k_float)})"
        if k_float != int(k_float):
            results.append(_issue(
                "invalid_configuration", claim,
                f"{label} is impossible as stated: a "
                "geometric X counts whole trials or "
                "failures, so k must be an integer"))
            continue
        k = int(k_float)
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        expected = _prob(op, k, p, failures)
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
            f"geometric ({convention}) with p = "
            f"{_fmt(p)}, q = 1 - p = {_fmt(q)}: "
            + ("P(X = k) = q^(k - 1) p, P(X > k) = q^k"
               if not failures else
               "P(X = k) = q^k p, P(X > k) = q^(k + 1)"),
            [(_prob(op, k, p, not failures),
              f"the {other} convention -- counting "
              f"{other} shifts every exponent by one; "
              f"this sentence counts {convention}"),
             (1.0 - expected if op != "=" else None,
              "the wrong tail -- that is the "
              "probability on the other side of k; "
              "the two tails sum to 1")],
            percent="%" in raw)
    if mean_match is not None:
        _check(
            results, "wrong_mean", "the mean",
            mean_match.group("value"), mean, claim, approx,
            f"a geometric mean ({convention}) is "
            + ("(1 - p) / p" if failures else "1 / p")
            + f" with p = {_fmt(p)}",
            [(other_mean,
              f"the {other} mean -- "
              + ("(1 - p) / p counts failures before "
                 "the success; trials until it add the "
                 "successful trial, 1 / p"
                 if not failures else
                 "1 / p counts trials including the "
                 "success; failures before it are "
                 "(1 - p) / p")),
             (p if p != mean else None,
              "p itself quoted as the mean -- the mean "
              "wait is a reciprocal of p, not p")])
    if variance_match is not None:
        raw = variance_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a variance of {_fmt(_num(raw))} is "
                "impossible: variances are never "
                f"negative (here variance = "
                f"(1 - p) / p^2 = {_fmt(variance)})"))
        else:
            _check(
                results, "wrong_variance", "the variance",
                raw, variance, claim, approx,
                f"a geometric variance is (1 - p) / p^2 "
                f"= {_fmt(q)} / {_fmt(p)}^2 under "
                "either convention",
                [(q / p,
                  "(1 - p) / p with a p dropped -- the "
                  "variance is (1 - p) / p^2"),
                 (mean if mean != variance else None,
                  "the mean quoted as the variance -- "
                  "a geometric is over-dispersed, "
                  "variance (1 - p) / p^2")])
    if sd_match is not None:
        raw = sd_match.group("value")
        if _num(raw) < 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a standard deviation of "
                f"{_fmt(_num(raw))} is impossible: it "
                f"is sqrt(1 - p) / p = {_fmt(sd)} here"))
        else:
            _check(
                results, "wrong_standard_deviation",
                "the standard deviation", raw, sd,
                claim, approx,
                "the sd of a geometric is "
                "sqrt(1 - p) / p",
                [(variance if variance != sd else None,
                  "the variance (1 - p) / p^2 quoted as "
                  "the standard deviation -- the sd is "
                  "its square root, sqrt(1 - p) / p")])
    if median_match is not None:
        _check(
            results, "wrong_median", "the median",
            median_match.group("value"), median, claim,
            approx,
            "a geometric median is the smallest k "
            "with CDF >= 0.5, i.e. ceil(log(0.5) / "
            "log(1 - p))"
            + (" - 1 for failures" if failures else ""),
            [(mean if mean != median else None,
              "the mean quoted as the median -- the "
              "long right tail pulls the mean above "
              "the median"),
             (median + 1 if not failures else median - 1,
              f"the {other} median -- counting "
              f"{other} shifts the median by one")])
    if mode_match is not None:
        _check(
            results, "wrong_mode", "the mode",
            mode_match.group("value"), mode, claim, approx,
            f"a geometric ({convention}) is most "
            f"likely to end at once, so the mode is "
            f"{_fmt(mode)}",
            [(1.0 - mode,
              f"the {other} mode -- counting {other} "
              "shifts the mode by one")])
    return results


def extract_geometric(content: str) -> list[dict]:
    """Stated geometric probability/mean/variance claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step geometric-distribution issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_geometric(step.content)
        results.append({
            "step": step,
            "geometric_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def geometric(traces, *,
              agent_name: str | None = None,
              tag: str | None = None,
              limit: int = 10) -> dict:
    """Audit output steps for wrong geometric maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in GEOMETRIC_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "geometric_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["geometric_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["geometric_claims_checked"] += checked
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
                "geometric_claims_checked": checked,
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
        checked = agent["geometric_claims_checked"]
        by_agent.append({
            **agent, "geometric_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["geometric_error_rate"] is None,
        -(a["geometric_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_geometric_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_geometric_claims": steps_with_claims,
        "geometric_claims_checked": claims_checked,
        "geometric_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "geometric_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated geometric point/tail-probability, "
            "mean, variance, standard-deviation, median "
            "and mode claims in output steps are "
            "recomputed from the success probability p "
            "stated with them -- so geometric with "
            "p = 0.25 gives mean 1 / p = 4 trials until "
            "the first success, not 3 (3 = (1 - p) / p "
            "is the mean failures before it), variance "
            "(1 - p) / p^2 = 12, P(X = 3) = "
            "(1 - p)^2 p = 0.141 and P(X > 3) = "
            "(1 - p)^3 = 0.422. A sentence saying "
            "\"failures before\" is checked under that "
            "convention instead. Memoryless, conditional "
            "and negative-binomial sentences are not "
            "parsed. The judge checks that numbers "
            "appear in evidence, never recomputes "
            "(1 - p)^(k - 1) p, so wrong geometric "
            "maths passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a "
            "worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
