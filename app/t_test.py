"""T-test audit: t is not Cohen's d, and df is n1+n2-2.

Two-sample t claims drop the standard-error step:
"means 10 and 8, SDs 4 and 4, n1 = n2 = 25, so
t = 0.5" passes judging whenever 0.5 is grounded, even
though 0.5 is Cohen's d (difference over pooled SD);
t divides by the standard error of the difference,
pooled SD x sqrt(1/n1 + 1/n2) = 4 x sqrt(2/25) = 1.131,
so t = 2/1.131 = 1.77 on df = 25+25-2 = 48, p = 0.083
two-sided -- not df = 50 (the -2 forgotten) and not
p = 0.042 (the one-sided p quoted as two-sided).

This audit extracts stated t, degrees-of-freedom and
p-value claims from output steps and recomputes them
from the two group means, SDs and sizes stated in the
same sentence (Student pooled-variance test, or Welch
when the sentence says Welch):

- ``wrong_t_statistic`` -- t = (M1-M2) / SE with
  SE = sqrt(sp^2 (1/n1 + 1/n2)); Cohen's d (SE step
  dropped), total-N standard error, pooled-variance
  denominator, pooled-vs-Welch confusion and the
  sign-flipped value are named as traps.
- ``wrong_degrees_of_freedom`` -- df = n1+n2-2 pooled,
  or the Welch-Satterthwaite value for Welch; n1+n2
  and n1+n2-1 are named as traps.
- ``wrong_p_value`` -- two-sided unless one-sided is
  stated, from the t distribution (regularised
  incomplete beta, no scipy); the opposite-sided p
  is named as a trap. ``p < x`` / ``p > x`` claims
  are checked as inequalities.
- ``invalid_configuration`` -- SD of zero or below,
  group size below 2, or a stated p outside [0, 1].

Correct claims are counted too, so the error rate has
a denominator (``t_test_error_rate`` is null when
none was stated). Honest scope: two independent
groups with means, SDs and sizes in one sentence;
paired and one-sample tests are not parsed (a
sentence mentioning them is skipped). "About" widens
tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import (
    _MEANS_PAIR_RE, _MEAN_ONE_RE, _SDS_PAIR_RE,
    _SD_ONE_RE, _group_sizes, _pair, _trap_text)
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

T_TEST_KINDS = (
    "wrong_t_statistic",
    "wrong_degrees_of_freedom",
    "wrong_p_value",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"paired|one[-\s]sample|single[-\s]sample",
    re.IGNORECASE)
_WELCH_RE = re.compile(r"\bwelch", re.IGNORECASE)
_ONE_SIDED_RE = re.compile(
    r"one[-\s](?:sided|tailed)", re.IGNORECASE)
# t(48) = 1.77 carries a df claim in the parentheses.
_T_RE = re.compile(
    r"\bt\s*(?:\(\s*(?P<df>\d[\d,]*(?:\.\d+)?)\s*\))?\s*"
    r"(?:statistic\s*)?(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_DF_RE = re.compile(
    r"\b(?:df|degrees\s+of\s+freedom)\s*"
    r"(?:is|was|=|:|of)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_P_RE = re.compile(
    r"\bp(?:[-\s]?value)?\s*"
    r"(?P<op>=|<|>|is|was|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)",
    re.IGNORECASE)
_PER_GROUP_RE = re.compile(
    r"\b(\d[\d,]*)\s*(?:participants?\s*|people\s*|"
    r"subjects?\s*)?(?:per\s+group|in\s+each\s+group|"
    r"each)\b", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / (
            (a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _regularised_beta(x, a, b):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a)
        - math.lgamma(b) + a * math.log(x)
        + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_p_value(t_value, df, one_sided):
    """P(|T| >= |t|) for Student t, halved one-sided."""
    x = df / (df + t_value ** 2)
    p_two = _regularised_beta(x, df / 2.0, 0.5)
    return p_two / 2.0 if one_sided else p_two


def _sizes(sentence):
    sizes = _group_sizes(sentence)
    if sizes is not None:
        return sizes
    match = _PER_GROUP_RE.search(sentence)
    if match:
        n = _num(match.group(1))
        return n, n
    return None


def _sentence_claims(sentence: str) -> list[dict]:
    if _SKIP_RE.search(sentence):
        return []
    t_match = _T_RE.search(sentence)
    df_match = _DF_RE.search(sentence)
    p_match = _P_RE.search(sentence)
    if t_match is None and df_match is None \
            and p_match is None:
        return []
    means = _pair(_MEANS_PAIR_RE, _MEAN_ONE_RE, sentence)
    sds = _pair(_SDS_PAIR_RE, _SD_ONE_RE, sentence)
    sizes = _sizes(sentence)
    if means is None or sds is None or sizes is None:
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    m1, m2 = means
    s1, s2 = sds
    n1, n2 = sizes
    welch = bool(_WELCH_RE.search(sentence))
    one_sided = bool(_ONE_SIDED_RE.search(sentence))

    if s1 <= 0 or s2 <= 0:
        bad = s1 if s1 <= 0 else s2
        return [_issue(
            "invalid_configuration", claim,
            f"a standard deviation of {_fmt(bad)} is "
            "impossible: spread cannot be zero or "
            "negative, so the t-test has no standard "
            "error")]
    if min(sizes) < 2:
        return [_issue(
            "invalid_configuration", claim,
            f"a group of {_fmt(min(sizes))} cannot "
            "estimate a standard deviation, so the "
            "t-test is undefined: each group needs "
            "at least 2")]

    diff = m1 - m2
    pooled_var = (((n1 - 1) * s1 ** 2
                   + (n2 - 1) * s2 ** 2)
                  / (n1 + n2 - 2))
    pooled_sd = math.sqrt(pooled_var)
    if welch:
        a, b = s1 ** 2 / n1, s2 ** 2 / n2
        se = math.sqrt(a + b)
        df = (a + b) ** 2 / (
            a ** 2 / (n1 - 1) + b ** 2 / (n2 - 1))
        workings = (
            f"Welch SE = sqrt({_fmt(s1)}^2/{_fmt(n1)} + "
            f"{_fmt(s2)}^2/{_fmt(n2)}) = {_fmt(se)}, "
            f"t = ({_fmt(m1)} - {_fmt(m2)})/{_fmt(se)}")
    else:
        se = math.sqrt(pooled_var * (1 / n1 + 1 / n2))
        df = n1 + n2 - 2
        workings = (
            f"pooled SD = {_fmt(pooled_sd)}, SE = "
            f"{_fmt(pooled_sd)} x sqrt(1/{_fmt(n1)} + "
            f"1/{_fmt(n2)}) = {_fmt(se)}, t = "
            f"({_fmt(m1)} - {_fmt(m2)})/{_fmt(se)}")
    expected_t = diff / se
    results = []

    if t_match is not None:
        raw = t_match.group("value")
        claimed = _num(raw)
        tolerance = _tolerance(raw, 1.0, expected_t, approx)
        if abs(claimed - expected_t) <= tolerance:
            results.append({"kind": None, "claim": claim})
        else:
            detail = (f"t is {_fmt(expected_t)}, not "
                      f"{_fmt(claimed)} ({workings})")
            welch_se = math.sqrt(s1 ** 2 / n1
                                 + s2 ** 2 / n2)
            pooled_se = math.sqrt(
                pooled_var * (1 / n1 + 1 / n2))
            traps = [
                (diff / pooled_sd,
                 "Cohen's d -- the difference over the "
                 "pooled SD, with the standard-error "
                 "step sqrt(1/n1 + 1/n2) dropped; d "
                 "measures effect size, t also weighs "
                 "how much data backs it"),
                (diff / (pooled_sd
                         / math.sqrt(n1 + n2)),
                 "the standard error built from the "
                 "TOTAL sample size -- each group "
                 "contributes its own 1/n term"),
                (diff / pooled_var,
                 "the difference divided by the pooled "
                 "VARIANCE -- no square root, no "
                 "standard error"),
                (-expected_t,
                 "the sign flipped against the stated "
                 "mean order -- t is (first mean - "
                 "second mean) over the SE"),
                (diff,
                 "the raw mean difference, never "
                 "divided by any standard error"),
            ]
            if welch:
                traps.append((
                    diff / pooled_se,
                    "the pooled-variance (Student) t -- "
                    "a Welch test uses each group's own "
                    "variance, s1^2/n1 + s2^2/n2"))
            else:
                traps.append((
                    diff / welch_se,
                    "the Welch t -- the pooled test "
                    "stated here combines both groups "
                    "into one pooled variance first"))
            detail += _trap_text(
                claimed, max(tolerance, 0.005),
                expected_t, traps)
            results.append(_issue(
                "wrong_t_statistic", claim, detail))

    df_raw = None
    if df_match is not None:
        df_raw = df_match.group("value")
    elif t_match is not None and t_match.group("df"):
        df_raw = t_match.group("df")
    if df_raw is not None:
        claimed_df = _num(df_raw)
        tolerance = _tolerance(df_raw, 1.0, df, approx)
        if abs(claimed_df - df) <= tolerance:
            results.append({"kind": None, "claim": claim})
        else:
            kind_name = ("Welch-Satterthwaite df"
                         if welch else "df")
            detail = (
                f"{kind_name} is {_fmt(df)}, not "
                f"{_fmt(claimed_df)} (n1 {_fmt(n1)}, "
                f"n2 {_fmt(n2)})")
            traps = [
                (n1 + n2,
                 "n1 + n2 with nothing subtracted -- "
                 "estimating two group means costs "
                 "two degrees of freedom"),
                (n1 + n2 - 1,
                 "n1 + n2 - 1, the one-sample df -- "
                 "two groups estimate two means, so "
                 "subtract 2"),
            ]
            if welch:
                traps.append((
                    n1 + n2 - 2,
                    "the pooled-test df -- Welch df is "
                    "reduced by unequal variances"))
            detail += _trap_text(
                claimed_df, max(tolerance, 0.005),
                df, traps)
            results.append(_issue(
                "wrong_degrees_of_freedom", claim, detail))

    if p_match is not None:
        raw = p_match.group("value").replace("%", "").strip()
        claimed_p = _num(raw)
        if "%" in p_match.group("value"):
            claimed_p /= 100.0
        op = p_match.group("op")
        expected_p = _t_p_value(expected_t, df, one_sided)
        sided = "one-sided" if one_sided else "two-sided"
        if claimed_p < 0 or claimed_p > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a p-value of {_fmt(claimed_p)} is "
                "impossible: p is a probability, so it "
                "lies between 0 and 1"))
        elif op in ("<", ">"):
            holds = (expected_p < claimed_p if op == "<"
                     else expected_p > claimed_p)
            if holds:
                results.append({"kind": None,
                                "claim": claim})
            else:
                results.append(_issue(
                    "wrong_p_value", claim,
                    f"the {sided} p-value is "
                    f"{_fmt(expected_p)} (t = "
                    f"{_fmt(expected_t)}, df = "
                    f"{_fmt(df)}), so p {op} "
                    f"{_fmt(claimed_p)} does not hold"))
        else:
            tolerance = _tolerance(
                raw, 1.0, expected_p, approx)
            if "%" in p_match.group("value"):
                tolerance /= 100.0
            if abs(claimed_p - expected_p) <= tolerance:
                results.append({"kind": None,
                                "claim": claim})
            else:
                detail = (
                    f"the {sided} p-value is "
                    f"{_fmt(expected_p)}, not "
                    f"{_fmt(claimed_p)} (t = "
                    f"{_fmt(expected_t)}, df = "
                    f"{_fmt(df)})")
                other = _t_p_value(
                    expected_t, df, not one_sided)
                detail += _trap_text(
                    claimed_p, max(tolerance, 0.001),
                    expected_p, [(
                        other,
                        "the one-sided p-value quoted "
                        "as two-sided -- a two-sided "
                        "test counts extreme results in "
                        "both directions, doubling it"
                        if not one_sided else
                        "the two-sided p-value quoted "
                        "as one-sided")])
                results.append(_issue(
                    "wrong_p_value", claim, detail))
    return results


def extract_t_test(content: str) -> list[dict]:
    """Stated t / df / p claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step t-test issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_t_test(step.content)
        results.append({
            "step": step,
            "t_test_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def t_test(traces, *,
           agent_name: str | None = None,
           tag: str | None = None,
           limit: int = 10) -> dict:
    """Audit output steps for wrong t-test maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in T_TEST_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "t_test_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["t_test_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["t_test_claims_checked"] += checked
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
                "t_test_claims_checked": checked,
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
        checked = agent["t_test_claims_checked"]
        by_agent.append({
            **agent, "t_test_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["t_test_error_rate"] is None,
        -(a["t_test_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_t_test_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_t_test_claims": steps_with_claims,
        "t_test_claims_checked": claims_checked,
        "t_test_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "t_test_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated t, df and p claims in output steps "
            "are recomputed from the two group means, "
            "SDs and sizes stated with them -- so means "
            "10 and 8, SDs 4 and 4, n1 = n2 = 25 give "
            "SE = 4 x sqrt(2/25) = 1.131 and t = 1.77 "
            "on df = 48, p = 0.083 two-sided, not "
            "t = 0.5 (that is Cohen's d, the "
            "standard-error step dropped), not df = 50 "
            "(estimating two means costs 2 df), and "
            "not p = 0.042 (the one-sided p quoted as "
            "two-sided). Welch sentences use each "
            "group's own variance and the "
            "Welch-Satterthwaite df. Paired and "
            "one-sample tests are not parsed. The "
            "judge checks that numbers appear in "
            "evidence, never recomputes t, so wrong "
            "t-test maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. "
            "Correct claims are counted, so the rate "
            "is null -- not zero -- when none was "
            "stated."),
    }
