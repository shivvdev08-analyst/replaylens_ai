"""A/B-test audit: a lift is not a percentage point.

Experiment readouts mix up relative and absolute change
and quote whichever p-value looks better: "control: 400
conversions out of 10,000 visitors, treatment: 60
conversions out of 1,000 visitors, so the uplift is 2%"
passes judging whenever 2% is grounded, even though 2
percentage points is the absolute difference (4% to 6%);
the relative uplift is 50%, the pooled two-proportion
z-statistic is 3.01 and the two-sided p-value is
0.0026 (0.0013 is the one-sided value, 0.010 comes from
the unpooled standard error).

This audit extracts stated claims from output steps and
recomputes them from the control/treatment conversion
counts stated in the same sentence:

- ``wrong_conversion_rate`` -- conversions / visitors
  per group. The other group's rate and the pooled rate
  named as traps.
- ``wrong_uplift`` -- relative uplift
  (treatment - control) / control. The absolute
  percentage-point difference, difference / treatment,
  the treatment/control ratio and the treatment rate
  named as traps. Undefined when the control rate is 0.
- ``wrong_absolute_difference`` -- treatment - control
  in percentage points. The relative uplift named as a
  trap.
- ``wrong_z_statistic`` -- difference over the pooled
  standard error sqrt(p(1-p)(1/n_c + 1/n_t)) with p the
  pooled rate. The unpooled-SE and sign-flipped values
  named as traps.
- ``wrong_p_value`` -- two-sided normal p-value unless
  the sentence says one-sided. The other tail and the
  unpooled-SE p-value named as traps.
- ``wrong_significance`` -- "statistically significant"
  (at a stated alpha, default 5%) checked against the
  two-sided p-value.
- ``invalid_configuration`` -- more conversions than
  visitors, zero visitors, a claimed p-value/rate
  outside [0, 1], or a z/p/uplift claim where it is
  undefined (zero pooled variance, zero control rate).

Correct claims are counted too, so the error rate has a
denominator (``ab_test_error_rate`` is null when none
was stated). Honest scope: two-proportion z-test with
counts stated in one sentence; chi-squared, t-tests,
sequential/peeking corrections and multi-arm tests are
not parsed. "About" widens tolerance to 5%; otherwise
tolerance is half a unit of the last decimal shown.
Percentages are accepted.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

AB_TEST_KINDS = (
    "wrong_conversion_rate",
    "wrong_uplift",
    "wrong_absolute_difference",
    "wrong_z_statistic",
    "wrong_p_value",
    "wrong_significance",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_UNIT = r"(?P<unit>%|percentage\s+points?|pp)?"
_CONTEXT_RE = re.compile(
    r"uplift|\blift\b|p-?value|z-?(?:statistic|score)|"
    r"statistically\s+significant|conversion\s+rate|"
    r"absolute\s+difference|percentage\s+points?",
    re.IGNORECASE)


def _group_patterns(label):
    return [
        re.compile(
            rf"\b{label}(?:\s+group)?\b[^.;]{{0,40}}?"
            rf"(?P<x>\d[\d,]*)\s*"
            r"(?:conversions?|successes?)?\s*"
            r"(?:out\s+of|of|from|/)\s*"
            r"(?P<n>\d[\d,]*)",
            re.IGNORECASE),
        re.compile(
            rf"\b{label}(?:\s+group)?\b[^.;]{{0,40}}?"
            r"(?P<n>\d[\d,]*)\s*"
            r"(?:visitors?|users?|sessions?|people)\b"
            r"[^.;]{0,30}?(?P<x>\d[\d,]*)\s*"
            r"(?:conversions?|successes?)",
            re.IGNORECASE),
    ]


_GROUP_RES = {label: _group_patterns(label)
              for label in ("control", "treatment")}
_RATE_RE = re.compile(
    r"\b(?P<group>control|treatment)(?:\s+group)?\s+"
    r"(?:conversion\s+)?rate\s*(?:is|was|=|:|of)?\s*"
    + _APPROX + rf"(?P<value>{_NUM})\s*{_UNIT}",
    re.IGNORECASE)
_UPLIFT_RE = re.compile(
    r"\b(?:relative\s+)?(?:uplift|lift)\s*"
    r"(?:is|was|=|:|of)?\s*"
    + _APPROX + rf"(?P<value>{_NUM})\s*{_UNIT}",
    re.IGNORECASE)
_ABS_RE = re.compile(
    r"\b(?:absolute\s+(?:difference|lift|uplift)|"
    r"difference)\s*(?:is|was|=|:|of)?\s*"
    + _APPROX + rf"(?P<value>{_NUM})\s*{_UNIT}",
    re.IGNORECASE)
_PP_RE = re.compile(
    rf"(?P<value>{_NUM})\s*"
    r"(?P<unit>percentage\s+points?|pp)\s+"
    r"(?:increase|difference|lift|gain|improvement)\b",
    re.IGNORECASE)
_Z_RE = re.compile(
    r"\bz(?:-?(?:statistic|score|value))?\s*"
    r"(?:is|was|=|:)\s*"
    + _APPROX + rf"(?P<value>{_NUM})",
    re.IGNORECASE)
_P_RE = re.compile(
    r"\b(?:p-?value\s*(?:is|was|=|:|of)?|p\s*=)\s*"
    + _APPROX + rf"(?P<value>{_NUM})\s*(?P<unit>%?)",
    re.IGNORECASE)
_SIG_RE = re.compile(
    r"\b(?P<neg>not\s+|n't\s+|never\s+)?"
    r"(?:statistically\s+significant|"
    r"significant\s+at\s+(?:the\s+)?"
    rf"(?P<alpha2>{_NUM})\s*(?P<alpha2_unit>%|level))"
    r"(?:\s+at\s+(?:the\s+)?"
    rf"(?P<alpha>{_NUM})\s*(?P<alpha_unit>%|level))?",
    re.IGNORECASE)
_ONE_SIDED_RE = re.compile(
    r"one[\s-]?(?:sided|tailed)", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None and math.isfinite(value) \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _verdict(kind, label, raw, unit, claim, approx,
             expected, workings, traps):
    scale = 0.01 if unit else 1.0
    claimed = _num(raw) * scale
    tolerance = _tolerance(raw, scale, expected, approx)
    if abs(claimed - expected) <= tolerance:
        return {"kind": None, "claim": claim}
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance, expected, traps)
    return _issue(kind, claim, detail)


def _counts(sentence):
    found = {}
    for label, patterns in _GROUP_RES.items():
        for pattern in patterns:
            match = pattern.search(sentence)
            if match:
                found[label] = (
                    int(_num(match.group("x"))),
                    int(_num(match.group("n"))))
                break
    return found if len(found) == 2 else None


def _values(sentence):
    """(values, workings) or (None, invalid) or (None, None)."""
    counts = _counts(sentence)
    if counts is None:
        return None, None
    (xc, nc), (xt, nt) = counts["control"], counts["treatment"]
    for label, x, n in (("control", xc, nc),
                        ("treatment", xt, nt)):
        if n == 0:
            return None, (
                f"the {label} group has 0 visitors: a "
                "conversion rate with no denominator is "
                "undefined, not 0")
        if x > n:
            return None, (
                f"the {label} group has {_fmt(x)} "
                f"conversions out of {_fmt(n)} visitors: "
                "conversions cannot exceed visitors")
    pc, pt = xc / nc, xt / nt
    diff = pt - pc
    pooled = (xc + xt) / (nc + nt)
    se_pooled = math.sqrt(
        pooled * (1 - pooled) * (1 / nc + 1 / nt))
    se_unpooled = math.sqrt(
        pc * (1 - pc) / nc + pt * (1 - pt) / nt)
    values = {
        "control_rate": pc, "treatment_rate": pt,
        "pooled_rate": pooled, "diff": diff,
        "uplift": diff / pc if pc else None,
        "ratio": pt / pc if pc else None,
        "diff_over_treatment": diff / pt if pt else None,
        "z": diff / se_pooled if se_pooled else None,
        "z_unpooled": (diff / se_unpooled
                       if se_unpooled else None),
    }
    for key in ("z", "z_unpooled"):
        z = values[key]
        values[key.replace("z", "p")] = (
            math.erfc(abs(z) / math.sqrt(2))
            if z is not None else None)
    workings = (
        f"control {_fmt(xc)}/{_fmt(nc)} = {_fmt(pc)}, "
        f"treatment {_fmt(xt)}/{_fmt(nt)} = {_fmt(pt)}")
    return values, workings


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    one_sided = bool(_ONE_SIDED_RE.search(sentence))
    found = []  # (position, result)

    def add(pos, result):
        found.append((pos, result))

    matches = []
    for pattern, kind in (
            (_RATE_RE, "rate"), (_UPLIFT_RE, "uplift"),
            (_ABS_RE, "abs"), (_PP_RE, "abs"),
            (_Z_RE, "z"), (_P_RE, "p"), (_SIG_RE, "sig")):
        matches.extend(
            (m.start(), kind, m)
            for m in pattern.finditer(sentence))
    if not matches:
        return []
    values, workings = _values(sentence)

    for pos, kind, match in sorted(matches):
        if kind == "sig":
            if values is None:
                if workings is not None:
                    add(pos, _issue(
                        "invalid_configuration",
                        claim, workings))
                continue
            if values["p"] is None:
                add(pos, _issue(
                    "invalid_configuration", claim,
                    "significance is undefined here: the "
                    "pooled standard error is 0 (both "
                    "groups converted at 0% or 100%), so "
                    "there is no z-statistic or p-value"))
                continue
            raw_alpha = (match.group("alpha")
                         or match.group("alpha2"))
            alpha_unit = (match.group("alpha_unit")
                          or match.group("alpha2_unit"))
            alpha = _num(raw_alpha) if raw_alpha else 0.05
            if alpha_unit == "%" or alpha > 1:
                alpha /= 100.0
            claimed_sig = not match.group("neg")
            actual_sig = values["p"] < alpha
            if claimed_sig == actual_sig:
                add(pos, {"kind": None, "claim": claim})
            else:
                add(pos, _issue(
                    "wrong_significance", claim,
                    f"the two-sided p-value is "
                    f"{_fmt(values['p'])}, which is "
                    f"{'below' if actual_sig else 'not below'} "
                    f"alpha {_fmt(alpha)}: the result is "
                    f"{'' if actual_sig else 'not '}"
                    f"statistically significant at that "
                    f"level ({workings})"))
            continue

        raw = match.group("value")
        unit = match.group("unit") if "unit" in match.re.groupindex \
            else None
        claimed = _num(raw) * (0.01 if unit else 1.0)
        if kind == "rate":
            group = match.group("group").lower()
            name = f"{group} conversion rate"
            error_kind, key = "wrong_conversion_rate", \
                f"{group}_rate"
            other = "treatment" if group == "control" \
                else "control"
            traps = []
            if values is not None:
                traps = [
                    (values[f"{other}_rate"],
                     f"the {other} group's rate, not the "
                     f"{group} rate"),
                    (values["pooled_rate"],
                     "the pooled rate across both groups, "
                     f"not the {group} rate")]
            detail_workings = workings
            invalid = not 0.0 <= claimed <= 1.0
            invalid_detail = (
                f"{name} cannot be {_fmt(claimed)}: a "
                "conversion rate lies in [0, 1]")
        elif kind == "uplift":
            name, error_kind, key = (
                "relative uplift", "wrong_uplift", "uplift")
            traps = []
            if values is not None:
                traps = [
                    (values["diff"],
                     "the absolute difference in "
                     "percentage points, not the relative "
                     "uplift -- relative uplift divides "
                     "the difference by the control rate"),
                    (values["diff_over_treatment"],
                     "the difference divided by the "
                     "treatment rate -- relative uplift "
                     "divides by the control rate, the "
                     "baseline"),
                    (values["ratio"],
                     "the treatment/control ratio, not "
                     "the uplift -- uplift is ratio - 1"),
                    (values["treatment_rate"],
                     "the treatment conversion rate, "
                     "not the uplift")]
            detail_workings = (
                "relative uplift = (treatment - control)"
                " / control; " + str(workings))
            invalid, invalid_detail = False, ""
        elif kind == "abs":
            name, error_kind, key = (
                "absolute difference",
                "wrong_absolute_difference", "diff")
            traps = []
            if values is not None:
                traps = [
                    (values["uplift"],
                     "the relative uplift, not the "
                     "absolute difference -- the absolute "
                     "difference is in percentage points"),
                    (values["treatment_rate"],
                     "the treatment conversion rate, "
                     "not the difference"),
                    (values["control_rate"],
                     "the control conversion rate, "
                     "not the difference")]
            detail_workings = (
                "absolute difference = treatment rate - "
                "control rate; " + str(workings))
            invalid = not -1.0 <= claimed <= 1.0
            invalid_detail = (
                f"absolute difference cannot be "
                f"{_fmt(claimed)}: rates lie in [0, 1], "
                "so their difference lies in [-1, 1]")
        elif kind == "z":
            name, error_kind, key = (
                "z-statistic", "wrong_z_statistic", "z")
            traps = []
            if values is not None and values["z"] is not None:
                traps = [
                    (values["z_unpooled"],
                     "the z-statistic from the unpooled "
                     "standard error -- the two-proportion "
                     "z-test pools both groups under the "
                     "null hypothesis"),
                    (-values["z"],
                     "the sign-flipped z-statistic "
                     "(control - treatment) -- the "
                     "convention here is treatment - "
                     "control")]
            detail_workings = (
                "z = (treatment - control) / pooled "
                "standard error; " + str(workings))
            invalid, invalid_detail = False, ""
        else:  # p-value
            name = ("one-sided p-value" if one_sided
                    else "two-sided p-value")
            error_kind, key = "wrong_p_value", "p"
            traps = []
            if values is not None and values["p"] is not None:
                traps = [
                    (values["p"] / 2 if not one_sided
                     else values["p"],
                     "the one-sided p-value, not the "
                     "two-sided one -- halving the tail "
                     "needs a direction fixed before "
                     "seeing the data"
                     if not one_sided else
                     "the two-sided p-value, not the "
                     "one-sided one"),
                    ((values["p_unpooled"] / 2 if one_sided
                      else values["p_unpooled"]),
                     "the p-value from the unpooled "
                     "standard error -- the z-test pools "
                     "both groups under the null"),
                    (1 - values["p"],
                     "1 - p, not the p-value")]
            detail_workings = (
                f"{name} from the pooled z-statistic; "
                + str(workings))
            invalid = not 0.0 <= claimed <= 1.0
            invalid_detail = (
                f"p-value cannot be {_fmt(claimed)}: "
                "it lies in [0, 1]")

        if invalid:
            add(pos, _issue("invalid_configuration",
                            claim, invalid_detail))
            continue
        if values is None:
            if workings is not None:
                add(pos, _issue("invalid_configuration",
                                claim, workings))
            continue
        expected = values[key]
        if kind == "p" and one_sided and expected is not None:
            expected = expected / 2
        if expected is None:
            reason = (
                "relative uplift is undefined when the "
                "control rate is 0: there is no baseline "
                "to divide by, so report the absolute "
                "difference instead"
                if kind == "uplift" else
                f"{name} is undefined here: the pooled "
                "standard error is 0 (both groups "
                "converted at 0% or 100%)")
            add(pos, _issue("invalid_configuration",
                            claim, reason))
            continue
        add(pos, _verdict(error_kind, name, raw, unit,
                          claim, approx, expected,
                          detail_workings, traps))
    return [result for _, result in sorted(found)]


def extract_ab_test(content: str) -> list[dict]:
    """Stated A/B-test claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step A/B-test issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_ab_test(step.content)
        results.append({
            "step": step,
            "ab_test_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def ab_test(traces, *,
            agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong A/B-test maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in AB_TEST_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "ab_test_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["ab_test_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["ab_test_claims_checked"] += checked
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
                "ab_test_claims_checked": checked,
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
        checked = agent["ab_test_claims_checked"]
        by_agent.append({
            **agent, "ab_test_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["ab_test_error_rate"] is None,
        -(a["ab_test_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_ab_test_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_ab_test_claims": steps_with_claims,
        "ab_test_claims_checked": claims_checked,
        "ab_test_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "ab_test_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated A/B-test claims in output steps are "
            "recomputed from the control/treatment "
            "conversion counts stated with them -- so "
            "control 400/10,000 (4%) against treatment "
            "60/1,000 (6%) is a 2-percentage-point "
            "absolute difference and a 50% relative "
            "uplift (2% quoted as uplift mixes the two), "
            "with pooled z-statistic 3.01 and two-sided "
            "p-value 0.0026 (0.0013 is one-sided, 0.010 "
            "comes from the unpooled standard error). "
            "Relative uplift is undefined at a 0% "
            "control rate. Chi-squared, t-tests, "
            "sequential corrections and multi-arm tests "
            "are not parsed. The judge checks that "
            "numbers appear in evidence, never divides "
            "by the control rate, so wrong experiment "
            "maths passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a "
            "worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
