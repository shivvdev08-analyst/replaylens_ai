"""ANOVA audit: F is MSB/MSW, not SSB/SSW.

One-way ANOVA claims skip the mean-square step:
"group means 10, 12 and 14, SDs 4, 4 and 4, n = 25
per group, so F = 0.17" passes judging whenever 0.17
is grounded, even though 0.17 is SSB/SSW (200/1152);
F divides each sum of squares by its degrees of
freedom first -- MSB = 200/2 = 100, MSW = 1152/72 =
16, so F = 6.25 on df (2, 72), p = 0.0031, and
eta-squared = SSB/(SSB+SSW) = 0.148, not SSB/SSW.

This audit extracts stated F, degrees-of-freedom,
p-value and eta-squared claims from output steps and
recomputes them from the group means, SDs and sizes
stated in the same sentence:

- ``wrong_f_statistic`` -- F = MSB/MSW with
  SSB = sum of n_i (M_i - grand mean)^2 and
  SSW = sum of (n_i - 1) SD_i^2; SSB/SSW (the df
  division skipped), MSW/MSB (inverted) and SSB/MSW
  are named traps.
- ``wrong_degrees_of_freedom`` -- df between = k-1,
  df within = N-k; k, N-1 and N-k-1 are named traps.
- ``wrong_p_value`` -- upper tail of the F
  distribution (regularised incomplete beta, no
  scipy). ``p < x`` / ``p > x`` claims are checked
  as inequalities.
- ``wrong_eta_squared`` -- SSB/(SSB+SSW); SSB/SSW
  and partial eta-squared quoted as eta-squared in
  a one-way design are named traps.
- ``invalid_configuration`` -- fewer than 2 groups,
  mismatched means/SDs/sizes lists, SD of zero or
  below, group size below 2, or p outside [0, 1].

Correct claims are counted too, so the error rate has
a denominator (``anova_error_rate`` is null when none
was stated). Honest scope: one-way between-groups
ANOVA with means, SDs and sizes in one sentence;
two-way, repeated-measures, ANCOVA and MANOVA
sentences are skipped. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType
from .t_test import _regularised_beta

ANOVA_KINDS = (
    "wrong_f_statistic",
    "wrong_degrees_of_freedom",
    "wrong_p_value",
    "wrong_eta_squared",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_LIST = rf"{_NUM}(?:\s*,\s*{_NUM})*(?:\s*,?\s+and\s+{_NUM})?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"two[-\s]way|repeated[-\s]measures|ancova|manova|"
    r"factorial|mixed[-\s]design",
    re.IGNORECASE)
_MEANS_RE = re.compile(
    r"\b(?:group\s+)?means?\s*(?:are|were|=|:)?\s*"
    rf"(?P<list>{_LIST})", re.IGNORECASE)
_SDS_RE = re.compile(
    r"\b(?:sds?|standard\s+deviations?)\s*"
    r"(?:are|were|=|:)?\s*"
    rf"(?P<list>{_LIST})", re.IGNORECASE)
_SIZES_RE = re.compile(
    r"\b(?:group\s+sizes?|sizes?|ns)\s*"
    r"(?:are|were|=|:)?\s*"
    rf"(?P<list>{_LIST})", re.IGNORECASE)
_PER_GROUP_RE = re.compile(
    r"\bn\s*=\s*(?P<n>\d[\d,]*)\s*(?:per\s+group|"
    r"in\s+each\s+group|each)\b|"
    r"\b(?P<n2>\d[\d,]*)\s*(?:participants?\s*|"
    r"people\s*|subjects?\s*)?(?:per\s+group|"
    r"in\s+each\s+group)\b", re.IGNORECASE)
# F(2, 72) = 6.25 carries both df claims in parens.
_F_RE = re.compile(
    r"\bF\s*(?:\(\s*(?P<dfb>\d[\d,]*(?:\.\d+)?)\s*,\s*"
    r"(?P<dfw>\d[\d,]*(?:\.\d+)?)\s*\))?\s*"
    r"(?:statistic\s*)?(?:is|was|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_DF_BETWEEN_RE = re.compile(
    r"\bdf\s*(?:between|numerator)\s*"
    r"(?:is|was|=|:|of)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_DF_WITHIN_RE = re.compile(
    r"\bdf\s*(?:within|denominator|error)\s*"
    r"(?:is|was|=|:|of)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_ETA_RE = re.compile(
    r"(?:eta[-\s]?squared|η²|eta2|η2)\s*"
    r"(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)
_P_RE = re.compile(
    r"\bp(?:[-\s]?value)?\s*"
    r"(?P<op>=|<|>|is|was|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _parse_list(raw):
    return [_num(v) for v in re.findall(_NUM, raw)]


def _f_p_value(f_value, df_between, df_within):
    """P(X >= f) for F(df_between, df_within)."""
    if f_value <= 0:
        return 1.0
    x = df_within / (df_within + df_between * f_value)
    return _regularised_beta(
        x, df_within / 2.0, df_between / 2.0)


def _sentence_claims(sentence: str) -> list[dict]:
    if _SKIP_RE.search(sentence):
        return []
    means_match = _MEANS_RE.search(sentence)
    sds_match = _SDS_RE.search(sentence)
    if means_match is None or sds_match is None:
        return []
    f_match = _F_RE.search(sentence)
    eta_match = _ETA_RE.search(sentence)
    p_match = _P_RE.search(sentence)
    dfb_match = _DF_BETWEEN_RE.search(sentence)
    dfw_match = _DF_WITHIN_RE.search(sentence)
    if (f_match is None and eta_match is None
            and p_match is None and dfb_match is None
            and dfw_match is None):
        return []
    means = _parse_list(means_match.group("list"))
    sds = _parse_list(sds_match.group("list"))
    sizes_match = _SIZES_RE.search(sentence)
    per_group = _PER_GROUP_RE.search(sentence)
    if sizes_match is not None:
        sizes = _parse_list(sizes_match.group("list"))
    elif per_group is not None:
        raw_n = per_group.group("n") or per_group.group("n2")
        sizes = [_num(raw_n)] * len(means)
    else:
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    k = len(means)

    def invalid(detail):
        return [_issue("invalid_configuration",
                       claim, detail)]

    if k < 2:
        return invalid(
            "a one-way ANOVA needs at least 2 groups: "
            f"only {_fmt(k)} group mean is stated")
    if len(sds) != k or len(sizes) != k:
        return invalid(
            f"{_fmt(k)} group means but "
            f"{_fmt(len(sds))} SDs and "
            f"{_fmt(len(sizes))} group sizes are "
            "stated: each group needs one mean, one "
            "SD and one size")
    for sd in sds:
        if sd <= 0:
            return invalid(
                f"an SD of {_fmt(sd)} is impossible "
                "here: within-group variance would be "
                "zero or negative, so MSW cannot be "
                "formed")
    for size in sizes:
        if size < 2 or size != int(size):
            return invalid(
                f"a group size of {_fmt(size)} cannot "
                "carry an SD: each group needs at "
                "least 2 whole cases")
    total_n = sum(sizes)
    grand = sum(n * m for n, m in zip(sizes, means)) / total_n
    ssb = sum(n * (m - grand) ** 2
              for n, m in zip(sizes, means))
    ssw = sum((n - 1) * sd ** 2
              for n, sd in zip(sizes, sds))
    df_between = k - 1
    df_within = total_n - k
    msb = ssb / df_between
    msw = ssw / df_within
    f_value = msb / msw
    eta_squared = ssb / (ssb + ssw)
    workings = (
        f"grand mean {_fmt(grand)}, SSB = {_fmt(ssb)}, "
        f"SSW = {_fmt(ssw)}, MSB = {_fmt(ssb)}/"
        f"{_fmt(df_between)} = {_fmt(msb)}, MSW = "
        f"{_fmt(ssw)}/{_fmt(df_within)} = {_fmt(msw)}")
    results = []

    if f_match is not None:
        raw = f_match.group("value")
        claimed = _num(raw)
        tolerance = _tolerance(raw, 1.0, f_value, approx)
        if abs(claimed - f_value) <= tolerance:
            results.append({"kind": None, "claim": claim})
        else:
            detail = (
                f"F is {_fmt(f_value)}, not "
                f"{_fmt(claimed)} ({workings}, "
                f"F = MSB/MSW)")
            detail += _trap_text(
                claimed, max(tolerance, 0.005), f_value, [
                    (ssb / ssw if ssw else None,
                     "SSB/SSW -- each sum of squares is "
                     "divided by its df first: "
                     "F = (SSB/df between)/(SSW/df "
                     "within)"),
                    (msw / msb if msb else None,
                     "MSW/MSB, the ratio inverted -- "
                     "between-group variance goes on "
                     "top"),
                    (ssb / msw,
                     "SSB/MSW -- SSB is divided by "
                     "df between before the ratio"),
                ])
            results.append(_issue(
                "wrong_f_statistic", claim, detail))

    df_claims = []
    if dfb_match is not None:
        df_claims.append(("between",
                          dfb_match.group("value"),
                          df_between))
    elif f_match is not None and f_match.group("dfb"):
        df_claims.append(("between", f_match.group("dfb"),
                          df_between))
    if dfw_match is not None:
        df_claims.append(("within",
                          dfw_match.group("value"),
                          df_within))
    elif f_match is not None and f_match.group("dfw"):
        df_claims.append(("within", f_match.group("dfw"),
                          df_within))
    for label, raw, expected_df in df_claims:
        claimed_df = _num(raw)
        tolerance = _tolerance(raw, 1.0, expected_df, approx)
        if abs(claimed_df - expected_df) <= tolerance:
            results.append({"kind": None, "claim": claim})
        else:
            if label == "between":
                formula = f"k - 1 = {_fmt(k)} - 1"
                traps = [(
                    k,
                    "the number of groups k -- one df "
                    "is spent on the grand mean, so "
                    "df between = k - 1")]
            else:
                formula = (f"N - k = {_fmt(total_n)} - "
                           f"{_fmt(k)}")
                traps = [
                    (total_n - 1,
                     "N - 1, the total df -- df within "
                     "is what remains after df between: "
                     "N - k"),
                    (total_n - k - 1,
                     "N - k - 1 -- the grand mean is "
                     "already counted in df between, "
                     "not subtracted twice"),
                ]
            detail = (
                f"df {label} is {_fmt(expected_df)}, "
                f"not {_fmt(claimed_df)} ({formula})")
            detail += _trap_text(
                claimed_df, max(tolerance, 0.005),
                expected_df, traps)
            results.append(_issue(
                "wrong_degrees_of_freedom", claim, detail))

    if eta_match is not None:
        raw = eta_match.group("value").replace("%", "").strip()
        claimed_eta = _num(raw)
        if "%" in eta_match.group("value"):
            claimed_eta /= 100.0
        tolerance = _tolerance(raw, 1.0, eta_squared, approx)
        if "%" in eta_match.group("value"):
            tolerance /= 100.0
        if claimed_eta < 0 or claimed_eta > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"an eta-squared of {_fmt(claimed_eta)} "
                "is impossible: it is a share of the "
                "total sum of squares, so it lies "
                "between 0 and 1"))
        elif abs(claimed_eta - eta_squared) <= tolerance:
            results.append({"kind": None, "claim": claim})
        else:
            detail = (
                f"eta-squared is {_fmt(eta_squared)}, "
                f"not {_fmt(claimed_eta)} (SSB/(SSB+SSW) "
                f"= {_fmt(ssb)}/{_fmt(ssb + ssw)})")
            detail += _trap_text(
                claimed_eta, max(tolerance, 0.000001),
                eta_squared, [(
                    ssb / ssw if ssw else None,
                    "SSB/SSW -- eta-squared divides by "
                    "the TOTAL sum of squares, "
                    "SSB + SSW")])
            results.append(_issue(
                "wrong_eta_squared", claim, detail))

    if p_match is not None:
        raw = p_match.group("value").replace("%", "").strip()
        claimed_p = _num(raw)
        if "%" in p_match.group("value"):
            claimed_p /= 100.0
        op = p_match.group("op")
        expected_p = _f_p_value(f_value, df_between, df_within)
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
                    f"the p-value is {_fmt(expected_p)} "
                    f"(F = {_fmt(f_value)}, df = "
                    f"({_fmt(df_between)}, "
                    f"{_fmt(df_within)})), so p {op} "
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
                results.append(_issue(
                    "wrong_p_value", claim,
                    f"the p-value is {_fmt(expected_p)}, "
                    f"not {_fmt(claimed_p)} (F = "
                    f"{_fmt(f_value)}, df = "
                    f"({_fmt(df_between)}, "
                    f"{_fmt(df_within)}))"))
    return results


def extract_anova(content: str) -> list[dict]:
    """Stated F / df / p / eta-squared claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step ANOVA issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_anova(step.content)
        results.append({
            "step": step,
            "anova_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def anova(traces, *,
          agent_name: str | None = None,
          tag: str | None = None,
          limit: int = 10) -> dict:
    """Audit output steps for wrong ANOVA maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in ANOVA_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "anova_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["anova_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["anova_claims_checked"] += checked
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
                "anova_claims_checked": checked,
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
        checked = agent["anova_claims_checked"]
        by_agent.append({
            **agent, "anova_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["anova_error_rate"] is None,
        -(a["anova_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_anova_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_anova_claims": steps_with_claims,
        "anova_claims_checked": claims_checked,
        "anova_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "anova_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated F, df, p and eta-squared claims in "
            "output steps are recomputed from the group "
            "means, SDs and sizes stated with them -- "
            "so means 10, 12 and 14, SDs 4, 4 and 4, "
            "n = 25 per group give SSB = 200, SSW = "
            "1152, MSB = 100, MSW = 16, F = 6.25 on "
            "df (2, 72), p = 0.0031, eta-squared = "
            "0.148, not F = 0.17 (SSB/SSW, the df "
            "division skipped). Two-way, repeated-"
            "measures, ANCOVA and MANOVA tests are not "
            "parsed. The judge checks that numbers "
            "appear in evidence, never recomputes "
            "ANOVA, so wrong ANOVA maths passes "
            "judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims "
            "are counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
