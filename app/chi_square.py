"""Chi-square audit: df is (rows-1)(cols-1), not cells-1.

Chi-square claims for a contingency table go wrong in
predictable ways: "observed [[40, 10], [20, 30]], so
chi-square = 20, df = 3" passes judging whenever those
numbers are grounded, even though the expected counts
under independence are row total x column total / N =
[[30, 20], [30, 20]], giving chi-square = 16.67 on
df = (2-1)(2-1) = 1, p = 0.000045. The claimed 20 is
what an equal split (N/4 = 25 in every cell) gives,
and df = 3 is cells - 1, which ignores that the row
and column totals are fixed.

This audit extracts stated chi-square, df, p-value and
expected-count claims from output steps and recomputes
them from the observed table stated in the same
sentence as a matrix literal ``[[a, b], [c, d]]``:

- ``wrong_chi_square`` -- sum of (O-E)^2/E with
  E = row total x column total / N; equal-split
  expected counts, dividing by O instead of E, the
  Yates-corrected value quoted as uncorrected (and
  vice versa when Yates is stated) are named traps.
- ``wrong_degrees_of_freedom`` -- (rows-1)(cols-1);
  cells-1 and rows+cols-2 are named traps.
- ``wrong_p_value`` -- upper tail of the chi-square
  distribution (regularised incomplete gamma, no
  scipy); the p at the cells-1 df is named as a trap.
  ``p < x`` / ``p > x`` claims are checked as
  inequalities.
- ``wrong_expected_counts`` -- a stated expected
  matrix checked cell by cell against row x col / N;
  the equal split N/(rows x cols) is named.
- ``invalid_configuration`` -- negative or non-integer
  counts, a zero row/column total (expected counts
  of zero), a table under 2x2, or p outside [0, 1].

Correct claims are counted too, so the error rate has
a denominator (``chi_square_error_rate`` is null when
none was stated). Honest scope: independence tests
with the observed table as a matrix literal in one
sentence; goodness-of-fit, McNemar and Fisher exact
sentences are skipped, and small expected counts are
not flagged (that is a validity warning, not wrong
arithmetic). "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

CHI_SQUARE_KINDS = (
    "wrong_chi_square",
    "wrong_degrees_of_freedom",
    "wrong_p_value",
    "wrong_expected_counts",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"goodness[-\s]of[-\s]fit|mcnemar|fisher",
    re.IGNORECASE)
_YATES_RE = re.compile(r"\byates", re.IGNORECASE)
_ROW = rf"\[\s*{_NUM}(?:\s*,\s*{_NUM})*\s*\]"
_MATRIX_RE = re.compile(
    rf"\[\s*{_ROW}(?:\s*,\s*{_ROW})*\s*\]")
# chi-square(1) = 16.67 carries a df claim in parens;
# chi-square(1, N = 100) is the APA form.
_CHI_RE = re.compile(
    r"(?:chi[-\s]?square|chi2|χ²|χ2|x²)"
    r"\s*(?:\(\s*(?P<df>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*,\s*n\s*=\s*[\d,]+)?\s*\))?\s*"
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


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _gamma_p_series(a, x):
    """Regularised lower incomplete gamma P(a, x)."""
    term = 1.0 / a
    total = term
    for n in range(1, 501):
        term *= x / (a + n)
        total += term
        if abs(term) < abs(total) * 1e-15:
            break
    return total * math.exp(
        -x + a * math.log(x) - math.lgamma(a))


def _gamma_q_fraction(a, x):
    """Regularised upper incomplete gamma Q(a, x)."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b else 1.0 / tiny
    h = d
    for i in range(1, 501):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return math.exp(
        -x + a * math.log(x) - math.lgamma(a)) * h


def _chi_square_p_value(chi2, df):
    """P(X >= chi2) for chi-square with df degrees."""
    if chi2 <= 0:
        return 1.0
    a, x = df / 2.0, chi2 / 2.0
    if x < a + 1.0:
        return 1.0 - _gamma_p_series(a, x)
    return _gamma_q_fraction(a, x)


def _matrices(sentence):
    """(observed, expected-or-None) matrix literals."""
    observed = None
    expected = None
    for match in _MATRIX_RE.finditer(sentence):
        rows = [
            [_num(v) for v in re.findall(_NUM, row)]
            for row in re.findall(_ROW, match.group(0))]
        before = sentence[max(0, match.start() - 30):
                          match.start()].lower()
        if "expected" in before and expected is None:
            expected = rows
        elif observed is None:
            observed = rows
    return observed, expected


def _fmt_matrix(matrix):
    return "[" + ", ".join(
        "[" + ", ".join(_fmt(v) for v in row) + "]"
        for row in matrix) + "]"


def _sentence_claims(sentence: str) -> list[dict]:
    if _SKIP_RE.search(sentence):
        return []
    chi_match = _CHI_RE.search(sentence)
    df_match = _DF_RE.search(sentence)
    p_match = _P_RE.search(sentence)
    observed, expected_claim = _matrices(sentence)
    if observed is None:
        return []
    if (chi_match is None and df_match is None
            and p_match is None
            and expected_claim is None):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    rows = len(observed)
    cols = len(observed[0]) if rows else 0

    def invalid(detail):
        return [_issue("invalid_configuration",
                       claim, detail)]

    if rows < 2 or cols < 2 or any(
            len(row) != cols for row in observed):
        return invalid(
            f"a {_fmt(rows)}x{_fmt(cols)} table has no "
            "chi-square test of independence: it needs "
            "at least 2 rows and 2 columns of equal "
            "length")
    for row in observed:
        for value in row:
            if value < 0:
                return invalid(
                    f"an observed count of "
                    f"{_fmt(value)} is impossible: "
                    "counts cannot be negative")
            if value != int(value):
                return invalid(
                    f"an observed count of "
                    f"{_fmt(value)} is not a whole "
                    "number: contingency-table cells "
                    "count cases")
    row_totals = [sum(row) for row in observed]
    col_totals = [sum(observed[r][c] for r in range(rows))
                  for c in range(cols)]
    total = sum(row_totals)
    if min(row_totals) <= 0 or min(col_totals) <= 0:
        return invalid(
            "a row or column total of zero makes some "
            "expected counts zero, so (O-E)^2/E divides "
            "by zero: that row or column carries no "
            "cases and must be dropped")
    expected = [[row_totals[r] * col_totals[c] / total
                 for c in range(cols)]
                for r in range(rows)]
    df = (rows - 1) * (cols - 1)
    yates = bool(_YATES_RE.search(sentence)) \
        and rows == 2 and cols == 2

    def statistic(exp, corrected):
        return sum(
            (max(abs(o - e) - 0.5, 0.0) ** 2 / e
             if corrected else (o - e) ** 2 / e)
            for o_row, e_row in zip(observed, exp)
            for o, e in zip(o_row, e_row))

    chi2 = statistic(expected, yates)
    workings = (
        f"expected = row total x column total / "
        f"{_fmt(total)} = {_fmt_matrix(expected)}, "
        f"chi-square = sum of (O-E)^2/E")
    results = []

    if chi_match is not None:
        raw = chi_match.group("value")
        claimed = _num(raw)
        tolerance = _tolerance(raw, 1.0, chi2, approx)
        if abs(claimed - chi2) <= tolerance:
            results.append({"kind": None, "claim": claim})
        else:
            detail = (
                f"chi-square is {_fmt(chi2)}, not "
                f"{_fmt(claimed)} ({workings})")
            equal = [[total / (rows * cols)] * cols
                     for _ in range(rows)]
            traps = [
                (statistic(equal, False),
                 "the value from an EQUAL split of N "
                 "over the cells -- expected counts "
                 "follow the row and column totals, "
                 "not N/(rows x cols), unless the "
                 "margins happen to be equal"),
                (sum((o - e) ** 2 / o
                     for o_row, e_row
                     in zip(observed, expected)
                     for o, e in zip(o_row, e_row)
                     if o),
                 "dividing by the OBSERVED count -- "
                 "each term is (O-E)^2/E, scaled by "
                 "what independence predicts"),
                (sum(abs(o - e) / e
                     for o_row, e_row
                     in zip(observed, expected)
                     for o, e in zip(o_row, e_row)),
                 "the differences never squared -- "
                 "each term is (O-E)^2/E"),
            ]
            if rows == 2 and cols == 2:
                traps.append((
                    statistic(expected, not yates),
                    "the uncorrected value quoted for "
                    "a Yates-corrected test -- Yates "
                    "shrinks each |O-E| by 0.5 first"
                    if yates else
                    "the Yates-corrected value -- "
                    "unless Yates is stated, each term "
                    "uses the full |O-E|"))
            detail += _trap_text(
                claimed, max(tolerance, 0.005),
                chi2, traps)
            results.append(_issue(
                "wrong_chi_square", claim, detail))

    df_raw = None
    if df_match is not None:
        df_raw = df_match.group("value")
    elif chi_match is not None and chi_match.group("df"):
        df_raw = chi_match.group("df")
    if df_raw is not None:
        claimed_df = _num(df_raw)
        tolerance = _tolerance(df_raw, 1.0, df, approx)
        if abs(claimed_df - df) <= tolerance:
            results.append({"kind": None, "claim": claim})
        else:
            detail = (
                f"df is {_fmt(df)}, not "
                f"{_fmt(claimed_df)} (({_fmt(rows)}-1) x "
                f"({_fmt(cols)}-1) for a "
                f"{_fmt(rows)}x{_fmt(cols)} table)")
            detail += _trap_text(
                claimed_df, max(tolerance, 0.005), df, [
                    (rows * cols - 1,
                     "cells - 1, the goodness-of-fit df "
                     "-- fixed row and column totals "
                     "leave only (rows-1)(cols-1) cells "
                     "free to vary"),
                    (rows + cols - 2,
                     "rows + cols - 2, the two-sample "
                     "t-test shape -- here df multiplies: "
                     "(rows-1)(cols-1)"),
                ])
            results.append(_issue(
                "wrong_degrees_of_freedom", claim, detail))

    if expected_claim is not None:
        same_shape = (
            len(expected_claim) == rows and all(
                len(row) == cols
                for row in expected_claim))
        tolerance = max(0.51, total * 0.001)
        if approx:
            tolerance = max(tolerance, total * 0.01)
        matches = same_shape and all(
            abs(expected_claim[r][c] - expected[r][c])
            <= tolerance
            for r in range(rows) for c in range(cols))
        if matches:
            results.append({"kind": None, "claim": claim})
        else:
            detail = (
                f"expected counts are "
                f"{_fmt_matrix(expected)}, not "
                f"{_fmt_matrix(expected_claim)} "
                f"(row total x column total / "
                f"{_fmt(total)})")
            equal_value = total / (rows * cols)
            if same_shape and all(
                    abs(v - equal_value) <= tolerance
                    for row in expected_claim
                    for v in row):
                detail += (
                    " -- the claimed counts are an "
                    "EQUAL split of N over the cells; "
                    "independence predicts each cell "
                    "from its own row and column totals")
            results.append(_issue(
                "wrong_expected_counts", claim, detail))

    if p_match is not None:
        raw = p_match.group("value").replace("%", "").strip()
        claimed_p = _num(raw)
        if "%" in p_match.group("value"):
            claimed_p /= 100.0
        op = p_match.group("op")
        expected_p = _chi_square_p_value(chi2, df)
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
                    f"(chi-square = {_fmt(chi2)}, df = "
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
                    f"the p-value is {_fmt(expected_p)}, "
                    f"not {_fmt(claimed_p)} (chi-square "
                    f"= {_fmt(chi2)}, df = {_fmt(df)})")
                detail += _trap_text(
                    claimed_p, max(tolerance, 0.000001),
                    expected_p, [(
                        _chi_square_p_value(
                            chi2, rows * cols - 1),
                        "the p-value at df = cells - 1 -- "
                        "the table's df is "
                        "(rows-1)(cols-1), and a larger "
                        "df makes the same chi-square "
                        "look less extreme")])
                results.append(_issue(
                    "wrong_p_value", claim, detail))
    return results


def extract_chi_square(content: str) -> list[dict]:
    """Stated chi-square / df / p / expected claims."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step chi-square issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_chi_square(step.content)
        results.append({
            "step": step,
            "chi_square_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def chi_square(traces, *,
               agent_name: str | None = None,
               tag: str | None = None,
               limit: int = 10) -> dict:
    """Audit output steps for wrong chi-square maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in CHI_SQUARE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "chi_square_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["chi_square_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["chi_square_claims_checked"] += checked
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
                "chi_square_claims_checked": checked,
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
        checked = agent["chi_square_claims_checked"]
        by_agent.append({
            **agent, "chi_square_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["chi_square_error_rate"] is None,
        -(a["chi_square_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_chi_square_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_chi_square_claims": steps_with_claims,
        "chi_square_claims_checked": claims_checked,
        "chi_square_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "chi_square_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated chi-square, df, p and expected-count "
            "claims in output steps are recomputed from "
            "the observed table stated with them -- so "
            "[[40, 10], [20, 30]] has expected counts "
            "row total x column total / 100 = "
            "[[30, 20], [30, 20]], chi-square = 16.67 "
            "on df = (2-1)(2-1) = 1, p = 0.000045, not "
            "chi-square = 20 (an equal split of N over "
            "the cells) and not df = 3 (cells - 1, the "
            "goodness-of-fit df). Yates sentences use "
            "the continuity correction. Goodness-of-fit, "
            "McNemar and Fisher exact tests are not "
            "parsed. The judge checks that numbers "
            "appear in evidence, never recomputes "
            "chi-square, so wrong chi-square maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims "
            "are counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
