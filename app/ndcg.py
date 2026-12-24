"""nDCG audit: grounded numbers, unnormalized ranking score.

The retrieval audit recomputes precision@k, recall@k, F1@k,
reciprocal rank and hit@k, but binary relevance cannot say
whether the *best* chunks came first. That is nDCG's job --
and its classic reporting error is quoting the raw DCG as
nDCG: "for relevance grades [3, 2, 3, 0, 1, 2], the nDCG is
13.85" passes judging whenever 13.85 is grounded, even
though nDCG is DCG divided by the ideal DCG and so lies in
[0, 1] -- here 13.85 / 14.60 = 0.949. The mirror errors are
an IDCG that forgets to sort the grades descending first
(so it equals the DCG and every ranking looks perfect), a
DCG that forgets the log discount (a plain sum of gains),
and an inverted IDCG / DCG ratio above 1.

This audit extracts stated claims from output steps and
recomputes them from the graded relevance list stated in
the same sentence, in rank order (only sentences in an
nDCG/DCG context, so unrelated numbers are not flagged):

- ``wrong_dcg`` -- sum over ranks of gain / log2(rank + 1),
  truncated at k when @k / top-k is stated. The
  undiscounted gain sum and the ideal (sorted) DCG named.
- ``wrong_idcg`` -- the same sum over the grades sorted
  descending. The unsorted DCG named: that is the
  sort-forgotten value.
- ``wrong_ndcg`` -- DCG / IDCG, in [0, 1] (percentages
  accepted). The raw DCG and the inverted ratio named.
- ``invalid_configuration`` -- a negative relevance grade,
  or a cutoff k below 1.

Gain convention: exponential gain 2^rel - 1 (the
scikit-learn convention) is the headline value, but the
linear-gain convention (gain = rel) is also in wide use, so
a claim matching either convention is counted correct --
only a value matching neither is flagged. Correct claims
are counted too, so the error rate has a denominator
(``ndcg_error_rate`` is null when none was stated). Honest
scope: the stated grade list only -- grades for documents
the answer never lists, tie handling, and averaging nDCG
over queries are not parsed; a cutoff beyond the stated
list truncates to the list. When every grade is 0 the
ideal DCG is 0 and nDCG is undefined (0 accepted, the
common convention; anything else flagged). "About" widens
tolerance to 5%; otherwise tolerance is half a unit of
the last decimal shown.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

NDCG_KINDS = (
    "wrong_dcg",
    "wrong_idcg",
    "wrong_ndcg",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:n?dcg|idcg|discounted\s+cumulative\s+gain)\b",
    re.IGNORECASE)
_GRADES_RE = re.compile(
    r"\b(?:relevance\s+(?:grades?|scores?|labels?|values?)"
    r"|graded\s+relevances?|relevances?|grades?)"
    r"\s*(?:are|is|=|:|of)?\s*"
    r"\[\s*(-?\d+(?:\.\d+)?"
    r"(?:\s*,\s*-?\d+(?:\.\d+)?)*)\s*\]",
    re.IGNORECASE)
_CUTOFF_RE = re.compile(
    r"@\s*(\d+)\b|\btop[-\s]?(\d+)\b|\bk\s*=\s*(\d+)\b",
    re.IGNORECASE)
_CLAIM_RE = re.compile(
    r"\b(n?dcg|idcg|discounted\s+cumulative\s+gain)"
    r"(?:\s*@\s*\d+)?\s*"
    r"(?:is|are|=|:|of)?\s*" + _APPROX
    + rf"({_NUM})\s*(%?)",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _dcg(grades, gain):
    return sum(gain(g) / math.log2(rank + 2)
               for rank, g in enumerate(grades))


def _values(grades, cutoff):
    """(dcg, idcg, ndcg) under both gain conventions."""
    shown = grades[:cutoff] if cutoff else grades
    ideal = sorted(grades, reverse=True)
    ideal = ideal[:cutoff] if cutoff else ideal
    out = {}
    for name, gain in (("exp", lambda g: 2.0 ** g - 1.0),
                       ("lin", lambda g: g)):
        dcg = _dcg(shown, gain)
        idcg = _dcg(ideal, gain)
        out[name] = (dcg, idcg,
                     dcg / idcg if idcg > 0 else None)
    return out


def _trap_text(claimed, tolerance, expected_values, traps):
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and all(abs(value - e) > tolerance
                        for e in expected_values):
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _verdict(kind, label, raw, percent, claim, approx,
             expected_values, workings, traps):
    claimed = _num(raw) / (100.0 if percent else 1.0)
    tolerance = _tolerance(raw, 0.01 if percent else 1.0,
                           expected_values[0], approx)
    if any(abs(claimed - e) <= tolerance
           for e in expected_values):
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected_values[0])}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance,
                         expected_values, traps)
    return [_issue(kind, claim, detail)]


def _check(sentence, match, claim, approx):
    label_raw = " ".join(match.group(1).lower().split())
    raw, percent = match.group(2), match.group(3) == "%"
    grades_match = _GRADES_RE.search(sentence)
    if grades_match is None:
        return []
    grades = [float(g) for g in
              grades_match.group(1).split(",")]
    if any(g < 0 for g in grades):
        return [_issue(
            "invalid_configuration", claim,
            "Relevance grades cannot be negative: "
            f"{_fmt(min(grades))} is not a grade, it is a "
            "sign error -- grades run from 0 (irrelevant) "
            "upwards")]
    cutoff = None
    cutoff_match = _CUTOFF_RE.search(sentence)
    if cutoff_match is not None:
        cutoff = int(next(g for g in cutoff_match.groups()
                          if g is not None))
        if cutoff < 1:
            return [_issue(
                "invalid_configuration", claim,
                f"A cutoff of {_fmt(cutoff)} keeps no "
                "results: @k needs k of at least 1")]
    values = _values(grades, cutoff)
    exp_dcg, exp_idcg, exp_ndcg = values["exp"]
    lin_dcg, lin_idcg, lin_ndcg = values["lin"]
    shown = grades[:cutoff] if cutoff else grades
    at = f"@{cutoff}" if cutoff else ""
    grade_text = "[" + ", ".join(_fmt(g) for g in grades) + "]"
    gain_note = ("exponential gain 2^rel - 1, discount "
                 "log2(rank + 1); linear gain also accepted")

    if label_raw in ("dcg", "discounted cumulative gain"):
        undiscounted = sum(2.0 ** g - 1.0 for g in shown)
        return _verdict(
            "wrong_dcg", f"DCG{at}", raw, percent, claim,
            approx, [exp_dcg, lin_dcg],
            f"grades {grade_text} in rank order, "
            + gain_note,
            [(undiscounted,
              "the undiscounted sum of gains -- each rank "
              "is discounted by log2(rank + 1), so later "
              "results count for less"),
             (exp_idcg,
              "the ideal DCG (grades sorted descending) "
              "-- DCG scores the ranking as returned, "
              "not the best possible order")])
    if label_raw == "idcg":
        return _verdict(
            "wrong_idcg", f"IDCG{at}", raw, percent, claim,
            approx, [exp_idcg, lin_idcg],
            f"grades {grade_text} sorted descending, "
            + gain_note,
            [(exp_dcg,
              "the DCG of the ranking as returned -- "
              "IDCG first sorts the grades descending, "
              "the best order the same grades could "
              "have had")])
    # nDCG.
    if exp_ndcg is None:
        claimed = _num(raw) / (100.0 if percent else 1.0)
        tolerance = _tolerance(
            raw, 0.01 if percent else 1.0, 0.0, approx)
        if abs(claimed) <= tolerance:
            return [{"kind": None, "claim": claim}]
        return [_issue(
            "wrong_ndcg", claim,
            f"nDCG{at} is undefined here, not "
            f"{_fmt(claimed)}: every grade in "
            f"{grade_text} is 0, so the ideal DCG is 0 "
            "and there is no relevant result to rank "
            "(0 is the usual convention)")]
    percent = percent or _num(raw) > 1 and _num(raw) <= 100 \
        and exp_ndcg * 100 >= 1 and abs(_num(raw)
                                       - exp_ndcg * 100) \
        < abs(_num(raw) - exp_dcg)
    inverted = (exp_idcg / exp_dcg) if exp_dcg > 0 else None
    return _verdict(
        "wrong_ndcg", f"nDCG{at}", raw, percent, claim,
        approx, [exp_ndcg, lin_ndcg],
        f"DCG {_fmt(exp_dcg)} / IDCG {_fmt(exp_idcg)} "
        f"for grades {grade_text}, " + gain_note,
        [(exp_dcg,
          "the raw DCG -- nDCG divides it by the ideal "
          "DCG, so nDCG always lies in [0, 1]"),
         (inverted,
          "IDCG / DCG, the ratio inverted -- nDCG is "
          "the achieved DCG over the ideal, never "
          "above 1")])


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    for match in _CLAIM_RE.finditer(sentence):
        # "nDCG is DCG / IDCG" states no value: the claim
        # regex needs a number, so definitions never match.
        # "DCG / IDCG is 0.949" defines nDCG; the IDCG there
        # is a divisor, not a claimed IDCG value.
        before = sentence[max(0, match.start() - 12):
                          match.start()].lower()
        if "/" in before or "divided by" in before:
            continue
        results.extend(_check(sentence, match, claim, approx))
    return results


def extract_ndcg(content: str) -> list[dict]:
    """Stated DCG/IDCG/nDCG claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step nDCG issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_ndcg(step.content)
        results.append({
            "step": step,
            "ndcg_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def ndcg(traces, *,
         agent_name: str | None = None,
         tag: str | None = None,
         limit: int = 10) -> dict:
    """Audit output steps for wrong DCG/IDCG/nDCG maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in NDCG_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "ndcg_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["ndcg_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["ndcg_claims_checked"] += checked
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
                "ndcg_claims_checked": checked,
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
        checked = agent["ndcg_claims_checked"]
        by_agent.append({
            **agent, "ndcg_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["ndcg_error_rate"] is None,
        -(a["ndcg_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_ndcg_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_ndcg_claims": steps_with_claims,
        "ndcg_claims_checked": claims_checked,
        "ndcg_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "ndcg_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated DCG, IDCG and nDCG claims in output "
            "steps are recomputed from the graded "
            "relevance list stated with them, in rank "
            "order: DCG sums gain / log2(rank + 1), IDCG "
            "is the same sum over the grades sorted "
            "descending, and nDCG = DCG / IDCG lies in "
            "[0, 1] -- so for grades [3, 2, 3, 0, 1, 2] "
            "the DCG is 13.85, the IDCG is 14.6 and the "
            "nDCG is 0.949; quoting 13.85 as the nDCG is "
            "the unnormalized value. Exponential gain "
            "2^rel - 1 is the headline convention and "
            "linear gain is also accepted, so only a "
            "value matching neither is flagged. Stated "
            "grade list only; unlisted documents, ties "
            "and averaging over queries are not parsed. "
            "The judge checks that numbers appear in "
            "evidence, never divides, so wrong nDCG maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims "
            "are counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
