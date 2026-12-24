"""RAG retrieval-metrics audit: grounded, wrong precision/recall.

The judge checks whether an answer's numbers appear in the
evidence. It never divides. So "retrieval returned the top 10
chunks, 3 relevant among them, 5 relevant chunks in total, so
precision@10 is 0.6" passes judging whenever 0.6 is grounded --
even though precision@10 is 3/10 = 0.3; 0.6 is recall@10
(3 of the 5 relevant chunks found). Swapping the two is the
classic retrieval-reporting error: it makes a retriever that
mostly returns noise look precise, and top-k gets tuned on a
lie. The same gap covers an F1 taken as the plain average of
precision and recall, a reciprocal rank quoted as the rank
itself, and a hit@k quoted as the precision.

This audit extracts stated claims from output steps and
recomputes them from the counts stated in the same sentence
(only sentences in a retrieval context -- retrieval/top-k/
relevant chunks -- so unrelated fractions are not flagged):

- ``wrong_precision_at_k`` -- relevant retrieved / k. Recall
  (relevant retrieved / total relevant) and the irrelevant
  share named.
- ``wrong_recall_at_k`` -- relevant retrieved / total
  relevant. Precision named as the swap.
- ``wrong_f1_at_k`` -- harmonic mean 2PR/(P+R); the plain
  average (P+R)/2 named (it flatters a lopsided retriever).
- ``wrong_reciprocal_rank`` -- 1 / rank of the first relevant
  result (for one query this is also its MRR contribution).
  The rank itself and 1/(rank+1) named.
- ``wrong_hit_at_k`` -- 1 when at least one relevant chunk is
  in the top k, else 0; precision named (hit is yes/no, not
  a share).
- ``invalid_configuration`` -- more relevant retrieved than
  retrieved or than exist, a non-positive k/total, or a first
  relevant rank outside 1..k.

Correct claims are counted too, so the error rate has a
denominator (``retrieval_error_rate`` is null when none was
stated). Honest scope: binary relevance and the counts as
stated only -- graded relevance (nDCG), relevance judged by a
model, and multi-query averaging beyond one stated reciprocal
rank are not parsed. Percentages and fractions both accepted.
"About" widens tolerance to 5%; otherwise tolerance is half a
unit of the last decimal shown.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

RETRIEVAL_KINDS = (
    "wrong_precision_at_k",
    "wrong_recall_at_k",
    "wrong_f1_at_k",
    "wrong_reciprocal_rank",
    "wrong_hit_at_k",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?|of|comes?\s+to)\s*"
_OPT_CONN = r"\s*(?:is|are|=|:|of)?\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:retriev\w*|top[-\s]?\d+|precision@|recall@|"
    r"hit@|f1@|reciprocal\s+rank|\bmrr\b|relevant\s+"
    r"(?:chunks?|documents?|results?))\b", re.IGNORECASE)

_K_RE = re.compile(
    rf"\btop[-\s]?({_NUM})\b"
    rf"|\bretriev\w*\s+(?:the\s+)?({_NUM})\s+"
    r"(?:chunks?|documents?|results?)\b"
    rf"|\bk\b" + _OPT_CONN + rf"({_NUM})\b",
    re.IGNORECASE)
_REL_RET_RE = re.compile(
    rf"\b({_NUM})\s+relevant\s+(?:chunks?\s+|documents?\s+|"
    r"results?\s+)?(?:among|in|within)\s+"
    r"(?:them|the\s+top|the\s+retrieved|those)\b"
    rf"|\b({_NUM})\s+of\s+(?:them|the\s+retrieved|those)\s+"
    r"(?:are|were)\s+relevant\b"
    r"|\brelevant\s+(?:retrieved|in\s+the\s+top[-\s]?\d+)\b"
    + _OPT_CONN + rf"({_NUM})\b",
    re.IGNORECASE)
_TOTAL_REL_RE = re.compile(
    rf"\b({_NUM})\s+relevant\s+(?:chunks?\s+|documents?\s+|"
    r"results?\s+)?(?:in\s+total|total|in\s+the\s+corpus|"
    r"exist\w*|overall)\b"
    r"|\btotal\s+relevant\b" + _OPT_CONN + rf"({_NUM})\b",
    re.IGNORECASE)
_RANK_RE = re.compile(
    r"\bfirst\s+relevant\b[^.]{0,40}?\b(?:rank|position)\b"
    + _OPT_CONN + rf"({_NUM})\b",
    re.IGNORECASE)

_VALUE = _APPROX + rf"({_NUM})\s*(%?)"
_PRECISION_RE = re.compile(
    r"\bprecision\s*@\s*(\d+)\b" + _CONN + _VALUE
    + r"|\bprecision\b" + _CONN + _VALUE, re.IGNORECASE)
_RECALL_RE = re.compile(
    r"\brecall\s*@\s*(\d+)\b" + _CONN + _VALUE
    + r"|\brecall\b" + _CONN + _VALUE, re.IGNORECASE)
_F1_RE = re.compile(
    r"\bf1\s*@\s*(\d+)\b" + _CONN + _VALUE
    + r"|\bf1(?:[-\s]score)?\b" + _CONN + _VALUE,
    re.IGNORECASE)
_RR_RE = re.compile(
    r"\b(?:reciprocal\s+rank|mrr)\b" + _CONN + _VALUE,
    re.IGNORECASE)
_HIT_RE = re.compile(
    r"\bhit\s*@\s*(\d+)\b" + _CONN + _VALUE, re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _first(match):
    return next(g for g in match.groups() if g is not None)


def _inputs(sentence, claim, at_k=None):
    values = {}
    for field, pattern in (("k", _K_RE),
                           ("rel_ret", _REL_RET_RE),
                           ("total_rel", _TOTAL_REL_RE),
                           ("rank", _RANK_RE)):
        match = pattern.search(sentence)
        if match:
            values[field] = _num(_first(match))
    if at_k is not None:
        values.setdefault("k", float(at_k))
    k = values.get("k")
    rel = values.get("rel_ret")
    total = values.get("total_rel")
    rank = values.get("rank")
    bad = None
    if k is not None and k <= 0:
        bad = f"k of {_fmt(k)} is not positive: nothing retrieved"
    elif total is not None and total <= 0:
        bad = (f"Total relevant of {_fmt(total)} is not "
               f"positive: recall has no denominator")
    elif rel is not None and rel < 0:
        bad = f"Relevant retrieved of {_fmt(rel)} is negative"
    elif rel is not None and k is not None and rel > k:
        bad = (f"{_fmt(rel)} relevant among the top "
               f"{_fmt(k)}: more relevant retrieved than "
               f"retrieved")
    elif rel is not None and total is not None and rel > total:
        bad = (f"{_fmt(rel)} relevant retrieved but only "
               f"{_fmt(total)} relevant exist: more found "
               f"than there are")
    elif rank is not None and rank < 1:
        bad = f"First relevant rank of {_fmt(rank)} is below 1"
    elif rank is not None and k is not None and rank > k:
        bad = (f"First relevant at rank {_fmt(rank)} is "
               f"outside the top {_fmt(k)}")
    if bad:
        return None, [_issue("invalid_configuration",
                             claim, bad)]
    return values, None


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _verdict(kind, label, raw, percent, claim, approx,
             expected, workings, traps):
    claimed = _num(raw) / (100.0 if percent else 1.0)
    tolerance = _tolerance(raw, 0.01 if percent else 1.0,
                           expected, approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance, expected, traps)
    return [_issue(kind, claim, detail)]


def _claim_value(match):
    """(at_k, raw value, is_percent) from a claim match."""
    groups = match.groups()
    if len(groups) == 5:  # @k form, else plain form
        if groups[0] is not None:
            return groups[0], groups[1], groups[2] == "%"
        return None, groups[3], groups[4] == "%"
    if len(groups) == 3:  # hit@k: only the @k form
        return groups[0], groups[1], groups[2] == "%"
    return None, groups[0], groups[1] == "%"


def _precision(v):
    return v["rel_ret"] / v["k"]


def _recall(v):
    return v["rel_ret"] / v["total_rel"]


def _check_precision(sentence, match, claim, approx):
    at_k, raw, pct = _claim_value(match)
    v, bad = _inputs(sentence, claim, at_k)
    if bad is not None:
        return bad
    if not {"k", "rel_ret"} <= v.keys():
        return []
    traps = [(1 - _precision(v),
              "the irrelevant share of the top k -- "
              "precision counts the relevant ones")]
    if "total_rel" in v:
        traps.append((_recall(v),
                      "recall@k (relevant retrieved / total "
                      "relevant) -- precision divides by k, "
                      "the chunks actually returned"))
    return _verdict(
        "wrong_precision_at_k", "Precision@k", raw, pct,
        claim, approx, _precision(v),
        f"{_fmt(v['rel_ret'])} relevant / top "
        f"{_fmt(v['k'])}", traps)


def _check_recall(sentence, match, claim, approx):
    at_k, raw, pct = _claim_value(match)
    v, bad = _inputs(sentence, claim, at_k)
    if bad is not None:
        return bad
    if not {"rel_ret", "total_rel"} <= v.keys():
        return []
    traps = []
    if "k" in v:
        traps.append((_precision(v),
                      "precision@k (relevant retrieved / k) "
                      "-- recall divides by all relevant "
                      "chunks that exist"))
    return _verdict(
        "wrong_recall_at_k", "Recall@k", raw, pct, claim,
        approx, _recall(v),
        f"{_fmt(v['rel_ret'])} found / "
        f"{_fmt(v['total_rel'])} relevant in total", traps)


def _check_f1(sentence, match, claim, approx):
    at_k, raw, pct = _claim_value(match)
    v, bad = _inputs(sentence, claim, at_k)
    if bad is not None:
        return bad
    if not {"k", "rel_ret", "total_rel"} <= v.keys():
        return []
    p, r = _precision(v), _recall(v)
    expected = 2 * p * r / (p + r) if p + r else 0.0
    traps = [((p + r) / 2,
              "the plain average of precision and recall "
              "-- F1 is the harmonic mean, which punishes "
              "the weaker of the two"),
             (p, "precision@k alone, not the F1 blend"),
             (r, "recall@k alone, not the F1 blend")]
    return _verdict(
        "wrong_f1_at_k", "F1@k", raw, pct, claim, approx,
        expected,
        f"2 * {_fmt(p)} * {_fmt(r)} / ({_fmt(p)} + "
        f"{_fmt(r)})", traps)


def _check_rr(sentence, match, claim, approx):
    _, raw, pct = _claim_value(match)
    v, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "rank" not in v:
        return []
    rank = v["rank"]
    traps = [(rank,
              "the rank itself -- reciprocal rank is "
              "1 / rank, so rank 4 scores 0.25, not 4"),
             (1 / (rank + 1),
              "1 / (rank + 1) -- ranks start at 1, so no "
              "shift is added")]
    return _verdict(
        "wrong_reciprocal_rank", "Reciprocal rank", raw,
        pct, claim, approx, 1 / rank,
        f"1 / first relevant rank {_fmt(rank)}", traps)


def _check_hit(sentence, match, claim, approx):
    at_k, raw, pct = _claim_value(match)
    v, bad = _inputs(sentence, claim, at_k)
    if bad is not None:
        return bad
    if "rel_ret" not in v:
        return []
    expected = 1.0 if v["rel_ret"] > 0 else 0.0
    traps = []
    if "k" in v:
        traps.append((_precision(v),
                      "precision@k -- hit@k is yes/no (any "
                      "relevant in the top k), not the share"))
    return _verdict(
        "wrong_hit_at_k", "Hit@k", raw, pct, claim, approx,
        expected,
        f"{_fmt(v['rel_ret'])} relevant in the top k",
        traps)


_CHECKS = (
    (_PRECISION_RE, _check_precision),
    (_RECALL_RE, _check_recall),
    (_F1_RE, _check_f1),
    (_RR_RE, _check_rr),
    (_HIT_RE, _check_hit),
)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    claimed_spans = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            if any(match.start() < end
                   and start < match.end()
                   for start, end in claimed_spans):
                continue
            claimed_spans.append(match.span())
            results.extend(check(
                sentence, match, claim, approx))
    return results


def extract_retrieval(content: str) -> list[dict]:
    """Stated RAG retrieval-metric claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step retrieval-metric issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_retrieval(step.content)
        results.append({
            "step": step,
            "retrieval_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def retrieval(traces, *,
              agent_name: str | None = None,
              tag: str | None = None,
              limit: int = 10) -> dict:
    """Audit output steps for wrong retrieval metrics."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in RETRIEVAL_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "retrieval_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["retrieval_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["retrieval_claims_checked"] += checked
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
                "retrieval_claims_checked": checked,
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
        checked = agent["retrieval_claims_checked"]
        by_agent.append({
            **agent, "retrieval_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["retrieval_error_rate"] is None,
        -(a["retrieval_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_retrieval_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_retrieval_claims": steps_with_claims,
        "retrieval_claims_checked": claims_checked,
        "retrieval_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "retrieval_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated RAG retrieval metrics in output steps "
            "are recomputed from the counts stated with "
            "them: precision@k is relevant retrieved / k "
            "and recall@k is relevant retrieved / total "
            "relevant, so top 10 with 3 relevant among "
            "them and 5 relevant in total gives precision "
            "0.3 and recall 0.6 -- quoting 0.6 as precision "
            "is the swap that makes a noisy retriever look "
            "precise. F1@k is the harmonic mean, reciprocal "
            "rank is 1 / first relevant rank, and hit@k is "
            "yes/no, not a share. Binary relevance only; "
            "graded relevance (nDCG) is not parsed. The "
            "judge checks that numbers appear in evidence, "
            "never divides, so wrong retrieval maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst step "
            "is exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero -- "
            "when none was stated."),
    }
