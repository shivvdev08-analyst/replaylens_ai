"""LoRA audit: grounded, wrong low-rank adapter maths.

The judge checks whether an answer's numbers appear in the
evidence. It never counts parameters. So "LoRA rank 8,
input dimension 4096, output dimension 4096, trainable
parameters are 8192" passes judging whenever those numbers
are grounded -- even though the adapter holds two matrices,
A (r x d_in) and B (d_out x r), so trainable parameters
are r * (d_in + d_out) = 8 * 8192 = 65,536: 8192 is the
rank forgotten, and 32,768 counts only one of the two
matrices. The same gap covers quoting the full matrix
size d_in * d_out as the trainable count, the scaling
factor as alpha alone instead of alpha / r, and a merged
delta entry that never had the scaling applied.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence (only sentences in a LoRA context):

- ``wrong_trainable_parameters`` -- r * (d_in + d_out)
  per adapted matrix. Forgetting the rank, counting one
  matrix, and quoting the full matrix are named.
- ``wrong_full_parameters`` -- d_in * d_out for the
  frozen base matrix; the adapter count is named.
- ``wrong_trainable_fraction`` -- trainable / full.
  r / d (one matrix only) and the inverted ratio named.
- ``wrong_reduction_factor`` -- full / trainable, how
  many times fewer parameters the adapter trains; the
  fraction itself is named.
- ``wrong_scaling_factor`` -- alpha / r. Alpha alone
  and r / alpha are named.
- ``wrong_delta_entry`` -- (alpha / r) * (BA entry) for
  the merged weight update; the unscaled entry and
  alpha * entry are named.
- ``wrong_total_trainable`` -- layers/modules times the
  per-matrix count; the per-matrix count is named.
- ``invalid_configuration`` -- a non-positive or
  non-integer rank/dimension/layer count, or a
  non-positive alpha.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score (``lora_error_rate``
is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed, for one adapted
matrix shape. Biases, embeddings/lm_head training, DoRA,
quantised-base (QLoRA) memory and spelled-out numbers are
not parsed; a rank at or above the smaller dimension is
legal maths (just no saving), so it is not flagged.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

LORA_KINDS = (
    "wrong_trainable_parameters",
    "wrong_full_parameters",
    "wrong_trainable_fraction",
    "wrong_reduction_factor",
    "wrong_scaling_factor",
    "wrong_delta_entry",
    "wrong_total_trainable",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\blora\b|low[-\s]rank\s+adapt",
    re.IGNORECASE)


def _input_re(names):
    return re.compile(
        rf"\b(?:{names})\s*(?:is|=|:)?\s*({_NUM})",
        re.IGNORECASE)


_FIELD_RES = {
    "rank": re.compile(
        rf"\b(?:lora\s+)?rank\s*(?:r\s*)?(?:is|=|:)?\s*"
        rf"({_NUM})|\br\s*=\s*({_NUM})", re.IGNORECASE),
    "alpha": _input_re(r"(?:lora\s+)?alpha"),
    "d_in": _input_re(
        r"input\s+(?:dimension|size)|d_in|in_features"),
    "d_out": _input_re(
        r"output\s+(?:dimension|size)|d_out|out_features"),
    "layers": re.compile(
        rf"\b(?:layers|target\s+modules|modules|matrices)"
        rf"\s*(?:is|=|:)?\s*({_NUM})"
        rf"|\b({_NUM})\s+(?:layers|target\s+modules|"
        rf"modules|matrices)\b", re.IGNORECASE),
    "ba_entry": _input_re(
        r"(?:ba|b\s*a|product)\s+entry"),
}
_WHOLE_FIELDS = ("rank", "d_in", "d_out", "layers")

_TOTAL_RE = re.compile(
    r"\btotal\s+trainable\s+(?:parameters|params)"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_TRAINABLE_RE = re.compile(
    r"(?<!total )\b(?:trainable|adapter)\s+"
    r"(?:parameters|params)"
    r"(?:\s+per\s+(?:matrix|layer|module))?"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_FULL_RE = re.compile(
    r"\b(?:full(?:\s+fine[-\s]tuning)?|frozen|base)\s+"
    r"(?:matrix\s+|weight\s+)?(?:parameters|params)"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_FRACTION_RE = re.compile(
    r"\btrainable\s+(?:fraction|percentage|percent|share)"
    + _CONN + _APPROX + rf"({_NUM})(\s*%)?",
    re.IGNORECASE)
_REDUCTION_RE = re.compile(
    r"\b(?:parameter\s+)?reduction\s+factor"
    + _CONN + _APPROX + rf"({_NUM})"
    + rf"|\b({_NUM})\s+times\s+fewer\s+"
    r"(?:trainable\s+)?(?:parameters|params)",
    re.IGNORECASE)
_SCALING_RE = re.compile(
    r"\b(?:lora\s+)?scaling\s+factor"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_DELTA_RE = re.compile(
    r"\b(?:merged\s+)?(?:delta\s+(?:weight\s+)?entry|"
    r"weight\s+update\s+entry|update\s+entry)"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    if not match:
        return None
    for group in match.groups():
        if group is not None:
            return float(group.replace(",", ""))
    return None


def _named_trap(claimed_raw, claimed, expected, approx,
                traps):
    best = None
    for value, description in traps:
        if value is not None and _matches(
                claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-15:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    if best is not None:
        return f" -- the claimed value is {best[1]}"
    return ""


def _invalid(claim, detail):
    return [_issue("invalid_configuration", claim, detail)]


def _verdict(kind, label, claimed_raw, claim, approx,
             expected, workings, traps, scale=1.0):
    claimed = float(claimed_raw.replace(",", "")) / scale
    raw_clean = claimed_raw.replace(",", "")
    if scale != 1.0:
        places = (len(raw_clean.split(".", 1)[1])
                  if "." in raw_clean else 0)
        match_raw = f"{claimed:.{places + 2}f}"
    else:
        match_raw = raw_clean
    if _matches(match_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _named_trap(match_raw, claimed, expected,
                          approx, traps)
    return [_issue(kind, claim, detail)]


def _need(sentence, claim, fields):
    """(values, error): values None when an input is absent."""
    values = {}
    for field in fields:
        value = _value(_FIELD_RES[field], sentence)
        if value is None:
            return None, None
        if field in _WHOLE_FIELDS and (
                value <= 0 or value != int(value)):
            return None, _invalid(
                claim,
                f"LoRA {field} {_fmt(value)} is not a "
                f"positive whole number: ranks, dimensions "
                f"and layer counts come in whole units, so "
                f"no adapter exists for it")
        if field == "alpha" and value <= 0:
            return None, _invalid(
                claim,
                f"LoRA alpha {_fmt(value)} is not positive: "
                f"the update is scaled by alpha / r, so a "
                f"zero or negative alpha disables or "
                f"reverses the adapter instead of scaling it")
        values[field] = value
    return values, None


def _counts(values):
    trainable = values["rank"] * (
        values["d_in"] + values["d_out"])
    full = values["d_in"] * values["d_out"]
    return trainable, full


def _check_trainable(sentence, claimed_raw, claim, approx):
    values, bad = _need(
        sentence, claim, ("rank", "d_in", "d_out"))
    if bad is not None:
        return bad
    if values is None:
        return []
    trainable, full = _counts(values)
    rank, d_in, d_out = (values["rank"], values["d_in"],
                         values["d_out"])
    return _verdict(
        "wrong_trainable_parameters",
        "Trainable parameters per matrix",
        claimed_raw, claim, approx, trainable,
        f"r * (d_in + d_out) = {_fmt(rank)} * "
        f"({_fmt(d_in)} + {_fmt(d_out)}) -- the adapter "
        f"is two matrices, A (r x d_in) and B "
        f"(d_out x r), and both are trained while the "
        f"base weight stays frozen",
        [(d_in + d_out,
          "d_in + d_out, the rank forgotten -- each of "
          "the two adapter matrices has r rows or "
          "columns, so the sum is multiplied by r"),
         (rank * d_in,
          "r * d_in, matrix A only -- B "
          "(d_out x r) is trained too"),
         (rank * d_out,
          "r * d_out, matrix B only -- A "
          "(r x d_in) is trained too"),
         (full,
          "d_in * d_out, the full frozen matrix -- "
          "that is the count LoRA avoids training")])


def _check_full(sentence, claimed_raw, claim, approx):
    values, bad = _need(sentence, claim, ("d_in", "d_out"))
    if bad is not None:
        return bad
    if values is None:
        return []
    rank = _value(_FIELD_RES["rank"], sentence)
    trainable = (rank * (values["d_in"] + values["d_out"])
                 if rank else None)
    return _verdict(
        "wrong_full_parameters", "Full matrix parameters",
        claimed_raw, claim, approx,
        values["d_in"] * values["d_out"],
        f"d_in * d_out = {_fmt(values['d_in'])} * "
        f"{_fmt(values['d_out'])} -- the frozen base "
        f"matrix is dense, every input connects to "
        f"every output",
        [(trainable,
          "r * (d_in + d_out), the adapter's trainable "
          "count -- the full matrix it adapts is "
          "d_in * d_out"),
         (values["d_in"] + values["d_out"],
          "d_in + d_out -- a dense matrix multiplies "
          "its dimensions, it does not add them")])


def _check_fraction(sentence, claimed_raw, claim, approx,
                    percent=False):
    values, bad = _need(
        sentence, claim, ("rank", "d_in", "d_out"))
    if bad is not None:
        return bad
    if values is None:
        return []
    trainable, full = _counts(values)
    smaller = min(values["d_in"], values["d_out"])
    return _verdict(
        "wrong_trainable_fraction", "Trainable fraction",
        claimed_raw, claim, approx, trainable / full,
        f"r * (d_in + d_out) / (d_in * d_out) = "
        f"{_fmt(trainable)} / {_fmt(full)} -- both "
        f"adapter matrices count against the one frozen "
        f"matrix they adapt",
        [(values["rank"] / smaller,
          "r / d, one adapter matrix only -- A and B "
          "together double it for a square matrix"),
         (full / trainable,
          "full / trainable, the reduction factor -- "
          "the fraction is its reciprocal")],
        scale=100.0 if percent else 1.0)


def _check_reduction(sentence, claimed_raw, claim, approx):
    values, bad = _need(
        sentence, claim, ("rank", "d_in", "d_out"))
    if bad is not None:
        return bad
    if values is None:
        return []
    trainable, full = _counts(values)
    return _verdict(
        "wrong_reduction_factor", "Reduction factor",
        claimed_raw, claim, approx, full / trainable,
        f"(d_in * d_out) / (r * (d_in + d_out)) = "
        f"{_fmt(full)} / {_fmt(trainable)} -- how many "
        f"times fewer parameters the adapter trains "
        f"than full fine-tuning of this matrix",
        [(trainable / full,
          "trainable / full, the trainable fraction -- "
          "the reduction factor is its reciprocal"),
         (full / (values["rank"] * values["d_in"]),
          "the factor for matrix A alone -- B is "
          "trained too, halving the saving for a "
          "square matrix")])


def _check_scaling(sentence, claimed_raw, claim, approx):
    values, bad = _need(sentence, claim, ("rank", "alpha"))
    if bad is not None:
        return bad
    if values is None:
        return []
    rank, alpha = values["rank"], values["alpha"]
    return _verdict(
        "wrong_scaling_factor", "LoRA scaling factor",
        claimed_raw, claim, approx, alpha / rank,
        f"alpha / r = {_fmt(alpha)} / {_fmt(rank)} -- "
        f"dividing by r keeps the update size roughly "
        f"stable when the rank changes, so alpha alone "
        f"is not the scale",
        [(alpha,
          "alpha itself -- the scale divides alpha "
          "by the rank"),
         (rank / alpha,
          "r / alpha, inverted -- alpha is the "
          "numerator"),
         (alpha * rank,
          "alpha * r -- the rank divides, it does "
          "not multiply")])


def _check_delta(sentence, claimed_raw, claim, approx):
    values, bad = _need(
        sentence, claim, ("rank", "alpha", "ba_entry"))
    if bad is not None:
        return bad
    if values is None:
        return []
    scale = values["alpha"] / values["rank"]
    entry = values["ba_entry"]
    return _verdict(
        "wrong_delta_entry", "Merged delta entry",
        claimed_raw, claim, approx, scale * entry,
        f"(alpha / r) * BA entry = {_fmt(scale)} * "
        f"{_fmt(entry)} -- merging adds "
        f"(alpha / r) * B @ A to the frozen weight, "
        f"scaling included",
        [(entry,
          "the unscaled BA entry -- the merged update "
          "carries the alpha / r scaling"),
         (values["alpha"] * entry,
          "alpha * BA entry -- the scaling is "
          "alpha / r, the rank still divides")])


def _check_total(sentence, claimed_raw, claim, approx):
    values, bad = _need(
        sentence, claim,
        ("rank", "d_in", "d_out", "layers"))
    if bad is not None:
        return bad
    if values is None:
        return []
    trainable, _full = _counts(values)
    return _verdict(
        "wrong_total_trainable", "Total trainable parameters",
        claimed_raw, claim, approx,
        values["layers"] * trainable,
        f"layers * r * (d_in + d_out) = "
        f"{_fmt(values['layers'])} * {_fmt(trainable)} "
        f"-- every adapted matrix carries its own A "
        f"and B pair",
        [(trainable,
          "the per-matrix count -- each adapted layer "
          "or module has its own adapter pair")])


_CHECKS = (
    (_TOTAL_RE, _check_total),
    (_TRAINABLE_RE, _check_trainable),
    (_FULL_RE, _check_full),
    (_FRACTION_RE, _check_fraction),
    (_REDUCTION_RE, _check_reduction),
    (_SCALING_RE, _check_scaling),
    (_DELTA_RE, _check_delta),
)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            groups = [g for g in match.groups()
                      if g is not None]
            if not groups:
                continue
            percent = groups[-1].strip() == "%"
            claimed = groups[-2] if percent else groups[0]
            if check is _check_fraction:
                results.extend(check(
                    sentence, claimed, claim, approx,
                    percent=percent))
            else:
                results.extend(check(
                    sentence, claimed, claim, approx))
    return results


def extract_lora(content: str) -> list[dict]:
    """Stated LoRA claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step LoRA issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_lora(step.content)
        results.append({
            "step": step,
            "lora_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def lora(traces, *, agent_name: str | None = None,
         tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated LoRA maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in LORA_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "lora_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["lora_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["lora_claims_checked"] += checked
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
                "lora_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong LoRA maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["lora_claims_checked"]
        by_agent.append({**agent, "lora_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["lora_error_rate"] is None,
        -(a["lora_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_lora_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_lora_claims": steps_with_claims,
        "lora_claims_checked": claims_checked,
        "lora_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "lora_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated LoRA claims in output steps are "
            "recomputed from the rank, alpha and "
            "dimensions stated with them: trainable "
            "parameters per matrix = r * (d_in + d_out) "
            "for the two adapter matrices A and B, full "
            "matrix = d_in * d_out, scaling = alpha / r, "
            "merged delta = (alpha / r) * BA -- so rank "
            "8 on a 4096 x 4096 matrix trains 65,536 "
            "parameters, not 8,192 (rank forgotten) or "
            "32,768 (one matrix). The judge checks that "
            "numbers appear in evidence, never counts "
            "parameters, so wrong LoRA maths passes "
            "judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
