"""Chinchilla scaling audit: grounded, wrong optimal-size maths.

The judge checks whether an answer's numbers appear in the
evidence. It never multiplies parameters by 20. So "the
Chinchilla-optimal token count for a 7 billion parameter
model is 70 billion tokens" passes judging whenever 70
billion is grounded -- even though the Chinchilla rule of
thumb is about 20 training tokens per parameter, so the
compute-optimal token count is about 140 billion, not 10
tokens per parameter. The same gap covers inverting tokens
per parameter (parameters divided by tokens), sizing a
model from a compute budget as if one token per parameter
were optimal, and calling a run overtrained by its raw
tokens-per-parameter ratio instead of by that ratio over
the optimal 20.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence
(only sentences in a Chinchilla / compute-optimal /
tokens-per-parameter context):

- ``wrong_optimal_tokens`` -- about 20 * N tokens for N
  parameters, or sqrt(10 * C / 3) tokens for a compute
  budget C (from C = 6 * N * D with D = 20 * N). The
  10-tokens-per-parameter value and one token per
  parameter are named.
- ``wrong_optimal_parameters`` -- D / 20 parameters for D
  tokens, or sqrt(C / 120) parameters for compute budget C
  (C = 6 * N * 20 * N = 120 * N^2). The 10-per-parameter
  and one-per-parameter sizings are named.
- ``wrong_tokens_per_parameter`` -- D / N. The inverted
  N / D is named.
- ``wrong_overtraining_factor`` -- overtrained by
  (D / N) / 20, undertrained by 20 / (D / N). Quoting the
  raw ratio, or the inverse factor, is named.
- ``invalid_configuration`` -- a non-positive parameter,
  token or compute value.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``chinchilla_error_rate`` is null then).

Honest scope: 20 tokens per parameter is the Chinchilla
rule of thumb for compute-optimal training (the fitted
optimum is near it, not exactly it), so "about" widens
tolerance to 10% and only claims explicitly labelled
Chinchilla-/compute-optimal are checked against it --
deliberately overtrained models (trained far past 20 for
cheaper inference) are legitimate and are never flagged
for their ratio alone. The compute-budget forms also use
the 6 * N * D estimate. Only explicit forms naming the
claim and its inputs in one sentence are recomputed;
spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .models import StepType

CHINCHILLA_KINDS = (
    "wrong_optimal_tokens",
    "wrong_optimal_parameters",
    "wrong_tokens_per_parameter",
    "wrong_overtraining_factor",
    "invalid_configuration")

# Chinchilla rule of thumb: ~20 training tokens per
# parameter at the compute optimum.
_OPTIMAL_RATIO = 20.0

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|of|equals?)?\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:chinchilla|compute[-\s]optimal|"
    r"tokens?\s+per\s+parameter|"
    r"over[-\s]?train(?:ed|ing)?|"
    r"under[-\s]?train(?:ed|ing)?)\b",
    re.IGNORECASE)
_SCALE = (r"(?:\s*-?\s*(thousand|million|billion|trillion)"
          r"|\s*([kmbt])(?=[-\s]))?")
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9,
           "trillion": 1e12, "k": 1e3, "m": 1e6,
           "b": 1e9, "t": 1e12}
_OPTIMAL = (r"(?:chinchilla[-\s]optimal|"
            r"compute[-\s]optimal|optimal)")

_OPTIMAL_TOKENS_RE = re.compile(
    rf"\b{_OPTIMAL}\s+(?:training\s+)?"
    r"(?:token\s+count|tokens?|training\s+tokens?)"
    rf"(?:\s+for\s+(?:a\s+)?{_NUM}"
    r"(?:\s*-?\s*(?:thousand|million|billion|trillion)"
    r"|\s*[kmbt](?=[-\s]))?[-\s]"
    r"parameters?\s+model)?"
    + _CONN + _APPROX
    + rf"({_NUM}){_SCALE}\s*(?:tokens?)?\b",
    re.IGNORECASE)
_OPTIMAL_PARAMS_RE = re.compile(
    rf"\b{_OPTIMAL}\s+"
    r"(?:model\s+size|parameter\s+count|parameters?|"
    r"model)"
    + _CONN + _APPROX
    + rf"({_NUM}){_SCALE}\s*(?:parameters?)?\b",
    re.IGNORECASE)
_RATIO_RE = re.compile(
    r"\btokens?\s+per\s+parameter"
    + _CONN + _APPROX + rf"({_NUM})\b"
    rf"|(?<![\w.])({_NUM})\s+tokens?\s+per\s+parameter\b",
    re.IGNORECASE)
_FACTOR_RE = re.compile(
    r"\b(over|under)[-\s]?trained\s+by\s+"
    r"(?:a\s+factor\s+of\s+)?"
    + _APPROX + rf"({_NUM})\s*(?:x|times)?\b",
    re.IGNORECASE)

_PARAMS_RES = (
    re.compile(rf"(?<![\w.])({_NUM}){_SCALE}[-\s]+"
               r"parameters?\b", re.IGNORECASE),
    re.compile(rf"\bparameters?\s*(?:count\s*)?"
               rf"(?:is|=|:|of)\s*({_NUM}){_SCALE}\b",
               re.IGNORECASE),
    re.compile(rf"\bN\s*=\s*({_NUM}){_SCALE}\b"),
)
_TOKENS_RES = (
    re.compile(rf"(?<![\w.])({_NUM}){_SCALE}\s+"
               r"(?:training\s+)?tokens?\b"
               r"(?!\s*(?:per|/))", re.IGNORECASE),
    re.compile(rf"\b(?:training\s+)?tokens?\s*"
               rf"(?:is|=|:|of)\s*({_NUM}){_SCALE}\b",
               re.IGNORECASE),
    re.compile(rf"\bD\s*=\s*({_NUM}){_SCALE}\b"),
)
_COMPUTE_RE = re.compile(
    rf"\b(?:compute\s+(?:budget|of)|budget\s+of|C\s*=)\s*"
    rf"({_NUM})\s*"
    r"(zettaflops|exaflops|petaflops|teraflops|"
    r"zflops|eflops|pflops|tflops|flops)?\b",
    re.IGNORECASE)
_UNITS = {"flops": 1.0, "tflops": 1e12, "teraflops": 1e12,
          "pflops": 1e15, "petaflops": 1e15,
          "eflops": 1e18, "exaflops": 1e18,
          "zflops": 1e21, "zettaflops": 1e21}


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _scaled(raw, word, letter):
    scale = _SCALES.get((word or letter or "").lower(), 1.0)
    return _num(raw) * scale, scale


def _fmt_big(value):
    if abs(value) >= 1e15 or (0 < abs(value) < 1e-3):
        return f"{value:.6g}"
    return _fmt(value)


def _tolerance(claimed_raw, factor, expected, approx):
    if approx:
        # 20 tokens/parameter is itself a rule of thumb.
        return max(abs(expected) * 0.10, 0.01) + 1e-9
    raw = claimed_raw.replace(",", "")
    mantissa, _, exponent = raw.lower().partition("e")
    places = (len(mantissa.split(".", 1)[1])
              if "." in mantissa else 0)
    power = (int(exponent) if exponent else 0) - places
    return 0.5 * 10 ** power * factor + 1e-9


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    for field, patterns in (("params", _PARAMS_RES),
                            ("tokens", _TOKENS_RES)):
        for pattern in patterns:
            match = pattern.search(sentence)
            if match:
                values[field], _ = _scaled(
                    match.group(1), match.group(2),
                    match.group(3))
                break
    match = _COMPUTE_RE.search(sentence)
    if match:
        unit = (match.group(2) or "flops").lower()
        values["compute"] = _num(match.group(1)) \
            * _UNITS[unit]
    for field, label in (("params", "Parameter count"),
                         ("tokens", "Token count"),
                         ("compute", "Compute budget")):
        value = values.get(field)
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{label} of {_fmt_big(value)} is not "
                f"positive: no such training run exists")]
    return values, None


def _verdict(kind, label, claimed_raw, factor, claim, approx,
             expected, workings, traps, fmt=_fmt_big):
    claimed = _num(claimed_raw) * factor
    tolerance = _tolerance(claimed_raw, factor, expected,
                           approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {fmt(expected)}, not "
              f"{fmt(claimed)} ({workings})")
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    if best is not None:
        detail += f" -- the claimed value is {best[1]}"
    return [_issue(kind, claim, detail)]


def _claim_factor(groups):
    raw = groups[0]
    _, scale = _scaled(raw, groups[1], groups[2])
    return raw, scale


def _check_optimal_tokens(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    raw, factor = _claim_factor(groups)
    if "params" in values:
        n = values["params"]
        traps = [
            (10 * n,
             "10 tokens per parameter -- the Chinchilla "
             "optimum is about 20 tokens per parameter, "
             "so the token count doubles"),
            (n,
             "one token per parameter -- the optimum is "
             "about 20 tokens for every parameter"),
        ]
        return _verdict(
            "wrong_optimal_tokens",
            "Chinchilla-optimal tokens", raw, factor,
            claim, approx, _OPTIMAL_RATIO * n,
            f"20 * N = 20 * {_fmt_big(n)}", traps)
    if "compute" in values:
        c = values["compute"]
        # C = 6 * N * D and D = 20 * N, so
        # D = sqrt(10 * C / 3).
        traps = [
            (math.sqrt(c / 6),
             "the size if one token per parameter were "
             "optimal (D = N in C = 6 * N * D) -- at "
             "20 tokens per parameter the same compute "
             "trains a smaller model on far more tokens"),
            (math.sqrt(5 * c / 3),
             "the 10-tokens-per-parameter optimum -- "
             "Chinchilla puts the optimum near 20"),
        ]
        return _verdict(
            "wrong_optimal_tokens",
            "Chinchilla-optimal tokens", raw, factor,
            claim, approx, math.sqrt(10 * c / 3),
            f"sqrt(10 * C / 3) with C = {_fmt_big(c)} "
            f"(C = 6 * N * D, D = 20 * N)", traps)
    return []


def _check_optimal_params(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    raw, factor = _claim_factor(groups)
    if "compute" in values:
        c = values["compute"]
        # C = 6 * N * (20 * N) = 120 * N^2.
        traps = [
            (math.sqrt(c / 6),
             "the size if one token per parameter were "
             "optimal -- C = 6 * N * D with D = 20 * N "
             "gives C = 120 * N^2, not 6 * N^2"),
            (math.sqrt(c / 60),
             "the 10-tokens-per-parameter optimum -- "
             "Chinchilla puts the optimum near 20, so "
             "the model is smaller and the token count "
             "larger for the same compute"),
        ]
        return _verdict(
            "wrong_optimal_parameters",
            "Chinchilla-optimal parameters", raw, factor,
            claim, approx, math.sqrt(c / 120),
            f"sqrt(C / 120) with C = {_fmt_big(c)} "
            f"(C = 6 * N * 20 * N)", traps)
    if "tokens" in values:
        d = values["tokens"]
        traps = [
            (d / 10,
             "tokens / 10, the 10-tokens-per-parameter "
             "sizing -- the Chinchilla optimum is about "
             "20 tokens per parameter"),
            (d,
             "one parameter per token -- the optimum "
             "spends about 20 tokens on each parameter"),
        ]
        return _verdict(
            "wrong_optimal_parameters",
            "Chinchilla-optimal parameters", raw, factor,
            claim, approx, d / _OPTIMAL_RATIO,
            f"D / 20 = {_fmt_big(d)} / 20", traps)
    return []


def _check_ratio(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "params" not in values or "tokens" not in values:
        return []
    n, d = values["params"], values["tokens"]
    traps = [
        (n / d,
         "parameters / tokens, the ratio inverted -- "
         "tokens per parameter divides the token count "
         "by the parameter count"),
    ]
    return _verdict(
        "wrong_tokens_per_parameter",
        "Tokens per parameter", groups[0] or groups[1],
        1.0, claim,
        approx, d / n,
        f"D / N = {_fmt_big(d)} / {_fmt_big(n)}", traps,
        fmt=_fmt)


def _check_factor(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "params" not in values or "tokens" not in values:
        return []
    ratio = values["tokens"] / values["params"]
    over = groups[0].lower() == "over"
    expected = (ratio / _OPTIMAL_RATIO if over
                else _OPTIMAL_RATIO / ratio)
    inverse = (_OPTIMAL_RATIO / ratio if over
               else ratio / _OPTIMAL_RATIO)
    traps = [
        (ratio,
         "the raw tokens-per-parameter ratio -- the "
         "factor is measured against the optimal 20, "
         "so it is the ratio divided by 20"
         if over else
         "the raw tokens-per-parameter ratio -- the "
         "undertrained factor is 20 divided by the "
         "ratio"),
        (inverse,
         "the inverse factor -- overtrained means the "
         "ratio exceeds 20, undertrained that it falls "
         "short of 20"),
    ]
    label = ("Overtraining factor" if over
             else "Undertraining factor")
    workings = (
        f"(D / N) / 20 = {_fmt(ratio)} / 20" if over
        else f"20 / (D / N) = 20 / {_fmt(ratio)}")
    return _verdict(
        "wrong_overtraining_factor", label, groups[1], 1.0,
        claim, approx, expected, workings, traps, fmt=_fmt)


_CHECKS = (
    (_OPTIMAL_TOKENS_RE, _check_optimal_tokens),
    (_OPTIMAL_PARAMS_RE, _check_optimal_params),
    (_RATIO_RE, _check_ratio),
    (_FACTOR_RE, _check_factor),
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
                sentence, match.groups(), claim, approx))
    return results


def extract_chinchilla(content: str) -> list[dict]:
    """Stated Chinchilla scaling claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step Chinchilla scaling issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_chinchilla(step.content)
        results.append({
            "step": step,
            "chinchilla_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def chinchilla(traces, *,
               agent_name: str | None = None,
               tag: str | None = None,
               limit: int = 10) -> dict:
    """Audit output steps for wrong Chinchilla maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in CHINCHILLA_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "chinchilla_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["chinchilla_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["chinchilla_claims_checked"] += checked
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
                "chinchilla_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong scaling maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["chinchilla_claims_checked"]
        by_agent.append({
            **agent, "chinchilla_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["chinchilla_error_rate"] is None,
        -(a["chinchilla_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_chinchilla_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_chinchilla_claims": steps_with_claims,
        "chinchilla_claims_checked": claims_checked,
        "chinchilla_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "chinchilla_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Chinchilla scaling claims in output "
            "steps are recomputed from the parameters, "
            "tokens and compute budget stated with them: "
            "the compute optimum is about 20 training "
            "tokens per parameter, so a 7 billion "
            "parameter model is Chinchilla-optimal at "
            "about 140 billion tokens, not 70 billion "
            "(10 per parameter). Optimal parameters are "
            "D / 20 from tokens or sqrt(C / 120) from a "
            "compute budget C = 6 * N * D, tokens per "
            "parameter is D / N (not inverted), and the "
            "overtraining factor is the ratio over 20, "
            "not the raw ratio. Deliberately overtrained "
            "models are legitimate and never flagged for "
            "their ratio alone -- only claims labelled "
            "optimal, or the stated ratio/factor itself, "
            "are checked. The judge checks that numbers "
            "appear in evidence, never multiplies by 20, "
            "so wrong scaling maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly "
            "that case. Correct claims are counted, so "
            "the rate is null -- not zero -- when none "
            "was stated."),
    }
