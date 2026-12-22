"""Gradient-clipping audit: grounded, wrong clipping maths.

The judge checks whether an answer's numbers appear in the
evidence. It never clips. So "gradient 6, gradient norm 10,
max norm 1, the clipped gradient is 1.0" passes judging
whenever those numbers are grounded -- even though norm
clipping rescales the whole vector by max_norm / norm =
0.1, so that component becomes 0.6. Quoting 1 is VALUE
clipping (clamp each component to [-1, 1]), a different
operation that changes the gradient's direction, while
norm clipping preserves direction and only shrinks length.
The same gap covers scaling a small gradient UP to the
threshold (clipping only ever shrinks), inverting the
factor, and forgetting the clip in the weight update.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence:

- ``wrong_gradient_norm`` -- the norm of stated gradient
  components is sqrt(sum of squares); the sum of absolute
  values (L1) and the sum of squares (square root dropped)
  are named.
- ``wrong_clipping_factor`` -- min(1, max_norm / norm):
  below the threshold the factor is exactly 1 (no change),
  never above 1. The inverted norm / max_norm and the
  threshold alone are named.
- ``wrong_clipped_norm`` -- min(norm, max_norm). Quoting
  the threshold when the norm is already below it (scaling
  UP) and leaving an over-threshold norm unchanged are
  named.
- ``wrong_clipped_gradient`` -- one component after norm
  clipping is g * min(1, max_norm / norm), direction
  preserved. Clamping the component to the threshold
  (value clipping), g * max_norm and the unclipped g are
  named. When a clip VALUE is stated instead of a max
  norm, the claim is checked as value clipping:
  clamp(g, -value, value).
- ``wrong_updated_weight`` -- w - lr * clipped_g; using
  the unclipped gradient and the value-clamped gradient
  are named.
- ``invalid_configuration`` -- a non-positive max norm /
  clip value / learning rate, or a negative gradient norm
  (a norm is a length; it cannot be negative).

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``gradient_clipping_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed, for one component
plus the whole-vector norm. Per-layer vs global norm
choices, adaptive clipping (AGC), spelled-out numbers and
which threshold a framework defaults to are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

GRADIENT_CLIPPING_KINDS = (
    "wrong_gradient_norm",
    "wrong_clipping_factor",
    "wrong_clipped_norm",
    "wrong_clipped_gradient",
    "wrong_updated_weight",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|=|:|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"


def _input_re(names, connector=r"(?:is|=|:)?"):
    return re.compile(
        rf"\b(?:{names})\s*{connector}\s*({_NUM})",
        re.IGNORECASE)


# "clipped gradient/norm is ..." is a claim, not an input.
_NORM_RE = re.compile(
    rf"(?<!clipped )\b(?:gradient\s+norm|norm\s+of\s+the\s+"
    rf"gradient|total\s+norm)\s*(?:is|=|:)?\s*({_NUM})",
    re.IGNORECASE)
_MAX_NORM_RE = _input_re(
    r"max(?:imum)?[_\s-]?norm|norm\s+(?:cap|threshold|limit)|"
    r"clip(?:ping)?\s+(?:norm\s+)?threshold",
    connector=r"(?:is|=|:|of)?")
_CLIP_VALUE_RE = _input_re(
    r"clip(?:ping)?\s+value|value\s+(?:clip\s+)?threshold",
    connector=r"(?:is|=|:|of)?")
_GRAD_RE = re.compile(
    rf"(?<!clipped )\bgradient(?!\s+(?:norm|components|vector))"
    rf"\s*(?:is|=|:)?\s*({_NUM})", re.IGNORECASE)
_WEIGHT_RE = re.compile(
    rf"(?<!updated )(?<!new )\b(?:weight\s*(?:is|=|:)?|"
    rf"w\s*(?:is|=|:))\s*({_NUM})", re.IGNORECASE)
_LR_RE = _input_re(r"learning\s+rate|lr")
_COMPONENTS_RE = re.compile(
    r"\bgradient\s+(?:components|vector)\s*(?:are|is|=|:)?\s*"
    r"\[?\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+|"
    r"-?\d+(?:\.\d+)?\s+and\s+-?\d+(?:\.\d+)?)\s*\]?",
    re.IGNORECASE)

_NORM_CLAIM_RE = re.compile(
    r"(?<!clipped )\b(?:gradient\s+norm|norm\s+of\s+the\s+"
    r"gradient)" + _CONN + _APPROX + rf"({_NUM})",
    re.IGNORECASE)
_FACTOR_RE = re.compile(
    r"\b(?:clipping|clip|scaling|scale)\s+"
    r"(?:factor|coefficient)" + _CONN + _APPROX
    + rf"({_NUM})", re.IGNORECASE)
_CLIPPED_NORM_RE = re.compile(
    r"\b(?:clipped\s+(?:gradient\s+)?norm|"
    r"norm\s+after\s+clipping)" + _CONN + _APPROX
    + rf"({_NUM})", re.IGNORECASE)
_CLIPPED_GRAD_RE = re.compile(
    r"\bclipped\s+gradient(?!\s+norm)" + _CONN + _APPROX
    + rf"({_NUM})", re.IGNORECASE)
_UPDATED_RE = re.compile(
    r"\b(?:updated|new)\s+weight" + _CONN + _APPROX
    + rf"({_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    return float(match.group(1)) if match else None


def _components(sentence):
    match = _COMPONENTS_RE.search(sentence)
    if not match:
        return None
    return [float(x) for x in
            re.findall(r"-?\d+(?:\.\d+)?", match.group(1))]


def _norm(sentence):
    """Stated norm, or the norm of stated components."""
    components = _components(sentence)
    if components:
        return math.sqrt(sum(c * c for c in components))
    return _value(_NORM_RE, sentence)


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
             expected, workings, traps):
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, traps)
    return [_issue(kind, claim, detail)]


def _clip_inputs(sentence, claim):
    """(norm, max_norm, error) for norm-clipping claims."""
    norm = _norm(sentence)
    max_norm = _value(_MAX_NORM_RE, sentence)
    if None in (norm, max_norm):
        return None, None, []
    if max_norm <= 0:
        return None, None, _invalid(
            claim, f"Max norm {_fmt(max_norm)} is not "
            f"positive: clipping to a zero or negative "
            f"length would erase or reverse every "
            f"gradient, so no step could ever be taken")
    if norm < 0:
        return None, None, _invalid(
            claim, f"Gradient norm {_fmt(norm)} is "
            f"negative: a norm is a length, "
            f"sqrt(sum of squares), so it cannot be "
            f"below zero")
    return norm, max_norm, None


def _factor(norm, max_norm):
    return 1.0 if norm <= max_norm else max_norm / norm


def _check_norm_claim(sentence, claimed_raw, claim, approx):
    components = _components(sentence)
    if not components:
        return []  # a stated norm input, not a claim
    expected = math.sqrt(sum(c * c for c in components))
    shown = ", ".join(_fmt(c) for c in components)
    return _verdict(
        "wrong_gradient_norm", "Gradient norm",
        claimed_raw, claim, approx, expected,
        f"the norm of [{shown}] is sqrt of the sum of "
        f"squares -- the length of the whole gradient "
        f"vector, which is what norm clipping compares "
        f"against the threshold",
        [(sum(abs(c) for c in components),
          "the sum of absolute values (the L1 norm) -- "
          "clipping uses the L2 length, sqrt of squares"),
         (sum(c * c for c in components),
          "the sum of squares, the square root dropped"),
         (max(abs(c) for c in components),
          "the largest component alone -- the norm "
          "combines every component")])


def _check_factor(sentence, claimed_raw, claim, approx):
    norm, max_norm, bad = _clip_inputs(sentence, claim)
    if bad is not None:
        return bad
    return _verdict(
        "wrong_clipping_factor", "Clipping factor",
        claimed_raw, claim, approx, _factor(norm, max_norm),
        f"the factor is min(1, max_norm / norm) = "
        f"min(1, {_fmt(max_norm)} / {_fmt(norm)}) -- "
        f"clipping only shrinks: a norm already below "
        f"the threshold is left exactly as it is, factor "
        f"1, never scaled up",
        [(norm / max_norm,
          "norm / max_norm, the ratio inverted -- that "
          "factor is above 1 and would GROW the "
          "gradient"),
         (max_norm,
          "the max norm alone -- the factor is a ratio "
          "of threshold to current norm, not the "
          "threshold itself"),
         (1 / norm if norm else None,
          "1 / norm, the threshold dropped")])


def _check_clipped_norm(sentence, claimed_raw, claim,
                        approx):
    norm, max_norm, bad = _clip_inputs(sentence, claim)
    if bad is not None:
        return bad
    return _verdict(
        "wrong_clipped_norm", "Clipped gradient norm",
        claimed_raw, claim, approx, min(norm, max_norm),
        f"after clipping the norm is min(norm, max_norm) "
        f"= min({_fmt(norm)}, {_fmt(max_norm)}) -- the "
        f"vector is rescaled down to the threshold only "
        f"when it exceeds it",
        [(max_norm if norm < max_norm else None,
          "the threshold itself -- the norm was already "
          "below it, and clipping never scales a "
          "gradient UP to the threshold"),
         (norm if norm > max_norm else None,
          "the original norm, unchanged -- above the "
          "threshold it must come down to max_norm"),
         (norm * max_norm,
          "norm * max_norm -- rescaling multiplies by "
          "max_norm / norm, not by max_norm")])


def _clipped_gradient(sentence):
    """(clipped_g, g, workings, traps) or (None, ...)."""
    g = _value(_GRAD_RE, sentence)
    if g is None:
        return None, None, "", []
    max_norm = _value(_MAX_NORM_RE, sentence)
    norm = _norm(sentence)
    if max_norm is not None and norm is not None:
        factor = _factor(norm, max_norm)
        clamped = max(-max_norm, min(max_norm, g))
        return (g * factor, g,
                f"norm clipping rescales every component "
                f"by min(1, max_norm / norm) = "
                f"min(1, {_fmt(max_norm)} / {_fmt(norm)}), "
                f"so {_fmt(g)} becomes {_fmt(g)} * "
                f"{_fmt(factor)} -- direction preserved, "
                f"only the length shrinks",
                [(clamped,
                  "the component clamped to the threshold "
                  "-- that is VALUE clipping, which "
                  "changes the gradient's direction; norm "
                  "clipping rescales the whole vector"),
                 (g * max_norm,
                  "g * max_norm -- the factor is "
                  "max_norm / norm, not max_norm"),
                 (g,
                  "the unclipped gradient -- the norm "
                  "exceeds the threshold, so it must "
                  "shrink")])
    clip_value = _value(_CLIP_VALUE_RE, sentence)
    if clip_value is not None:
        return (max(-clip_value, min(clip_value, g)), g,
                f"value clipping clamps each component to "
                f"[-{_fmt(clip_value)}, "
                f"{_fmt(clip_value)}] independently -- "
                f"unlike norm clipping it can change the "
                f"gradient's direction",
                [(g,
                  "the unclipped gradient -- it lies "
                  "outside the clip value, so it must be "
                  "clamped"),
                 (-max(-clip_value, min(clip_value, g)),
                  "the clamped value with its sign "
                  "flipped -- clipping shrinks toward "
                  "zero, never reverses")])
    return None, None, "", []


def _check_clipped_gradient(sentence, claimed_raw, claim,
                            approx):
    # Invalid thresholds first, when stated.
    norm, max_norm, bad = _clip_inputs(sentence, claim)
    if bad:
        return bad
    clip_value = _value(_CLIP_VALUE_RE, sentence)
    if clip_value is not None and clip_value <= 0:
        return _invalid(
            claim, f"Clip value {_fmt(clip_value)} is "
            f"not positive: clamping to a zero or "
            f"negative bound erases every gradient")
    clipped, g, workings, traps = _clipped_gradient(
        sentence)
    if clipped is None:
        return []
    return _verdict(
        "wrong_clipped_gradient", "Clipped gradient",
        claimed_raw, claim, approx, clipped, workings,
        traps)


def _check_updated(sentence, claimed_raw, claim, approx):
    if "clip" not in sentence.lower():
        return []
    w = _value(_WEIGHT_RE, sentence)
    lr = _value(_LR_RE, sentence)
    clipped, g, workings, _ = _clipped_gradient(sentence)
    if None in (w, lr) or clipped is None:
        return []
    if lr <= 0:
        return _invalid(
            claim, f"Learning rate {_fmt(lr)} is not "
            f"positive: no step is taken")
    return _verdict(
        "wrong_updated_weight", "Updated weight",
        claimed_raw, claim, approx, w - lr * clipped,
        f"w - lr * clipped_g = {_fmt(w)} - {_fmt(lr)} * "
        f"{_fmt(clipped)}; {workings}",
        [(w - lr * g,
          "w - lr * g, the update with the UNCLIPPED "
          "gradient -- clipping exists precisely to cap "
          "this step"),
         (w + lr * clipped,
          "gradient ascent -- the step is subtracted, "
          "not added"),
         (w - clipped,
          "the learning rate dropped from the step")])


_CHECKS = (
    (_NORM_CLAIM_RE, _check_norm_claim),
    (_FACTOR_RE, _check_factor),
    (_CLIPPED_NORM_RE, _check_clipped_norm),
    (_CLIPPED_GRAD_RE, _check_clipped_gradient),
    (_UPDATED_RE, _check_updated),
)


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            results.extend(check(
                sentence, match.group(1), claim, approx))
    return results


def extract_gradient_clipping(content: str) -> list[dict]:
    """Stated gradient-clipping claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step clipping issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_gradient_clipping(step.content)
        results.append({
            "step": step,
            "gradient_clipping_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def gradient_clipping(traces, *,
                      agent_name: str | None = None,
                      tag: str | None = None,
                      limit: int = 10) -> dict:
    """Audit output steps for wrong stated clipping maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in GRADIENT_CLIPPING_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "gradient_clipping_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "gradient_clipping_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["gradient_clipping_claims_checked"] \
                    += checked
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
                "gradient_clipping_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong clipping
                # maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["gradient_clipping_claims_checked"]
        by_agent.append({**agent,
                         "gradient_clipping_error_rate": (
                             round(agent["errors"] / checked, 3)
                             if checked else None)})
    by_agent.sort(key=lambda a: (
        a["gradient_clipping_error_rate"] is None,
        -(a["gradient_clipping_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_gradient_clipping_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_gradient_clipping_claims":
            steps_with_claims,
        "gradient_clipping_claims_checked": claims_checked,
        "gradient_clipping_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "gradient_clipping_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated gradient-clipping claims in output "
            "steps are recomputed from the gradient, norm "
            "and threshold stated with them: norm = sqrt "
            "of sum of squares, factor = min(1, max_norm "
            "/ norm), clipped norm = min(norm, max_norm), "
            "clipped component = g * factor -- so gradient "
            "6 with norm 10 and max norm 1 clips to 0.6, "
            "not 1.0 (1.0 is value clipping, which changes "
            "direction; norm clipping preserves it). "
            "Clipping only shrinks: below the threshold "
            "nothing changes. The judge checks that "
            "numbers appear in evidence, never clips, so "
            "wrong clipping maths passes judging whenever "
            "its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly "
            "that case. Correct claims are counted, so "
            "the rate is null -- not zero -- when none "
            "was stated."),
    }
