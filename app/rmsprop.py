"""RMSprop audit: grounded numbers, wrong RMSprop maths.

The judge checks whether an answer's numbers appear in the
evidence. It never recomputes a squared-gradient average.
So "gradient 2, decay 0.9, cache is 3.6" passes judging
whenever those numbers are grounded -- even though the
cache starts at 0, so v = rho * 0 + (1 - rho) * g^2 =
0.1 * 4 = 0.4, and 3.6 is rho * g^2, the decay applied
to the new squared gradient instead of to the old cache.
The same gap covers forgetting to square the gradient,
dropping the square root in the effective learning rate
(lr / (sqrt(v) + eps), not lr / v -- the root puts the
cache back on the gradient's scale), multiplying by
sqrt(v) instead of dividing (RMSprop SHRINKS steps where
gradients have been large), and adding the step instead
of subtracting it (RMSprop descends: w' = w - update).
Unlike Adam there is no bias correction and no first
moment: the raw gradient is scaled directly.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence:

- ``wrong_cache`` -- v = rho * v_prev + (1 - rho) * g^2;
  the unsquared average, rho * g^2 and the bare g^2 are
  named.
- ``wrong_effective_learning_rate`` -- lr / (sqrt(v) +
  eps); no square root, multiplying by sqrt(v), eps
  dropped when it matters, and the bare lr are named.
- ``wrong_rmsprop_update`` -- lr * g / (sqrt(v) + eps);
  no square root, no cache at all (plain SGD), and the
  sign-flipped step are named.
- ``wrong_updated_weight`` -- w' = w - update; adding
  the step (gradient ascent) and quoting the bare update
  are named.
- ``invalid_configuration`` -- decay outside [0, 1), a
  non-positive learning rate, negative eps or cache, or
  sqrt(v) + eps = 0.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``rmsprop_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed. No previous cache
stated is read as the standard zero initialisation, and
no eps stated as eps = 0 (the usual 1e-8 changes nothing
at the stated precision unless v is 0). Centered RMSprop,
momentum/Nesterov variants, per-parameter vectors and
spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

RMSPROP_KINDS = (
    "wrong_cache",
    "wrong_effective_learning_rate",
    "wrong_rmsprop_update",
    "wrong_updated_weight",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)


def _input_re(names):
    return re.compile(
        rf"\b(?:{names})\s*(?:is|=|:)?\s*({_NUM})",
        re.IGNORECASE)


_G_RE = _input_re(r"gradient|g")
_DECAY_RE = _input_re(r"decay(?:\s+rate)?|rho|alpha")
_CACHE_PREV_RE = _input_re(
    r"previous\s+(?:squared[-\s]gradient\s+)?cache|"
    r"initial\s+(?:squared[-\s]gradient\s+)?cache|"
    r"previous\s+v|initial\s+v|v_prev")
_CACHE_RE = _input_re(
    r"(?:squared[-\s]gradient\s+)?cache|v")
_LR_RE = _input_re(r"learning\s+rate|lr|eta")
_EPS_RE = _input_re(r"epsilon|eps")
_W_RE = _input_re(
    r"(?:current|initial|starting)\s+weight(?:\s+w)?|w")

_CLAIM_TAIL = (
    r"\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|equals?|gives?|becomes?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})")
# Longer/more specific phrases first; overlapping matches
# are dropped so "effective learning rate" is one claim,
# not also a bare learning-rate input.
_CLAIM_RES = (
    ("effective", re.compile(
        r"\b(?:effective\s+learning\s+rate|"
        r"adapted\s+learning\s+rate|"
        r"per[-\s]parameter\s+learning\s+rate)\b"
        + _CLAIM_TAIL, re.IGNORECASE)),
    ("updated", re.compile(
        r"\b(?:updated\s+weight|new\s+weight|"
        r"weight\s+after\s+(?:the\s+)?(?:rmsprop\s+)?"
        r"update)\b" + _CLAIM_TAIL, re.IGNORECASE)),
    ("update", re.compile(
        r"\b(?:rmsprop\s+update|parameter\s+update|"
        r"weight\s+update|update\s+step)\b" + _CLAIM_TAIL,
        re.IGNORECASE)),
    ("cache", re.compile(
        r"(?<!previous\s)(?<!initial\s)"
        r"\b(?:rmsprop\s+cache|"
        r"squared[-\s]gradient\s+cache|cache)\b"
        + _CLAIM_TAIL, re.IGNORECASE)),
)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    return float(match.group(1)) if match else None


def _named_trap(claimed_raw, claimed, expected, approx,
                traps):
    for value, description in traps:
        if value is not None and _matches(
                claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            return f" -- the claimed value is {description}"
    return ""


def _check_cache(sentence, claimed_raw, claim, approx):
    g = _value(_G_RE, sentence)
    rho = _value(_DECAY_RE, sentence)
    if g is None or rho is None:
        return []
    if not 0.0 <= rho < 1.0:
        return [_issue(
            "invalid_configuration", claim,
            f"Decay {_fmt(rho)} is outside [0, 1): it is "
            f"an exponential decay rate, and at 1 the "
            f"cache never moves from its zero start")]
    v_prev = _value(_CACHE_PREV_RE, sentence)
    if v_prev is None:
        v_prev = 0.0
    expected = rho * v_prev + (1.0 - rho) * g * g
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Cache is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (v = rho * v_prev + "
        f"(1 - rho) * g^2 = {_fmt(rho)} * "
        f"{_fmt(v_prev)} + {_fmt(1.0 - rho)} * "
        f"{_fmt(g * g)}: rho decays the OLD cache, only "
        f"1 - rho of the new SQUARED gradient enters -- "
        f"and unlike Adam there is no bias correction)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (rho * g * g,
         "rho * g^2, the decay applied to the squared "
         "gradient instead of to the previous cache -- "
         "the two weights are swapped"),
        (rho * v_prev + (1.0 - rho) * g,
         "the unsquared average rho * v_prev + "
         "(1 - rho) * g -- the gradient was never "
         "squared"),
        (g * g,
         "the bare g^2, as if rho were 0 and no "
         "averaging happened"),
        ((1.0 - rho) * v_prev + rho * g * g,
         "the swapped-weight average (1 - rho) * "
         "v_prev + rho * g^2"),
    ])
    if claimed < 0:
        detail += (" -- the cache averages squared "
                   "gradients and cannot be negative")
    return [_issue("wrong_cache", claim, detail)]


def _denominator(sentence, claim):
    """(lr, cache, eps, sqrt(cache)+eps) or issue/None."""
    lr = _value(_LR_RE, sentence)
    cache = _value(_CACHE_RE, sentence)
    if lr is None or cache is None:
        return None
    eps = _value(_EPS_RE, sentence)
    if eps is None:
        eps = 0.0
    if lr <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Learning rate {_fmt(lr)} is not positive: "
            f"RMSprop steps along -g / (sqrt(v) + eps) "
            f"scaled by a positive rate")]
    if cache < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Cache {_fmt(cache)} is negative: it is an "
            f"average of squared gradients and cannot be "
            f"below zero")]
    if eps < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Epsilon {_fmt(eps)} is negative: eps only "
            f"guards the division by sqrt(v), it is a "
            f"small positive constant")]
    denom = math.sqrt(cache) + eps
    if denom == 0:
        return [_issue(
            "invalid_configuration", claim,
            "sqrt(v) + eps is 0, so the RMSprop step "
            "divides by zero -- that division is exactly "
            "what eps exists to prevent")]
    return (lr, cache, eps, denom)


def _check_effective(sentence, claimed_raw, claim, approx):
    found = _denominator(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    lr, cache, eps, denom = found
    expected = lr / denom
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Effective learning rate is {_fmt(expected)}, "
        f"not {_fmt(claimed)} (lr / (sqrt(v) + eps) = "
        f"{_fmt(lr)} / ({_fmt(math.sqrt(cache))} + "
        f"{_fmt(eps)}): the denominator is the ROOT of "
        f"the cache, putting it back on the gradient's "
        f"scale, and it DIVIDES -- RMSprop shrinks steps "
        f"where gradients have been large)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (lr / cache if cache else None,
         "lr / v with the square root dropped -- that "
         "over-shrinks steps for large gradients and "
         "over-grows them for small ones"),
        (lr * math.sqrt(cache),
         "lr * sqrt(v), multiplying by the root instead "
         "of dividing -- that GROWS steps exactly where "
         "gradients are already large, the opposite of "
         "RMSprop"),
        (lr / math.sqrt(cache) if cache and eps else None,
         "the effective rate with eps dropped from the "
         "denominator"),
        (lr,
         "the bare learning rate, as if the cache "
         "adapted nothing"),
    ])
    return [_issue("wrong_effective_learning_rate", claim,
                   detail)]


def _update_value(sentence, claim):
    """(update, lr, g, cache, eps) or issue list/None."""
    g = _value(_G_RE, sentence)
    found = _denominator(sentence, claim)
    if g is None or found is None:
        return None
    if isinstance(found, list):
        return found
    lr, cache, eps, denom = found
    return (lr * g / denom, lr, g, cache, eps)


def _check_update(sentence, claimed_raw, claim, approx):
    found = _update_value(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    expected, lr, g, cache, eps = found
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"RMSprop update is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (lr * g / (sqrt(v) + eps) = "
        f"{_fmt(lr)} * {_fmt(g)} / "
        f"({_fmt(math.sqrt(cache))} + {_fmt(eps)}): the "
        f"RAW gradient is scaled -- RMSprop has no first "
        f"moment and no bias correction, unlike Adam)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (lr * g / cache if cache else None,
         "lr * g / v with the square root dropped"),
        (lr * g,
         "lr * g with no adaptive denominator at all "
         "-- that is plain SGD, not RMSprop"),
        (-expected,
         "the sign-flipped step: RMSprop subtracts "
         "this update from the weight, it does not add "
         "it"),
        (lr * g / math.sqrt(cache)
         if cache and eps else None,
         "the update with eps dropped from the "
         "denominator"),
    ])
    return [_issue("wrong_rmsprop_update", claim, detail)]


def _check_updated(sentence, claimed_raw, claim, approx):
    w = _value(_W_RE, sentence)
    found = _update_value(sentence, claim)
    if w is None or found is None:
        return []
    if isinstance(found, list):
        return found
    update, lr, g, cache, eps = found
    expected = w - update
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Updated weight is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (w' = w - lr * g / "
        f"(sqrt(v) + eps) = {_fmt(w)} - "
        f"{_fmt(update)}: RMSprop DESCENDS, subtracting "
        f"the step)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (w + update,
         "w + update, adding the step -- gradient "
         "ASCENT, climbing the loss instead of "
         "descending it"),
        (update,
         "the bare update quoted as the new weight"),
        (w,
         "the unchanged weight, as if no step was taken"),
    ])
    return [_issue("wrong_updated_weight", claim, detail)]


_CHECKS = {
    "cache": _check_cache,
    "effective": _check_effective,
    "update": _check_update,
    "updated": _check_updated,
}


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    found = []
    for kind, pattern in _CLAIM_RES:
        for match in pattern.finditer(sentence):
            found.append((match.start(), -len(match.group(0)),
                          kind, match))
    found.sort(key=lambda item: (item[0], item[1]))
    results = []
    taken_until = -1
    for start, _neg_len, kind, match in found:
        if start < taken_until:
            continue  # inside a more specific claim
        taken_until = match.end()
        results.extend(_CHECKS[kind](
            sentence, match.group(1), claim, approx))
    return results


def extract_rmsprop(content: str) -> list[dict]:
    """Stated RMSprop claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step RMSprop issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_rmsprop(step.content)
        results.append({
            "step": step,
            "rmsprop_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def rmsprop(traces, *, agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong stated RMSprop maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in RMSPROP_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "rmsprop_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["rmsprop_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "rmsprop_claims_checked"]
                agent["rmsprop_claims_checked"] += result[
                    "rmsprop_claims_checked"]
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
                "rmsprop_claims_checked": result[
                    "rmsprop_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong RMSprop maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["rmsprop_claims_checked"]
        by_agent.append({**agent, "rmsprop_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["rmsprop_error_rate"] is None,
        -(a["rmsprop_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_rmsprop_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_rmsprop_claims": steps_with_claims,
        "rmsprop_claims_checked": claims_checked,
        "rmsprop_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "rmsprop_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated RMSprop values in output steps are "
            "recomputed from the gradient, decay, cache "
            "and learning rate stated with them: "
            "v = rho * v_prev + (1 - rho) * g^2 from a "
            "zero start, the effective learning rate is "
            "lr / (sqrt(v) + eps) and the update "
            "lr * g / (sqrt(v) + eps) is SUBTRACTED from "
            "the weight -- so gradient 2 with decay 0.9 "
            "gives a cache of 0.4, not 3.6 (rho * g^2, "
            "the weights swapped). Unlike Adam there is "
            "no first moment and no bias correction. The "
            "judge checks that numbers appear in "
            "evidence, never recomputes a squared-"
            "gradient average, so wrong RMSprop maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims "
            "are counted, so the rate is null -- not "
            "zero -- when none was stated."),
    }
