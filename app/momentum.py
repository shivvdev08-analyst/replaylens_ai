"""Momentum audit: grounded numbers, wrong momentum maths.

The judge checks whether an answer's numbers appear in the
evidence. It never recomputes a velocity. So "gradient 2,
momentum 0.9, velocity is 1.8" passes judging whenever
those numbers are grounded -- even though momentum
multiplies the OLD velocity, not the gradient: from a
zero start v = mu * v_prev + g = 0 + 2 = 2, and 1.8 is
mu * g with the weights swapped, as if the gradient were
the thing being decayed. The same gap covers the
EMA-style (1 - mu) * g form borrowed from Adam's first
moment (momentum takes the FULL gradient every step,
which is why a constant gradient builds velocity up to
g / (1 - mu) -- ten times the gradient at mu = 0.9, not
a weighted average of it), dropping mu entirely, plain
SGD with no velocity at all, and adding the step instead
of subtracting it (momentum descends: w' = w - lr * v).

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence, in the PyTorch SGD convention (dampening 0):

- ``wrong_velocity`` -- v = mu * v_prev + g; mu * g with
  the weights swapped, the EMA form mu * v_prev +
  (1 - mu) * g, mu * (v_prev + g), mu dropped and the
  gradient dropped are named.
- ``wrong_steady_state_velocity`` -- for a constant
  gradient the velocity settles at g / (1 - mu); g * mu,
  g * (1 - mu), g / mu and the bare gradient are named.
- ``wrong_momentum_update`` -- update = lr * v; plain SGD
  (lr * g, no velocity), the bare velocity with lr
  dropped, and the sign-flipped step are named.
- ``wrong_updated_weight`` -- w' = w - lr * v; adding the
  step (gradient ascent) and quoting the bare update are
  named.
- ``invalid_configuration`` -- a momentum coefficient
  outside [0, 1) (mu = 1 never forgets and the steady
  state divides by zero) or a non-positive learning rate.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``momentum_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed. No previous
velocity stated is read as the standard zero
initialisation. The alternative convention v = mu *
v_prev - lr * g (velocity already scaled by the learning
rate), Nesterov lookahead, dampening and spelled-out
numbers are not parsed.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

MOMENTUM_KINDS = (
    "wrong_velocity",
    "wrong_steady_state_velocity",
    "wrong_momentum_update",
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


_G_RE = _input_re(r"gradient|grad")
# "momentum update is ..." is a claim, not the coefficient.
_MU_RE = re.compile(
    rf"\b(?:momentum\s+coefficient|momentum(?!\s+update)|"
    rf"mu)\s*(?:is|=|:)?\s*({_NUM})", re.IGNORECASE)
_V_PREV_RE = _input_re(
    r"previous\s+velocity|initial\s+velocity|v_prev")
_V_RE = re.compile(
    rf"(?<!previous )(?<!initial )(?<!steady-state )"
    rf"(?<!steady state )"
    rf"\bvelocity\s*(?:is|=|:)?\s*({_NUM})",
    re.IGNORECASE)
_LR_RE = _input_re(r"learning\s+rate|lr|eta")
_W_RE = _input_re(
    r"(?:current|initial|starting)\s+weight(?:\s+w)?|w")

_CLAIM_TAIL = (
    r"\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|equals?|gives?|becomes?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})")
# Longer/more specific phrases first; overlapping matches
# are dropped so "steady-state velocity" is one claim,
# not also a bare velocity claim.
_CLAIM_RES = (
    ("steady", re.compile(
        r"\b(?:steady[-\s]state\s+velocity|"
        r"terminal\s+velocity|"
        r"velocity\s+at\s+steady\s+state)\b"
        + _CLAIM_TAIL, re.IGNORECASE)),
    ("updated", re.compile(
        r"\b(?:updated\s+weight|new\s+weight|"
        r"weight\s+after\s+(?:the\s+)?(?:momentum\s+)?"
        r"update)\b" + _CLAIM_TAIL, re.IGNORECASE)),
    ("update", re.compile(
        r"\b(?:momentum\s+update|parameter\s+update|"
        r"weight\s+update|update\s+step)\b" + _CLAIM_TAIL,
        re.IGNORECASE)),
    # The connector is mandatory here: bare "velocity 11"
    # is how the value is stated as an INPUT to an update
    # claim, not a claim about v itself.
    ("velocity", re.compile(
        r"(?<!previous\s)(?<!initial\s)"
        r"(?<!steady-state\s)(?<!steady\s)"
        r"\b(?:new\s+velocity|velocity)\b"
        r"\s*(?:\([^)]*\))?\s*"
        r"(?:is|=|:|equals?|becomes?)\s*"
        r"(?:about|approximately|approx\.?|around|"
        r"roughly)?\s*"
        rf"({_NUM})", re.IGNORECASE)),
)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    return float(match.group(1)) if match else None


def _named_trap(claimed_raw, claimed, expected, approx,
                traps):
    # Closest match wins: at a zero start mu * g and
    # mu * (v_prev + g) are the same number, and an
    # integer claim can sit within rounding tolerance of
    # two traps -- the exact one is the explanation.
    best = None
    for value, description in traps:
        if value is not None and _matches(
                claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    if best is not None:
        return f" -- the claimed value is {best[1]}"
    return ""


def _mu_issue(mu, claim):
    if mu is not None and not 0 <= mu < 1:
        return [_issue(
            "invalid_configuration", claim,
            f"Momentum coefficient {_fmt(mu)} is outside "
            f"[0, 1): at mu = 1 the velocity never forgets "
            f"and the steady state g / (1 - mu) divides "
            f"by zero, and a negative mu flips the past "
            f"velocity's direction every step")]
    return None


def _velocity_value(sentence, claim):
    """(v, g, mu, v_prev) or issue list / None."""
    g = _value(_G_RE, sentence)
    mu = _value(_MU_RE, sentence)
    if g is None or mu is None:
        return None
    bad = _mu_issue(mu, claim)
    if bad:
        return bad
    v_prev = _value(_V_PREV_RE, sentence)
    if v_prev is None:
        v_prev = 0.0
    return (mu * v_prev + g, g, mu, v_prev)


def _check_velocity(sentence, claimed_raw, claim, approx):
    found = _velocity_value(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    expected, g, mu, v_prev = found
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Velocity is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (v = mu * v_prev + g = "
        f"{_fmt(mu)} * {_fmt(v_prev)} + {_fmt(g)}: "
        f"momentum multiplies the OLD velocity and adds "
        f"the FULL gradient -- the gradient is never "
        f"scaled down)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (mu * v_prev + (1 - mu) * g,
         "mu * v_prev + (1 - mu) * g, the EMA form from "
         "Adam's first moment -- momentum is not an "
         "average, it accumulates the full gradient, "
         "which is why velocity builds up toward "
         "g / (1 - mu)"),
        (mu * g + v_prev,
         "mu * g + v_prev with the weights swapped, as "
         "if the gradient were the thing being decayed"),
        (mu * (v_prev + g),
         "mu * (v_prev + g), decaying the new gradient "
         "along with the old velocity"),
        (v_prev + g if mu else None,
         "v_prev + g with mu dropped, as if the past "
         "velocity never decayed"),
        (mu * v_prev if g else None,
         "mu * v_prev with the gradient dropped, as if "
         "this step's gradient added nothing"),
        (-expected if expected else None,
         "the sign-flipped velocity"),
    ])
    return [_issue("wrong_velocity", claim, detail)]


def _check_steady(sentence, claimed_raw, claim, approx):
    g = _value(_G_RE, sentence)
    mu = _value(_MU_RE, sentence)
    if g is None or mu is None:
        return []
    bad = _mu_issue(mu, claim)
    if bad:
        return bad
    expected = g / (1 - mu)
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Steady-state velocity is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (a constant gradient g adds g "
        f"every step while mu of the velocity survives, "
        f"so v settles where v = mu * v + g, i.e. "
        f"v = g / (1 - mu) = {_fmt(g)} / "
        f"{_fmt(1 - mu)}: momentum AMPLIFIES a persistent "
        f"gradient, it does not average it)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (g * mu,
         "g * mu, scaling the gradient down instead of "
         "accumulating it"),
        (g * (1 - mu),
         "g * (1 - mu), the EMA steady state -- that is "
         "Adam's first moment, whose (1 - beta1) factor "
         "momentum does not have"),
        (g / mu if mu else None,
         "g / mu, dividing by mu instead of 1 - mu"),
        (g if mu else None,
         "the bare gradient, as if momentum built up "
         "nothing"),
    ])
    return [_issue("wrong_steady_state_velocity", claim,
                   detail)]


def _update_value(sentence, claim):
    """(update, lr, v, g) or issue list / None."""
    lr = _value(_LR_RE, sentence)
    if lr is None:
        return None
    v = _value(_V_RE, sentence)
    g = _value(_G_RE, sentence)
    if v is None:
        found = _velocity_value(sentence, claim)
        if found is None:
            return None
        if isinstance(found, list):
            return found
        v = found[0]
    if lr <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Learning rate {_fmt(lr)} is not positive: "
            f"momentum steps along -lr * v scaled by a "
            f"positive rate")]
    return (lr * v, lr, v, g)


def _check_update(sentence, claimed_raw, claim, approx):
    found = _update_value(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    expected, lr, v, g = found
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Momentum update is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (update = lr * v = {_fmt(lr)} "
        f"* {_fmt(v)}: the step is scaled by the "
        f"VELOCITY, which carries the past gradients, "
        f"not by this step's gradient alone)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (lr * g if g is not None else None,
         "lr * g with no velocity at all -- that is "
         "plain SGD, not momentum"),
        (v,
         "the bare velocity with the learning rate "
         "dropped"),
        (-expected if expected else None,
         "the sign-flipped step: momentum subtracts "
         "this update from the weight, it does not add "
         "it"),
    ])
    return [_issue("wrong_momentum_update", claim, detail)]


def _check_updated(sentence, claimed_raw, claim, approx):
    w = _value(_W_RE, sentence)
    found = _update_value(sentence, claim)
    if w is None or found is None:
        return []
    if isinstance(found, list):
        return found
    update, lr, v, g = found
    expected = w - update
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Updated weight is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (w' = w - lr * v = {_fmt(w)} "
        f"- {_fmt(update)}: momentum DESCENDS, "
        f"subtracting the step)")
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
    "velocity": _check_velocity,
    "steady": _check_steady,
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


def extract_momentum(content: str) -> list[dict]:
    """Stated momentum claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step momentum issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_momentum(step.content)
        results.append({
            "step": step,
            "momentum_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def momentum(traces, *, agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong stated momentum maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in MOMENTUM_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "momentum_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["momentum_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "momentum_claims_checked"]
                agent["momentum_claims_checked"] += result[
                    "momentum_claims_checked"]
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
                "momentum_claims_checked": result[
                    "momentum_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong momentum maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["momentum_claims_checked"]
        by_agent.append({**agent, "momentum_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["momentum_error_rate"] is None,
        -(a["momentum_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_momentum_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_momentum_claims": steps_with_claims,
        "momentum_claims_checked": claims_checked,
        "momentum_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "momentum_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated momentum values in output steps are "
            "recomputed from the gradient, momentum "
            "coefficient, previous velocity and learning "
            "rate stated with them (PyTorch convention): "
            "v = mu * v_prev + g from a zero start, the "
            "update lr * v is SUBTRACTED from the weight, "
            "and a constant gradient settles at velocity "
            "g / (1 - mu) -- so gradient 2 at mu = 0.9 "
            "gives velocity 2, not 1.8 (mu * g, weights "
            "swapped). Momentum multiplies the OLD "
            "velocity and adds the full gradient; unlike "
            "Adam's first moment there is no (1 - mu) "
            "factor, so it amplifies a persistent "
            "gradient instead of averaging it. The judge "
            "checks that numbers appear in evidence, "
            "never recomputes a velocity, so wrong "
            "momentum maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. "
            "Correct claims are counted, so the rate is "
            "null -- not zero -- when none was stated."),
    }
