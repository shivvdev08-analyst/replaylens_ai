"""Learning-rate schedule audit: grounded, wrong decay maths.

The judge checks whether an answer's numbers appear in the
evidence. It never applies a schedule. So "initial learning
rate 0.1, gamma 0.1, step decay every 10 epochs, at epoch 25
the scheduled learning rate is 0.01" passes judging whenever
those numbers are grounded -- even though epoch 25 is past
TWO drops (epochs 10 and 20), so the rate is 0.1 * 0.1 ** 2
= 0.001, and 0.01 counts only one drop. The same gap covers
exponential decay done linearly, cosine annealing without
the half (which ends at half the base rate instead of the
minimum), and warmup quoted at full rate from step one.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence:

- ``wrong_step_decay_lr`` -- lr = base * gamma **
  floor(t / step_size); one drop too few/many (off-by-one
  exponent), gamma * t linear decay and the undropped base
  rate are named.
- ``wrong_exponential_lr`` -- lr = base * gamma ** t; the
  off-by-one exponent, linear subtraction and gamma ** t
  with the base dropped are named.
- ``wrong_cosine_lr`` -- lr = eta_min + 0.5 * (base -
  eta_min) * (1 + cos(pi * t / T)); dropping the 0.5,
  dropping eta_min and linear decay to eta_min are named.
  t beyond T is read as clamped at eta_min (PyTorch keeps
  the rate at eta_min once annealing finishes).
- ``wrong_warmup_lr`` -- linear warmup lr = base * t /
  warmup_steps, capped at base once warmup ends; the full
  base rate during warmup and the remaining fraction
  (1 - t / warmup_steps) are named.
- ``invalid_configuration`` -- a non-positive base rate, a
  gamma outside (0, 1], a non-positive step size / total /
  warmup length, a negative time, or eta_min outside
  [0, base].

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``lr_schedule_error_rate`` is null then).

Honest scope: only explicit forms naming the schedule type,
its inputs and the claimed rate in one sentence are
recomputed. No eta_min stated is read as 0. ReduceLROnPlateau
(depends on the metric history), one-cycle, restarts,
per-group rates and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

LR_SCHEDULE_KINDS = (
    "wrong_step_decay_lr",
    "wrong_exponential_lr",
    "wrong_cosine_lr",
    "wrong_warmup_lr",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)


def _input_re(names):
    return re.compile(
        rf"\b(?:{names})\s*(?:is|=|:)?\s*({_NUM})",
        re.IGNORECASE)


_BASE_RE = _input_re(
    r"(?:initial|base|starting|maximum|peak)\s+"
    r"(?:learning\s+rate|lr)|lr0|eta_max")
_GAMMA_RE = _input_re(r"gamma|decay\s+factor")
_STEP_SIZE_RE = re.compile(
    rf"\b(?:every|step\s+size(?:\s+of)?|drop\s+interval(?:\s+of)?)"
    rf"\s*({_NUM})\s*(?:epochs?|steps?)?", re.IGNORECASE)
_T_RE = re.compile(
    rf"\b(?:at|after)\s+(?:epoch|step)\s*({_NUM})|"
    rf"\b(?:epoch|step)\s*({_NUM})\s*[,)]",
    re.IGNORECASE)
_TOTAL_RE = re.compile(
    rf"\b(?:total\s+(?:epochs?|steps?)|t_max|"
    rf"over|annealing\s+over)\s*(?:is|=|:|of)?\s*({_NUM})"
    rf"\s*(?:epochs?|steps?)?", re.IGNORECASE)
_MIN_RE = _input_re(
    r"(?:minimum|min)\s+(?:learning\s+rate|lr)|eta_min")
_WARMUP_RE = re.compile(
    rf"\b(?:warmup\s+(?:steps?|epochs?|length)|"
    rf"warmup\s+over|warm[-\s]?up\s+for)\s*"
    rf"(?:is|=|:|of)?\s*({_NUM})|"
    rf"\b({_NUM})\s+warmup\s+(?:steps?|epochs?)",
    re.IGNORECASE)

# A claim names the scheduled rate explicitly; bare
# "learning rate 0.1" is how the base rate is stated as an
# input, and "initial/minimum learning rate is ..." are
# inputs too, so the claim forms are the qualified ones.
_CLAIM_RE = re.compile(
    r"\b(?:a\s+|the\s+)?(?:(?:scheduled|new|decayed|annealed|current|"
    r"warmup|cosine(?:[-\s]annealed)?|step[-\s]decay|"
    r"exponential(?:[-\s]decay)?)\s+"
    r"(?:learning\s+rate|lr)|"
    r"(?:learning\s+rate|lr)\s+at\s+(?:epoch|step)\s*"
    rf"(?:{_NUM}))\b"
    r"\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|of|equals?|becomes?|drops?\s+to|falls?\s+to)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    if not match:
        return None
    for group in match.groups():
        if group is not None:
            return float(group)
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


def _check_step(sentence, claimed_raw, claim, approx):
    base = _value(_BASE_RE, sentence)
    gamma = _value(_GAMMA_RE, sentence)
    step_size = _value(_STEP_SIZE_RE, sentence)
    t = _value(_T_RE, sentence)
    if None in (base, gamma, step_size, t):
        return []
    if base <= 0:
        return _invalid(claim, f"Base learning rate "
                        f"{_fmt(base)} is not positive")
    if not 0 < gamma <= 1:
        return _invalid(claim, f"Gamma {_fmt(gamma)} is "
                        f"outside (0, 1]: step decay "
                        f"multiplies the rate by gamma at "
                        f"each drop, so gamma above 1 grows "
                        f"it and gamma at or below 0 kills "
                        f"or flips it")
    if step_size <= 0 or t < 0:
        return _invalid(claim, "Step size must be "
                        "positive and the epoch/step "
                        "non-negative")
    drops = math.floor(t / step_size)
    expected = base * gamma ** drops
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Scheduled learning rate is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (step decay drops at every "
        f"{_fmt(step_size)} epochs/steps, so at "
        f"{_fmt(t)} there have been floor({_fmt(t)} / "
        f"{_fmt(step_size)}) = {drops} drops and lr = "
        f"base * gamma ** drops = {_fmt(base)} * "
        f"{_fmt(gamma)} ** {drops})")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (base * gamma ** (drops - 1) if drops >= 1 else None,
         "one drop too few -- every boundary crossed "
         "multiplies by gamma again, the drops compound"),
        (base * gamma ** (drops + 1),
         "one drop too many -- the next drop has not "
         "happened yet at this epoch/step"),
        (base * gamma * drops if drops else None,
         "base * gamma * drops, decaying linearly -- "
         "each drop multiplies the CURRENT rate, so "
         "gamma is raised to the drop count"),
        (base if drops else None,
         "the undropped base rate, as if no drop had "
         "happened"),
    ])
    return [_issue("wrong_step_decay_lr", claim, detail)]


def _check_exponential(sentence, claimed_raw, claim, approx):
    base = _value(_BASE_RE, sentence)
    gamma = _value(_GAMMA_RE, sentence)
    t = _value(_T_RE, sentence)
    if None in (base, gamma, t):
        return []
    if base <= 0:
        return _invalid(claim, f"Base learning rate "
                        f"{_fmt(base)} is not positive")
    if not 0 < gamma <= 1:
        return _invalid(claim, f"Gamma {_fmt(gamma)} is "
                        f"outside (0, 1]: exponential decay "
                        f"multiplies by gamma every epoch, "
                        f"so gamma above 1 grows the rate")
    if t < 0:
        return _invalid(claim, "The epoch/step is negative")
    expected = base * gamma ** t
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Scheduled learning rate is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (exponential decay multiplies by "
        f"gamma EVERY epoch/step: lr = base * gamma ** t "
        f"= {_fmt(base)} * {_fmt(gamma)} ** {_fmt(t)} -- "
        f"the factor compounds, it is not subtracted)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (base * gamma ** (t - 1) if t >= 1 else None,
         "one epoch of decay too few (gamma ** (t - 1))"),
        (base * gamma ** (t + 1),
         "one epoch of decay too many (gamma ** (t + 1))"),
        (base - gamma * t,
         "base - gamma * t, subtracting linearly -- "
         "decay multiplies, so the rate shrinks toward "
         "zero without crossing it"),
        (gamma ** t,
         "gamma ** t with the base rate dropped"),
        (base * gamma * t if t else None,
         "base * gamma * t, linear in t instead of "
         "compounding"),
    ])
    return [_issue("wrong_exponential_lr", claim, detail)]


def _check_cosine(sentence, claimed_raw, claim, approx):
    base = _value(_BASE_RE, sentence)
    total = _value(_TOTAL_RE, sentence)
    t = _value(_T_RE, sentence)
    if None in (base, total, t):
        return []
    eta_min = _value(_MIN_RE, sentence)
    if eta_min is None:
        eta_min = 0.0
    if base <= 0:
        return _invalid(claim, f"Base learning rate "
                        f"{_fmt(base)} is not positive")
    if total <= 0 or t < 0:
        return _invalid(claim, "The total annealing "
                        "length must be positive and the "
                        "epoch/step non-negative")
    if not 0 <= eta_min <= base:
        return _invalid(claim, f"Minimum learning rate "
                        f"{_fmt(eta_min)} is outside "
                        f"[0, base]: cosine annealing "
                        f"descends from the base rate to "
                        f"eta_min, never below it")
    clamped = min(t, total)
    cos_term = math.cos(math.pi * clamped / total)
    expected = eta_min + 0.5 * (base - eta_min) * (
        1 + cos_term)
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Scheduled learning rate is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (cosine annealing: lr = eta_min "
        f"+ 0.5 * (base - eta_min) * (1 + cos(pi * t / "
        f"T)) = {_fmt(eta_min)} + 0.5 * ({_fmt(base)} - "
        f"{_fmt(eta_min)}) * (1 + cos(pi * {_fmt(t)} / "
        f"{_fmt(total)})) -- the 0.5 maps the cosine's "
        f"[-1, 1] range onto [eta_min, base], so halfway "
        f"through the rate is the midpoint, and it ends "
        f"AT eta_min)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        ((base - eta_min) * (1 + cos_term) + eta_min,
         "the 0.5 dropped -- (1 + cos) runs 2 to 0, so "
         "without the half the rate starts at twice the "
         "base and halfway sits at the full base rate"),
        (0.5 * base * (1 + cos_term) if eta_min else None,
         "eta_min dropped, annealing to zero instead of "
         "the stated minimum"),
        (base + (eta_min - base) * clamped / total,
         "linear decay from base to eta_min -- cosine "
         "annealing is slow at both ends and fastest in "
         "the middle, not a straight line"),
        (eta_min + 0.5 * (base - eta_min) * (
            1 + math.cos(2 * math.pi * clamped / total)),
         "cos(2 * pi * t / T), a full period -- that "
         "returns to the base rate at t = T instead of "
         "ending at eta_min"),
    ])
    return [_issue("wrong_cosine_lr", claim, detail)]


def _check_warmup(sentence, claimed_raw, claim, approx):
    base = _value(_BASE_RE, sentence)
    warmup = _value(_WARMUP_RE, sentence)
    t = _value(_T_RE, sentence)
    if None in (base, warmup, t):
        return []
    if base <= 0:
        return _invalid(claim, f"Base learning rate "
                        f"{_fmt(base)} is not positive")
    if warmup <= 0 or t < 0:
        return _invalid(claim, "The warmup length must be "
                        "positive and the step non-negative")
    expected = base * min(t / warmup, 1.0)
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Scheduled learning rate is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (linear warmup ramps from 0 to "
        f"the base rate over {_fmt(warmup)} steps: lr = "
        f"base * t / warmup_steps = {_fmt(base)} * "
        f"{_fmt(t)} / {_fmt(warmup)}, capped at the base "
        f"rate once warmup ends -- the whole point is "
        f"that early steps use a SMALL rate)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (base if t < warmup else None,
         "the full base rate during warmup, as if the "
         "ramp did not exist"),
        (base * (1 - t / warmup) if t < warmup else None,
         "base * (1 - t / warmup_steps), the REMAINING "
         "fraction -- warmup counts up from zero, it "
         "does not decay down from the base"),
        (base * t / warmup if t > warmup else None,
         "the ramp continued past warmup -- the rate "
         "caps at the base once warmup ends"),
    ])
    return [_issue("wrong_warmup_lr", claim, detail)]


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    lowered = sentence.lower()
    if "cosine" in lowered:
        check = _check_cosine
    elif "warmup" in lowered or "warm-up" in lowered \
            or "warm up" in lowered:
        check = _check_warmup
    elif "step decay" in lowered or "step-decay" in lowered \
            or _STEP_SIZE_RE.search(sentence) and (
                "drop" in lowered or "decay" in lowered):
        check = _check_step
    elif "exponential" in lowered:
        check = _check_exponential
    else:
        return []
    results = []
    for match in _CLAIM_RE.finditer(sentence):
        results.extend(check(
            sentence, match.group(1), claim, approx))
    return results


def extract_lr_schedule(content: str) -> list[dict]:
    """Stated LR-schedule claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step LR-schedule issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_lr_schedule(step.content)
        results.append({
            "step": step,
            "lr_schedule_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def lr_schedule(traces, *, agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong stated schedule maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in LR_SCHEDULE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "lr_schedule_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["lr_schedule_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "lr_schedule_claims_checked"]
                agent["lr_schedule_claims_checked"] += result[
                    "lr_schedule_claims_checked"]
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
                "lr_schedule_claims_checked": result[
                    "lr_schedule_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong schedule maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["lr_schedule_claims_checked"]
        by_agent.append({**agent, "lr_schedule_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["lr_schedule_error_rate"] is None,
        -(a["lr_schedule_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_lr_schedule_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_lr_schedule_claims": steps_with_claims,
        "lr_schedule_claims_checked": claims_checked,
        "lr_schedule_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "lr_schedule_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated scheduled learning rates in output "
            "steps are recomputed from the base rate, "
            "gamma, step size, total length, eta_min and "
            "warmup length stated with them: step decay "
            "base * gamma ** floor(t / step_size), "
            "exponential base * gamma ** t, cosine "
            "eta_min + 0.5 * (base - eta_min) * (1 + "
            "cos(pi * t / T)), linear warmup base * t / "
            "warmup_steps capped at base -- so base 0.1, "
            "gamma 0.1, drops every 10 epochs gives "
            "0.001 at epoch 25 (two drops), not 0.01. "
            "The judge checks that numbers appear in "
            "evidence, never applies a schedule, so wrong "
            "schedule maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. "
            "Correct claims are counted, so the rate is "
            "null -- not zero -- when none was stated."),
    }
