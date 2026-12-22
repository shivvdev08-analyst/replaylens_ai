"""Adagrad audit: grounded numbers, wrong Adagrad maths.

The judge checks whether an answer's numbers appear in the
evidence. It never recomputes an accumulated squared
gradient. So "gradient 2, previous accumulator 1,
accumulator is 4" passes judging whenever those numbers
are grounded -- even though Adagrad ADDS to its history:
G = G_prev + g^2 = 1 + 4 = 5, and 4 is the bare g^2, as
if every past gradient were forgotten. That forgetting is
the whole point of Adagrad: the accumulator only grows,
so the effective learning rate lr / (sqrt(G) + eps) only
shrinks -- the opposite failure mode from RMSprop, whose
decayed cache can forget old large gradients. The same
gap covers adding the unsquared gradient, averaging
instead of summing, dropping the square root (lr / G
over-shrinks), multiplying by sqrt(G) instead of dividing,
plain SGD with no accumulator at all, and adding the step
instead of subtracting it (Adagrad descends: w' = w -
update).

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence:

- ``wrong_accumulator`` -- G = G_prev + g^2; the bare g^2
  (history forgotten), the unsquared sum and the average
  instead of the sum are named.
- ``wrong_effective_learning_rate`` -- lr / (sqrt(G) +
  eps); no square root, multiplying by sqrt(G), eps
  dropped when it matters, and the bare lr are named.
- ``wrong_adagrad_update`` -- lr * g / (sqrt(G) + eps);
  no square root, no accumulator at all (plain SGD), and
  the sign-flipped step are named.
- ``wrong_updated_weight`` -- w' = w - update; adding
  the step (gradient ascent) and quoting the bare update
  are named.
- ``invalid_configuration`` -- a non-positive learning
  rate, negative eps or accumulator, or sqrt(G) + eps = 0.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``adagrad_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed. No previous
accumulator stated is read as the standard zero
initialisation, and no eps stated as eps = 0 (the usual
1e-8 changes nothing at the stated precision unless G is
0). Per-parameter vectors, sparse-feature variants and
spelled-out numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

ADAGRAD_KINDS = (
    "wrong_accumulator",
    "wrong_effective_learning_rate",
    "wrong_adagrad_update",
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


# "accumulated squared gradient 0.25" must not read as a
# gradient of 0.25, and "previous accumulator 1" must not
# read as the current accumulator.
_G_RE = re.compile(
    rf"(?<!squared )(?<!squared-)\b(?:gradient|grad)"
    rf"\s*(?:is|=|:)?\s*({_NUM})", re.IGNORECASE)
_ACC_PREV_RE = _input_re(
    r"previous\s+(?:accumulated\s+squared[-\s]gradients?|"
    r"accumulator|G)|"
    r"initial\s+(?:accumulated\s+squared[-\s]gradients?|"
    r"accumulator|G)|G_prev")
_ACC_RE = re.compile(
    rf"(?<!previous )(?<!initial )"
    rf"\b(?:accumulated\s+squared[-\s]gradients?|"
    rf"accumulator|G)\s*(?:is|=|:)?\s*({_NUM})",
    re.IGNORECASE)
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
        r"weight\s+after\s+(?:the\s+)?(?:adagrad\s+)?"
        r"update)\b" + _CLAIM_TAIL, re.IGNORECASE)),
    ("update", re.compile(
        r"\b(?:adagrad\s+update|parameter\s+update|"
        r"weight\s+update|update\s+step)\b" + _CLAIM_TAIL,
        re.IGNORECASE)),
    # The connector is mandatory here: bare "accumulator
    # 0.25" is how the value is stated as an INPUT to an
    # update claim, not a claim about G itself.
    ("accumulator", re.compile(
        r"(?<!previous\s)(?<!initial\s)"
        r"\b(?:adagrad\s+accumulator|"
        r"accumulated\s+squared[-\s]gradients?|"
        r"accumulator)\b"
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
    for value, description in traps:
        if value is not None and _matches(
                claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            return f" -- the claimed value is {description}"
    return ""


def _check_accumulator(sentence, claimed_raw, claim,
                       approx):
    g = _value(_G_RE, sentence)
    if g is None:
        return []
    g_prev = _value(_ACC_PREV_RE, sentence)
    if g_prev is None:
        g_prev = 0.0
    if g_prev < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Previous accumulator {_fmt(g_prev)} is "
            f"negative: it is a sum of squared gradients "
            f"and can only grow from zero")]
    expected = g_prev + g * g
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Accumulator is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (G = G_prev + g^2 = "
        f"{_fmt(g_prev)} + {_fmt(g * g)}: Adagrad ADDS "
        f"the squared gradient to ALL of its history -- "
        f"nothing decays, unlike RMSprop, so the "
        f"effective learning rate only ever shrinks)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (g * g if g_prev else None,
         "the bare g^2, as if the previous accumulator "
         "were forgotten -- Adagrad never forgets, that "
         "is exactly what RMSprop's decay was invented "
         "to fix"),
        (g_prev + g,
         "G_prev + g, the unsquared sum -- the gradient "
         "was never squared"),
        ((g_prev + g * g) / 2 if g_prev else None,
         "the average (G_prev + g^2) / 2 -- Adagrad "
         "sums its history, it does not average it"),
        (g_prev if g_prev else None,
         "the previous accumulator unchanged, as if the "
         "new gradient added nothing"),
    ])
    if claimed < 0:
        detail += (" -- the accumulator sums squared "
                   "gradients and cannot be negative")
    return [_issue("wrong_accumulator", claim, detail)]


def _denominator(sentence, claim):
    """(lr, accumulator, eps, sqrt(G)+eps) or issue/None."""
    lr = _value(_LR_RE, sentence)
    acc = _value(_ACC_RE, sentence)
    if acc is None:
        # G may be stated through its parts instead.
        g = _value(_G_RE, sentence)
        g_prev = _value(_ACC_PREV_RE, sentence)
        if g is not None and g_prev is not None:
            acc = g_prev + g * g
    if lr is None or acc is None:
        return None
    eps = _value(_EPS_RE, sentence)
    if eps is None:
        eps = 0.0
    if lr <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Learning rate {_fmt(lr)} is not positive: "
            f"Adagrad steps along -g / (sqrt(G) + eps) "
            f"scaled by a positive rate")]
    if acc < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Accumulator {_fmt(acc)} is negative: it is "
            f"a sum of squared gradients and cannot be "
            f"below zero")]
    if eps < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Epsilon {_fmt(eps)} is negative: eps only "
            f"guards the division by sqrt(G), it is a "
            f"small positive constant")]
    denom = math.sqrt(acc) + eps
    if denom == 0:
        return [_issue(
            "invalid_configuration", claim,
            "sqrt(G) + eps is 0, so the Adagrad step "
            "divides by zero -- that division is exactly "
            "what eps exists to prevent")]
    return (lr, acc, eps, denom)


def _check_effective(sentence, claimed_raw, claim, approx):
    found = _denominator(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    lr, acc, eps, denom = found
    expected = lr / denom
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Effective learning rate is {_fmt(expected)}, "
        f"not {_fmt(claimed)} (lr / (sqrt(G) + eps) = "
        f"{_fmt(lr)} / ({_fmt(math.sqrt(acc))} + "
        f"{_fmt(eps)}): the denominator is the ROOT of "
        f"the accumulator, putting it back on the "
        f"gradient's scale, and it DIVIDES -- and since "
        f"G only grows, this rate only ever shrinks)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (lr / acc if acc else None,
         "lr / G with the square root dropped -- that "
         "over-shrinks steps for large accumulators and "
         "over-grows them for small ones"),
        (lr * math.sqrt(acc),
         "lr * sqrt(G), multiplying by the root instead "
         "of dividing -- that GROWS steps exactly where "
         "gradients have been largest, the opposite of "
         "Adagrad"),
        (lr / math.sqrt(acc) if acc and eps else None,
         "the effective rate with eps dropped from the "
         "denominator"),
        (lr,
         "the bare learning rate, as if the accumulator "
         "adapted nothing"),
    ])
    return [_issue("wrong_effective_learning_rate", claim,
                   detail)]


def _update_value(sentence, claim):
    """(update, lr, g, accumulator, eps) or issue/None."""
    g = _value(_G_RE, sentence)
    found = _denominator(sentence, claim)
    if g is None or found is None:
        return None
    if isinstance(found, list):
        return found
    lr, acc, eps, denom = found
    return (lr * g / denom, lr, g, acc, eps)


def _check_update(sentence, claimed_raw, claim, approx):
    found = _update_value(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    expected, lr, g, acc, eps = found
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Adagrad update is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (lr * g / (sqrt(G) + eps) = "
        f"{_fmt(lr)} * {_fmt(g)} / "
        f"({_fmt(math.sqrt(acc))} + {_fmt(eps)}): the "
        f"raw gradient is scaled by the ROOT of ALL "
        f"past squared gradients summed in G)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (lr * g / acc if acc else None,
         "lr * g / G with the square root dropped"),
        (lr * g,
         "lr * g with no adaptive denominator at all "
         "-- that is plain SGD, not Adagrad"),
        (-expected,
         "the sign-flipped step: Adagrad subtracts "
         "this update from the weight, it does not add "
         "it"),
        (lr * g / math.sqrt(acc)
         if acc and eps else None,
         "the update with eps dropped from the "
         "denominator"),
    ])
    return [_issue("wrong_adagrad_update", claim, detail)]


def _check_updated(sentence, claimed_raw, claim, approx):
    w = _value(_W_RE, sentence)
    found = _update_value(sentence, claim)
    if w is None or found is None:
        return []
    if isinstance(found, list):
        return found
    update, lr, g, acc, eps = found
    expected = w - update
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Updated weight is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (w' = w - lr * g / "
        f"(sqrt(G) + eps) = {_fmt(w)} - "
        f"{_fmt(update)}: Adagrad DESCENDS, subtracting "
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
    "accumulator": _check_accumulator,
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


def extract_adagrad(content: str) -> list[dict]:
    """Stated Adagrad claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step Adagrad issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_adagrad(step.content)
        results.append({
            "step": step,
            "adagrad_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def adagrad(traces, *, agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong stated Adagrad maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in ADAGRAD_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "adagrad_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["adagrad_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "adagrad_claims_checked"]
                agent["adagrad_claims_checked"] += result[
                    "adagrad_claims_checked"]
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
                "adagrad_claims_checked": result[
                    "adagrad_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong Adagrad maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["adagrad_claims_checked"]
        by_agent.append({**agent, "adagrad_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["adagrad_error_rate"] is None,
        -(a["adagrad_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_adagrad_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_adagrad_claims": steps_with_claims,
        "adagrad_claims_checked": claims_checked,
        "adagrad_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "adagrad_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Adagrad values in output steps are "
            "recomputed from the gradient, accumulator "
            "and learning rate stated with them: "
            "G = G_prev + g^2 from a zero start, the "
            "effective learning rate is "
            "lr / (sqrt(G) + eps) and the update "
            "lr * g / (sqrt(G) + eps) is SUBTRACTED from "
            "the weight -- so gradient 2 on a previous "
            "accumulator of 1 gives G = 5, not 4 (the "
            "bare g^2, history forgotten). Nothing "
            "decays, unlike RMSprop, so the effective "
            "rate only ever shrinks. The judge checks "
            "that numbers appear in evidence, never "
            "recomputes an accumulated squared gradient, "
            "so wrong Adagrad maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly "
            "that case. Correct claims are counted, so "
            "the rate is null -- not zero -- when none "
            "was stated."),
    }
