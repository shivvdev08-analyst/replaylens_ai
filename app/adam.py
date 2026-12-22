"""Adam optimizer audit: grounded numbers, wrong Adam maths.

The judge checks whether an answer's numbers appear in the
evidence. It never recomputes an exponential moving average.
So "gradient 2, beta1 0.9, first moment is 1.8" passes
judging whenever those numbers are grounded -- even though
the first moment starts at 0, so m = beta1 * 0 +
(1 - beta1) * g = 0.1 * 2 = 0.2, and 1.8 is beta1 * g,
the decay applied to the gradient instead of to the old
moment. The same gap covers forgetting to square the
gradient in the second moment, multiplying by the bias-
correction factor instead of dividing (m_hat =
m / (1 - beta1^t) is LARGER than m early on, because the
moments start biased toward zero), dropping the square
root in the update (lr * m_hat / (sqrt(v_hat) + eps), not
lr * m_hat / v_hat), and adding the step instead of
subtracting it (Adam descends: w' = w - update).

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence:

- ``wrong_first_moment`` -- m = beta1 * m_prev +
  (1 - beta1) * g; beta1 * g, the bare gradient and the
  un-decayed sum are named.
- ``wrong_second_moment`` -- v = beta2 * v_prev +
  (1 - beta2) * g^2; forgetting the square, beta2 * g^2
  and the bare g^2 are named.
- ``wrong_bias_correction`` -- m_hat = m / (1 - beta1^t),
  v_hat = v / (1 - beta2^t); multiplying by the factor,
  dividing by (1 - beta) with the step exponent dropped,
  and quoting the uncorrected moment are named.
- ``wrong_adam_update`` -- update = lr * m_hat /
  (sqrt(v_hat) + eps); no square root, eps dropped when
  it matters, and the sign-flipped step are named.
- ``wrong_updated_weight`` -- w' = w - update; adding the
  step (gradient ascent) and quoting the bare update are
  named.
- ``invalid_configuration`` -- beta outside [0, 1), a
  non-positive learning rate, negative eps or v_hat, a
  step below 1, or sqrt(v_hat) + eps = 0.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``adam_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed. No previous moment
stated is read as the standard zero initialisation, no
step stated as the first step (t = 1), and no eps stated
as eps = 0 (the usual 1e-8 changes nothing at the stated
precision unless v_hat is 0). AMSGrad, AdamW weight decay,
per-parameter vectors and spelled-out numbers are not
parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

ADAM_KINDS = (
    "wrong_first_moment",
    "wrong_second_moment",
    "wrong_bias_correction",
    "wrong_adam_update",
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
_B1_RE = _input_re(r"beta\s*_?\s*1|beta1")
_B2_RE = _input_re(r"beta\s*_?\s*2|beta2")
_M_PREV_RE = _input_re(
    r"previous\s+(?:first\s+)?moment(?:\s+m)?|"
    r"initial\s+(?:first\s+)?moment(?:\s+m)?|m_prev|"
    r"previous\s+m|initial\s+m")
_V_PREV_RE = _input_re(
    r"previous\s+(?:second\s+)?moment(?:\s+v)?|"
    r"initial\s+(?:second\s+)?moment(?:\s+v)?|v_prev|"
    r"previous\s+v|initial\s+v")
_M_RE = _input_re(r"m")
_V_RE = _input_re(r"v")
_MHAT_RE = _input_re(r"m_hat|m-hat|mhat")
_VHAT_RE = _input_re(r"v_hat|v-hat|vhat")
_LR_RE = _input_re(r"learning\s+rate|lr|eta")
_EPS_RE = _input_re(r"epsilon|eps")
_STEP_RE = _input_re(r"(?:time\s*)?step|timestep|t\s*=")
_W_RE = _input_re(
    r"(?:current|initial|starting)\s+weight(?:\s+w)?|w")

_CLAIM_TAIL = (
    r"\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|equals?|gives?|becomes?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})")
# Longer/more specific phrases first; overlapping matches
# are dropped so "bias-corrected first moment" is one
# claim, not a bias correction plus a first moment.
_CLAIM_RES = (
    ("bias_m", re.compile(
        r"\b(?:bias[-\s]corrected\s+first\s+moment|m_hat|"
        r"m-hat)\b" + _CLAIM_TAIL, re.IGNORECASE)),
    ("bias_v", re.compile(
        r"\b(?:bias[-\s]corrected\s+second\s+moment|v_hat|"
        r"v-hat)\b" + _CLAIM_TAIL, re.IGNORECASE)),
    ("updated", re.compile(
        r"\b(?:updated\s+weight|new\s+weight|"
        r"weight\s+after\s+(?:the\s+)?(?:adam\s+)?update)\b"
        + _CLAIM_TAIL, re.IGNORECASE)),
    ("update", re.compile(
        r"\b(?:adam\s+update|parameter\s+update|"
        r"weight\s+update|update\s+step)\b" + _CLAIM_TAIL,
        re.IGNORECASE)),
    ("first", re.compile(
        r"\bfirst\s+moment\b" + _CLAIM_TAIL, re.IGNORECASE)),
    ("second", re.compile(
        r"\bsecond\s+moment\b" + _CLAIM_TAIL, re.IGNORECASE)),
)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    return float(match.group(1)) if match else None


def _beta_issue(name, beta, claim):
    if beta is not None and not 0.0 <= beta < 1.0:
        return [_issue(
            "invalid_configuration", claim,
            f"{name} {_fmt(beta)} is outside [0, 1): it "
            f"is an exponential decay rate, and at 1 the "
            f"moment never moves from its zero start (and "
            f"the bias correction divides by zero)")]
    return None


def _named_trap(claimed_raw, claimed, expected, approx,
                traps):
    for value, description in traps:
        if value is not None and _matches(
                claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            return f" -- the claimed value is {description}"
    return ""


def _check_first(sentence, claimed_raw, claim, approx):
    g = _value(_G_RE, sentence)
    beta1 = _value(_B1_RE, sentence)
    if g is None or beta1 is None:
        return []
    bad = _beta_issue("Beta1", beta1, claim)
    if bad:
        return bad
    m_prev = _value(_M_PREV_RE, sentence)
    if m_prev is None:
        m_prev = 0.0
    expected = beta1 * m_prev + (1.0 - beta1) * g
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"First moment is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (m = beta1 * m_prev + "
        f"(1 - beta1) * g = {_fmt(beta1)} * "
        f"{_fmt(m_prev)} + {_fmt(1.0 - beta1)} * "
        f"{_fmt(g)}: beta1 decays the OLD moment, only "
        f"1 - beta1 of the new gradient enters)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (beta1 * g,
         "beta1 * g, the decay applied to the gradient "
         "instead of to the previous moment -- the two "
         "weights are swapped"),
        (g,
         "the bare gradient, as if beta1 were 0 and no "
         "averaging happened"),
        (m_prev + g,
         "m_prev + g, adding the gradient with no decay "
         "at all"),
        ((1.0 - beta1) * m_prev + beta1 * g,
         "the swapped-weight average (1 - beta1) * "
         "m_prev + beta1 * g"),
    ])
    return [_issue("wrong_first_moment", claim, detail)]


def _check_second(sentence, claimed_raw, claim, approx):
    g = _value(_G_RE, sentence)
    beta2 = _value(_B2_RE, sentence)
    if g is None or beta2 is None:
        return []
    bad = _beta_issue("Beta2", beta2, claim)
    if bad:
        return bad
    v_prev = _value(_V_PREV_RE, sentence)
    if v_prev is None:
        v_prev = 0.0
    expected = beta2 * v_prev + (1.0 - beta2) * g * g
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Second moment is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (v = beta2 * v_prev + "
        f"(1 - beta2) * g^2 = {_fmt(beta2)} * "
        f"{_fmt(v_prev)} + {_fmt(1.0 - beta2)} * "
        f"{_fmt(g * g)}: v averages SQUARED gradients, "
        f"which is what makes it a variance-like scale)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (beta2 * v_prev + (1.0 - beta2) * g,
         "the unsquared average beta2 * v_prev + "
         "(1 - beta2) * g -- the gradient was never "
         "squared"),
        (beta2 * g * g,
         "beta2 * g^2, the decay applied to the squared "
         "gradient instead of to the previous moment"),
        (g * g,
         "the bare g^2, as if beta2 were 0 and no "
         "averaging happened"),
    ])
    if claimed < 0:
        detail += (" -- v averages squared gradients and "
                   "cannot be negative")
    return [_issue("wrong_second_moment", claim, detail)]


def _check_bias(sentence, claimed_raw, claim, approx,
                which):
    if which == "m":
        value = _value(_M_RE, sentence)
        beta = _value(_B1_RE, sentence)
        label, beta_name = "m_hat", "beta1"
    else:
        value = _value(_V_RE, sentence)
        beta = _value(_B2_RE, sentence)
        label, beta_name = "v_hat", "beta2"
    if value is None or beta is None:
        return []
    bad = _beta_issue(beta_name.capitalize(), beta, claim)
    if bad:
        return bad
    step = _value(_STEP_RE, sentence)
    if step is None:
        step = 1.0
    if step < 1 or step != int(step):
        return [_issue(
            "invalid_configuration", claim,
            f"Step {_fmt(step)} is not a positive whole "
            f"number: the bias correction 1 - {beta_name}^t "
            f"counts updates taken, starting at t = 1")]
    factor = 1.0 - beta ** int(step)
    expected = value / factor
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Bias-corrected moment {label} is "
        f"{_fmt(expected)}, not {_fmt(claimed)} "
        f"({label} = {_fmt(value)} / (1 - {beta_name}^"
        f"{int(step)}) = {_fmt(value)} / {_fmt(factor)}: "
        f"the moments start at zero, so early values are "
        f"biased toward zero and the correction DIVIDES "
        f"by a factor below 1, making {label} larger in "
        f"magnitude)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (value * factor,
         f"the moment MULTIPLIED by (1 - {beta_name}^t) "
         f"instead of divided -- that shrinks it further "
         f"toward zero, the opposite of correcting the "
         f"bias"),
        (value / (1.0 - beta) if step != 1 else None,
         f"division by (1 - {beta_name}) with the step "
         f"exponent dropped -- that is only the t = 1 "
         f"correction"),
        (value,
         "the uncorrected moment quoted as corrected"),
    ])
    return [_issue("wrong_bias_correction", claim, detail)]


def _update_value(sentence, claim):
    """(update, lr, m_hat, v_hat, eps) or issue list/None."""
    lr = _value(_LR_RE, sentence)
    m_hat = _value(_MHAT_RE, sentence)
    v_hat = _value(_VHAT_RE, sentence)
    if lr is None or m_hat is None or v_hat is None:
        return None
    eps = _value(_EPS_RE, sentence)
    if eps is None:
        eps = 0.0
    if lr <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Learning rate {_fmt(lr)} is not positive: "
            f"Adam steps along -m_hat / (sqrt(v_hat) + "
            f"eps) scaled by a positive rate")]
    if v_hat < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"v_hat {_fmt(v_hat)} is negative: it is a "
            f"bias-corrected average of squared gradients "
            f"and cannot be below zero")]
    if eps < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Epsilon {_fmt(eps)} is negative: eps only "
            f"guards the division by sqrt(v_hat), it is a "
            f"small positive constant")]
    denom = math.sqrt(v_hat) + eps
    if denom == 0:
        return [_issue(
            "invalid_configuration", claim,
            "sqrt(v_hat) + eps is 0, so the Adam update "
            "divides by zero -- that division is exactly "
            "what eps exists to prevent")]
    return (lr * m_hat / denom, lr, m_hat, v_hat, eps)


def _check_update(sentence, claimed_raw, claim, approx):
    found = _update_value(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    expected, lr, m_hat, v_hat, eps = found
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Adam update is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (lr * m_hat / (sqrt(v_hat) + "
        f"eps) = {_fmt(lr)} * {_fmt(m_hat)} / "
        f"({_fmt(math.sqrt(v_hat))} + {_fmt(eps)}): the "
        f"denominator is the ROOT of v_hat, putting it "
        f"back on the gradient's scale)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (lr * m_hat / v_hat if v_hat else None,
         "lr * m_hat / v_hat with the square root "
         "dropped -- that over-shrinks steps for large "
         "gradients and over-grows them for small ones"),
        (lr * m_hat / math.sqrt(v_hat)
         if v_hat and eps else None,
         "the update with eps dropped from the "
         "denominator"),
        (-expected,
         "the sign-flipped step: Adam subtracts this "
         "update from the weight, it does not add it"),
        (lr * m_hat,
         "lr * m_hat with no adaptive denominator at "
         "all -- that is plain momentum SGD, not Adam"),
    ])
    return [_issue("wrong_adam_update", claim, detail)]


def _check_updated(sentence, claimed_raw, claim, approx):
    w = _value(_W_RE, sentence)
    found = _update_value(sentence, claim)
    if w is None or found is None:
        return []
    if isinstance(found, list):
        return found
    update, lr, m_hat, v_hat, eps = found
    expected = w - update
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Updated weight is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (w' = w - lr * m_hat / "
        f"(sqrt(v_hat) + eps) = {_fmt(w)} - "
        f"{_fmt(update)}: Adam DESCENDS, subtracting the "
        f"step)")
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
    "first": _check_first,
    "second": _check_second,
    "update": _check_update,
    "updated": _check_updated,
    "bias_m": lambda s, r, c, a: _check_bias(s, r, c, a, "m"),
    "bias_v": lambda s, r, c, a: _check_bias(s, r, c, a, "v"),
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


def extract_adam(content: str) -> list[dict]:
    """Stated Adam claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step Adam issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_adam(step.content)
        results.append({
            "step": step,
            "adam_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def adam(traces, *, agent_name: str | None = None,
         tag: str | None = None,
         limit: int = 10) -> dict:
    """Audit output steps for wrong stated Adam maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in ADAM_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "adam_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["adam_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "adam_claims_checked"]
                agent["adam_claims_checked"] += result[
                    "adam_claims_checked"]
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
                "adam_claims_checked": result[
                    "adam_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong Adam maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["adam_claims_checked"]
        by_agent.append({**agent, "adam_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["adam_error_rate"] is None,
        -(a["adam_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_adam_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_adam_claims": steps_with_claims,
        "adam_claims_checked": claims_checked,
        "adam_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "adam_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated Adam values in output steps are "
            "recomputed from the gradient, betas, moments, "
            "learning rate and step stated with them: "
            "m = beta1 * m_prev + (1 - beta1) * g and "
            "v = beta2 * v_prev + (1 - beta2) * g^2 from a "
            "zero start, bias correction DIVIDES by "
            "(1 - beta^t), and the update is lr * m_hat / "
            "(sqrt(v_hat) + eps) SUBTRACTED from the "
            "weight -- so gradient 2 with beta1 0.9 gives "
            "a first moment of 0.2, not 1.8 (beta1 * g, "
            "the weights swapped). The judge checks that "
            "numbers appear in evidence, never recomputes "
            "an exponential average, so wrong Adam maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst step "
            "is exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero -- "
            "when none was stated."),
    }
