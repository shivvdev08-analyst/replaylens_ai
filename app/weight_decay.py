"""Weight-decay audit: grounded, wrong shrinkage maths.

The judge checks whether an answer's numbers appear in the
evidence. It never applies decay. So "weight 4, gradient 2,
learning rate 0.5, weight decay 0.1, the updated weight is
3.0" passes judging whenever those numbers are grounded --
even though the update is w - lr * (g + lambda * w) =
4 - 0.5 * (2 + 0.4) = 2.8, and 3.0 is the plain SGD step with
the decay term forgotten entirely. The same gap covers the
L2 penalty quoted without its half, the decay term with the
learning rate folded into it, and a shrink factor that adds
instead of subtracting.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence:

- ``wrong_decay_term`` -- the gradient contribution of L2
  is lambda * w (the learning rate is NOT part of it; it
  multiplies the whole gradient later). lr * lambda * w
  and lambda * w ** 2 are named.
- ``wrong_penalty`` -- the L2 penalty for one weight is
  (lambda / 2) * w ** 2; the half is what makes its
  derivative exactly lambda * w. Dropping the half and
  forgetting to square w are named.
- ``wrong_shrink_factor`` -- decoupled decay multiplies
  the weight by (1 - lr * lambda) each step; 1 + lr *
  lambda (growth, not decay) and lambda alone are named.
- ``wrong_decayed_weight`` -- w * (1 - lr * lambda), the
  weight after the decay step alone, before the gradient
  step; subtracting lambda * w with the lr dropped is
  named.
- ``wrong_decay_amount`` -- the amount decay removes in
  one step is lr * lambda * w; lambda * w (lr dropped)
  is named.
- ``wrong_updated_weight`` -- w - lr * (g + lambda * w).
  For plain SGD, L2-in-the-loss and decoupled decay give
  this same update; they only diverge under adaptive
  optimizers (Adam), where L2's decay gets rescaled by
  the adaptive denominator and decoupled decay (AdamW)
  does not. Decay forgotten, lr dropped on the decay
  term, sign flip and ascent are named.
- ``invalid_configuration`` -- a negative lambda, a
  non-positive learning rate, or lr * lambda above 1
  (the shrink factor goes negative and flips the weight's
  sign every step -- that is not decay).

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``weight_decay_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed, for a single
weight. Summed penalties over a whole layer, decay
exclusions (biases, norm parameters), per-group lambdas
and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

WEIGHT_DECAY_KINDS = (
    "wrong_decay_term",
    "wrong_penalty",
    "wrong_shrink_factor",
    "wrong_decayed_weight",
    "wrong_decay_amount",
    "wrong_updated_weight",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)


def _input_re(names, connector=r"(?:is|=|:)?"):
    return re.compile(
        rf"\b(?:{names})\s*{connector}\s*({_NUM})",
        re.IGNORECASE)


# "updated/decayed weight is ..." is a claim, not the input
# weight, so those two prefixes are excluded.
_WEIGHT_RE = re.compile(
    rf"(?<!updated )(?<!decayed )(?<!new )"
    rf"\b(?:weight\s*(?:is|=|:)?|w\s*(?:is|=|:))"
    rf"\s*({_NUM})",
    re.IGNORECASE)
_GRAD_RE = _input_re(r"gradient|grad")
_LR_RE = _input_re(r"learning\s+rate|lr")
_LAMBDA_RE = _input_re(
    r"weight[-\s]?decay(?:\s+coefficient)?|lambda|"
    r"decay\s+coefficient|"
    r"regularization\s+(?:coefficient|strength)|"
    r"l2\s+coefficient",
    connector=r"(?:is|=|:|of)?")

_CONN = r"\s*(?:is|=|:|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_TERM_RE = re.compile(
    r"\b(?:decay\s+term|weight[-\s]?decay\s+term|"
    r"decay\s+contribution|"
    r"regularization\s+gradient(?:\s+contribution)?)"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_PENALTY_RE = re.compile(
    r"\b(?:l2\s+)?(?:penalty(?:\s+term)?|"
    r"regularization\s+penalty)"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_SHRINK_RE = re.compile(
    r"\b(?:shrink(?:age)?\s+factor|decay\s+multiplier|"
    r"weight\s+multiplier)"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_DECAYED_RE = re.compile(
    r"\b(?:decayed\s+weight|weight\s+after\s+decay)"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_AMOUNT_RE = re.compile(
    r"\b(?:decay\s+amount|amount\s+of\s+decay|"
    r"shrinkage\s+amount)"
    + _CONN + _APPROX + rf"({_NUM})|"
    r"\bweight\s+shrinks\s+by\s*" + _APPROX + rf"({_NUM})",
    re.IGNORECASE)
_UPDATED_RE = re.compile(
    r"\b(?:updated|new)\s+weight"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)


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


def _check_lambda(claim, lam):
    if lam < 0:
        return _invalid(
            claim, f"Weight decay {_fmt(lam)} is negative: "
            f"that rewards large weights instead of "
            f"penalising them, so weights grow without "
            f"bound rather than decaying")
    return None


def _check_lr(claim, lr):
    if lr <= 0:
        return _invalid(
            claim, f"Learning rate {_fmt(lr)} is not "
            f"positive: no step is taken, so nothing "
            f"decays")
    return None


def _verdict(kind, label, sentence, claimed_raw, claim,
             approx, expected, workings, traps):
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, traps)
    return [_issue(kind, claim, detail)]


def _check_term(sentence, claimed_raw, claim, approx):
    w = _value(_WEIGHT_RE, sentence)
    lam = _value(_LAMBDA_RE, sentence)
    if None in (w, lam):
        return []
    bad = _check_lambda(claim, lam)
    if bad:
        return bad
    lr = _value(_LR_RE, sentence)
    return _verdict(
        "wrong_decay_term", "Decay term", sentence,
        claimed_raw, claim, approx, lam * w,
        f"the L2 gradient contribution is lambda * w = "
        f"{_fmt(lam)} * {_fmt(w)} -- the learning rate "
        f"multiplies the whole gradient later, it is not "
        f"part of the decay term itself",
        [(lr * lam * w if lr is not None else None,
          "lr * lambda * w, the learning rate folded in "
          "-- that is the amount decay removes in one "
          "step, not the gradient term"),
         (lam * w * w,
          "lambda * w ** 2 -- that is (twice) the "
          "penalty, not its derivative"),
         (lam,
          "lambda alone, the weight dropped")])


def _check_penalty(sentence, claimed_raw, claim, approx):
    lowered = sentence.lower()
    if not any(word in lowered for word in (
            "l2", "weight decay", "weight-decay",
            "lambda", "regularization")):
        return []
    w = _value(_WEIGHT_RE, sentence)
    lam = _value(_LAMBDA_RE, sentence)
    if None in (w, lam):
        return []
    bad = _check_lambda(claim, lam)
    if bad:
        return bad
    return _verdict(
        "wrong_penalty", "L2 penalty", sentence,
        claimed_raw, claim, approx, 0.5 * lam * w * w,
        f"the penalty for one weight is (lambda / 2) * "
        f"w ** 2 = ({_fmt(lam)} / 2) * {_fmt(w)} ** 2 -- "
        f"the half is there so the derivative comes out "
        f"as exactly lambda * w",
        [(lam * w * w,
          "lambda * w ** 2, the half dropped -- its "
          "derivative would be 2 * lambda * w"),
         (0.5 * lam * w,
          "(lambda / 2) * w, the square dropped -- the "
          "penalty grows with the SQUARE of the weight, "
          "which is why large weights are punished "
          "disproportionately"),
         (lam * w,
          "lambda * w -- that is the decay term (the "
          "derivative), not the penalty itself")])


def _shrink_inputs(sentence, claim):
    """(lr, lambda, error) for shrink-family claims."""
    lr = _value(_LR_RE, sentence)
    lam = _value(_LAMBDA_RE, sentence)
    if None in (lr, lam):
        return None, None, []
    bad = _check_lambda(claim, lam) or _check_lr(claim, lr)
    if bad:
        return None, None, bad
    if lr * lam > 1:
        return None, None, _invalid(
            claim, f"lr * lambda = {_fmt(lr)} * "
            f"{_fmt(lam)} = {_fmt(lr * lam)} is above 1: "
            f"the shrink factor 1 - lr * lambda goes "
            f"negative and flips the weight's sign every "
            f"step -- that is oscillation, not decay")
    return lr, lam, None


def _check_shrink(sentence, claimed_raw, claim, approx):
    lr, lam, bad = _shrink_inputs(sentence, claim)
    if bad is not None:
        return bad
    return _verdict(
        "wrong_shrink_factor", "Shrink factor", sentence,
        claimed_raw, claim, approx, 1 - lr * lam,
        f"decoupled decay multiplies the weight by "
        f"(1 - lr * lambda) = 1 - {_fmt(lr)} * "
        f"{_fmt(lam)} each step -- a factor just below 1, "
        f"so the weight shrinks toward zero by that "
        f"fraction",
        [(1 + lr * lam,
          "1 + lr * lambda -- that GROWS the weight; "
          "decay subtracts the fraction"),
         (lam,
          "lambda alone -- the factor also needs the "
          "learning rate, which sets how much of the "
          "decay is applied per step"),
         (lr * lam,
          "lr * lambda, the fraction REMOVED -- the "
          "factor kept is 1 minus that")])


def _check_decayed(sentence, claimed_raw, claim, approx):
    w = _value(_WEIGHT_RE, sentence)
    if w is None:
        return []
    lr, lam, bad = _shrink_inputs(sentence, claim)
    if bad is not None:
        return bad
    return _verdict(
        "wrong_decayed_weight", "Decayed weight", sentence,
        claimed_raw, claim, approx, w * (1 - lr * lam),
        f"the decay step alone gives w * (1 - lr * "
        f"lambda) = {_fmt(w)} * (1 - {_fmt(lr)} * "
        f"{_fmt(lam)}) -- decay moves the weight toward "
        f"zero by the fraction lr * lambda, before any "
        f"gradient step",
        [(w - lam * w,
          "w - lambda * w, the learning rate dropped -- "
          "only the fraction lr * lambda is removed per "
          "step"),
         (w - lr * lam,
          "w - lr * lambda, the weight dropped from the "
          "amount removed -- bigger weights lose more, "
          "that proportionality is the point"),
         (w * (1 + lr * lam),
          "w * (1 + lr * lambda) -- that grows the "
          "weight away from zero")])


def _check_amount(sentence, claimed_raw, claim, approx):
    w = _value(_WEIGHT_RE, sentence)
    if w is None:
        return []
    lr, lam, bad = _shrink_inputs(sentence, claim)
    if bad is not None:
        return bad
    return _verdict(
        "wrong_decay_amount", "Decay amount", sentence,
        claimed_raw, claim, approx, lr * lam * w,
        f"one step of decay removes lr * lambda * w = "
        f"{_fmt(lr)} * {_fmt(lam)} * {_fmt(w)} -- the "
        f"fraction lr * lambda of the current weight",
        [(lam * w,
          "lambda * w, the learning rate dropped -- "
          "that is the gradient term, not the amount "
          "removed in one step"),
         (lr * lam,
          "lr * lambda, the weight dropped -- that is "
          "the fraction removed, not the amount"),
         (lr * w,
          "lr * w, lambda dropped -- without lambda "
          "there is no decay at all")])


def _check_updated(sentence, claimed_raw, claim, approx):
    w = _value(_WEIGHT_RE, sentence)
    g = _value(_GRAD_RE, sentence)
    lr = _value(_LR_RE, sentence)
    lam = _value(_LAMBDA_RE, sentence)
    if None in (w, g, lr, lam):
        return []
    bad = _check_lambda(claim, lam) or _check_lr(claim, lr)
    if bad:
        return bad
    return _verdict(
        "wrong_updated_weight", "Updated weight", sentence,
        claimed_raw, claim, approx, w - lr * (g + lam * w),
        f"w - lr * (g + lambda * w) = {_fmt(w)} - "
        f"{_fmt(lr)} * ({_fmt(g)} + {_fmt(lam)} * "
        f"{_fmt(w)}) -- for plain SGD, L2 in the loss and "
        f"decoupled decay give this same update; they "
        f"only diverge under adaptive optimizers like "
        f"Adam, where L2's decay is rescaled by the "
        f"adaptive denominator and AdamW's decoupled "
        f"decay is not",
        [(w - lr * g,
          "w - lr * g, the plain SGD step with decay "
          "forgotten"),
         (w - lr * g - lam * w,
          "the decay amount without the learning rate "
          "-- decay removes lr * lambda * w per step, "
          "not lambda * w"),
         (w - lr * (g - lam * w),
          "the decay term subtracted inside the "
          "gradient -- decay pulls toward zero, so it "
          "ADDS to the gradient when w is positive"),
         (w + lr * (g + lam * w),
          "gradient ascent -- the step is subtracted, "
          "not added")])


_CHECKS = (
    (_TERM_RE, _check_term),
    (_PENALTY_RE, _check_penalty),
    (_SHRINK_RE, _check_shrink),
    (_DECAYED_RE, _check_decayed),
    (_AMOUNT_RE, _check_amount),
    (_UPDATED_RE, _check_updated),
)


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            raw = next(g for g in match.groups()
                       if g is not None)
            results.extend(check(
                sentence, raw, claim, approx))
    return results


def extract_weight_decay(content: str) -> list[dict]:
    """Stated weight-decay claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step weight-decay issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_weight_decay(step.content)
        results.append({
            "step": step,
            "weight_decay_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def weight_decay(traces, *, agent_name: str | None = None,
                 tag: str | None = None,
                 limit: int = 10) -> dict:
    """Audit output steps for wrong stated decay maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in WEIGHT_DECAY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "weight_decay_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["weight_decay_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "weight_decay_claims_checked"]
                agent["weight_decay_claims_checked"] += result[
                    "weight_decay_claims_checked"]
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
                "weight_decay_claims_checked": result[
                    "weight_decay_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong decay maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["weight_decay_claims_checked"]
        by_agent.append({**agent, "weight_decay_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["weight_decay_error_rate"] is None,
        -(a["weight_decay_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_weight_decay_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_weight_decay_claims": steps_with_claims,
        "weight_decay_claims_checked": claims_checked,
        "weight_decay_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "weight_decay_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated weight-decay claims in output steps "
            "are recomputed from the weight, gradient, "
            "learning rate and lambda stated with them: "
            "decay term lambda * w, L2 penalty (lambda / "
            "2) * w ** 2, shrink factor 1 - lr * lambda, "
            "decayed weight w * (1 - lr * lambda), decay "
            "amount lr * lambda * w, updated weight w - "
            "lr * (g + lambda * w) -- so weight 4, "
            "gradient 2, lr 0.5, lambda 0.1 updates to "
            "2.8, not the decay-free 3.0. For plain SGD, L2 "
            "in the loss and decoupled decay coincide; "
            "they diverge under Adam, where L2's decay is "
            "rescaled by the adaptive denominator and "
            "AdamW's is not. The judge checks that numbers "
            "appear in evidence, never applies decay, so "
            "wrong decay maths passes judging whenever "
            "its numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
