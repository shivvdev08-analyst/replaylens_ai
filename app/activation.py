"""Activation audit: grounded numbers, wrong activation maths.

The judge checks whether an answer's numbers appear in the
evidence. It never applies the function. So "ReLU(-3) is -3"
passes judging whenever -3 is grounded -- even though ReLU
clips negatives to exactly 0, and a unit that outputs -3 is
not a ReLU at all (that is the identity, the dead-neuron
problem in reverse). The same gap covers tanh(0) quoted as 1
(that is sigmoid-shaped thinking; tanh(0) is 0), leaky ReLU
quoted as plain ReLU, and derivative claims: the derivative
of sigmoid at 0 is 0.25, not 0.5 -- 0.5 is sigmoid(0) itself,
and confusing the two overstates the gradient by 2x exactly
where it is largest.

This audit extracts stated claims from output steps and
recomputes them from the input stated in the same sentence:

- ``wrong_activation_value`` -- ReLU(x) = max(0, x), leaky
  ReLU with its stated alpha, ELU (alpha stated, else the
  standard alpha = 1), tanh(x). Identity/absolute-value
  answers for negative ReLU inputs, plain-ReLU answers for
  leaky ReLU, and sigmoid-shaped tanh answers are named.
  Sigmoid values themselves are the softmax audit's job.
- ``wrong_activation_derivative`` -- ReLU/leaky ReLU slope,
  sigmoid'(x) = s(x)(1 - s(x)), tanh'(x) = 1 - tanh(x)^2,
  ELU slope. Quoting the function value as its derivative
  is named.
- ``invalid_configuration`` -- a leaky-ReLU alpha outside
  (0, 1) or an ELU alpha of 0 or less: the named function
  is not the function described.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``activation_error_rate`` is null then).

Honest scope: only explicit forms stating the function, its
input and the claimed value/derivative in one sentence are
recomputed; leaky ReLU needs its alpha stated (there is no
universal default), ELU assumes alpha = 1 when unstated.
GELU, Swish/SiLU, softmax (its own audit) and spelled-out
numbers are not parsed. ReLU's derivative at exactly 0 is
a subgradient convention (0 or 1), so claims there are not
checked.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

ACTIVATION_KINDS = (
    "wrong_activation_value",
    "wrong_activation_derivative",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_ALPHA_RE = re.compile(
    rf"\b(?:alpha|slope|negative\s+slope)\s*(?:is|=|:)?\s*"
    rf"({_NUM})", re.IGNORECASE)

# Value claims: ReLU(-3) is -3 / tanh(0) = 1 /
# leaky ReLU(-10) with alpha 0.01 is -0.1 (alpha anywhere in
# the sentence). ELU(-1) is -0.63.
_VALUE_RE = re.compile(
    r"\b(leaky\s+relu|relu|elu|tanh)\s*\(\s*"
    rf"({_NUM})\s*\)\s*(?:is|=|:|equals?|gives?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})", re.IGNORECASE)

# Derivative claims, three explicit forms:
#   derivative of sigmoid at x = 0 is 0.5
#   sigmoid'(0) = 0.25
#   ReLU derivative at x = -2 is 1
_DERIV_OF_RE = re.compile(
    r"\bderivative\s+of\s+(?:the\s+)?"
    r"(leaky\s+relu|relu|elu|tanh|sigmoid)\b[^.]*?"
    rf"\bat\s+x\s*=\s*({_NUM})\s*"
    rf"(?:is|=|:|equals?)?\s*(?:about|approximately|approx\.?|around|roughly)?\s*({_NUM})", re.IGNORECASE)
_DERIV_PRIME_RE = re.compile(
    r"\b(leaky\s+relu|relu|elu|tanh|sigmoid)\s*'\s*\(\s*"
    rf"({_NUM})\s*\)\s*(?:is|=|:|equals?)?\s*(?:about|approximately|approx\.?|around|roughly)?\s*({_NUM})",
    re.IGNORECASE)
_DERIV_SUFFIX_RE = re.compile(
    r"\b(leaky\s+relu|relu|elu|tanh|sigmoid)\s+derivative\b"
    rf"[^.]*?\bat\s+x\s*=\s*({_NUM})\s*"
    rf"(?:is|=|:|equals?)?\s*(?:about|approximately|approx\.?|around|roughly)?\s*({_NUM})", re.IGNORECASE)


def _name(raw: str) -> str:
    name = " ".join(raw.lower().split())
    return {"relu": "ReLU", "leaky relu": "leaky ReLU",
            "elu": "ELU", "tanh": "tanh",
            "sigmoid": "sigmoid"}[name]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


def _value(name: str, x: float, alpha: float | None):
    if name == "ReLU":
        return max(0.0, x)
    if name == "leaky ReLU":
        return x if x >= 0 else alpha * x
    if name == "ELU":
        a = 1.0 if alpha is None else alpha
        return x if x >= 0 else a * (math.exp(x) - 1)
    if name == "tanh":
        return math.tanh(x)
    return _sigmoid(x)


def _derivative(name: str, x: float, alpha: float | None):
    if name == "ReLU":
        return 1.0 if x > 0 else 0.0
    if name == "leaky ReLU":
        return 1.0 if x >= 0 else alpha
    if name == "ELU":
        a = 1.0 if alpha is None else alpha
        return 1.0 if x >= 0 else _value(name, x, alpha) + a
    if name == "tanh":
        return 1 - math.tanh(x) ** 2
    s = _sigmoid(x)
    return s * (1 - s)


def _formula(name: str, alpha: float | None) -> str:
    if name == "ReLU":
        return "ReLU(x) = max(0, x) -- negatives clip to 0"
    if name == "leaky ReLU":
        return (f"leaky ReLU(x) = x for x >= 0 and "
                f"{_fmt(alpha)}*x below -- the negative "
                f"slope is alpha, not 0 and not 1")
    if name == "ELU":
        a = 1.0 if alpha is None else alpha
        return (f"ELU(x) = x for x >= 0 and "
                f"{_fmt(a)}*(exp(x) - 1) below, saturating "
                f"at -{_fmt(a)}")
    if name == "tanh":
        return ("tanh(x) lies in (-1, 1) with tanh(0) = 0 "
                "-- it is centred on 0, unlike sigmoid")
    return "sigmoid'(x) = s(x)(1 - s(x)), at most 0.25"


def _invalid(name, alpha, claim):
    if name == "leaky ReLU" and alpha is not None \
            and not 0 < alpha < 1:
        return [{
            "kind": "invalid_configuration", "claim": claim,
            "detail": f"Leaky ReLU alpha {_fmt(alpha)} is "
                      f"outside (0, 1): alpha 0 is plain "
                      f"ReLU and alpha 1 is the identity, "
                      f"so neither is leaky"}]
    if name == "ELU" and alpha is not None and alpha <= 0:
        return [{
            "kind": "invalid_configuration", "claim": claim,
            "detail": f"ELU alpha {_fmt(alpha)} cannot "
                      f"work: alpha must be positive, it "
                      f"sets how far below 0 the curve "
                      f"saturates"}]
    return None


def _check(name, x, claimed_raw, alpha, claim, approx,
           derivative: bool):
    invalid = _invalid(name, alpha, claim)
    if invalid:
        return invalid
    if name == "leaky ReLU" and alpha is None:
        # No universal default alpha: not checkable.
        return []
    if derivative and name in ("ReLU", "leaky ReLU") \
            and x == 0:
        # Subgradient convention at the kink: not checked.
        return []
    claimed = float(claimed_raw)
    expected = (_derivative(name, x, alpha) if derivative
                else _value(name, x, alpha))
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    label = (f"Derivative of {name} at x = {_fmt(x)}"
             if derivative else f"{name}({_fmt(x)})")
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({_formula(name, alpha)})")
    traps = []
    if not derivative and name == "ReLU" and x < 0:
        traps = [
            (x, "the identity value -- ReLU clips "
                "negatives to exactly 0, it does not pass "
                "them through"),
            (-x, "the absolute value -- ReLU is not "
                 "|x|, negatives become 0, not positive")]
    elif not derivative and name == "leaky ReLU" and x < 0:
        traps = [
            (0.0, "the plain-ReLU value -- the leak is "
                  "the point: a small negative slope "
                  "keeps gradient flowing"),
            (x, "the identity value -- the negative side "
                "is scaled by alpha, not passed through")]
    elif not derivative and name == "tanh":
        traps = [
            (_sigmoid(x), "the sigmoid value -- tanh is "
                          "centred on 0 (tanh(0) = 0), "
                          "sigmoid on 0.5")]
    elif derivative:
        traps = [
            (_value(name, x, alpha),
             "the function value itself, not its "
             "derivative -- the slope is a different "
             "number from the output")]
        if name == "ReLU" and x < 0:
            traps.append(
                (1.0, "the positive-side slope -- below 0 "
                      "ReLU is flat, so its derivative "
                      "is 0 (the dead-neuron case)"))
    for value, description in traps:
        if _matches(claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            detail += f" -- the claimed value is {description}"
            break
    kind = ("wrong_activation_derivative" if derivative
            else "wrong_activation_value")
    return [{"kind": kind, "claim": claim, "detail": detail}]


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    alpha_match = _ALPHA_RE.search(sentence)
    alpha = float(alpha_match.group(1)) if alpha_match \
        else None
    results = []
    derivative_spans = []
    for pattern in (_DERIV_OF_RE, _DERIV_PRIME_RE,
                    _DERIV_SUFFIX_RE):
        for match in pattern.finditer(sentence):
            if any(match.start() < end
                   and match.end() > start
                   for start, end in derivative_spans):
                continue
            derivative_spans.append(
                (match.start(), match.end()))
            results.extend(_check(
                _name(match.group(1)),
                float(match.group(2)), match.group(3),
                alpha, claim, approx, derivative=True))
    for match in _VALUE_RE.finditer(sentence):
        if any(match.start() < end and match.end() > start
               for start, end in derivative_spans):
            continue
        results.extend(_check(
            _name(match.group(1)), float(match.group(2)),
            match.group(3), alpha, claim, approx,
            derivative=False))
    return results


def extract_activation(content: str) -> list[dict]:
    """Stated activation claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step activation issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_activation(step.content)
        results.append({
            "step": step,
            "activation_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def activation(traces, *, agent_name: str | None = None,
               tag: str | None = None,
               limit: int = 10) -> dict:
    """Audit output steps for wrong stated activation maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in ACTIVATION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "activation_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["activation_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "activation_claims_checked"]
                agent["activation_claims_checked"] += result[
                    "activation_claims_checked"]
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
                "activation_claims_checked": result[
                    "activation_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong activation
                # maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["activation_claims_checked"]
        by_agent.append({**agent, "activation_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["activation_error_rate"] is None,
        -(a["activation_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_activation_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_activation_claims": steps_with_claims,
        "activation_claims_checked": claims_checked,
        "activation_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "activation_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated activation values and derivatives in "
            "output steps are recomputed from the input "
            "stated with them: ReLU(x) = max(0, x), so "
            "ReLU(-3) is 0, not -3 (the identity) or 3 "
            "(the absolute value); tanh(0) is 0, not the "
            "sigmoid-shaped 0.5; the derivative of sigmoid "
            "at 0 is 0.25, not sigmoid(0) itself. The "
            "judge checks that numbers appear in evidence, "
            "never applies the function, so wrong "
            "activation maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true on "
            "a worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
