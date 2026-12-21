"""Gradient audit: grounded numbers, wrong descent maths.

The judge checks whether an answer's numbers appear in the
evidence. It never applies the update rule. So with weight
2.0, gradient 0.5 and learning rate 0.1, "the updated weight
is 2.05" passes judging whenever those numbers are grounded
-- even though gradient descent subtracts: 2.0 - 0.1*0.5 =
1.95, and 2.05 is gradient *ascent*, a step uphill that makes
the loss worse. The same gap covers derivative claims: "the
derivative of x^2 at x = 3 is 3" is grounded whenever 2 and 3
are, but the power rule gives 2x = 6 at x = 3 -- the claimed
value forgot to bring the exponent down.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence:

- ``wrong_weight_update`` -- one gradient-descent step,
  w' = w - lr * gradient. Quoting the ascent value
  (w + lr*g), the learning-rate-forgotten value (w - g),
  the divided value (w - g/lr), or the bare step size
  (lr*g) as the new weight is named in the detail.
- ``wrong_derivative`` -- the power rule for c*x^n (value at
  a stated x, or the symbolic derivative), and the standard
  derivatives of sin(x), cos(x), e^x and ln(x). Forgetting
  to bring the exponent down, keeping the old exponent, and
  the missing minus sign on cos are named.
- ``invalid_configuration`` -- a learning rate of 0 or less:
  no step is taken, or the step climbs the loss.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``gradient_error_rate`` is null then).

Honest scope: only explicit forms stating the weight,
gradient, learning rate and claimed updated weight (or the
function and claimed derivative) in one sentence are
recomputed. Momentum, Adam, weight decay, chain-rule
compositions, partial derivatives of several variables and
spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

GRADIENT_KINDS = (
    "wrong_weight_update", "wrong_derivative",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_NEW_WEIGHT_RE = re.compile(
    rf"\b(?:updated|new)\s+(?:weight|parameter|value)\s*"
    rf"(?:is|=|:|becomes?)?\s*({_NUM})"
    rf"|\b(?:weight|parameter)\s+"
    rf"(?:after\s+(?:the\s+)?(?:update|step)|becomes?)\s*"
    rf"(?:is|=|:)?\s*({_NUM})",
    re.IGNORECASE)
_WEIGHT_RE = re.compile(
    rf"\b(?:weight|parameter)\s*(?:is|=|:)?\s*({_NUM})"
    rf"|\bw\s*=\s*({_NUM})",
    re.IGNORECASE)
_GRADIENT_RE = re.compile(
    rf"\b(?:gradient|grad)\s*(?:is|=|:)?\s*({_NUM})"
    rf"|\bg\s*=\s*({_NUM})",
    re.IGNORECASE)
_LR_RE = re.compile(
    rf"\blearning\s+rate\s*(?:is|=|:)?\s*({_NUM})"
    rf"|\blr\s*=\s*({_NUM})",
    re.IGNORECASE)
# derivative of 3x^2 / x^3 / 5x, optionally "at x = 2", value
_DERIV_NUMERIC_RE = re.compile(
    rf"\b(?:derivative|gradient)\s+of\s+"
    rf"({_NUM})?\s*\*?\s*x(?:\s*\^\s*({_NUM}))?\s+"
    rf"at\s+x\s*=\s*({_NUM})\s*"
    rf"(?:is|=|:)?\s*({_NUM})",
    re.IGNORECASE)
# derivative of 3x^2 is 6x / derivative of x^3 is 3x^2
_DERIV_SYMBOLIC_RE = re.compile(
    rf"\bderivative\s+of\s+({_NUM})?\s*\*?\s*x"
    rf"(?:\s*\^\s*({_NUM}))?\s+(?:is|=)\s+"
    rf"({_NUM})?\s*\*?\s*x(?:\s*\^\s*({_NUM}))?\b",
    re.IGNORECASE)
# derivative of sin(x) is cos(x) etc.
_DERIV_STANDARD_RE = re.compile(
    r"\bderivative\s+of\s+"
    r"(sin|cos|e\^|ln|tan)\s*\(?\s*x\s*\)?\s+"
    r"(?:is|=)\s+(-?)\s*"
    r"(sin|cos|e\^|ln|tan|sec\^2|1/x)\s*\(?\s*x?\s*\)?",
    re.IGNORECASE)
_STANDARD = {
    "sin": ("", "cos"),
    "cos": ("-", "sin"),
    "e^": ("", "e^"),
    "ln": ("", "1/x"),
    "tan": ("", "sec^2"),
}


def _group(match, *indexes):
    if not match:
        return None
    for index in indexes:
        if match.group(index) is not None:
            return match.group(index)
    return None


def _update_claim(sentence, claim):
    new_match = _NEW_WEIGHT_RE.search(sentence)
    if not new_match:
        return []
    claimed_raw = _group(new_match, 1, 2)
    # The current weight is a weight mention outside the
    # claimed-new-weight span.
    weight = None
    for match in _WEIGHT_RE.finditer(sentence):
        if match.start() < new_match.end() \
                and match.end() > new_match.start():
            continue
        weight = float(_group(match, 1, 2))
        break
    gradient_match = _GRADIENT_RE.search(sentence)
    lr_match = _LR_RE.search(sentence)
    if weight is None or not gradient_match or not lr_match:
        return []
    gradient = float(_group(gradient_match, 1, 2))
    lr = float(_group(lr_match, 1, 2))
    claimed = float(claimed_raw)
    approx = bool(_APPROX_RE.search(sentence))

    if lr <= 0:
        return [{
            "kind": "invalid_configuration", "claim": claim,
            "detail": f"Learning rate {_fmt(lr)} cannot "
                      f"train: a rate of 0 takes no step "
                      f"and a negative rate climbs the "
                      f"loss instead of descending it"}]
    expected = weight - lr * gradient
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Updated weight is {_fmt(expected)}, not "
        f"{_fmt(claimed)} ({_fmt(weight)} - {_fmt(lr)}*"
        f"{_fmt(gradient)}; gradient descent subtracts "
        f"learning rate times gradient)")
    traps = [
        (weight + lr * gradient,
         "the gradient-ascent value -- the step is "
         "subtracted, not added, or the loss goes up"),
        (weight - gradient,
         "the value with the learning rate forgotten -- "
         "the gradient is scaled by the learning rate "
         "before subtracting"),
        (lr * gradient,
         "the bare step size, not the new weight -- the "
         "step is subtracted from the current weight"),
        (-lr * gradient,
         "the signed step alone, not the new weight -- "
         "it is subtracted from the current weight"),
    ]
    if lr != 0:
        traps.append((
            weight - gradient / lr,
            "the value dividing by the learning rate -- "
            "the rate multiplies the gradient"))
    for value, description in traps:
        if _matches(claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            detail += f" -- the claimed weight is {description}"
            break
    return [{"kind": "wrong_weight_update", "claim": claim,
             "detail": detail}]


def _power(coefficient, exponent):
    """(coef, exp) of the derivative of coef*x^exp."""
    return coefficient * exponent, exponent - 1


def _term(coefficient, exponent):
    if exponent == 0:
        return _fmt(coefficient)
    base = "x" if exponent == 1 else f"x^{_fmt(exponent)}"
    if coefficient == 1:
        return base
    if coefficient == -1:
        return f"-{base}"
    return f"{_fmt(coefficient)}{base}"


def _derivative_claims(sentence, claim):
    results = []
    approx = bool(_APPROX_RE.search(sentence))

    match = _DERIV_NUMERIC_RE.search(sentence)
    if match:
        coefficient = float(match.group(1) or 1)
        exponent = float(match.group(2) or 1)
        at = float(match.group(3))
        claimed_raw = match.group(4)
        claimed = float(claimed_raw)
        d_coef, d_exp = _power(coefficient, exponent)
        expected = d_coef * at ** d_exp if not (
            at == 0 and d_exp < 0) else float("inf")
        if _matches(claimed_raw, claimed, expected, approx):
            results.append({"kind": None, "claim": claim})
        else:
            detail = (
                f"Derivative of "
                f"{_term(coefficient, exponent)} at "
                f"x = {_fmt(at)} is {_fmt(expected)}, not "
                f"{_fmt(claimed)} (power rule: "
                f"{_term(d_coef, d_exp)})")
            traps = [
                (coefficient * at ** (exponent - 1),
                 "the value forgetting to bring the "
                 "exponent down as a multiplier"),
                (coefficient * exponent * at ** exponent,
                 "the value keeping the old exponent -- "
                 "the power rule reduces it by one"),
                (coefficient * at ** exponent,
                 "the function value itself, not its "
                 "derivative"),
            ]
            for value, description in traps:
                if _matches(claimed_raw, claimed, value,
                            approx) \
                        and abs(value - expected) > 1e-12:
                    detail += (f" -- the claimed value is "
                               f"{description}")
                    break
            results.append({
                "kind": "wrong_derivative", "claim": claim,
                "detail": detail})
        return results

    match = _DERIV_SYMBOLIC_RE.search(sentence)
    if match:
        coefficient = float(match.group(1) or 1)
        exponent = float(match.group(2) or 1)
        claimed_coef = float(match.group(3) or 1)
        claimed_exp = float(match.group(4) or 1)
        d_coef, d_exp = _power(coefficient, exponent)
        if claimed_coef == d_coef and claimed_exp == d_exp:
            results.append({"kind": None, "claim": claim})
        else:
            detail = (
                f"Derivative of "
                f"{_term(coefficient, exponent)} is "
                f"{_term(d_coef, d_exp)}, not "
                f"{_term(claimed_coef, claimed_exp)} "
                f"(power rule: bring the exponent down, "
                f"then reduce it by one)")
            if claimed_coef == coefficient \
                    and claimed_exp == d_exp:
                detail += (" -- the claimed derivative "
                           "forgets to bring the exponent "
                           "down as a multiplier")
            elif claimed_coef == d_coef \
                    and claimed_exp == exponent:
                detail += (" -- the claimed derivative "
                           "keeps the old exponent")
            results.append({
                "kind": "wrong_derivative", "claim": claim,
                "detail": detail})
        return results

    match = _DERIV_STANDARD_RE.search(sentence)
    if match:
        function = match.group(1).lower()
        claimed_sign = match.group(2)
        claimed_fn = match.group(3).lower()
        sign, expected_fn = _STANDARD[function]
        if claimed_sign == sign and claimed_fn == expected_fn:
            results.append({"kind": None, "claim": claim})
        else:
            shown_map = {"e^": "e^x", "sec^2": "sec^2(x)",
                         "1/x": "1/x"}
            shown = shown_map.get(
                expected_fn, f"{expected_fn}(x)")
            claimed_shown = shown_map.get(
                claimed_fn, f"{claimed_fn}(x)")
            source = shown_map.get(
                function, f"{function}(x)")
            detail = (
                f"Derivative of {source} is {sign}{shown}, "
                f"not {claimed_sign}{claimed_shown}")
            if function == "cos" and claimed_fn == "sin" \
                    and not claimed_sign:
                detail += (" -- the minus sign is missing; "
                           "cos decreases where sin is "
                           "positive")
            results.append({
                "kind": "wrong_derivative", "claim": claim,
                "detail": detail})
    return results


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    return (_update_claim(sentence, claim)
            + _derivative_claims(sentence, claim))


def extract_gradient(content: str) -> list[dict]:
    """Stated gradient/descent claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step gradient issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_gradient(step.content)
        results.append({
            "step": step,
            "gradient_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def gradient(traces, *, agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong stated descent maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in GRADIENT_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "gradient_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["gradient_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "gradient_claims_checked"]
                agent["gradient_claims_checked"] += result[
                    "gradient_claims_checked"]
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
                "gradient_claims_checked": result[
                    "gradient_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong descent maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["gradient_claims_checked"]
        by_agent.append({**agent, "gradient_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["gradient_error_rate"] is None,
        -(a["gradient_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_gradient_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_gradient_claims": steps_with_claims,
        "gradient_claims_checked": claims_checked,
        "gradient_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "gradient_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated gradient-descent weight updates and "
            "derivative claims in output steps are "
            "recomputed from the values stated with them: "
            "w' = w - lr*gradient, so weight 2.0 with "
            "gradient 0.5 and learning rate 0.1 updates to "
            "1.95, not 2.05 (that adds the step -- gradient "
            "ascent). Derivatives follow the power rule "
            "and the standard sin/cos/e^x/ln forms. The "
            "judge checks that numbers appear in evidence, "
            "never applies the update rule, so wrong "
            "descent maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true on "
            "a worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
