"""Batch-normalization audit: grounded numbers, wrong BN maths.

The judge checks whether an answer's numbers appear in the
evidence. It never takes a square root. So "input 10, mean 6,
variance 4, normalized value is 1" passes judging whenever
those numbers are grounded -- even though batch normalization
divides by the standard deviation sqrt(variance + eps), so
x_hat = (10 - 6) / sqrt(4) = 2, and 1 is the divide-by-the-
variance value. The same gap covers forgetting to centre
(x / std), flipping the centring (mean - x), swapping the
learned scale and shift (beta * x_hat + gamma instead of
gamma * x_hat + beta), and swapping the momentum in the
running-statistic update (momentum * old + (1 - momentum) *
batch instead of (1 - momentum) * old + momentum * batch --
with the usual momentum 0.1 that makes the running mean jump
almost all the way to one batch).

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence:

- ``wrong_normalized_value`` -- x_hat = (x - mean) /
  sqrt(variance + eps) from stated input x, mean and variance
  (or standard deviation, squared); eps defaults to 0 when not
  stated (a stated eps is used inside the root, where it
  belongs). Divide-by-variance, uncentred, sign-flipped and
  centred-but-unscaled values are named.
- ``wrong_batch_norm_output`` -- y = gamma * x_hat + beta
  when gamma and beta are stated with a batch-norm output
  claim; gamma/beta swapped and scale/shift forgotten are
  named.
- ``wrong_running_statistic`` -- updated running mean /
  variance = (1 - momentum) * old + momentum * batch value,
  from the stated old running value, batch value and
  momentum; the momentum-swapped value is named.
- ``invalid_configuration`` -- negative variance, negative
  eps, variance + eps of 0 (division by zero -- that is what
  eps exists to prevent), or momentum outside [0, 1].

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``batch_norm_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed. Whole-batch lists,
per-channel statistics, layer/group/instance norm and
spelled-out numbers are not parsed; the running-variance
update uses the batch variance as stated (PyTorch feeds it
the unbiased estimate -- if the sentence states that value,
it is the one recomputed).
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

BATCH_NORM_KINDS = (
    "wrong_normalized_value",
    "wrong_batch_norm_output",
    "wrong_running_statistic",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)


def _input_re(names):
    return re.compile(
        rf"\b(?:{names})\s*(?:is|=|:)?\s*({_NUM})",
        re.IGNORECASE)


_X_RE = _input_re(r"input(?:\s+value)?|x")
_MEAN_RE = _input_re(r"(?:batch\s+)?mean|mu|μ")
_VAR_RE = _input_re(r"(?:batch\s+)?variance|var")
_STD_RE = _input_re(r"(?:batch\s+)?standard\s+deviation|std")
_EPS_RE = _input_re(r"epsilon|eps")
_GAMMA_RE = _input_re(r"gamma|γ")
_BETA_RE = _input_re(r"beta|β")
_MOMENTUM_RE = _input_re(r"momentum")
_RUNNING_MEAN_RE = _input_re(r"running\s+mean")
_RUNNING_VAR_RE = _input_re(r"running\s+variance")
_BATCH_MEAN_RE = _input_re(r"batch\s+mean")
_BATCH_VAR_RE = _input_re(r"batch\s+variance")

_CLAIM_TAIL = (
    r"\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|equals?|gives?|becomes?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})")
_NORMALIZED_CLAIM_RE = re.compile(
    r"\b(?:normalized\s+value|x_hat|xhat|"
    r"batch[-\s]normalized\s+value)\b" + _CLAIM_TAIL,
    re.IGNORECASE)
_OUTPUT_CLAIM_RE = re.compile(
    r"\b(?:batch[-\s]?norm(?:alization)?\s+output|"
    r"batch[-\s]normalized\s+output)\b" + _CLAIM_TAIL,
    re.IGNORECASE)
_RUNNING_CLAIM_RE = re.compile(
    r"\b(?:updated\s+running\s+(mean|variance)|"
    r"new\s+running\s+(mean|variance)|"
    r"running\s+(mean|variance)\s+"
    r"(?:after\s+the\s+update|updates?\s+to))\b"
    + _CLAIM_TAIL, re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    return float(match.group(1)) if match else None


def _x_hat(sentence, claim):
    """(x, mean, variance, eps, x_hat) or an issue list."""
    x = _value(_X_RE, sentence)
    mean = _value(_MEAN_RE, sentence)
    variance = _value(_VAR_RE, sentence)
    if variance is None:
        std = _value(_STD_RE, sentence)
        variance = std * std if std is not None else None
    eps = _value(_EPS_RE, sentence)
    eps = 0.0 if eps is None else eps
    if x is None or mean is None or variance is None:
        return None  # inputs not stated: not checkable
    if variance < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Variance {_fmt(variance)} is negative: a "
            f"variance is an average of squared deviations "
            f"and cannot go below 0, so no normalized "
            f"value exists for it")]
    if eps < 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Epsilon {_fmt(eps)} is negative: eps is a "
            f"small positive constant added inside the "
            f"square root for numerical stability")]
    if variance + eps == 0:
        return [_issue(
            "invalid_configuration", claim,
            "Variance + eps is 0, so x_hat divides by "
            "zero: a constant batch has variance 0, which "
            "is exactly what eps exists to prevent")]
    return (x, mean, variance, eps,
            (x - mean) / math.sqrt(variance + eps))


def _check_normalized(sentence, claimed_raw, claim, approx):
    found = _x_hat(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    x, mean, variance, eps, expected = found
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Normalized value is {_fmt(expected)}, not "
        f"{_fmt(claimed)} ((x - mean) / sqrt(variance + "
        f"eps) = ({_fmt(x)} - {_fmt(mean)}) / "
        f"sqrt({_fmt(variance)} + {_fmt(eps)}): batch "
        f"normalization divides by the standard deviation, "
        f"the square root of the variance)")
    std = math.sqrt(variance + eps)
    traps = [
        ((x - mean) / variance if variance else None,
         "dividing by the variance itself instead of its "
         "square root -- the denominator is the standard "
         "deviation"),
        (x / std,
         "the uncentred value x / std: the mean must be "
         "subtracted first, that is what centres the batch "
         "at 0"),
        ((mean - x) / std,
         "the sign-flipped value (mean - x) / std: an "
         "input above the mean normalizes to a positive "
         "value"),
        (x - mean,
         "the centred but unscaled value x - mean: "
         "centring alone does not give unit variance"),
    ]
    for value, description in traps:
        if value is not None and _matches(
                claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            detail += f" -- the claimed value is {description}"
            break
    return [_issue("wrong_normalized_value", claim, detail)]


def _check_output(sentence, claimed_raw, claim, approx):
    gamma = _value(_GAMMA_RE, sentence)
    beta = _value(_BETA_RE, sentence)
    if gamma is None or beta is None:
        return []  # scale/shift not stated: not checkable
    found = _x_hat(sentence, claim)
    if isinstance(found, list):
        return found
    if found is None:
        stated = _value(_input_re(r"x_hat|xhat"), sentence)
        if stated is None:
            return []
        x_hat = stated
    else:
        x_hat = found[4]
    expected = gamma * x_hat + beta
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Batch norm output is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (y = gamma * x_hat + beta with "
        f"x_hat = {_fmt(x_hat)}, gamma = {_fmt(gamma)} "
        f"and beta = {_fmt(beta)}: gamma scales, beta "
        f"shifts)")
    traps = [
        (beta * x_hat + gamma,
         "gamma and beta swapped (beta * x_hat + gamma): "
         "gamma is the learned scale, beta the learned "
         "shift"),
        (x_hat,
         "the bare normalized value x_hat: the learned "
         "scale and shift still have to be applied"),
        (gamma * x_hat,
         "gamma * x_hat with the shift beta forgotten"),
        (x_hat + beta,
         "x_hat + beta with the scale gamma forgotten"),
    ]
    for value, description in traps:
        if _matches(claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            detail += f" -- the claimed value is {description}"
            break
    return [_issue("wrong_batch_norm_output", claim, detail)]


def _check_running(sentence, which, claimed_raw, claim,
                   approx, claim_span=(0, 0)):
    momentum = _value(_MOMENTUM_RE, sentence)
    old_re = (_RUNNING_MEAN_RE if which == "mean"
              else _RUNNING_VAR_RE)
    batch_re = (_BATCH_MEAN_RE if which == "mean"
                else _BATCH_VAR_RE)
    # The old value is a stated running statistic outside
    # the claim phrase itself ("updated running mean is
    # X" must not read X back as the old value).
    old = None
    for m in old_re.finditer(sentence):
        if m.start() < claim_span[1] and \
                m.end() > claim_span[0]:
            continue
        old = float(m.group(1))
        break
    batch = _value(batch_re, sentence)
    if momentum is None or old is None or batch is None:
        return []
    if not 0.0 <= momentum <= 1.0:
        return [_issue(
            "invalid_configuration", claim,
            f"Momentum {_fmt(momentum)} is outside [0, 1]: "
            f"the running statistic is a weighted average "
            f"of the old value and the batch value, so the "
            f"weights (1 - momentum) and momentum must "
            f"both lie in [0, 1]")]
    expected = (1.0 - momentum) * old + momentum * batch
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Updated running {which} is {_fmt(expected)}, "
        f"not {_fmt(claimed)} ((1 - momentum) * old + "
        f"momentum * batch = (1 - {_fmt(momentum)}) * "
        f"{_fmt(old)} + {_fmt(momentum)} * {_fmt(batch)}: "
        f"momentum is the weight on the new batch, so a "
        f"small momentum moves the running statistic "
        f"slowly)")
    swapped = momentum * old + (1.0 - momentum) * batch
    if _matches(claimed_raw, claimed, swapped, approx) \
            and abs(swapped - expected) > 1e-12:
        detail += (
            " -- the claimed value has the momentum "
            "swapped, which makes the running statistic "
            "jump almost all the way to a single batch")
    return [_issue("wrong_running_statistic", claim, detail)]


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    for match in _NORMALIZED_CLAIM_RE.finditer(sentence):
        results.extend(_check_normalized(
            sentence, match.group(1), claim, approx))
    for match in _OUTPUT_CLAIM_RE.finditer(sentence):
        results.extend(_check_output(
            sentence, match.group(1), claim, approx))
    for match in _RUNNING_CLAIM_RE.finditer(sentence):
        which = next(g for g in match.groups()[:3] if g)
        results.extend(_check_running(
            sentence, which.lower(), match.group(4),
            claim, approx, match.span()))
    return results


def extract_batch_norm(content: str) -> list[dict]:
    """Stated batch-normalization claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step batch-norm issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_batch_norm(step.content)
        results.append({
            "step": step,
            "batch_norm_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def batch_norm(traces, *, agent_name: str | None = None,
               tag: str | None = None,
               limit: int = 10) -> dict:
    """Audit output steps for wrong stated BN maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in BATCH_NORM_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "batch_norm_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["batch_norm_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "batch_norm_claims_checked"]
                agent["batch_norm_claims_checked"] += result[
                    "batch_norm_claims_checked"]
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
                "batch_norm_claims_checked": result[
                    "batch_norm_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong BN maths is
                # the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["batch_norm_claims_checked"]
        by_agent.append({**agent, "batch_norm_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["batch_norm_error_rate"] is None,
        -(a["batch_norm_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_batch_norm_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_batch_norm_claims": steps_with_claims,
        "batch_norm_claims_checked": claims_checked,
        "batch_norm_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "batch_norm_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated batch-normalization values in output "
            "steps are recomputed from the input, mean, "
            "variance, gamma/beta and momentum stated with "
            "them: x_hat = (x - mean) / sqrt(variance + "
            "eps), so input 10 with mean 6 and variance 4 "
            "normalizes to 2, not 1 (dividing by the "
            "variance instead of its square root); the "
            "output is gamma * x_hat + beta (gamma scales, "
            "beta shifts); the running statistic updates "
            "as (1 - momentum) * old + momentum * batch. "
            "The judge checks that numbers appear in "
            "evidence, never takes a square root, so wrong "
            "batch-norm maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true on "
            "a worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
