"""Dropout audit: grounded numbers, wrong dropout maths.

The judge checks whether an answer's numbers appear in the
evidence. It never divides by a probability. So "input 10,
keep probability 0.5, dropout output is 5" passes judging
whenever those numbers are grounded -- even though inverted
dropout scales a kept activation UP by 1 / keep_probability
so the expected value is preserved, giving 10 / 0.5 = 20,
and 5 is the multiply-by-keep-probability value. The same
gap covers dividing by the drop rate instead of the keep
probability (the classic p-vs-q swap: frameworks take the
drop rate p, the maths uses q = 1 - p), forgetting the
scale entirely, scaling again at inference time (dropout
is off in eval mode, so the output is the input), quoting
the expected number of DROPPED units as the kept count,
and quoting the unscaled Bernoulli variance.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence:

- ``wrong_dropout_output`` -- a kept neuron's training
  output under inverted dropout, y = x / q where q is the
  keep probability (q = 1 - p for a stated drop rate p);
  a stated dropped neuron / mask 0 gives y = 0. Multiply-
  by-q, divide-by-p, unscaled and dropped-but-scaled
  values are named.
- ``wrong_expected_output`` -- E[y] = x under inverted
  dropout (that is what the 1/q scale is for); the
  unscaled expectation q * x is named.
- ``wrong_kept_count`` -- expected kept units = N * q;
  the dropped count N * p quoted instead is named.
- ``wrong_eval_output`` -- inference/eval output = x,
  dropout off; scaling by 1/q or q at eval is named.
- ``wrong_dropout_variance`` -- Var[y] = x^2 (1 - q) / q
  for inverted dropout; the unscaled x^2 q (1 - q) is
  named.
- ``invalid_configuration`` -- keep/drop probability
  outside [0, 1], stated p and q that do not sum to 1,
  keep probability 0 for a scaled output or variance
  (division by zero -- every neuron is dropped), or a
  non-positive unit count.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``dropout_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed. A dropout-output
claim with no mask stated is read as the kept neuron's
scaled value (the value inverted dropout defines); whole-
layer masks, dropout variants (spatial, DropConnect,
variational) and spelled-out numbers are not parsed.
Percent rates ("dropout rate 50%") are read as 0.5.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

DROPOUT_KINDS = (
    "wrong_dropout_output",
    "wrong_expected_output",
    "wrong_kept_count",
    "wrong_eval_output",
    "wrong_dropout_variance",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)


def _input_re(names):
    return re.compile(
        rf"\b(?:{names})\s*(?:is|=|:)?\s*({_NUM})",
        re.IGNORECASE)


def _prob_re(names):
    return re.compile(
        rf"\b(?:{names})\s*(?:is|=|:)?\s*({_NUM})\s*(%|percent)?",
        re.IGNORECASE)


_X_RE = _input_re(r"input(?:\s+value)?|activation(?:\s+value)?|x")
_KEEP_RE = _prob_re(
    r"keep(?:ing)?\s+probability|keep\s+prob\.?|keep\s+rate")
_DROP_RE = _prob_re(
    r"dropout\s+rate|drop\s+rate|drop(?:ping)?\s+probability|"
    r"drop\s+prob\.?")
_MASK_RE = _input_re(r"mask")
_DROPPED_RE = re.compile(
    r"\b(?:neuron|unit|activation)\s+is\s+dropped\b|"
    r"\bdropped\s+(?:neuron|unit|activation)\b",
    re.IGNORECASE)
_UNITS_AFTER_RE = re.compile(
    rf"\b({_NUM})\s*(?:units|neurons|activations)\b",
    re.IGNORECASE)
_UNITS_BEFORE_RE = _input_re(
    r"(?:number\s+of\s+)?(?:units|neurons|activations)")

_CLAIM_TAIL = (
    r"\s*(?:\([^)]*\))?\s*"
    r"(?:is|=|:|equals?|gives?|becomes?)?\s*"
    r"(?:about|approximately|approx\.?|around|roughly)?\s*"
    rf"({_NUM})")
# Longer/more specific phrases first; overlapping matches
# are dropped so "expected dropout output" is one claim,
# not an expected claim plus a dropout-output claim.
_CLAIM_RES = (
    ("expected", re.compile(
        r"\bexpected\s+(?:dropout\s+)?output\b" + _CLAIM_TAIL,
        re.IGNORECASE)),
    ("kept_count", re.compile(
        r"\bexpected\s+(?:number\s+of\s+)?"
        r"(?:kept|active|surviving)\s+"
        r"(?:units|neurons|activations)\b" + _CLAIM_TAIL,
        re.IGNORECASE)),
    ("eval", re.compile(
        r"\b(?:inference|eval(?:uation)?|test[-\s]time)\s+"
        r"(?:dropout\s+)?output\b" + _CLAIM_TAIL,
        re.IGNORECASE)),
    ("variance", re.compile(
        r"\b(?:dropout\s+(?:output\s+)?variance|"
        r"variance\s+of\s+the\s+dropout\s+output)\b"
        + _CLAIM_TAIL, re.IGNORECASE)),
    ("output", re.compile(
        r"\b(?:dropout\s+output|training\s+(?:dropout\s+)?"
        r"output|kept\s+(?:neuron\s+|unit\s+)?output|"
        r"scaled\s+(?:dropout\s+)?output)\b" + _CLAIM_TAIL,
        re.IGNORECASE)),
)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _value(pattern, sentence):
    match = pattern.search(sentence)
    return float(match.group(1)) if match else None


def _prob(pattern, sentence):
    match = pattern.search(sentence)
    if not match:
        return None
    value = float(match.group(1))
    if match.group(2):  # stated as a percent
        value /= 100.0
    return value


def _keep_prob(sentence, claim):
    """(q, p) or an issue list; None if neither stated."""
    q = _prob(_KEEP_RE, sentence)
    p = _prob(_DROP_RE, sentence)
    if q is None and p is None:
        return None
    for name, value in (("Keep probability", q),
                        ("Dropout rate", p)):
        if value is not None and not 0.0 <= value <= 1.0:
            return [_issue(
                "invalid_configuration", claim,
                f"{name} {_fmt(value)} is outside [0, 1]: "
                f"it is a probability, so no dropout "
                f"output is defined for it")]
    if q is not None and p is not None \
            and abs(q + p - 1.0) > 1e-9:
        return [_issue(
            "invalid_configuration", claim,
            f"Keep probability {_fmt(q)} and dropout "
            f"rate {_fmt(p)} do not sum to 1: q = 1 - p, "
            f"so one of the two stated values is wrong")]
    if q is None:
        q = 1.0 - p
    if p is None:
        p = 1.0 - q
    return (q, p)


def _named_trap(claimed_raw, claimed, expected, approx,
                traps):
    for value, description in traps:
        if value is not None and _matches(
                claimed_raw, claimed, value, approx) \
                and abs(value - expected) > 1e-12:
            return f" -- the claimed value is {description}"
    return ""


def _check_output(sentence, claimed_raw, claim, approx):
    x = _value(_X_RE, sentence)
    found = _keep_prob(sentence, claim)
    if x is None or found is None:
        return []
    if isinstance(found, list):
        return found
    q, p = found
    mask = _value(_MASK_RE, sentence)
    dropped = mask == 0 or bool(_DROPPED_RE.search(sentence))
    claimed = float(claimed_raw)
    if dropped:
        expected = 0.0
        if _matches(claimed_raw, claimed, expected, approx):
            return [{"kind": None, "claim": claim}]
        detail = (
            f"Dropout output is 0, not {_fmt(claimed)}: a "
            f"dropped neuron is zeroed by the mask, and "
            f"scaling applies only to kept neurons")
        if q:
            detail += _named_trap(
                claimed_raw, claimed, expected, approx, [
                    (x / q,
                     "the scaled kept value x / q applied "
                     "to a dropped neuron")])
        return [_issue("wrong_dropout_output", claim, detail)]
    if q == 0:
        return [_issue(
            "invalid_configuration", claim,
            "Keep probability is 0, so the inverted-"
            "dropout scale 1 / q divides by zero: every "
            "neuron is dropped and no kept output exists")]
    expected = x / q
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Dropout output is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (inverted dropout scales a kept "
        f"activation by 1 / keep_probability: "
        f"{_fmt(x)} / {_fmt(q)}; the scale-up is what "
        f"keeps the expected value unchanged)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (x * q,
         "x * q, multiplying by the keep probability "
         "instead of dividing -- that shrinks the "
         "activation twice over"),
        (x / p if p else None,
         "x / p, dividing by the drop rate instead of "
         "the keep probability q = 1 - p -- the classic "
         "p-vs-q swap"),
        (x,
         "the unscaled input: without the 1 / q scale "
         "the layer's expected output drops by a factor "
         "of q"),
        (x * p,
         "x * p, scaling by the drop rate"),
    ])
    return [_issue("wrong_dropout_output", claim, detail)]


def _check_expected(sentence, claimed_raw, claim, approx):
    x = _value(_X_RE, sentence)
    found = _keep_prob(sentence, claim)
    if x is None or found is None:
        return []
    if isinstance(found, list):
        return found
    q, p = found
    # q = 0 drops everything, so the expectation really
    # is 0; for q > 0 the 1/q scale makes E[y] = x.
    expected = x if q else 0.0
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Expected dropout output is {_fmt(expected)}, "
        f"not {_fmt(claimed)} (inverted dropout scales "
        f"kept activations by 1 / q exactly so that "
        f"E[y] = q * (x / q) = x, the input itself)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (q * x,
         "q * x, the expectation WITHOUT the inverted-"
         "dropout scale -- that shrinkage is what the "
         "1 / q factor exists to cancel"),
        (p * x,
         "p * x, weighting by the drop rate instead of "
         "the keep probability"),
    ])
    return [_issue("wrong_expected_output", claim, detail)]


def _check_kept_count(sentence, claimed_raw, claim, approx,
                      claim_span=(0, 0)):
    found = _keep_prob(sentence, claim)
    if found is None:
        return []
    if isinstance(found, list):
        return found
    q, p = found
    # The unit count is stated outside the claim phrase
    # itself ("expected kept units is 50" must not read
    # 50 back as the layer size).
    units = None
    for pattern in (_UNITS_AFTER_RE, _UNITS_BEFORE_RE):
        for m in pattern.finditer(sentence):
            if m.start() < claim_span[1] and \
                    m.end() > claim_span[0]:
                continue
            units = float(m.group(1))
            break
        if units is not None:
            break
    if units is None:
        return []
    if units <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"Unit count {_fmt(units)} is not positive: "
            f"a layer has at least one unit, so no kept "
            f"count is defined for it")]
    expected = units * q
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Expected kept units is {_fmt(expected)}, not "
        f"{_fmt(claimed)} ({_fmt(units)} units * keep "
        f"probability {_fmt(q)}: each unit survives "
        f"independently with probability q)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (units * p,
         "the expected DROPPED count N * p quoted as "
         "the kept count -- p and q are swapped"),
        (units,
         "the full unit count, as if nothing were "
         "dropped"),
    ])
    return [_issue("wrong_kept_count", claim, detail)]


def _check_eval(sentence, claimed_raw, claim, approx):
    x = _value(_X_RE, sentence)
    found = _keep_prob(sentence, claim)
    if x is None:
        return []
    if isinstance(found, list):
        return found
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, x, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Eval output is {_fmt(x)}, not {_fmt(claimed)}: "
        f"dropout is switched off at inference, so the "
        f"output is the input unchanged -- inverted "
        f"dropout already did its scaling in training")
    if found is not None:
        q, p = found
        detail += _named_trap(
            claimed_raw, claimed, x, approx, [
                (x / q if q else None,
                 "x / q, applying the training-time scale "
                 "again at inference -- that double-counts "
                 "it"),
                (x * q,
                 "x * q, shrinking the activation at "
                 "inference as if dropout were still on"),
                (0.0,
                 "zero, as if the neuron were dropped at "
                 "inference -- no mask is applied in eval "
                 "mode"),
            ])
    return [_issue("wrong_eval_output", claim, detail)]


def _check_variance(sentence, claimed_raw, claim, approx):
    x = _value(_X_RE, sentence)
    found = _keep_prob(sentence, claim)
    if x is None or found is None:
        return []
    if isinstance(found, list):
        return found
    q, p = found
    if q == 0:
        return [_issue(
            "invalid_configuration", claim,
            "Keep probability is 0, so the dropout "
            "variance x^2 (1 - q) / q divides by zero: "
            "every neuron is dropped and the scaled "
            "output does not exist")]
    expected = x * x * (1.0 - q) / q
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (
        f"Dropout variance is {_fmt(expected)}, not "
        f"{_fmt(claimed)} (Var[y] = x^2 (1 - q) / q with "
        f"x = {_fmt(x)} and q = {_fmt(q)}: the 1 / q "
        f"scale that fixes the mean inflates the "
        f"variance)")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, [
        (x * x * q * (1.0 - q),
         "x^2 q (1 - q), the variance WITHOUT the "
         "inverted-dropout scale"),
        (x * x * (1.0 - q),
         "x^2 (1 - q), forgetting to divide by q"),
    ])
    if claimed < 0:
        detail += (" -- a variance is an average of "
                   "squared deviations and cannot be "
                   "negative")
    return [_issue("wrong_dropout_variance", claim, detail)]


_CHECKS = {
    "output": _check_output,
    "expected": _check_expected,
    "eval": _check_eval,
    "variance": _check_variance,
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
        if kind == "kept_count":
            results.extend(_check_kept_count(
                sentence, match.group(1), claim, approx,
                match.span()))
        else:
            results.extend(_CHECKS[kind](
                sentence, match.group(1), claim, approx))
    return results


def extract_dropout(content: str) -> list[dict]:
    """Stated dropout claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step dropout issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_dropout(step.content)
        results.append({
            "step": step,
            "dropout_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def dropout(traces, *, agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong stated dropout maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in DROPOUT_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "dropout_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["dropout_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "dropout_claims_checked"]
                agent["dropout_claims_checked"] += result[
                    "dropout_claims_checked"]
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
                "dropout_claims_checked": result[
                    "dropout_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong dropout maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["dropout_claims_checked"]
        by_agent.append({**agent, "dropout_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["dropout_error_rate"] is None,
        -(a["dropout_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_dropout_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_dropout_claims": steps_with_claims,
        "dropout_claims_checked": claims_checked,
        "dropout_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "dropout_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated dropout values in output steps are "
            "recomputed from the input and keep/drop "
            "probability stated with them: inverted "
            "dropout scales a kept activation by 1 / q "
            "(q = keep probability = 1 - drop rate), so "
            "input 10 with keep probability 0.5 gives a "
            "dropout output of 20, not 5 (multiplying by "
            "q instead of dividing); the expected output "
            "stays x, the expected kept count is N * q, "
            "eval output is x unchanged (dropout off), "
            "and Var[y] = x^2 (1 - q) / q. The judge "
            "checks that numbers appear in evidence, "
            "never divides by a probability, so wrong "
            "dropout maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. "
            "Correct claims are counted, so the rate is "
            "null -- not zero -- when none was stated."),
    }
