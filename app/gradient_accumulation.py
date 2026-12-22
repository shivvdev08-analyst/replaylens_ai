"""Gradient-accumulation audit: grounded, wrong accumulation.

The judge checks whether an answer's numbers appear in the
evidence. It never accumulates. So "micro-batch size 8,
accumulation steps 4, the effective batch size is 12" passes
judging whenever those numbers are grounded -- even though
accumulation multiplies, it does not add: the optimizer sees
8 * 4 = 32 examples per step. The same gap covers quoting
the SUM of micro-batch gradients as the accumulated gradient
(each micro loss must be divided by the accumulation steps,
or the step is that many times too large), forgetting the
world size in distributed training, and counting optimizer
steps as if every micro-batch updated the weights.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence:

- ``wrong_effective_batch_size`` -- micro_batch *
  accumulation_steps * world_size (world size 1 when not
  stated). Adding instead of multiplying, forgetting the
  accumulation steps, and forgetting the world size are
  named.
- ``wrong_accumulated_gradient`` -- the mean of the stated
  micro-batch gradients, or gradient sum / accumulation
  steps. The undivided sum (loss not scaled by 1/steps)
  and dividing by the micro-batch size are named.
- ``wrong_scaled_loss`` -- loss / accumulation_steps, and
  the loss scaling factor 1 / accumulation_steps. The
  unscaled loss and multiplying by the steps are named.
- ``wrong_optimizer_steps`` -- ceil(dataset / effective
  batch), or floor when drop_last is stated. Counting
  micro-steps as optimizer steps (accumulation forgotten)
  and dropping the partial last batch are named.
- ``wrong_micro_steps`` -- ceil(dataset / micro_batch)
  (per device when a world size is stated: the dataset is
  sharded first). Dividing by the effective batch is
  named.
- ``wrong_updated_weight`` -- w - lr * accumulated
  gradient (the mean); stepping with the summed gradient
  is named.
- ``invalid_configuration`` -- a non-positive or
  non-integer micro-batch size, accumulation steps or
  world size, or a non-positive learning rate.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``gradient_accumulation_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed, for one gradient
component. Remainder flushing at epoch end, uneven shards,
gradient synchronization details (no_sync), spelled-out
numbers and framework defaults are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

GRADIENT_ACCUMULATION_KINDS = (
    "wrong_effective_batch_size",
    "wrong_accumulated_gradient",
    "wrong_scaled_loss",
    "wrong_optimizer_steps",
    "wrong_micro_steps",
    "wrong_updated_weight",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|=|:|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"


def _input_re(names, connector=r"(?:is|=|:)?"):
    return re.compile(
        rf"\b(?:{names})\s*{connector}\s*({_NUM})",
        re.IGNORECASE)


_MICRO_RE = _input_re(
    r"micro[-\s]?batch(?:\s+size)?|per[-\s]device\s+"
    r"batch(?:\s+size)?")
_STEPS_RE = re.compile(
    rf"\b(?:gradient\s+)?accumulation\s+steps?\s*"
    rf"(?:is|=|:|of)?\s*({_NUM})"
    rf"|\baccumulat\w*\s+(?:over\s+)?({_NUM})\s+"
    rf"(?:micro[-\s]?batches|steps?)",
    re.IGNORECASE)
_WORLD_RE = re.compile(
    rf"\bworld\s+size\s*(?:is|=|:|of)?\s*({_NUM})"
    rf"|\b({_NUM})\s+(?:gpus?|devices?|workers?|"
    rf"processes)\b",
    re.IGNORECASE)
_DATASET_RE = re.compile(
    rf"\bdataset(?:\s+size)?\s*(?:is|=|:|of|has)?\s*"
    rf"({_NUM})"
    rf"|\b({_NUM})\s+(?:training\s+)?(?:examples|samples)"
    rf"\b",
    re.IGNORECASE)
_EFFECTIVE_INPUT_RE = _input_re(
    r"effective\s+batch(?:\s+size)?")
_GRAD_SUM_RE = _input_re(
    r"gradient\s+sum|summed\s+gradient|"
    r"sum\s+of\s+(?:the\s+)?gradients?")
_ACCUM_INPUT_RE = re.compile(
    rf"\baccumulated\s+gradient\s*(?:is|=|:)?\s*({_NUM})",
    re.IGNORECASE)
_LOSS_RE = re.compile(
    rf"(?<!scaled )\bloss\s*(?:is|=|:)?\s*({_NUM})",
    re.IGNORECASE)
_WEIGHT_RE = re.compile(
    rf"(?<!updated )(?<!new )\b(?:weight\s*(?:is|=|:)?|"
    rf"w\s*(?:is|=|:))\s*({_NUM})", re.IGNORECASE)
_LR_RE = _input_re(r"learning\s+rate|lr")
_GRADS_RE = re.compile(
    r"\b(?:micro[-\s]?batch\s+)?gradients?\s*"
    r"(?:are|is|=|:)?\s*\[?\s*"
    r"(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+|"
    r"-?\d+(?:\.\d+)?\s+and\s+-?\d+(?:\.\d+)?)\s*\]?",
    re.IGNORECASE)

_EFFECTIVE_RE = re.compile(
    r"\beffective\s+batch(?:\s+size)?" + _CONN + _APPROX
    + rf"({_NUM})", re.IGNORECASE)
_ACCUM_RE = re.compile(
    r"\b(?:accumulated|averaged)\s+gradient" + _CONN
    + _APPROX + rf"({_NUM})", re.IGNORECASE)
_SCALED_LOSS_RE = re.compile(
    r"\bscaled\s+loss" + _CONN + _APPROX + rf"({_NUM})",
    re.IGNORECASE)
_SCALE_FACTOR_RE = re.compile(
    r"\bloss\s+scal(?:e|ing)\s+factor" + _CONN + _APPROX
    + rf"({_NUM})", re.IGNORECASE)
_OPT_STEPS_RE = re.compile(
    r"\boptimizer\s+steps?(?:\s+per\s+epoch)?" + _CONN
    + _APPROX + rf"({_NUM})", re.IGNORECASE)
_MICRO_STEPS_RE = re.compile(
    r"\bmicro[-\s]?(?:steps?|batches)(?:\s+per\s+epoch)?"
    + _CONN + _APPROX + rf"({_NUM})", re.IGNORECASE)
_UPDATED_RE = re.compile(
    r"\b(?:updated|new)\s+weight" + _CONN + _APPROX
    + rf"({_NUM})", re.IGNORECASE)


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


def _gradients(sentence):
    match = _GRADS_RE.search(sentence)
    if not match:
        return None
    return [float(x) for x in
            re.findall(r"-?\d+(?:\.\d+)?", match.group(1))]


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


def _verdict(kind, label, claimed_raw, claim, approx,
             expected, workings, traps):
    claimed = float(claimed_raw)
    if _matches(claimed_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _named_trap(claimed_raw, claimed, expected,
                          approx, traps)
    return [_issue(kind, claim, detail)]


def _config(sentence, claim):
    """(micro, steps, world, error) -- any may be None."""
    micro = _value(_MICRO_RE, sentence)
    steps = _value(_STEPS_RE, sentence)
    world = _value(_WORLD_RE, sentence)
    for label, value in (
            ("Micro-batch size", micro),
            ("Accumulation steps", steps),
            ("World size", world)):
        if value is None:
            continue
        if value <= 0 or value != int(value):
            return None, None, None, _invalid(
                claim,
                f"{label} {_fmt(value)} is not a positive "
                f"whole number: batches, accumulation "
                f"steps and devices come in whole units, "
                f"so no effective batch or step count "
                f"exists for it")
    return micro, steps, world, None


def _effective(sentence):
    """Stated effective batch, or micro * steps * world."""
    stated = _value(_EFFECTIVE_INPUT_RE, sentence)
    if stated is not None:
        return stated
    micro, steps, world, bad = _config(sentence, "")
    if bad is not None or None in (micro, steps):
        return None
    return micro * steps * (world or 1)


def _check_effective(sentence, claimed_raw, claim, approx):
    micro, steps, world, bad = _config(sentence, claim)
    if bad is not None:
        return bad
    if None in (micro, steps):
        return []
    world = world or 1
    expected = micro * steps * world
    return _verdict(
        "wrong_effective_batch_size", "Effective batch size",
        claimed_raw, claim, approx, expected,
        f"accumulation multiplies: micro-batch "
        f"{_fmt(micro)} * accumulation steps {_fmt(steps)}"
        + (f" * world size {_fmt(world)}" if world != 1
           else "")
        + " examples reach the optimizer per step -- "
          "that product is the batch the learning rate "
          "effectively sees",
        [(micro + steps,
          "micro-batch + steps -- accumulation multiplies "
          "the batch, it does not add the step count"),
         (micro * steps if world != 1 else None,
          "micro-batch * steps, the world size forgotten "
          "-- every device accumulates its own "
          "micro-batches, so the global batch carries "
          "another world-size factor"),
         (micro,
          "the micro-batch alone -- the accumulation "
          "steps are exactly what grows the effective "
          "batch beyond it"),
         (micro * world if steps != 1 else None,
          "micro-batch * world size, the accumulation "
          "steps forgotten")])


def _accumulated(sentence):
    """(mean, summed, steps, workings) or (None, ...)."""
    grads = _gradients(sentence)
    steps = _value(_STEPS_RE, sentence)
    if grads:
        total = sum(grads)
        shown = ", ".join(_fmt(g) for g in grads)
        return (total / len(grads), total,
                steps or len(grads),
                f"the accumulated gradient is the MEAN of "
                f"the micro-batch gradients [{shown}]: "
                f"sum {_fmt(total)} / {len(grads)} -- each "
                f"micro loss is divided by the accumulation "
                f"steps before backward, so the result "
                f"matches one large batch, not "
                f"{len(grads)} batches at once")
    total = _value(_GRAD_SUM_RE, sentence)
    if total is not None and steps:
        return (total / steps, total, steps,
                f"the accumulated gradient is gradient "
                f"sum / accumulation steps = {_fmt(total)} "
                f"/ {_fmt(steps)} -- dividing by the steps "
                f"(scaling each micro loss by 1/steps) is "
                f"what makes it equal the large-batch "
                f"gradient")
    return None, None, steps, ""


def _check_accumulated(sentence, claimed_raw, claim,
                       approx):
    _, _, _, bad = _config(sentence, claim)
    if bad is not None:
        return bad
    mean, total, steps, workings = _accumulated(sentence)
    if mean is None:
        return []
    micro = _value(_MICRO_RE, sentence)
    return _verdict(
        "wrong_accumulated_gradient",
        "Accumulated gradient",
        claimed_raw, claim, approx, mean, workings,
        [(total,
          "the undivided SUM of the micro-batch "
          "gradients -- the loss was not scaled by "
          "1/steps, so the optimizer step would be "
          "that many times too large"),
         (total / micro if micro else None,
          "the sum divided by the micro-batch size -- "
          "the divisor is the accumulation step count, "
          "not the examples per micro-batch"),
         (total / (steps * steps) if steps else None,
          "the sum divided by steps twice -- scale "
          "once, by 1/steps, not once per micro-batch "
          "and again at the end")])


def _check_scaled_loss(sentence, claimed_raw, claim,
                       approx):
    _, steps, _, bad = _config(sentence, claim)
    if bad is not None:
        return bad
    loss = _value(_LOSS_RE, sentence)
    if None in (loss, steps):
        return []
    return _verdict(
        "wrong_scaled_loss", "Scaled loss",
        claimed_raw, claim, approx, loss / steps,
        f"each micro loss is divided by the accumulation "
        f"steps before backward: {_fmt(loss)} / "
        f"{_fmt(steps)} -- summed over the steps, the "
        f"gradients then equal one large-batch gradient",
        [(loss,
          "the unscaled loss -- without dividing by the "
          "steps, the accumulated gradient is steps "
          "times too large"),
         (loss * steps,
          "loss * steps -- scaling divides by the "
          "steps, it never multiplies")])


def _check_scale_factor(sentence, claimed_raw, claim,
                        approx):
    _, steps, _, bad = _config(sentence, claim)
    if bad is not None:
        return bad
    if not steps:
        return []
    return _verdict(
        "wrong_scaled_loss", "Loss scaling factor",
        claimed_raw, claim, approx, 1 / steps,
        f"the factor is 1 / accumulation steps = 1 / "
        f"{_fmt(steps)} -- each micro loss carries that "
        f"share so the summed gradient matches one "
        f"large batch",
        [(float(steps),
          "the step count itself -- the factor is its "
          "reciprocal, 1/steps"),
         (1.0,
          "1, no scaling at all -- the accumulated "
          "gradient would be steps times too large")])


def _check_optimizer_steps(sentence, claimed_raw, claim,
                           approx):
    _, steps, _, bad = _config(sentence, claim)
    if bad is not None:
        return bad
    dataset = _value(_DATASET_RE, sentence)
    effective = _effective(sentence)
    if None in (dataset, effective) or not effective:
        return []
    drop_last = bool(re.search(
        r"drop[_\s-]?last", sentence, re.IGNORECASE))
    exact = dataset / effective
    expected = (math.floor(exact) if drop_last
                else math.ceil(exact))
    micro = _value(_MICRO_RE, sentence)
    return _verdict(
        "wrong_optimizer_steps", "Optimizer steps",
        claimed_raw, claim, approx, expected,
        f"the optimizer steps once per effective batch: "
        f"dataset {_fmt(dataset)} / effective batch "
        f"{_fmt(effective)}"
        + (" rounded down (drop_last discards the "
           "partial batch)" if drop_last else
           " rounded up (the partial last batch still "
           "gets its step)"),
        [(math.ceil(dataset / micro) if micro else None,
          "dataset / micro-batch -- that counts "
          "micro-steps; the optimizer only steps once "
          "per accumulation window"),
         (math.floor(exact) if not drop_last else None,
          "the exact quotient rounded down -- without "
          "drop_last the partial last batch still "
          "triggers an optimizer step"),
         (math.ceil(exact) if drop_last else None,
          "the exact quotient rounded up -- drop_last "
          "discards the partial batch, so it never "
          "reaches the optimizer")])


def _check_micro_steps(sentence, claimed_raw, claim,
                       approx):
    micro, _, world, bad = _config(sentence, claim)
    if bad is not None:
        return bad
    dataset = _value(_DATASET_RE, sentence)
    if None in (dataset, micro):
        return []
    world = world or 1
    per_device = dataset / world
    expected = math.ceil(per_device / micro)
    effective = _effective(sentence)
    return _verdict(
        "wrong_micro_steps", "Micro steps",
        claimed_raw, claim, approx, expected,
        f"each device walks its shard in micro-batches: "
        f"dataset {_fmt(dataset)}"
        + (f" / world size {_fmt(world)}" if world != 1
           else "")
        + f" / micro-batch {_fmt(micro)}, rounded up "
          f"for the partial last micro-batch",
        [(math.ceil(dataset / effective)
          if effective else None,
          "dataset / effective batch -- that counts "
          "optimizer steps; micro-steps are the "
          "accumulation windows multiplied back out"),
         (math.ceil(dataset / micro) if world != 1
          else None,
          "dataset / micro-batch with no sharding -- "
          "each device only sees its shard, "
          "dataset / world size")])


def _check_updated(sentence, claimed_raw, claim, approx):
    if "accumulat" not in sentence.lower():
        return []
    _, _, _, bad = _config(sentence, claim)
    if bad is not None:
        return bad
    w = _value(_WEIGHT_RE, sentence)
    lr = _value(_LR_RE, sentence)
    mean, total, steps, workings = _accumulated(sentence)
    if mean is None:
        stated = _value(_ACCUM_INPUT_RE, sentence)
        if stated is not None:
            mean, total = stated, None
            workings = (f"the accumulated gradient is "
                        f"{_fmt(stated)}")
    if None in (w, lr) or mean is None:
        return []
    if lr <= 0:
        return _invalid(
            claim, f"Learning rate {_fmt(lr)} is not "
            f"positive: no step is taken")
    return _verdict(
        "wrong_updated_weight", "Updated weight",
        claimed_raw, claim, approx, w - lr * mean,
        f"w - lr * accumulated gradient = {_fmt(w)} - "
        f"{_fmt(lr)} * {_fmt(mean)}; {workings}",
        [(w - lr * total if total is not None else None,
          "w - lr * summed gradient -- the unscaled "
          "sum makes the step accumulation-steps times "
          "too large"),
         (w + lr * mean,
          "gradient ascent -- the step is subtracted, "
          "not added"),
         (w - mean,
          "the learning rate dropped from the step")])


_CHECKS = (
    (_EFFECTIVE_RE, _check_effective),
    (_ACCUM_RE, _check_accumulated),
    (_SCALED_LOSS_RE, _check_scaled_loss),
    (_SCALE_FACTOR_RE, _check_scale_factor),
    (_OPT_STEPS_RE, _check_optimizer_steps),
    (_MICRO_STEPS_RE, _check_micro_steps),
    (_UPDATED_RE, _check_updated),
)


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            results.extend(check(
                sentence, match.group(1), claim, approx))
    return results


def extract_gradient_accumulation(content: str) -> list[dict]:
    """Stated gradient-accumulation claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step accumulation issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_gradient_accumulation(step.content)
        results.append({
            "step": step,
            "gradient_accumulation_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def gradient_accumulation(traces, *,
                      agent_name: str | None = None,
                      tag: str | None = None,
                      limit: int = 10) -> dict:
    """Audit output steps for wrong stated accumulation maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in GRADIENT_ACCUMULATION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "gradient_accumulation_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "gradient_accumulation_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["gradient_accumulation_claims_checked"] \
                    += checked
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
                "gradient_accumulation_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong clipping
                # maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["gradient_accumulation_claims_checked"]
        by_agent.append({**agent,
                         "gradient_accumulation_error_rate": (
                             round(agent["errors"] / checked, 3)
                             if checked else None)})
    by_agent.sort(key=lambda a: (
        a["gradient_accumulation_error_rate"] is None,
        -(a["gradient_accumulation_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_gradient_accumulation_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_gradient_accumulation_claims":
            steps_with_claims,
        "gradient_accumulation_claims_checked": claims_checked,
        "gradient_accumulation_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "gradient_accumulation_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated gradient-accumulation claims in "
            "output steps are recomputed from the "
            "micro-batch size, accumulation steps and "
            "world size stated with them: effective "
            "batch = micro * steps * world, accumulated "
            "gradient = mean of the micro-batch "
            "gradients (each micro loss scaled by "
            "1/steps), optimizer steps = dataset / "
            "effective batch -- so micro-batch 8 with "
            "4 accumulation steps is an effective batch "
            "of 32, not 12, and the summed gradient is "
            "steps times too large as a step. The judge "
            "checks that numbers appear in evidence, "
            "never accumulates, so wrong accumulation "
            "maths passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a "
            "worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
