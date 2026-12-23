"""FLOPs/MFU audit: grounded, wrong training-compute maths.

The judge checks whether an answer's numbers appear in the
evidence. It never multiplies 6 * N * D. So "a 7 billion
parameter model trained on 140 billion tokens needs
training compute of 1.96e21 FLOPs" passes judging whenever
1.96e21 is grounded -- even though 1.96e21 is 2 * N * D,
the forward pass alone. Training pays for the forward pass
plus roughly twice as much again for the backward pass, so
the standard estimate is 6 * N * D = 5.88e21 FLOPs for
those values, not 2 * N * D and not N * D. The same gap
covers quoting 6 * N as the inference cost per token
(inference is the forward pass only, about 2 * N), an MFU
that forgets how many GPUs the achieved throughput was
spread over, and a training time that assumes the hardware
runs at peak FLOPS instead of at the stated MFU.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence
(only sentences in a FLOPs/MFU context):

- ``wrong_training_flops`` -- 6 * N * D for N parameters
  and D training tokens. The forward-only 2 * N * D, the
  bare N * D, and 6 * N (tokens forgotten) are named.
- ``wrong_flops_per_token`` -- about 6 * N per token in
  training, about 2 * N per token for inference/forward.
  Each mode's factor quoted for the other is named.
- ``wrong_mfu`` -- achieved FLOPS / (peak FLOPS per GPU *
  GPUs), or 6 * N * D / (training time * peak * GPUs).
  Forgetting the GPU count and inverting the ratio are
  named.
- ``wrong_training_time`` -- 6 * N * D / (MFU * peak per
  GPU * GPUs). Assuming peak throughput (MFU forgotten),
  forgetting the GPU count, and the forward-only 2 * N * D
  estimate are named.
- ``invalid_configuration`` -- an MFU outside 0..1 (40
  stated without a percent sign is the classic case), a
  non-positive parameter/token/GPU/peak/time value, or a
  non-integer GPU count.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``flops_error_rate`` is null then).

Honest scope: 6 * N * D and 2 * N are the standard
first-order estimates for a dense transformer, not exact
counts -- attention's sequence-length term, embeddings,
activation recomputation, sparsity/MoE active-vs-total
parameters, and communication overhead are not modelled,
so a claim derived from a more detailed count can differ
legitimately; "about" widens tolerance to 5%. Peak FLOPS
is read as per-GPU (GPU count defaults to 1 when unstated)
and achieved FLOPS as the total across GPUs unless stated
per GPU. Only explicit forms naming the claim and its
inputs in one sentence are recomputed; spelled-out numbers
are not parsed.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _preview
from .models import StepType

FLOPS_KINDS = (
    "wrong_training_flops",
    "wrong_flops_per_token",
    "wrong_mfu",
    "wrong_training_time",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|of|equals?)?\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:flops|mfu|model\s+flops\s+utili[sz]ation|"
    r"training\s+compute)\b",
    re.IGNORECASE)
_SCALE = (r"(?:\s*-?\s*(thousand|million|billion|trillion)"
          r"|\s*([kmbt])(?=[-\s]))?")
_UNIT = (r"(zettaflops|exaflops|petaflops|teraflops|"
         r"gigaflops|zflops|eflops|pflops|tflops|gflops|"
         r"mflops|flops)")
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9,
           "trillion": 1e12, "k": 1e3, "m": 1e6,
           "b": 1e9, "t": 1e12}
_UNITS = {"flops": 1.0, "mflops": 1e6, "gflops": 1e9,
          "gigaflops": 1e9, "tflops": 1e12,
          "teraflops": 1e12, "pflops": 1e15,
          "petaflops": 1e15, "eflops": 1e18,
          "exaflops": 1e18, "zflops": 1e21,
          "zettaflops": 1e21}

_TRAINING_FLOPS_RE = re.compile(
    r"\b(?:(?:total\s+)?training\s+(?:compute|flops)|"
    r"compute\s+(?:budget|required|needed)|"
    r"flops\s+to\s+train)"
    + _CONN + _APPROX
    + rf"({_NUM}){_SCALE}\s*{_UNIT}?\b",
    re.IGNORECASE)
_PER_TOKEN_RE = re.compile(
    r"\b(training|inference|forward(?:\s+pass)?)\s+"
    r"flops\s+per\s+token"
    + _CONN + _APPROX
    + rf"({_NUM}){_SCALE}\s*{_UNIT}?\b"
    + r"|\bper[-\s]token\s+(training|inference)\s+flops"
    + _CONN + _APPROX
    + rf"({_NUM}){_SCALE}\s*{_UNIT}?\b",
    re.IGNORECASE)
_MFU_RE = re.compile(
    r"\b(?:mfu|model\s+flops\s+utili[sz]ation)"
    + _CONN + _APPROX + rf"({_NUM})\s*(%)?",
    re.IGNORECASE)
_TIME_RE = re.compile(
    r"\b(?:training\s+time|time\s+to\s+train|"
    r"training\s+takes|trained\s+for)"
    + _CONN + _APPROX
    + rf"({_NUM})\s*(days?|hours?|hrs?|weeks?)\b",
    re.IGNORECASE)

_PARAMS_RES = (
    re.compile(rf"(?<![\w.])({_NUM}){_SCALE}[-\s]+"
               r"parameters?\b", re.IGNORECASE),
    re.compile(rf"\bparameters?\s*(?:count\s*)?"
               rf"(?:is|=|:|of)?\s*({_NUM}){_SCALE}\b",
               re.IGNORECASE),
    re.compile(rf"\bN\s*=\s*({_NUM}){_SCALE}\b"),
)
_TOKENS_RES = (
    re.compile(rf"(?<![\w.])({_NUM}){_SCALE}\s+"
               r"(?:training\s+)?tokens?\b"
               r"(?!\s*(?:per|/))", re.IGNORECASE),
    re.compile(rf"\b(?:training\s+)?tokens?\s*"
               rf"(?:is|=|:|of)\s*({_NUM}){_SCALE}\b",
               re.IGNORECASE),
    re.compile(rf"\bD\s*=\s*({_NUM}){_SCALE}\b"),
)
_GPUS_RE = re.compile(rf"(?<![\w.])({_NUM})\s*(?:x\s*)?gpus?\b",
                      re.IGNORECASE)
_PEAK_RES = (
    re.compile(rf"\bpeak\s*(?:flops\s*)?"
               rf"(?:of|is|=|:)?\s*({_NUM})\s*{_UNIT}\b",
               re.IGNORECASE),
    re.compile(rf"(?<![\w.])({_NUM})\s*{_UNIT}\s+peak\b",
               re.IGNORECASE),
)
_ACHIEVED_RE = re.compile(
    rf"\bachieved\s*(?:throughput\s*)?(?:of|is|=|:)?\s*"
    rf"({_NUM})\s*{_UNIT}\b(\s+per\s+gpu)?",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _scaled(raw, word, letter):
    scale = _SCALES.get((word or letter or "").lower(), 1.0)
    return _num(raw) * scale, scale


def _fmt_flops(value):
    if abs(value) >= 1e15 or (0 < abs(value) < 1e-3):
        return f"{value:.6g}"
    return _fmt(value)


def _tolerance(claimed_raw, factor, expected, approx):
    if approx:
        return max(abs(expected) * 0.05, 0.01) + 1e-9
    raw = claimed_raw.replace(",", "")
    mantissa, _, exponent = raw.lower().partition("e")
    places = (len(mantissa.split(".", 1)[1])
              if "." in mantissa else 0)
    power = (int(exponent) if exponent else 0) - places
    return 0.5 * 10 ** power * factor + 1e-9


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    for field, patterns in (("params", _PARAMS_RES),
                            ("tokens", _TOKENS_RES)):
        for pattern in patterns:
            match = pattern.search(sentence)
            if match:
                values[field], _ = _scaled(
                    match.group(1), match.group(2),
                    match.group(3))
                break
    match = _GPUS_RE.search(sentence)
    if match:
        values["gpus"] = _num(match.group(1))
    for pattern in _PEAK_RES:
        match = pattern.search(sentence)
        if match:
            values["peak"] = _num(match.group(1)) * _UNITS[
                match.group(2).lower()]
            break
    match = _ACHIEVED_RE.search(sentence)
    if match:
        achieved = _num(match.group(1)) * _UNITS[
            match.group(2).lower()]
        values["achieved_per_gpu"] = bool(match.group(3))
        values["achieved"] = achieved
    match = _MFU_RE.search(sentence)
    if match:
        raw = _num(match.group(1))
        values["mfu"] = raw / 100.0 if match.group(2) else raw
        values["mfu_percent"] = bool(match.group(2))
    match = _TIME_RE.search(sentence)
    if match:
        seconds = {"week": 604800.0, "day": 86400.0,
                   "hour": 3600.0, "hr": 3600.0}[
            match.group(2).lower().rstrip("s")]
        values["time_seconds"] = _num(match.group(1)) * seconds

    for field, label in (("params", "Parameter count"),
                         ("tokens", "Token count"),
                         ("peak", "Peak FLOPS"),
                         ("achieved", "Achieved FLOPS"),
                         ("time_seconds", "Training time")):
        value = values.get(field)
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{label} of {_fmt_flops(value)} is not "
                f"positive: no such training run exists")]
    gpus = values.get("gpus")
    if gpus is not None and (gpus <= 0
                             or gpus != int(gpus)):
        return None, [_issue(
            "invalid_configuration", claim,
            f"GPU count of {_fmt(gpus)} is not a positive "
            f"whole number: hardware comes in whole GPUs")]
    mfu = values.get("mfu")
    if mfu is not None and not 0.0 < mfu <= 1.0:
        if not values.get("mfu_percent") and mfu > 1.0:
            detail = (f"MFU of {_fmt(mfu)} is outside "
                      f"0..1: it is a fraction of peak, so "
                      f"40% must be stated as 0.4 or with a "
                      f"percent sign")
        else:
            detail = (f"MFU of {_fmt(mfu)} is outside "
                      f"0..1: achieved throughput cannot "
                      f"exceed peak FLOPS")
        return None, [_issue(
            "invalid_configuration", claim, detail)]
    return values, None


def _verdict(kind, label, claimed_raw, factor, claim, approx,
             expected, workings, traps, fmt=_fmt_flops):
    claimed = _num(claimed_raw) * factor
    tolerance = _tolerance(claimed_raw, factor, expected,
                           approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {fmt(expected)}, not "
              f"{fmt(claimed)} ({workings})")
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    if best is not None:
        detail += f" -- the claimed value is {best[1]}"
    return [_issue(kind, claim, detail)]


def _claim_factor(groups, offset=0):
    """(raw, factor) for NUM+scale+unit groups at offset."""
    raw = groups[offset]
    _, scale = _scaled(raw, groups[offset + 1],
                       groups[offset + 2])
    unit = groups[offset + 3]
    return raw, scale * (_UNITS[unit.lower()] if unit else 1.0)


def _check_training_flops(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "params" not in values or "tokens" not in values:
        return []
    n, d = values["params"], values["tokens"]
    raw, factor = _claim_factor(groups)
    traps = [
        (2 * n * d,
         "2 * N * D, the forward pass alone -- training "
         "also pays for the backward pass, roughly twice "
         "the forward cost again, hence 6 * N * D"),
        (n * d,
         "N * D with no per-parameter factor at all -- "
         "each parameter costs about 6 FLOPs per token "
         "in training, not 1"),
        (6 * n,
         "6 * N, the per-token cost with the token count "
         "forgotten -- total compute multiplies by every "
         "training token"),
    ]
    return _verdict(
        "wrong_training_flops", "Training compute (FLOPs)",
        raw, factor, claim, approx, 6 * n * d,
        f"6 * N * D = 6 * {_fmt_flops(n)} * "
        f"{_fmt_flops(d)}", traps)


def _check_per_token(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "params" not in values:
        return []
    # Two alternatives: mode first, or after "per-token".
    if groups[0] is not None:
        mode, offset = groups[0], 1
    else:
        mode, offset = groups[5], 6
    training = mode.lower().startswith("training")
    n = values["params"]
    raw, factor = _claim_factor(groups, offset)
    if training:
        expected, other = 6 * n, 2 * n
        traps = [
            (other,
             "2 * N, the forward-pass (inference) cost -- "
             "training adds the backward pass, roughly "
             "twice the forward cost again"),
            (n,
             "N itself -- each parameter costs about 6 "
             "FLOPs per training token, not 1"),
        ]
        workings = f"6 * N = 6 * {_fmt_flops(n)}"
        label = "Training FLOPs per token"
    else:
        expected, other = 2 * n, 6 * n
        traps = [
            (other,
             "6 * N, the training cost -- inference is "
             "the forward pass only, about 2 * N, with "
             "no backward pass to pay for"),
            (n,
             "N itself -- each parameter costs about 2 "
             "FLOPs per inference token (a multiply and "
             "an add), not 1"),
        ]
        workings = f"2 * N = 2 * {_fmt_flops(n)}"
        label = "Inference FLOPs per token"
    return _verdict(
        "wrong_flops_per_token", label, raw, factor, claim,
        approx, expected, workings, traps)


def _check_mfu(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "peak" not in values:
        return []
    gpus = values.get("gpus", 1.0)
    peak_total = values["peak"] * gpus
    percent = groups[1] == "%"
    scale = 100.0 if percent else 1.0
    if "achieved" in values:
        achieved = values["achieved"] * (
            gpus if values.get("achieved_per_gpu") else 1.0)
        expected = achieved / peak_total * scale
        traps = [
            (achieved / values["peak"] * scale
             if gpus != 1 else None,
             "achieved divided by one GPU's peak, the GPU "
             f"count forgotten -- the achieved throughput "
             f"was spread over {_fmt(gpus)} GPUs, so the "
             f"denominator is peak * {_fmt(gpus)}"),
            (peak_total / achieved * scale
             if achieved else None,
             "peak divided by achieved, the ratio inverted "
             "-- MFU is the share of peak actually reached, "
             "so it cannot exceed 1"),
        ]
        workings = (f"achieved / (peak per GPU * GPUs) = "
                    f"{_fmt_flops(achieved)} / "
                    f"({_fmt_flops(values['peak'])} * "
                    f"{_fmt(gpus)})")
    elif all(k in values
             for k in ("params", "tokens", "time_seconds")):
        flops = 6 * values["params"] * values["tokens"]
        achieved = flops / values["time_seconds"]
        expected = achieved / peak_total * scale
        traps = [
            (achieved / values["peak"] * scale
             if gpus != 1 else None,
             "the GPU count forgotten -- the training "
             f"compute was spread over {_fmt(gpus)} GPUs, "
             f"so the denominator is peak * {_fmt(gpus)}"),
            (expected / 3,
             "the forward-only 2 * N * D compute -- "
             "training compute is 6 * N * D, so the "
             "achieved throughput is three times higher"),
        ]
        workings = (f"6 * N * D / (time * peak per GPU * "
                    f"GPUs) = {_fmt_flops(flops)} / "
                    f"({_fmt_flops(values['time_seconds'])} "
                    f"* {_fmt_flops(values['peak'])} * "
                    f"{_fmt(gpus)})")
    else:
        return []
    return _verdict(
        "wrong_mfu",
        "MFU (percent)" if percent else "MFU",
        groups[0], 1.0, claim, approx, expected, workings,
        traps, fmt=_fmt)


def _check_training_time(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not all(k in values for k in
               ("params", "tokens", "mfu", "peak")):
        return []
    # The stated time is the claim, not an input here; the
    # MFU/peak/GPU inputs come from the same sentence.
    gpus = values.get("gpus", 1.0)
    flops = 6 * values["params"] * values["tokens"]
    unit = groups[1].lower().rstrip("s")
    per_unit = {"week": 604800.0, "day": 86400.0,
                "hour": 3600.0, "hr": 3600.0}[unit]
    expected = flops / (values["mfu"] * values["peak"]
                        * gpus) / per_unit
    traps = [
        (expected * values["mfu"],
         "the time at peak FLOPS, MFU forgotten -- the "
         "hardware sustains only the stated fraction of "
         "peak, so training takes 1/MFU times longer"),
        (expected * gpus if gpus != 1 else None,
         "the single-GPU time, the GPU count forgotten "
         f"-- {_fmt(gpus)} GPUs share the compute, so "
         f"the wall-clock time divides by {_fmt(gpus)}"),
        (expected / 3,
         "the forward-only 2 * N * D estimate -- "
         "training compute is 6 * N * D, three times "
         "the inference cost"),
    ]
    return _verdict(
        "wrong_training_time",
        f"Training time ({unit}s)", groups[0], 1.0, claim,
        approx, expected,
        f"6 * N * D / (MFU * peak per GPU * GPUs) = "
        f"{_fmt_flops(flops)} / ({_fmt(values['mfu'])} * "
        f"{_fmt_flops(values['peak'])} * {_fmt(gpus)}) "
        f"seconds", traps, fmt=_fmt)


_CHECKS = (
    (_PER_TOKEN_RE, _check_per_token),
    (_TRAINING_FLOPS_RE, _check_training_flops),
    (_MFU_RE, _check_mfu),
    (_TIME_RE, _check_training_time),
)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    claimed_spans = []
    # MFU and training time can each be the other's input:
    # "at MFU 0.4 ... training time of 1.7 days" claims the
    # time, "... training time of 1.7 days ... MFU of 0.4"
    # claims the MFU. When both are stated, the later one
    # is the claim and the earlier one an input.
    mfu_match = _MFU_RE.search(sentence)
    time_match = _TIME_RE.search(sentence)
    skip = None
    if mfu_match and time_match:
        skip = (_MFU_RE if mfu_match.start()
                < time_match.start() else _TIME_RE)
    for pattern, check in _CHECKS:
        if pattern is skip:
            continue
        for match in pattern.finditer(sentence):
            if any(match.start() < end
                   and start < match.end()
                   for start, end in claimed_spans):
                continue
            claimed_spans.append(match.span())
            results.extend(check(
                sentence, match.groups(), claim, approx))
    return results


def extract_flops(content: str) -> list[dict]:
    """Stated FLOPs/MFU claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step FLOPs/MFU issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_flops(step.content)
        results.append({
            "step": step,
            "flops_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def flops(traces, *,
          agent_name: str | None = None,
          tag: str | None = None,
          limit: int = 10) -> dict:
    """Audit output steps for wrong FLOPs/MFU maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in FLOPS_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "flops_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["flops_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["flops_claims_checked"] += checked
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
                "flops_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong compute maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["flops_claims_checked"]
        by_agent.append({
            **agent, "flops_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["flops_error_rate"] is None,
        -(a["flops_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_flops_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_flops_claims": steps_with_claims,
        "flops_claims_checked": claims_checked,
        "flops_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "flops_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated FLOPs/MFU claims in output steps are "
            "recomputed from the parameters, tokens, peak "
            "FLOPS and GPU count stated with them: "
            "training compute = 6 * N * D, so a 7 billion "
            "parameter model on 140 billion tokens needs "
            "5.88e21 FLOPs, not 2 * N * D = 1.96e21 (the "
            "forward pass alone). Inference costs about "
            "2 * N FLOPs per token against 6 * N in "
            "training, MFU = achieved / (peak per GPU * "
            "GPUs), and training time = 6 * N * D / (MFU "
            "* peak per GPU * GPUs) -- assuming peak "
            "throughput understates it by 1/MFU. The "
            "judge checks that numbers appear in evidence, "
            "never multiplies 6 * N * D, so wrong compute "
            "maths passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero -- "
            "when none was stated."),
    }
