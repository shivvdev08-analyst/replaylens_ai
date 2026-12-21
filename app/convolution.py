"""Convolution audit: grounded numbers, wrong layer maths.

The judge checks whether an answer's numbers appear in the
evidence. It never applies the output-size formula. So with
input 32x32, kernel 3x3, stride 1 and padding 1, "the output
size is 30x30" passes judging whenever those numbers are
grounded -- even though floor((32 + 2*1 - 3) / 1) + 1 = 32:
padding 1 with a 3x3 kernel is exactly the "same" setting
that preserves size, and 30x30 is the answer with the padding
forgotten. Output sizes and parameter counts are the numbers
an AI answer quotes when sizing a CNN, and the classic
errors are forgetting the padding, forgetting the +1 (the
first kernel position), counting padding on one side only,
rounding up instead of down when the kernel does not tile
the input, and dropping the bias term (one per output
channel / output unit) from a parameter count.

This audit extracts stated claims from output steps and
recomputes them from the configuration stated in the same
sentence:

- ``wrong_output_size`` -- floor((W + 2P - K_eff) / S) + 1
  per dimension, K_eff = dilation*(K-1)+1; "same" padding
  gives ceil(W / S). Defaults follow PyTorch: stride 1
  (pooling: stride = kernel size), padding 0, dilation 1.
  When the claimed size is the no-padding size, the
  no-+1 size, the one-sided-padding size, the rounded-up
  size or the stride-ignored size, the detail says so.
- ``wrong_parameter_count`` -- convolution:
  (K*K*C_in + 1) * C_out; linear/fully-connected:
  (in + 1) * out; the +1 is the bias, dropped only when
  the sentence says "without bias" / "no bias". Quoting
  the no-bias count, one bias in total, or a count that
  forgets the input channels / kernel area is named.
- ``invalid_configuration`` -- stride or kernel of 0, or
  an effective kernel larger than the padded input, so
  the layer cannot run at all.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``convolution_error_rate`` is null then).

Honest scope: only explicit forms stating the input size,
kernel size and claimed output size (or the channel/feature
counts, kernel and claimed parameter count) in one sentence
are recomputed. Transposed convolution, grouped/depthwise
parameter counts, receptive fields, FLOPs and spelled-out
numbers are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .models import StepType

CONVOLUTION_KINDS = (
    "wrong_output_size", "wrong_parameter_count",
    "invalid_configuration")

_DIM = r"(\d+)\s*[x×]\s*(\d+)"
_INPUT_RE = re.compile(
    rf"\binput(?:\s+size)?\s*(?:is|=|:)?\s*{_DIM}"
    rf"|\b{_DIM}\s+input\b", re.IGNORECASE)
_KERNEL_RE = re.compile(
    rf"\b(?:kernel|filter|pool(?:ing)?(?:\s+window|\s+size)?)"
    rf"\s*(?:size\s*)?(?:is|=|:)?\s*{_DIM}"
    rf"|\b{_DIM}\s+(?:kernel|filter)\b"
    r"|\b(?:kernel|filter)\s*(?:size\s*)?(?:is|=|:)?\s*(\d+)\b",
    re.IGNORECASE)
_OUTPUT_RE = re.compile(
    rf"\boutput(?:\s+size|\s+shape|\s+dimensions?)?\s*"
    rf"(?:is|=|:|will be|becomes?)?\s*{_DIM}",
    re.IGNORECASE)
_STRIDE_RE = re.compile(
    r"\bstride\s*(?:is|=|:)?\s*(\d+)", re.IGNORECASE)
_PADDING_RE = re.compile(
    r"\bpadding\s*(?:is|=|:)?\s*(\d+)", re.IGNORECASE)
_SAME_PADDING_RE = re.compile(
    r"\bsame\s+padding\b|\bpadding\s*(?:is|=|:)?\s*['\"]?same",
    re.IGNORECASE)
_DILATION_RE = re.compile(
    r"\bdilation\s*(?:is|=|:)?\s*(\d+)", re.IGNORECASE)
_PARAMS_RE = re.compile(
    r"(?:parameter\s+count|parameters?)\s*"
    r"(?:is|=|:)?\s*([\d,]+)"
    r"|([\d,]+)\s+(?:trainable\s+)?parameters?\b",
    re.IGNORECASE)
_IN_CH_RE = re.compile(
    r"\bin_?channels?\s*(?:is|=|:)?\s*(\d+)"
    r"|(\d+)\s+input\s+channels?\b", re.IGNORECASE)
_OUT_CH_RE = re.compile(
    r"\bout_?channels?\s*(?:is|=|:)?\s*(\d+)"
    r"|(\d+)\s+(?:output\s+channels?|filters?)\b",
    re.IGNORECASE)
_IN_FEAT_RE = re.compile(
    r"\bin_?features?\s*(?:is|=|:)?\s*(\d+)"
    r"|(\d+)\s+(?:input\s+(?:features?|units?|neurons?)|inputs?)\b",
    re.IGNORECASE)
_OUT_FEAT_RE = re.compile(
    r"\bout_?features?\s*(?:is|=|:)?\s*(\d+)"
    r"|(\d+)\s+(?:output\s+(?:features?|units?|neurons?)|outputs?)\b",
    re.IGNORECASE)
_NO_BIAS_RE = re.compile(
    r"\b(?:without|no)\s+bias\b|\bbias\s*=\s*false\b",
    re.IGNORECASE)


def _first_int(match) -> int | None:
    if not match:
        return None
    for group in match.groups():
        if group is not None:
            return int(group)
    return None


def _dims(match):
    if not match:
        return None
    values = [int(g) for g in match.groups()
              if g is not None]
    if len(values) >= 2:
        return values[0], values[1]
    if len(values) == 1:
        return values[0], values[0]
    return None


def _out_dim(size, kernel, stride, padding, dilation):
    effective = dilation * (kernel - 1) + 1
    return (size + 2 * padding - effective) // stride + 1


def _output_claim(sentence, claim):
    input_dims = _dims(_INPUT_RE.search(sentence))
    kernel_dims = _dims(_KERNEL_RE.search(sentence))
    output_match = _OUTPUT_RE.search(sentence)
    if not input_dims or not kernel_dims or not output_match:
        return []
    claimed = _dims(output_match)
    pooling = bool(re.search(r"\bpool", sentence,
                             re.IGNORECASE))
    stride = _first_int(_STRIDE_RE.search(sentence))
    if stride is None:
        stride = kernel_dims[0] if pooling else 1
    padding = _first_int(_PADDING_RE.search(sentence)) or 0
    same = bool(_SAME_PADDING_RE.search(sentence))
    dilation = _first_int(_DILATION_RE.search(sentence)) or 1

    if stride == 0 or 0 in kernel_dims:
        return [{
            "kind": "invalid_configuration", "claim": claim,
            "detail": "Stride and kernel size must be at "
                      "least 1; a stride or kernel of 0 "
                      "cannot run"}]
    if same:
        expected = tuple(
            math.ceil(size / stride) for size in input_dims)
    else:
        expected = tuple(
            _out_dim(size, kernel, stride, padding, dilation)
            for size, kernel in zip(input_dims, kernel_dims))
    if any(v <= 0 for v in expected):
        return [{
            "kind": "invalid_configuration", "claim": claim,
            "detail": f"Kernel {kernel_dims[0]}x"
                      f"{kernel_dims[1]} with padding "
                      f"{padding} does not fit input "
                      f"{input_dims[0]}x{input_dims[1]}: "
                      f"the output size would not be "
                      f"positive, so this layer cannot run"}]
    if claimed == expected:
        return [{"kind": None, "claim": claim}]

    if same:
        formula = (f"ceil({input_dims[0]}/{stride}) x "
                   f"ceil({input_dims[1]}/{stride})")
    else:
        formula = " x ".join(
            f"floor(({size} + 2*{padding} - {kernel})"
            f" / {stride}) + 1"
            for size, kernel in zip(input_dims, kernel_dims))
    detail = (
        f"Output size is {expected[0]}x{expected[1]}, not "
        f"{claimed[0]}x{claimed[1]} ({formula}; output = "
        f"floor((W + 2P - K) / S) + 1 per dimension)")

    def variant(pad, plus_one, ceil, use_stride):
        dims = []
        for size, kernel in zip(input_dims, kernel_dims):
            effective = dilation * (kernel - 1) + 1
            numerator = size + 2 * pad - effective
            step = stride if use_stride else 1
            value = (math.ceil(numerator / step)
                     if ceil else numerator // step)
            dims.append(value + (1 if plus_one else 0))
        return tuple(dims)

    traps = []
    if padding:
        traps.append((
            variant(0, True, False, True),
            "the size with the padding forgotten -- padding "
            "is added on both sides, hence 2P"))
        traps.append((
            tuple((size + padding
                   - (dilation * (kernel - 1) + 1))
                  // stride + 1
                  for size, kernel
                  in zip(input_dims, kernel_dims)),
            "the size with padding counted on one side "
            "only -- the formula uses 2P"))
    traps.append((
        variant(padding, False, False, True),
        "the size without the +1 -- the +1 is the first "
        "kernel position"))
    traps.append((
        variant(padding, True, True, True),
        "the size rounded up -- positions where the "
        "kernel would hang off the edge are dropped, so "
        "the division floors"))
    if stride != 1:
        traps.append((
            variant(padding, True, False, False),
            "the size with the stride ignored"))
    for dims, description in traps:
        if claimed == dims and dims != expected:
            detail += f" -- the claimed size is {description}"
            break
    return [{"kind": "wrong_output_size", "claim": claim,
             "detail": detail}]


def _parameter_claim(sentence, claim):
    match = _PARAMS_RE.search(sentence)
    if not match:
        return []
    claimed = int((match.group(1) or match.group(2))
                  .replace(",", ""))
    bias = not _NO_BIAS_RE.search(sentence)
    lowered = sentence.lower()

    if "conv" in lowered:
        in_ch = _first_int(_IN_CH_RE.search(sentence))
        out_ch = _first_int(_OUT_CH_RE.search(sentence))
        kernel_dims = _dims(_KERNEL_RE.search(sentence))
        if in_ch is None or out_ch is None \
                or kernel_dims is None:
            return []
        kh, kw = kernel_dims
        weights = kh * kw * in_ch * out_ch
        expected = weights + (out_ch if bias else 0)
        formula = (f"({kh}*{kw}*{in_ch}"
                   f"{' + 1' if bias else ''}) * {out_ch}")
        traps = [
            (weights,
             "the count without bias -- there is one bias "
             "per output channel"),
            (weights + 1,
             "the count with a single bias in total -- "
             "each output channel has its own bias"),
            ((kh * kw + 1) * out_ch,
             "the count forgetting the input channels -- "
             "every filter spans all input channels"),
            ((in_ch + 1) * out_ch,
             "the count forgetting the kernel area"),
        ]
        label = "Convolution parameter count"
    elif re.search(r"\b(?:linear|fully[-\s]connected|"
                   r"dense)\b", lowered):
        in_feat = _first_int(_IN_FEAT_RE.search(sentence))
        out_feat = _first_int(_OUT_FEAT_RE.search(sentence))
        if in_feat is None or out_feat is None:
            return []
        weights = in_feat * out_feat
        expected = weights + (out_feat if bias else 0)
        formula = (f"({in_feat}{' + 1' if bias else ''})"
                   f" * {out_feat}")
        traps = [
            (weights,
             "the count without bias -- there is one bias "
             "per output unit"),
            (weights + 1,
             "the count with a single bias in total -- "
             "each output unit has its own bias"),
            (in_feat + out_feat,
             "the inputs plus the outputs -- every output "
             "connects to every input, so they multiply"),
        ]
        label = "Linear layer parameter count"
    else:
        return []

    if claimed == expected:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({formula})")
    for value, description in traps:
        if claimed == value and value != expected:
            detail += f" -- the claimed count is {description}"
            break
    return [{"kind": "wrong_parameter_count",
             "claim": claim, "detail": detail}]


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    return (_output_claim(sentence, claim)
            + _parameter_claim(sentence, claim))


def extract_convolution(content: str) -> list[dict]:
    """Stated convolution/layer claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step convolution issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_convolution(step.content)
        results.append({
            "step": step,
            "convolution_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def convolution(traces, *, agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong stated layer maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in CONVOLUTION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "convolution_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["convolution_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result[
                    "convolution_claims_checked"]
                agent["convolution_claims_checked"] += result[
                    "convolution_claims_checked"]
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
                "convolution_claims_checked": result[
                    "convolution_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong layer maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["convolution_claims_checked"]
        by_agent.append({**agent, "convolution_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["convolution_error_rate"] is None,
        -(a["convolution_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_convolution_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_convolution_claims": steps_with_claims,
        "convolution_claims_checked": claims_checked,
        "convolution_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "convolution_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated convolution/pooling output sizes and "
            "conv/linear parameter counts in output steps "
            "are recomputed from the configuration stated "
            "with them: output = floor((W + 2P - K) / S) + 1 "
            "per dimension, so input 32x32 with kernel 3x3, "
            "stride 1, padding 1 gives 32x32, not 30x30 "
            "(that forgets the padding). Parameter counts "
            "include one bias per output channel/unit "
            "unless the claim says without bias. The judge "
            "checks that numbers appear in evidence, never "
            "applies the formula, so wrong layer maths "
            "passes judging whenever its numbers are "
            "grounded -- judge_passed=true on a worst step "
            "is exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero -- "
            "when none was stated."),
    }
