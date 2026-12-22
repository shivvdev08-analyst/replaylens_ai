"""EMA audit: grounded, wrong exponential moving average.

The judge checks whether an answer's numbers appear in the
evidence. It never averages. So "EMA decay 0.999, the
effective window is about 10 steps" passes judging whenever
those numbers are grounded -- even though the window is
1 / (1 - 0.999) = 1000 steps: a decay that close to 1
remembers a thousand updates, not ten. The same gap covers
swapping the weights in the shadow update (decay belongs on
the OLD shadow, 1 - decay on the new parameter -- swapped,
the "average" just tracks the latest weights), quoting the
decay itself as the weight on the newest parameter, and
forgetting that a zero-initialised shadow needs bias
correction early in training.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence (only sentences in an EMA/shadow context):

- ``wrong_shadow_weight`` -- decay * previous shadow +
  (1 - decay) * current parameter. The swapped-weights
  form and the plain average are named.
- ``wrong_effective_window`` -- 1 / (1 - decay) steps.
  1 / decay and the mean age decay / (1 - decay) are
  named (the mean age is one step less than the window).
- ``wrong_newest_weight`` -- the newest parameter enters
  with weight 1 - decay, not decay.
- ``wrong_remaining_weight`` -- after t steps the initial
  shadow still carries weight decay ** t. (1 - decay) ** t
  and the linear 1 - t * (1 - decay) are named.
- ``wrong_half_life`` -- ln(0.5) / ln(decay) steps for a
  contribution to halve; the effective window (longer by
  a factor 1 / ln 2) is named.
- ``wrong_bias_corrected`` -- shadow / (1 - decay ** t)
  for a zero-initialised shadow; the uncorrected shadow
  and dividing by (1 - decay) are named.
- ``invalid_configuration`` -- a decay outside [0, 1)
  (decay 1 never updates, above 1 diverges) or a
  non-positive/non-integer step count.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score (``ema_error_rate``
is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed, for one parameter
component. Dynamic decay schedules (e.g. decay ramped up
early in training), spelled-out numbers and framework
defaults are not parsed.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _matches, _preview
from .models import StepType

EMA_KINDS = (
    "wrong_shadow_weight",
    "wrong_effective_window",
    "wrong_newest_weight",
    "wrong_remaining_weight",
    "wrong_half_life",
    "wrong_bias_corrected",
    "invalid_configuration")

_NUM = r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|=|:|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\bema\b|shadow|exponential\s+moving\s+average",
    re.IGNORECASE)


def _input_re(names, connector=r"(?:is|=|:)?"):
    return re.compile(
        rf"\b(?:{names})\s*{connector}\s*({_NUM})",
        re.IGNORECASE)


_DECAY_RE = re.compile(
    rf"(?<!weight )\b(?:ema\s+)?decay\s*"
    rf"(?:is|=|:)?\s*({_NUM})", re.IGNORECASE)
_PREV_SHADOW_RE = _input_re(
    r"(?:previous|old|prior|current)\s+"
    r"(?:shadow|ema)(?:\s+weight)?")
_SHADOW_INPUT_RE = _input_re(
    r"(?:shadow|ema)\s+weight")
_PARAM_RE = re.compile(
    rf"(?<!shadow )(?<!ema )(?<!updated )(?<!new )"
    rf"(?<!previous )(?<!old )"
    rf"\b(?:current\s+)?(?:parameter|weight)\s*"
    rf"(?:is|=|:)?\s*({_NUM})", re.IGNORECASE)
_STEPS_RE = re.compile(
    rf"\bafter\s+({_NUM})\s+(?:steps?|updates?)\b"
    rf"|\b({_NUM})\s+(?:steps?|updates?)\b",
    re.IGNORECASE)

_SHADOW_RE = re.compile(
    r"\b(?:updated|new)\s+(?:shadow|ema)(?:\s+weight)?"
    + _CONN + _APPROX + rf"({_NUM})"
    + r"|(?<!previous )(?<!old )(?<!current )"
    r"\b(?:shadow|ema)\s+weight" + _CONN + _APPROX
    + rf"({_NUM})", re.IGNORECASE)
_WINDOW_RE = re.compile(
    r"\b(?:effective\s+(?:window|horizon)|"
    r"averaging\s+window|window\s+length)" + _CONN
    + _APPROX + rf"({_NUM})", re.IGNORECASE)
_NEWEST_RE = re.compile(
    r"\bweight\s+on\s+(?:the\s+)?(?:newest|latest|"
    r"current|new)\s+(?:parameter|weight|value)"
    + _CONN + _APPROX + rf"({_NUM})(\s*%)?",
    re.IGNORECASE)
_REMAINING_RE = re.compile(
    r"\b(?:remaining\s+weight|weight\s+on\s+(?:the\s+)?"
    r"initial\s+(?:shadow|parameter|weight)|"
    r"initial\s+(?:shadow|weight)(?:'s)?\s+"
    r"(?:remaining\s+)?weight)" + _CONN + _APPROX
    + rf"({_NUM})(\s*%)?", re.IGNORECASE)
_HALF_LIFE_RE = re.compile(
    r"\bhalf[-\s]?life" + _CONN + _APPROX + rf"({_NUM})",
    re.IGNORECASE)
_BIAS_RE = re.compile(
    r"\bbias[-\s]?corrected\s+(?:ema|shadow)"
    r"(?:\s+weight)?" + _CONN + _APPROX + rf"({_NUM})",
    re.IGNORECASE)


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


def _verdict(kind, label, claimed_raw, claim, approx,
             expected, workings, traps, scale=1.0):
    claimed = float(claimed_raw) / scale
    match_raw = (f"{claimed:.3f}" if scale != 1.0
                 else claimed_raw)
    if _matches(match_raw, claimed, expected, approx):
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _named_trap(match_raw, claimed, expected,
                          approx, traps)
    return [_issue(kind, claim, detail)]


def _decay(sentence, claim):
    """(decay, error) -- decay may be None."""
    decay = _value(_DECAY_RE, sentence)
    if decay is None:
        return None, None
    if decay < 0 or decay >= 1:
        return None, _invalid(
            claim,
            f"EMA decay {_fmt(decay)} is outside [0, 1): "
            f"decay 1 never updates the shadow at all and "
            f"anything above 1 makes it diverge, so no "
            f"moving average exists for it")
    return decay, None


def _steps(sentence, claim):
    steps = _value(_STEPS_RE, sentence)
    if steps is None:
        return None, None
    if steps <= 0 or steps != int(steps):
        return None, _invalid(
            claim,
            f"Step count {_fmt(steps)} is not a positive "
            f"whole number: EMA updates come in whole "
            f"steps")
    return steps, None


def _check_shadow(sentence, claimed_raw, claim, approx):
    decay, bad = _decay(sentence, claim)
    if bad is not None:
        return bad
    prev = _value(_PREV_SHADOW_RE, sentence)
    param = _value(_PARAM_RE, sentence)
    if None in (decay, prev, param):
        return []
    expected = decay * prev + (1 - decay) * param
    return _verdict(
        "wrong_shadow_weight", "Updated shadow weight",
        claimed_raw, claim, approx, expected,
        f"decay * previous shadow + (1 - decay) * "
        f"parameter = {_fmt(decay)} * {_fmt(prev)} + "
        f"{_fmt(1 - decay)} * {_fmt(param)} -- decay "
        f"belongs on the OLD shadow, which is what makes "
        f"it an average over roughly "
        f"{_fmt(1 / (1 - decay))} steps instead of a "
        f"copy of the latest weights",
        [((1 - decay) * prev + decay * param,
          "(1 - decay) * shadow + decay * parameter, "
          "the weights swapped -- that tracks the "
          "latest parameter, it does not average"),
         ((prev + param) / 2,
          "the plain average of shadow and parameter -- "
          "the EMA weights are decay and 1 - decay, "
          "equal only when decay is 0.5"),
         (param,
          "the parameter itself -- the shadow only "
          "moves a (1 - decay) fraction of the way "
          "toward it each step")])


def _check_window(sentence, claimed_raw, claim, approx):
    decay, bad = _decay(sentence, claim)
    if bad is not None:
        return bad
    if decay is None:
        return []
    expected = 1 / (1 - decay)
    return _verdict(
        "wrong_effective_window", "Effective window",
        claimed_raw, claim, approx, expected,
        f"1 / (1 - decay) = 1 / {_fmt(1 - decay)} steps "
        f"-- each step keeps a decay fraction of the "
        f"past, so the average spans about that many "
        f"updates; decay 0.999 remembers ~1000 steps, "
        f"decay 0.99 only ~100",
        [(1 / decay if decay else None,
          "1 / decay -- the window is set by how much "
          "is FORGOTTEN each step, 1 - decay, not by "
          "the decay itself"),
         (decay / (1 - decay),
          "decay / (1 - decay), the mean AGE of the "
          "averaged parameters -- one step less than "
          "the effective window 1 / (1 - decay)"),
         (1 - decay,
          "1 - decay itself -- that is the weight on "
          "the newest parameter, and the window is "
          "its reciprocal")])


def _check_newest(sentence, claimed_raw, claim, approx,
                  percent=False):
    decay, bad = _decay(sentence, claim)
    if bad is not None:
        return bad
    if decay is None:
        return []
    return _verdict(
        "wrong_newest_weight", "Weight on the newest "
        "parameter", claimed_raw, claim, approx,
        1 - decay,
        f"the newest parameter enters with weight "
        f"1 - decay = {_fmt(1 - decay)} -- decay is the "
        f"weight kept on the old shadow, so a decay of "
        f"{_fmt(decay)} lets each new parameter move "
        f"the average by only that fraction",
        [(decay,
          "the decay itself -- decay weights the OLD "
          "shadow; the newest parameter gets the "
          "complement, 1 - decay")],
        scale=100.0 if percent else 1.0)


def _check_remaining(sentence, claimed_raw, claim, approx,
                     percent=False):
    decay, bad = _decay(sentence, claim)
    if bad is not None:
        return bad
    steps, bad = _steps(sentence, claim)
    if bad is not None:
        return bad
    if None in (decay, steps):
        return []
    expected = decay ** steps
    return _verdict(
        "wrong_remaining_weight", "Remaining weight of "
        "the initial shadow", claimed_raw, claim, approx,
        expected,
        f"decay ** steps = {_fmt(decay)} ** "
        f"{_fmt(steps)} -- every update multiplies the "
        f"initial shadow's share by decay once more, "
        f"so it fades geometrically, never reaching "
        f"exactly zero",
        [((1 - decay) ** steps,
          "(1 - decay) ** steps -- the share that "
          "survives each step is decay, not the "
          "fraction replaced"),
         (1 - steps * (1 - decay),
          "1 - steps * (1 - decay), linear fading -- "
          "the share is multiplied by decay each "
          "step, so it decays geometrically and "
          "cannot go negative")],
        scale=100.0 if percent else 1.0)


def _check_half_life(sentence, claimed_raw, claim, approx):
    decay, bad = _decay(sentence, claim)
    if bad is not None:
        return bad
    if decay is None:
        return []
    expected = (0.0 if decay == 0
                else math.log(0.5) / math.log(decay))
    return _verdict(
        "wrong_half_life", "Half-life", claimed_raw,
        claim, approx, expected,
        f"ln(0.5) / ln(decay) = ln(0.5) / "
        f"ln({_fmt(decay)}) steps -- a contribution's "
        f"weight is multiplied by decay each step, so "
        f"it halves after that many steps",
        [(1 / (1 - decay),
          "the effective window 1 / (1 - decay) -- "
          "the half-life is shorter by a factor of "
          "ln 2, about 0.69 of the window"),
         (decay / (1 - decay),
          "decay / (1 - decay), the mean age -- the "
          "half-life comes from solving decay ** t "
          "= 0.5")])


def _check_bias(sentence, claimed_raw, claim, approx):
    decay, bad = _decay(sentence, claim)
    if bad is not None:
        return bad
    steps, bad = _steps(sentence, claim)
    if bad is not None:
        return bad
    shadow = _value(_SHADOW_INPUT_RE, sentence)
    if None in (decay, steps, shadow):
        return []
    denom = 1 - decay ** steps
    if denom == 0:
        return []
    return _verdict(
        "wrong_bias_corrected", "Bias-corrected EMA",
        claimed_raw, claim, approx, shadow / denom,
        f"shadow / (1 - decay ** steps) = "
        f"{_fmt(shadow)} / (1 - {_fmt(decay)} ** "
        f"{_fmt(steps)}) -- a zero-initialised shadow "
        f"starts pulled toward zero, and dividing by "
        f"the weight accumulated so far undoes that "
        f"early-training bias",
        [(shadow,
          "the uncorrected shadow -- early in training "
          "it is still pulled toward its zero "
          "initialisation"),
         (shadow / (1 - decay) if decay != 1 else None,
          "shadow / (1 - decay) -- the correction "
          "divides by the weight accumulated after t "
          "steps, 1 - decay ** t, not by one step's "
          "share")])


_CHECKS = (
    (_SHADOW_RE, _check_shadow),
    (_WINDOW_RE, _check_window),
    (_NEWEST_RE, _check_newest),
    (_REMAINING_RE, _check_remaining),
    (_HALF_LIFE_RE, _check_half_life),
    (_BIAS_RE, _check_bias),
)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            groups = [g for g in match.groups()
                      if g is not None]
            if not groups:
                continue
            percent = groups[-1].strip() == "%"
            claimed = groups[-2] if percent else groups[0]
            if check in (_check_newest, _check_remaining):
                results.extend(check(
                    sentence, claimed, claim, approx,
                    percent=percent))
            else:
                results.extend(check(
                    sentence, claimed, claim, approx))
    return results


def extract_ema(content: str) -> list[dict]:
    """Stated EMA claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step EMA issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_ema(step.content)
        results.append({
            "step": step,
            "ema_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def ema(traces, *, agent_name: str | None = None,
        tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated EMA maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in EMA_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "ema_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["ema_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["ema_claims_checked"] += checked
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
                "ema_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong EMA maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["ema_claims_checked"]
        by_agent.append({**agent, "ema_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["ema_error_rate"] is None,
        -(a["ema_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_ema_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_ema_claims": steps_with_claims,
        "ema_claims_checked": claims_checked,
        "ema_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "ema_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated EMA claims in output steps are "
            "recomputed from the decay, previous shadow "
            "and parameter stated with them: shadow = "
            "decay * old shadow + (1 - decay) * "
            "parameter, effective window = 1 / (1 - "
            "decay), newest parameter weight = 1 - "
            "decay, remaining initial weight = decay "
            "** steps, half-life = ln(0.5) / ln(decay) "
            "-- so decay 0.999 averages about 1000 "
            "steps, not 10, and swapping the update "
            "weights tracks the latest parameter "
            "instead of averaging. The judge checks "
            "that numbers appear in evidence, never "
            "averages, so wrong EMA maths passes "
            "judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
