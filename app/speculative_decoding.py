"""Speculative-decoding audit: grounded, wrong serving maths.

The judge checks whether an answer's numbers appear in the
evidence. It never runs the geometric series. So "with
speculative decoding, a draft length of 5 and an acceptance
rate of 0.8, the expected tokens per step is 4.0" passes
judging whenever 4.0 is grounded -- even though 4 is just
gamma * alpha, the linear guess. A step yields the accepted
draft tokens plus one bonus token from the target model,
and the first rejection ends the run, so the expectation is
(1 - alpha^(gamma+1)) / (1 - alpha) = 3.69 for those
values, not 4, not gamma + 1 = 6 (that assumes every draft
token is accepted), and not 1 / (1 - alpha) = 5 (that is
the infinite-draft limit). The same gap covers quoting the
expected *accepted* draft tokens as the tokens per step
(the bonus token forgotten), the all-accepted probability
as alpha instead of alpha^gamma, and a speedup that
ignores the time spent drafting.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence
(only sentences in a speculative-decoding context):

- ``wrong_expected_tokens`` -- (1 - alpha^(gamma+1)) /
  (1 - alpha), or gamma + 1 when alpha = 1. The linear
  gamma * alpha guess, gamma + 1, the infinite-draft limit
  1 / (1 - alpha), and the accepted-only count (bonus token
  forgotten) are named.
- ``wrong_accepted_tokens`` -- expected accepted draft
  tokens, expected tokens per step minus the bonus token.
  The full tokens-per-step value and gamma * alpha are
  named.
- ``wrong_all_accepted_probability`` -- alpha^gamma, as a
  fraction or a percent. Alpha itself (one token's chance,
  not all of them) and the at-least-one-rejection chance
  are named.
- ``wrong_speedup`` -- expected tokens * target time /
  (gamma * draft time + target time), against generating
  one token per target pass. The expected-token count alone
  (drafting time ignored) and gamma + 1 are named.
- ``wrong_throughput`` -- expected tokens per cycle time,
  in tokens per second. The baseline target-only rate and
  the speedup quoted as a rate are named.
- ``invalid_configuration`` -- an acceptance rate outside
  0..1 (80 stated without a percent sign is the classic
  case), a non-positive or non-integer draft length, or a
  non-positive draft/target time.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``speculative_decoding_error_rate`` is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed, under the standard
model of one constant per-token acceptance probability
alpha and independent accept/reject outcomes. Position-
dependent acceptance, tree drafting, draft/target batching
effects, verification cost growing with gamma, and
spelled-out numbers are not parsed. The speedup model
charges one target pass per cycle however many tokens are
verified, which is the usual first-order approximation,
not a measured latency.
"""
from __future__ import annotations

import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

SPECULATIVE_DECODING_KINDS = (
    "wrong_expected_tokens",
    "wrong_accepted_tokens",
    "wrong_all_accepted_probability",
    "wrong_speedup",
    "wrong_throughput",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|of|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:speculative[-\s]decoding|draft\s+model|"
    r"draft\s+tokens?|acceptance\s+rate)\b",
    re.IGNORECASE)

_EXPECTED_RE = re.compile(
    r"\bexpected\s+(?:number\s+of\s+)?tokens?\s+"
    r"(?:generated\s+)?per\s+(?:step|verification|round|cycle)"
    + _CONN + _APPROX + rf"({_NUM})\b"
    + r"|\btokens?\s+per\s+(?:step|verification|round|cycle)"
    + _CONN + _APPROX + rf"({_NUM})\b",
    re.IGNORECASE)
_ACCEPTED_RE = re.compile(
    r"\bexpected\s+(?:number\s+of\s+)?accepted\s+"
    r"(?:draft\s+)?tokens?" + _CONN + _APPROX + rf"({_NUM})\b"
    + r"|\baccepted\s+(?:draft\s+)?tokens?\s+per\s+"
    r"(?:step|round|cycle)" + _CONN + _APPROX + rf"({_NUM})\b",
    re.IGNORECASE)
_ALL_ACCEPTED_RE = re.compile(
    r"\b(?:probability|chance)\s+(?:that\s+)?all\s+"
    r"(?:draft\s+)?tokens?\s+(?:are\s+)?accepted"
    + _CONN + _APPROX + rf"({_NUM})\s*(%)?"
    + r"|\ball[-\s]accepted\s+(?:probability|chance)"
    + _CONN + _APPROX + rf"({_NUM})\s*(%)?",
    re.IGNORECASE)
_SPEEDUP_RE = re.compile(
    r"\bspeedup" + _CONN + _APPROX + rf"({_NUM})\s*(?:x|×|times)?\b"
    + r"|" + _APPROX + rf"({_NUM})\s*(?:x|×)\s+speedup\b",
    re.IGNORECASE)
_THROUGHPUT_RE = re.compile(
    r"\bthroughput" + _CONN + _APPROX + rf"({_NUM})\s*"
    r"(?:tokens?\s*(?:per|/)\s*(?:second|s)\b|tok/s\b)?"
    + r"|" + _APPROX + rf"({_NUM})\s+tokens?\s*"
    r"(?:per|/)\s*(?:second|s)\b",
    re.IGNORECASE)

_ALPHA_RES = (
    re.compile(
        rf"\bacceptance\s+(?:rate|probability)"
        rf"\s*(?:is|=|:|of)?\s*({_NUM})\s*(%)?",
        re.IGNORECASE),
    re.compile(rf"\balpha\s*=\s*({_NUM})\s*(%)?",
               re.IGNORECASE),
)
_GAMMA_RES = (
    re.compile(
        rf"\b(?:draft\s+length|speculative\s+length|"
        rf"lookahead|gamma)\s*(?:is|=|:|of)?\s*({_NUM})\b",
        re.IGNORECASE),
    re.compile(
        rf"\bdrafts?\s+({_NUM})\s+tokens?\b", re.IGNORECASE),
    re.compile(
        rf"(?<![\w.])({_NUM})\s+draft\s+tokens?\b",
        re.IGNORECASE),
)
_DRAFT_TIME_RES = (
    re.compile(
        rf"\bdraft\s+(?:model\s+)?(?:latency|time)"
        rf"(?:\s+per\s+token)?\s*(?:is|=|:|of)?\s*"
        rf"({_NUM})\s*(ms|milliseconds?|s|seconds?)\b",
        re.IGNORECASE),
    re.compile(
        rf"\beach\s+draft\s+token\s+takes\s+"
        rf"({_NUM})\s*(ms|milliseconds?|s|seconds?)\b",
        re.IGNORECASE),
)
_TARGET_TIME_RES = (
    re.compile(
        rf"\b(?:target\s+(?:model\s+)?|verification\s+)"
        rf"(?:latency|time)(?:\s+per\s+token)?"
        rf"\s*(?:is|=|:|of)?\s*"
        rf"({_NUM})\s*(ms|milliseconds?|s|seconds?)\b",
        re.IGNORECASE),
    re.compile(
        rf"\b(?:verifying|verification)\s+takes\s+"
        rf"({_NUM})\s*(ms|milliseconds?|s|seconds?)\b",
        re.IGNORECASE),
    re.compile(
        rf"\btarget\s+model\s+takes\s+"
        rf"({_NUM})\s*(ms|milliseconds?|s|seconds?)\b",
        re.IGNORECASE),
)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _seconds(raw, unit):
    value = _num(raw)
    return value / 1000.0 if unit.lower().startswith("m") \
        else value


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    for pattern in _ALPHA_RES:
        match = pattern.search(sentence)
        if match:
            alpha = _num(match.group(1))
            if match.group(2):
                alpha /= 100.0
            values["alpha"] = alpha
            break
    for pattern in _GAMMA_RES:
        match = pattern.search(sentence)
        if match:
            values["gamma"] = _num(match.group(1))
            break
    for field, patterns in (
            ("draft_time", _DRAFT_TIME_RES),
            ("target_time", _TARGET_TIME_RES)):
        for pattern in patterns:
            match = pattern.search(sentence)
            if match:
                values[field] = _seconds(
                    match.group(1), match.group(2))
                break

    alpha = values.get("alpha")
    if alpha is not None and not 0.0 <= alpha <= 1.0:
        return None, [_issue(
            "invalid_configuration", claim,
            f"Acceptance rate of {_fmt(alpha)} is outside "
            f"0..1: it is a probability, so 80% must be "
            f"stated as 0.8 or with a percent sign")]
    gamma = values.get("gamma")
    if gamma is not None and (gamma <= 0
                              or gamma != int(gamma)):
        return None, [_issue(
            "invalid_configuration", claim,
            f"Draft length of {_fmt(gamma)} is not a "
            f"positive whole number: the draft model "
            f"proposes whole tokens per step")]
    for field, label in (("draft_time", "draft time"),
                         ("target_time", "target time")):
        value = values.get(field)
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{label.capitalize()} of {_fmt(value)} "
                f"seconds is not positive: no such model "
                f"exists")]
    return values, None


def _expected_tokens(alpha, gamma):
    """Tokens per step, bonus token included."""
    if alpha == 1.0:
        return gamma + 1.0
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def _verdict(kind, label, claimed_raw, factor, claim, approx,
             expected, workings, traps):
    claimed = _num(claimed_raw) * factor
    tolerance = _tolerance(claimed_raw, factor, expected,
                           approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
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


def _alpha_gamma(values):
    if "alpha" not in values or "gamma" not in values:
        return None
    return values["alpha"], values["gamma"]


def _check_expected(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    pair = _alpha_gamma(values)
    if pair is None:
        return []
    alpha, gamma = pair
    expected = _expected_tokens(alpha, gamma)
    traps = [
        (gamma * alpha,
         "gamma * alpha, the linear guess -- the first "
         "rejection ends the run, so later draft tokens "
         "count for less, and the bonus token adds one "
         "more; the geometric series is the expectation"),
        (gamma + 1 if alpha != 1 else None,
         "gamma + 1, every draft token accepted plus the "
         "bonus -- that is the best case, not the "
         "expectation, unless acceptance is certain"),
        (1.0 / (1.0 - alpha) if alpha != 1 else None,
         "1 / (1 - alpha), the infinite-draft limit -- "
         f"a draft length of {_fmt(gamma)} truncates the "
         "series before it gets there"),
        (expected - 1,
         "the expected accepted draft tokens alone, "
         "bonus token forgotten -- the target model "
         "always contributes one token per step"),
    ]
    return _verdict(
        "wrong_expected_tokens", "Expected tokens per step",
        groups[0], 1.0, claim, approx, expected,
        f"(1 - alpha^(gamma+1)) / (1 - alpha) = "
        f"(1 - {_fmt(alpha)}^{_fmt(gamma + 1)}) / "
        f"(1 - {_fmt(alpha)})", traps)


def _check_accepted(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    pair = _alpha_gamma(values)
    if pair is None:
        return []
    alpha, gamma = pair
    expected = _expected_tokens(alpha, gamma) - 1
    traps = [
        (expected + 1,
         "the expected tokens per step including the "
         "bonus token -- accepted draft tokens exclude "
         "the token the target model adds"),
        (gamma * alpha,
         "gamma * alpha, the linear guess -- acceptance "
         "is sequential, so the i-th draft token counts "
         "only if every token before it was accepted"),
    ]
    return _verdict(
        "wrong_accepted_tokens",
        "Expected accepted draft tokens",
        groups[0], 1.0, claim, approx, expected,
        f"expected tokens per step - 1 = "
        f"{_fmt(expected + 1)} - 1", traps)


def _check_all_accepted(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    pair = _alpha_gamma(values)
    if pair is None:
        return []
    alpha, gamma = pair
    percent = groups[1] == "%"
    scale = 100.0 if percent else 1.0
    expected = alpha ** gamma * scale
    traps = [
        (alpha * scale if gamma != 1 else None,
         "alpha itself, one token's acceptance chance -- "
         f"all {_fmt(gamma)} draft tokens must survive, "
         "so the chances multiply"),
        ((1 - alpha ** gamma) * scale,
         "the chance at least one draft token is "
         "rejected, not the chance all are accepted -- "
         "the two sum to one"),
    ]
    return _verdict(
        "wrong_all_accepted_probability",
        "All-accepted probability (percent)" if percent
        else "All-accepted probability",
        groups[0], 1.0, claim, approx, expected,
        f"alpha^gamma = {_fmt(alpha)}^{_fmt(gamma)}"
        + (" * 100" if percent else ""), traps)


def _cycle(values):
    """(expected, cycle_seconds) or None without inputs."""
    pair = _alpha_gamma(values)
    if pair is None or "draft_time" not in values \
            or "target_time" not in values:
        return None
    alpha, gamma = pair
    expected = _expected_tokens(alpha, gamma)
    cycle = gamma * values["draft_time"] \
        + values["target_time"]
    return alpha, gamma, expected, cycle


def _check_speedup(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    found = _cycle(values)
    if found is None:
        return []
    _alpha, gamma, expected, cycle = found
    target = values["target_time"]
    speedup = expected * target / cycle
    traps = [
        (expected,
         "the expected tokens per step, drafting time "
         "ignored -- the draft model is not free, its "
         f"{_fmt(gamma)} passes are charged to the cycle"),
        (float(gamma + 1),
         "gamma + 1, the best case with free drafting -- "
         "rejections and draft time both cut into it"),
    ]
    return _verdict(
        "wrong_speedup", "Speedup", groups[0], 1.0, claim,
        approx, speedup,
        f"expected tokens * target time / (gamma * "
        f"draft time + target time) = {_fmt(expected)} * "
        f"{_fmt(target)} / {_fmt(cycle)}", traps)


def _check_throughput(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    found = _cycle(values)
    if found is None:
        return []
    _alpha, _gamma, expected, cycle = found
    target = values["target_time"]
    throughput = expected / cycle
    traps = [
        (1.0 / target,
         "the target-only baseline rate, one token per "
         "target pass -- speculative decoding exists to "
         "beat exactly this"),
        (expected * target / cycle,
         "the speedup, a ratio -- throughput is tokens "
         "per second, the speedup times the baseline "
         "rate"),
    ]
    return _verdict(
        "wrong_throughput", "Throughput (tokens/second)",
        groups[0], 1.0, claim, approx, throughput,
        f"expected tokens / cycle time = "
        f"{_fmt(expected)} / {_fmt(cycle)}", traps)


_CHECKS = (
    (_ALL_ACCEPTED_RE, _check_all_accepted),
    (_ACCEPTED_RE, _check_accepted),
    (_EXPECTED_RE, _check_expected),
    (_THROUGHPUT_RE, _check_throughput),
    (_SPEEDUP_RE, _check_speedup),
)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []
    claimed_spans = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            if any(match.start() < end
                   and start < match.end()
                   for start, end in claimed_spans):
                continue
            claimed_spans.append(match.span())
            groups = match.groups()
            if pattern is _ALL_ACCEPTED_RE:
                pairs = [(groups[i], groups[i + 1])
                         for i in range(0, len(groups), 2)
                         if groups[i] is not None]
            else:
                pairs = [(g, None) for g in groups
                         if g is not None]
            if not pairs:
                continue
            results.extend(check(
                sentence, pairs[0], claim, approx))
    return results


def extract_speculative_decoding(content: str) -> list[dict]:
    """Stated speculative-decoding claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step speculative-decoding issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_speculative_decoding(step.content)
        results.append({
            "step": step,
            "speculative_decoding_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def speculative_decoding(traces, *,
                         agent_name: str | None = None,
                         tag: str | None = None,
                         limit: int = 10) -> dict:
    """Audit output steps for wrong speculative-decoding maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in SPECULATIVE_DECODING_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "speculative_decoding_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "speculative_decoding_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["speculative_decoding_claims_checked"] \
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
                "speculative_decoding_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong serving maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["speculative_decoding_claims_checked"]
        by_agent.append({
            **agent, "speculative_decoding_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["speculative_decoding_error_rate"] is None,
        -(a["speculative_decoding_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_speculative_decoding_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_speculative_decoding_claims":
            steps_with_claims,
        "speculative_decoding_claims_checked": claims_checked,
        "speculative_decoding_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "speculative_decoding_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated speculative-decoding claims in output "
            "steps are recomputed from the acceptance rate "
            "and draft length stated with them: expected "
            "tokens per step = (1 - alpha^(gamma+1)) / "
            "(1 - alpha), bonus token included -- so a "
            "draft length of 5 at acceptance rate 0.8 "
            "yields 3.69 tokens per step, not gamma * "
            "alpha = 4, not gamma + 1 = 6, and not the "
            "infinite-draft limit 5. Expected accepted "
            "draft tokens exclude the bonus token, the "
            "all-accepted probability is alpha^gamma, and "
            "speedup charges the drafting time: expected "
            "tokens * target time / (gamma * draft time + "
            "target time). The judge checks that numbers "
            "appear in evidence, never runs the geometric "
            "series, so wrong serving maths passes judging "
            "whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly "
            "that case. Correct claims are counted, so the "
            "rate is null -- not zero -- when none was "
            "stated."),
    }
