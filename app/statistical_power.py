"""Statistical-power audit: 32 per group is a coin flip.

Two-sample power claims confuse the total sample with
the per-group sample, and beta with power: "with an
effect size of 0.5 and 32 participants per group at
alpha 0.05, the power is 80%" passes judging whenever
80% is grounded, even though the noncentrality is
d x sqrt(n/2) = 0.5 x sqrt(16) = 2.0 and two-sided
power is Phi(2.0 - 1.96) = about 52% -- 80% needs
about 63 per group (126 total), so 32 is the answer
with the factor of 2 for two groups dropped. The same
sentence family hides the other traps: 19% is beta
(1 - power) when power is 81%, and 88% at 64 per
group is the one-sided power quoted for a two-sided
test (true two-sided power about 81%).

This audit extracts stated claims from output steps
and recomputes them from the effect size (Cohen's d),
per-group n, alpha and sidedness stated in the same
sentence, normal approximation throughout:

- ``wrong_power`` -- achieved power
  Phi(d x sqrt(n/2) - z) plus the negligible far tail,
  z = z(1 - alpha/2) two-sided (default) or
  z(1 - alpha) when one-sided is stated. Beta quoted
  as power and one-sided/two-sided swaps named.
- ``wrong_required_n`` -- per-group n for a target
  power, 2 x ((z_alpha + z_power)/d)^2 rounded UP.
  Dropping the factor of 2, quoting the total as the
  per-group size and rounding down named as traps.
- ``invalid_configuration`` -- non-positive effect
  size, alpha or power outside (0, 1), per-group n
  below 2.

Correct claims are counted too, so the error rate has
a denominator (``statistical_power_error_rate`` is
null when none was stated). Honest scope: equal-size
two-sample comparison of means, normal approximation
(the exact t calculation needs 64 per group where
this says 63 for d = 0.5 / 80% / alpha 0.05, so
claims within one participant of the normal value are
accepted), inputs in one sentence; paired/one-sample
designs, unequal allocation, ANOVA and proportion
power are not parsed. "About" widens tolerance to 5%.
"""
from __future__ import annotations

import math
import re
from statistics import NormalDist

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

STATISTICAL_POWER_KINDS = (
    "wrong_power",
    "wrong_required_n",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\bpower\b|effect\s+size", re.IGNORECASE)
_D_RES = [
    re.compile(r"\b(?:cohen'?s\s+)?effect\s+size\s*"
               r"(?:d\s*)?(?:is|was|=|:|of)?\s*"
               rf"(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(r"\bd\s*=\s*"
               rf"(?P<value>{_NUM})", re.IGNORECASE),
]
_ALPHA_RES = [
    re.compile(r"\balpha\s*(?:is|was|=|:|of)?\s*"
               rf"(?P<value>{_NUM})\s*(?P<unit>%?)",
               re.IGNORECASE),
    re.compile(r"\bsignificance\s+level\s*"
               r"(?:is|was|=|:|of)?\s*"
               rf"(?P<value>{_NUM})\s*(?P<unit>%?)",
               re.IGNORECASE),
]
_ONE_SIDED_RE = re.compile(
    r"\bone[-\s]?(?:sided|tailed)\b", re.IGNORECASE)
# Target power: "80% power", "power of 80%" in a
# sizing sentence; achieved: "the power is 80%".
_POWER_TARGET_RE = re.compile(
    rf"\b{_APPROX}(?P<value>{_NUM})\s*%\s*power\b",
    re.IGNORECASE)
_POWER_CLAIM_RE = re.compile(
    r"\b(?:statistical\s+)?power\s*"
    r"(?:is|was|will\s+be|=|:)\s*"
    rf"{_APPROX}(?P<value>{_NUM})\s*(?P<unit>%?)",
    re.IGNORECASE)
_N_CLAIM_RES = [
    re.compile(
        r"\b(?:need|needs|require|requires)\s+"
        rf"{_APPROX}(?P<value>{_NUM})\s+"
        r"(?:participants|people|subjects|samples|"
        r"observations)?\s*per\s+group\b",
        re.IGNORECASE),
    re.compile(
        r"\b(?:required\s+)?(?:sample\s+size\s+)?"
        r"per\s+group\s*(?:is|was|=|:|of)?\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        r"\bn\s*=\s*(?P<value>\d[\d,]*)\s+per\s+group\b",
        re.IGNORECASE),
]
_N_INPUT_RES = [
    re.compile(r"\b(?P<value>\d[\d,]*)\s+"
               r"(?:participants|people|subjects|samples|"
               r"observations)?\s*per\s+group\b",
               re.IGNORECASE),
    re.compile(r"\bn\s*=\s*(?P<value>\d[\d,]*)\s+"
               r"per\s+group\b", re.IGNORECASE),
    re.compile(r"\bper[-\s]group\s+(?:sample\s+size|n)\s*"
               r"(?:is|was|=|:|of)?\s*"
               r"(?P<value>\d[\d,]*)", re.IGNORECASE),
]


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _first(patterns, sentence):
    for pattern in patterns:
        match = pattern.search(sentence)
        if match:
            return match
    return None


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None and math.isfinite(value) \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _power(d, n, alpha, one_sided):
    z = NormalDist().inv_cdf(
        1 - alpha if one_sided else 1 - alpha / 2)
    delta = d * math.sqrt(n / 2)
    return (NormalDist().cdf(delta - z)
            + NormalDist().cdf(-delta - z))


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    one_sided = bool(_ONE_SIDED_RE.search(sentence))

    d_match = _first(_D_RES, sentence)
    if d_match is None:
        return []
    d = _num(d_match.group("value"))
    alpha = 0.05
    alpha_match = _first(_ALPHA_RES, sentence)
    if alpha_match:
        alpha = _num(alpha_match.group("value"))
        if alpha_match.group("unit") == "%":
            alpha /= 100.0

    invalid = None
    if d <= 0:
        invalid = (f"an effect size of {_fmt(d)} cannot "
                   "be powered for: d must be positive "
                   "(its sign only says which group is "
                   "larger)")
    elif not 0.0 < alpha < 1.0:
        invalid = (f"an alpha of {_fmt(alpha)} is "
                   "impossible: the false-positive rate "
                   "must lie between 0 and 1")

    # Required n: target power is input, n is claim.
    n_claim = _first(_N_CLAIM_RES, sentence)
    target = _POWER_TARGET_RE.search(sentence)
    if n_claim is not None and target is not None:
        raw = n_claim.group("value")
        claimed = _num(raw)
        power = _num(target.group("value")) / 100.0
        if invalid:
            return [_issue("invalid_configuration",
                           claim, invalid)]
        if not 0.0 < power < 1.0:
            return [_issue(
                "invalid_configuration", claim,
                f"a target power of "
                f"{_fmt(power * 100)}% is impossible: "
                "power is a probability between 0% "
                "and 100%, and 100% needs an infinite "
                "sample")]
        if claimed < 2:
            return [_issue(
                "invalid_configuration", claim,
                f"a required sample of {_fmt(claimed)} "
                "per group cannot estimate a variance: "
                "each group needs at least 2")]
        z_a = NormalDist().inv_cdf(
            1 - alpha if one_sided else 1 - alpha / 2)
        z_p = NormalDist().inv_cdf(power)
        exact = 2 * ((z_a + z_p) / d) ** 2
        expected = math.ceil(exact)
        workings = (
            f"d {_fmt(d)}, {_fmt(power * 100)}% power, "
            f"alpha {_fmt(alpha)}"
            f"{' one-sided' if one_sided else ' two-sided'}"
            f": n per group = 2 x (({_fmt(z_a)} + "
            f"{_fmt(z_p)})/{_fmt(d)})^2 = {_fmt(exact)}")
        tolerance = (max(abs(expected) * 0.05, 0.01) + 1e-9
                     if approx else 1.0 + 1e-9)
        if abs(claimed - expected) <= tolerance:
            return [{"kind": None, "claim": claim}]
        detail = (f"the required sample is "
                  f"{_fmt(expected)} per group, not "
                  f"{_fmt(claimed)} ({workings}, "
                  "rounded up; the exact t calculation "
                  "can differ by one)")
        detail += _trap_text(claimed, max(tolerance, 0.5),
                             expected, [
            (math.ceil(exact / 2),
             "the size with the factor of 2 for two "
             "groups dropped -- that many in total "
             "leaves each group half the size it "
             "needs"),
            (2 * expected,
             "the total across both groups quoted as "
             "the per-group size"),
            (math.floor(exact),
             "the formula result rounded down -- a "
             "sample size rounds up, or power comes "
             "out below target")])
        return [_issue("wrong_required_n", claim, detail)]

    # Achieved power: n is input, power is claim.
    power_claim = _POWER_CLAIM_RE.search(sentence)
    n_match = _first(_N_INPUT_RES, sentence)
    if power_claim is None or n_match is None:
        return []
    n = int(_num(n_match.group("value")))
    raw = power_claim.group("value")
    claimed = _num(raw)
    if power_claim.group("unit") == "%" or claimed > 1:
        claimed /= 100.0
        factor = 0.01
    else:
        factor = 1.0
    if invalid:
        return [_issue("invalid_configuration", claim,
                       invalid)]
    if not 0.0 < claimed < 1.0:
        return [_issue(
            "invalid_configuration", claim,
            f"a power of {_fmt(claimed * 100)}% is "
            "impossible: power is a probability "
            "between 0% and 100%")]
    if n < 2:
        return [_issue(
            "invalid_configuration", claim,
            f"{_fmt(n)} per group cannot estimate a "
            "variance, so power is undefined: each "
            "group needs at least 2")]
    expected = _power(d, n, alpha, one_sided)
    tolerance = _tolerance(raw, factor, expected, approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    z = NormalDist().inv_cdf(
        1 - alpha if one_sided else 1 - alpha / 2)
    delta = d * math.sqrt(n / 2)
    workings = (
        f"d {_fmt(d)}, n {_fmt(n)} per group, alpha "
        f"{_fmt(alpha)}"
        f"{' one-sided' if one_sided else ' two-sided'}"
        f": noncentrality {_fmt(d)} x sqrt({_fmt(n)}/2) "
        f"= {_fmt(delta)}, power = Phi({_fmt(delta)} - "
        f"{_fmt(z)}) = {_fmt(expected * 100)}%")
    detail = (f"the power is {_fmt(expected * 100)}%, "
              f"not {_fmt(claimed * 100)}% ({workings})")
    detail += _trap_text(claimed, max(tolerance, 0.01), expected, [
        (1 - expected,
         "beta, the Type II error rate -- power is "
         "1 - beta, not beta itself"),
        (_power(d, n, alpha, not one_sided),
         "the one-sided power quoted for a two-sided "
         "test" if not one_sided else
         "the two-sided power quoted for a one-sided "
         "test"),
        (_power(d, 2 * n, alpha, one_sided),
         "the power if the stated n were in each "
         "group twice over -- total and per-group n "
         "are not interchangeable")])
    return [_issue("wrong_power", claim, detail)]


def extract_statistical_power(content: str) -> list[dict]:
    """Stated power claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step statistical-power issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_statistical_power(step.content)
        results.append({
            "step": step,
            "statistical_power_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def statistical_power(traces, *,
                      agent_name: str | None = None,
                      tag: str | None = None,
                      limit: int = 10) -> dict:
    """Audit output steps for wrong power maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in STATISTICAL_POWER_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "statistical_power_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "statistical_power_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["statistical_power_claims_checked"] \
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
                "statistical_power_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["statistical_power_claims_checked"]
        by_agent.append({
            **agent, "statistical_power_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["statistical_power_error_rate"] is None,
        -(a["statistical_power_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_statistical_power_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_statistical_power_claims":
            steps_with_claims,
        "statistical_power_claims_checked": claims_checked,
        "statistical_power_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "statistical_power_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated statistical-power claims in output "
            "steps are recomputed from the effect size, "
            "per-group n, alpha and sidedness stated "
            "with them (normal approximation, equal "
            "groups) -- so d = 0.5 with 32 per group at "
            "alpha 0.05 two-sided has about 52% power, "
            "not 80% (80% needs about 63 per group; 32 "
            "drops the factor of 2 for two groups), 19% "
            "at 64 per group is beta rather than the "
            "81% power, and 88% there is the one-sided "
            "power. Paired designs, unequal allocation "
            "and proportion power are not parsed. The "
            "judge checks that numbers appear in "
            "evidence, never recomputes power, so wrong "
            "power maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. "
            "Correct claims are counted, so the rate is "
            "null -- not zero -- when none was stated."),
    }
