"""Probability audit: grounded numbers, wrong probability maths.

The judge checks whether an answer's numbers appear in the evidence.
It never divides favourable outcomes by total outcomes. So "with 3
favourable outcomes out of 10 total outcomes, the probability of
drawing a red marble is 40%" passes judging whenever 3, 10 and 40
are grounded somewhere -- even though 3/10 is 30%. The proportions
audit recomputes part/whole shares stated as such; it does not parse
probability language, complements, or combined events.

This audit extracts stated probability claims from output steps and
recomputes them:

- ``wrong_probability`` -- favourable / total outcomes.
- ``wrong_complement`` -- probability of not X is 1 - P(X).
- ``wrong_joint_probability`` -- independent events: P(both) is
  P(A) x P(B).
- ``wrong_either_probability`` -- mutually exclusive events:
  P(either) is P(A) + P(B).
- ``impossible_probability`` -- a probability above 100% (or above
  1 as a decimal), a negative probability, more favourable outcomes
  than total outcomes, or mutually exclusive probabilities summing
  above 100%.

A claimed probability may be stated as a percent ("40%"), a decimal
("0.4") or a fraction ("2/5"); all are compared in probability
units. Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable probability
claim has none checked, not a perfect score
(``probability_error_rate`` is null then). Rounding to the decimals
shown is honoured and an explicitly approximate claim ("about 33%")
gets a 5% tolerance.

Honest scope: only explicit forms stating the inputs and the claimed
probability are recomputed. A bare "the chance is 40%" states
nothing checkable and is not counted. Conditional probability /
Bayes, dependent events without stated conditionals, odds-to-
probability conversion, expected value and spelled-out numbers are
not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
PROBABILITY_KINDS = ("wrong_probability", "wrong_complement",
                     "wrong_joint_probability",
                     "wrong_either_probability",
                     "impossible_probability")

_NUM = r"\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?P<approx>about|around|roughly|approximately)?\s*"
# A probability value: percent, fraction, or decimal. Group names are
# suffixed per use site by _prob() below.
def _prob(suffix: str) -> str:
    return (rf"(?:(?P<pct{suffix}>-?{_NUM})\s*(?:%|percent)"
            rf"|(?P<frac{suffix}>\d+)\s*/\s*(?P<den{suffix}>\d+)"
            rf"|(?P<dec{suffix}>-?\d*\.\d+))")


_CLAIMED = _APPROX + _prob("c")
_IS = r"(?:is|equals?|comes?\s+to|=)\s*"
_PROB_WORD = r"(?:probability|chance)"

_PATTERNS = [
    # "3 favourable outcomes out of 10 total outcomes, the
    # probability of drawing red is 40%"
    (re.compile(
        rf"(?P<fav>{_NUM})\s+(?:favou?rable\s+)?(?:outcomes?\s+)?"
        rf"out\s+of\s+(?P<tot>{_NUM})\s+(?:total\s+)?(?:outcomes?\s*)?"
        rf"[^.]{{0,80}}?\b{_PROB_WORD}\b[^.]{{0,60}}?{_IS}{_CLAIMED}",
        re.IGNORECASE), "favourable"),
    # "the probability of red is 3 out of 10, which is 40%"
    (re.compile(
        rf"\b{_PROB_WORD}\b[^.]{{0,60}}?{_IS}(?P<fav>{_NUM})\s+out\s+of\s+"
        rf"(?P<tot>{_NUM})\b[^.]{{0,40}}?(?:which\s+is|or|equals?|=|,)\s*"
        rf"{_CLAIMED}", re.IGNORECASE), "favourable"),
    # "the probability of rain is 30%, so the probability of not
    # rain is 60%" / "probability it does not rain"
    (re.compile(
        rf"\b{_PROB_WORD}\b[^.]{{0,60}}?{_IS}{_prob('a')}"
        rf"[^.]{{0,80}}?\b{_PROB_WORD}\b[^.]{{0,40}}?"
        rf"(?:\bnot\b|\bno\b|does\s+not|doesn't|never)"
        rf"[^.]{{0,40}}?{_IS}{_CLAIMED}", re.IGNORECASE), "complement"),
    # "independent events with probabilities 50% and 40%: the
    # probability both occur is 30%"
    (re.compile(
        rf"independent[^.]{{0,60}}?probabilit(?:y|ies)\s+(?:of\s+)?"
        rf"{_prob('a')}\s+and\s+{_prob('b')}"
        rf"[^.]{{0,80}}?\b{_PROB_WORD}\b[^.]{{0,40}}?\bboth\b"
        rf"[^.]{{0,40}}?{_IS}{_CLAIMED}", re.IGNORECASE), "joint"),
    # "mutually exclusive events with probabilities 30% and 20%:
    # the probability either occurs is 60%"
    (re.compile(
        rf"mutually\s+exclusive[^.]{{0,60}}?probabilit(?:y|ies)\s+"
        rf"(?:of\s+)?{_prob('a')}\s+and\s+{_prob('b')}"
        rf"[^.]{{0,80}}?\b{_PROB_WORD}\b[^.]{{0,40}}?\beither\b"
        rf"[^.]{{0,40}}?{_IS}{_CLAIMED}", re.IGNORECASE), "either"),
]


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt_pct(value: float) -> str:
    pct = value * 100
    if pct == int(pct):
        return f"{int(pct)}%"
    return f"{pct:.2f}".rstrip("0").rstrip(".") + "%"


def _value(groups: dict, suffix: str):
    """(probability, decimals_shown_in_probability_units) or None."""
    pct = groups.get(f"pct{suffix}")
    if pct is not None:
        raw = pct.replace(",", "")
        decimals = len(raw.lstrip("-").split(".")[1]) if "." in raw else 0
        return float(raw) / 100, decimals + 2
    frac = groups.get(f"frac{suffix}")
    if frac is not None:
        den = int(groups[f"den{suffix}"])
        if den == 0:
            return None
        return int(frac) / den, 9  # fractions are exact
    dec = groups.get(f"dec{suffix}")
    if dec is not None:
        decimals = len(dec.lstrip("-").split(".")[1])
        return float(dec), decimals
    return None


def _check(claim: str, groups: dict, form: str) -> dict:
    claimed_parsed = _value(groups, "c")
    if claimed_parsed is None:
        return {"kind": None, "claim": claim}
    claimed, decimals = claimed_parsed

    if form == "favourable":
        fav = float(groups["fav"].replace(",", ""))
        tot = float(groups["tot"].replace(",", ""))
        if tot <= 0 or fav < 0 or fav > tot:
            return {"kind": "impossible_probability", "claim": claim,
                    "detail": ("more favourable outcomes than total "
                               "outcomes" if fav > tot else
                               "outcomes cannot be negative or zero-total")}
        expected = fav / tot
        kind = "wrong_probability"
        label = "the probability"
    elif form == "complement":
        base = _value(groups, "a")
        if base is None:
            return {"kind": None, "claim": claim}
        expected = 1 - base[0]
        kind = "wrong_complement"
        label = "the probability of not happening"
    elif form in ("joint", "either"):
        first, second = _value(groups, "a"), _value(groups, "b")
        if first is None or second is None:
            return {"kind": None, "claim": claim}
        if form == "joint":
            expected = first[0] * second[0]
            kind = "wrong_joint_probability"
            label = "the probability both occur"
        else:
            expected = first[0] + second[0]
            kind = "wrong_either_probability"
            label = "the probability either occurs"
            if expected > 1 + 1e-9:
                return {"kind": "impossible_probability", "claim": claim,
                        "detail": ("mutually exclusive probabilities "
                                   f"sum to {_fmt_pct(expected)}, above "
                                   "100%")}
    else:  # pragma: no cover - patterns only produce the forms above
        return {"kind": None, "claim": claim}

    if claimed < 0 or claimed > 1 + 1e-9:
        return {"kind": "impossible_probability", "claim": claim,
                "detail": (f"a probability of {_fmt_pct(claimed)}; "
                           f"{label} is {_fmt_pct(expected)}")}
    tolerance = 0.5 * (10 ** -decimals)
    if groups.get("approx"):
        tolerance = max(tolerance, abs(expected) * 0.05)
    if abs(claimed - expected) <= tolerance + 1e-9:
        return {"kind": None, "claim": claim}
    return {"kind": kind, "claim": claim,
            "detail": (f"{label} is {_fmt_pct(expected)}, "
                       f"not {_fmt_pct(claimed)}")}


def extract_probability(content: str) -> list[dict]:
    """Stated probability claims in one output, each checked."""
    found = []
    for regex, form in _PATTERNS:
        for match in regex.finditer(content):
            found.append((match, form))
    found.sort(key=lambda pair: pair[0].start())

    results = []
    covered: list[tuple[int, int]] = []
    for match, form in found:
        if any(match.start() < end and start < match.end()
               for start, end in covered):
            continue  # same claim seen by two patterns
        covered.append((match.start(), match.end()))
        results.append(_check(_preview(match.group(0)),
                              match.groupdict(), form))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step probability issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_probability(step.content)
        results.append({
            "step": step,
            "probability_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def probability(traces, *, agent_name: str | None = None,
                tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated probability claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in PROBABILITY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "probability_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["probability_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["probability_claims_checked"]
                agent["probability_claims_checked"] += (
                    result["probability_claims_checked"])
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
                "probability_claims_checked":
                    result["probability_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong probability is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["probability_claims_checked"]
        by_agent.append({**agent, "probability_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["probability_error_rate"] is None,
                                 -(a["probability_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_probability_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_probability_claims": steps_with_claims,
        "probability_claims_checked": claims_checked,
        "probability_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "probability_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated probability claims in output steps (\"3 "
            "favourable outcomes out of 10 total outcomes, the "
            "probability is 40%\", complements, independent-event "
            "both, mutually-exclusive either) are recomputed -- "
            "favourable / total, 1 - P, P x P, P + P. The judge "
            "checks that numbers appear in evidence, never divides "
            "favourable by total, so a wrong probability passes "
            "judging whenever its numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. Only explicit forms stating the inputs and the "
            "claimed probability are checked; a bare \"the chance "
            "is 40%\" is not counted, and a probability above 100% "
            "or more favourable than total outcomes is impossible. "
            "Correct claims are counted, so the rate is null -- "
            "not zero -- when none was stated. Conditional "
            "probability/Bayes, odds conversion and spelled-out "
            "numbers are not parsed."),
    }
