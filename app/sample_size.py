"""Sample-size audit: 384.16 respondents means 385.

Survey sizing confuses the formula result with the
number of people to recruit: "95% confidence, margin
of error of 5%, so the required sample size is 384"
passes judging whenever 384 is grounded, even though
n0 = z^2 x p(1-p) / E^2 = 1.96^2 x 0.25 / 0.05^2 =
384.16 and a sample size must round UP to 385 -- 384
people give a margin slightly wider than 5%. The same
sentence family hides the other traps: 96 is the size
for a 10% margin (doubling E quarters n), 385 ignores
the finite-population correction for a population of
1,000 (278 after correction), and a sample of 100 has
a 9.8% margin at p = 0.5, not 5% (5% is one standard
error; 19.6% is the full interval width).

This audit extracts stated claims from output steps
and recomputes them from the confidence level, margin
of error, proportion / standard deviation and
population stated in the same sentence:

- ``wrong_sample_size`` -- required n for a proportion
  (z^2 p(1-p)/E^2, p = 0.5 worst case unless stated)
  or a mean ((z x SD/E)^2), rounded up, with the
  finite-population correction n0/(1+(n0-1)/N) when a
  population is stated. Rounding down, doubling E,
  omitting z, assuming p = 0.5 and skipping the
  correction named as traps.
- ``wrong_achieved_margin`` -- margin a stated sample
  size actually gives, z x sqrt(p(1-p)/n). One standard
  error and the full width named as traps.
- ``invalid_configuration`` -- margin at or below zero,
  proportion outside [0, 1], non-positive SD, a
  confidence level outside (0%, 100%), or a required
  sample larger than the stated population.

Correct claims are counted too, so the error rate has
a denominator (``sample_size_error_rate`` is null when
none was stated). Honest scope: normal-approximation
sizing for one proportion or mean with inputs in one
sentence; two-sample power calculations, design
effects, non-response inflation and t-based sizing are
not parsed. "About" widens tolerance to 5%; otherwise
a required sample size must be the exact ceiling.
"""
from __future__ import annotations

import math
import re
from statistics import NormalDist

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

SAMPLE_SIZE_KINDS = (
    "wrong_sample_size",
    "wrong_achieved_margin",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"sample\s+size|required\s+sample|respondents|"
    r"margin\s+of\s+error", re.IGNORECASE)
_LEVEL_RES = [
    re.compile(r"\b(?P<level>\d+(?:\.\d+)?)\s*%\s*"
               r"confidence", re.IGNORECASE),
    re.compile(r"\bconfidence\s+level\s*"
               r"(?:is|was|=|:|of)?\s*"
               r"(?P<level>\d+(?:\.\d+)?)\s*%",
               re.IGNORECASE),
]
_E_TARGET_RE = re.compile(
    r"\b(?:target\s+)?margin\s+of\s+error\s+of\s*"
    rf"(?:±|\+/-)?\s*(?P<value>{_NUM})"
    r"\s*(?P<unit>%|percentage\s+points?|points?)?",
    re.IGNORECASE)
_E_CLAIM_RE = re.compile(
    r"\bmargin\s+of\s+error\s*(?:is|was|will\s+be|=|:)\s*"
    rf"{_APPROX}(?:±|\+/-)?\s*(?P<value>{_NUM})"
    r"\s*(?P<unit>%|percentage\s+points?|points?)?",
    re.IGNORECASE)
_N_CLAIM_RES = [
    re.compile(
        r"\b(?:required|needed)\s+sample\s+size\s*"
        r"(?:is|was|=|:|of)?\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        r"\bsample\s+size\s+(?:required|needed)\s*"
        r"(?:is|was|=|:|of)?\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
    re.compile(
        r"\b(?:need|needs|require|requires)\s+"
        rf"{_APPROX}(?P<value>{_NUM})\s+"
        r"(?:respondents|participants|people|samples|"
        r"observations)\b", re.IGNORECASE),
    re.compile(
        r"\bsample\s+size\s*(?:is|was|=|:|of)\s*"
        rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE),
]
_N_INPUT_RES = [
    re.compile(r"\bsample\s+size\s*(?:is|was|=|:|of)\s*"
               r"(?P<value>\d[\d,]*)", re.IGNORECASE),
    re.compile(r"\bn\s*=\s*(?P<value>\d[\d,]*)",
               re.IGNORECASE),
    re.compile(r"\b(?P<value>\d[\d,]*)\s+"
               r"(?:respondents|participants|observations)\b",
               re.IGNORECASE),
]
_POP_RES = [
    re.compile(r"\bpopulation\s+(?:size\s+)?"
               r"(?:is|was|=|:|of)\s*"
               r"(?P<value>\d[\d,]*)", re.IGNORECASE),
    re.compile(r"\bN\s*=\s*(?P<value>\d[\d,]*)"),
]
_P_RES = [
    re.compile(r"\b(?:expected\s+)?proportion\s*"
               r"(?:is|was|=|:|of)?\s*"
               rf"(?P<value>{_NUM})\s*(?P<unit>%?)",
               re.IGNORECASE),
    re.compile(r"\bp\s*=\s*"
               rf"(?P<value>{_NUM})\s*(?P<unit>%?)",
               re.IGNORECASE),
]
_SD_RE = re.compile(
    r"\b(?:standard\s+deviation|sigma|sd)\s*"
    rf"(?:is|was|=|:|of)?\s*(?P<value>{_NUM})",
    re.IGNORECASE)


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


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))

    level = 0.95
    level_match = _first(_LEVEL_RES, sentence)
    if level_match:
        level = _num(level_match.group("level")) / 100.0
    pop_match = _first(_POP_RES, sentence)
    population = (int(_num(pop_match.group("value")))
                  if pop_match else None)
    p_match = _first(_P_RES, sentence)
    proportion = None
    if p_match:
        proportion = _num(p_match.group("value"))
        if p_match.group("unit") == "%":
            proportion /= 100.0
    sd_match = _SD_RE.search(sentence)
    sd = _num(sd_match.group("value")) if sd_match else None

    e_target = _E_TARGET_RE.search(sentence)
    e_claim = _E_CLAIM_RE.search(sentence)

    invalid = None
    if not 0.0 < level < 1.0:
        invalid = (f"a confidence level of "
                   f"{_fmt(level * 100)}% is impossible: "
                   "it must lie between 0% and 100%")
    elif proportion is not None \
            and not 0.0 <= proportion <= 1.0:
        invalid = (f"a proportion of {_fmt(proportion)} "
                   "is impossible: it must lie between "
                   "0 and 1")
    elif sd is not None and sd <= 0:
        invalid = (f"the standard deviation cannot be "
                   f"{_fmt(sd)}: spread must be positive "
                   "to size a sample from it")
    elif population is not None and population < 1:
        invalid = (f"a population of {_fmt(population)} "
                   "cannot be sampled")

    found = []

    # Achieved margin: n is an input, margin is the claim.
    if e_claim is not None:
        n_match = _first(_N_INPUT_RES, sentence)
        if n_match is not None and sd is None:
            n = int(_num(n_match.group("value")))
            raw = e_claim.group("value")
            claimed = _num(raw)
            percent = bool(e_claim.group("unit"))
            if percent or claimed > 1:
                claimed /= 100.0
                factor = 0.01
            else:
                factor = 1.0
            p = 0.5 if proportion is None else proportion
            if claimed <= 0:
                found.append(_issue(
                    "invalid_configuration", claim,
                    f"the margin of error cannot be "
                    f"{_fmt(_num(raw))}: a finite sample "
                    "always leaves a positive margin"))
            elif invalid:
                found.append(_issue(
                    "invalid_configuration", claim, invalid))
            elif n < 1:
                found.append(_issue(
                    "invalid_configuration", claim,
                    f"a sample size of {_fmt(n)} gives no "
                    "margin of error: there is nothing "
                    "to average"))
            else:
                z = NormalDist().inv_cdf((1 + level) / 2)
                se = math.sqrt(p * (1 - p) / n)
                expected = z * se
                tolerance = _tolerance(raw, factor,
                                       expected, approx)
                if abs(claimed - expected) <= tolerance:
                    found.append({"kind": None,
                                  "claim": claim})
                else:
                    workings = (
                        f"n {_fmt(n)}, p {_fmt(p)}, "
                        f"{_fmt(level * 100)}% confidence: "
                        f"margin = {_fmt(z)} x sqrt"
                        f"({_fmt(p)} x {_fmt(1 - p)}/"
                        f"{_fmt(n)}) = "
                        f"{_fmt(expected * 100)}%")
                    detail = (
                        f"the margin of error is "
                        f"{_fmt(expected * 100)}%, not "
                        f"{_fmt(claimed * 100)}% "
                        f"({workings})")
                    detail += _trap_text(
                        claimed, tolerance, expected, [
                            (se,
                             "one standard error, not the "
                             "margin -- multiply the SE "
                             "by z"),
                            (2 * expected,
                             "the full interval width -- "
                             "the margin of error is the "
                             "half-width")])
                    found.append(_issue(
                        "wrong_achieved_margin", claim,
                        detail))
            return found

    # Required sample size: margin is an input, n is claim.
    if e_target is None:
        return found
    n_claim = None
    for pattern in _N_CLAIM_RES:
        n_claim = pattern.search(sentence)
        if n_claim:
            break
    if n_claim is None:
        return found

    raw = n_claim.group("value")
    claimed = _num(raw)
    e_raw = e_target.group("value")
    margin = _num(e_raw)
    e_percent = bool(e_target.group("unit"))
    if sd is None and (e_percent or margin > 1):
        margin /= 100.0
    if claimed <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"a required sample size of {_fmt(claimed)} "
            "is impossible: sizing must recruit at "
            "least one respondent")]
    if population is not None and claimed > population:
        return [_issue(
            "invalid_configuration", claim,
            f"the required sample of {_fmt(claimed)} is "
            f"larger than the stated population of "
            f"{_fmt(population)} -- with the finite-"
            "population correction the required sample "
            "never exceeds the population")]
    if invalid:
        return [_issue("invalid_configuration", claim,
                       invalid)]
    if margin <= 0:
        return [_issue(
            "invalid_configuration", claim,
            f"a margin of error of {_fmt(_num(e_raw))} "
            "is impossible: no finite sample pins a "
            "proportion or mean down exactly")]
    if sd is None and margin >= 1:
        return found

    z = NormalDist().inv_cdf((1 + level) / 2)
    if sd is not None:
        exact = (z * sd / margin) ** 2
        workings = (
            f"SD {_fmt(sd)}, margin {_fmt(margin)}, "
            f"{_fmt(level * 100)}% confidence: n = "
            f"({_fmt(z)} x {_fmt(sd)}/{_fmt(margin)})^2 "
            f"= {_fmt(exact)}")
        traps = [
            (math.floor(exact),
             "the formula result rounded down -- a "
             "sample size rounds up, or the margin "
             "comes out wider than targeted"),
            ((sd / margin) ** 2,
             "(SD/margin)^2 with z omitted -- the "
             "confidence level enters through z"),
            (math.ceil((z * sd / (2 * margin)) ** 2),
             "the size for double the margin -- "
             "doubling E quarters n"),
            (math.floor((z * sd / (2 * margin)) ** 2),
             "the size for double the margin, rounded "
             "down -- doubling E quarters n")]
    else:
        p = 0.5 if proportion is None else proportion
        exact = z * z * p * (1 - p) / (margin * margin)
        workings = (
            f"p {_fmt(p)}, margin "
            f"{_fmt(margin * 100)}%, "
            f"{_fmt(level * 100)}% confidence: n0 = "
            f"{_fmt(z)}^2 x {_fmt(p)} x {_fmt(1 - p)} / "
            f"{_fmt(margin)}^2 = {_fmt(exact)}")
        traps = [
            (math.floor(exact),
             "the formula result rounded down -- a "
             "sample size rounds up, or the margin "
             "comes out wider than targeted"),
            (math.ceil(z * z * p * (1 - p)
                       / (4 * margin * margin)),
             "the size for double the margin -- "
             "doubling E quarters n"),
            (math.floor(z * z * p * (1 - p)
                        / (4 * margin * margin)),
             "the size for double the margin, rounded "
             "down -- doubling E quarters n"),
            (math.ceil(p * (1 - p)
                       / (margin * margin)),
             "p(1-p)/E^2 with z omitted -- the "
             "confidence level enters through z^2")]
        if proportion is not None and proportion != 0.5:
            traps.append((
                math.ceil(z * z * 0.25
                          / (margin * margin)),
                "the worst-case p = 0.5 size -- the "
                "stated proportion needs fewer "
                "respondents"))
    uncorrected = math.ceil(exact)
    if population is not None:
        corrected = exact / (1 + (exact - 1) / population)
        workings += (
            f"; population {_fmt(population)}: "
            f"n = {_fmt(exact)}/(1 + "
            f"({_fmt(exact)} - 1)/{_fmt(population)}) "
            f"= {_fmt(corrected)}")
        traps.append((
            uncorrected,
            "the size without the finite-population "
            "correction -- sampling a large share of "
            "a small population needs fewer people"))
        exact = corrected
    expected = math.ceil(exact)
    tolerance = (max(abs(expected) * 0.05, 0.01) + 1e-9
                 if approx else 1e-9)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"the required sample size is "
              f"{_fmt(expected)}, not {_fmt(claimed)} "
              f"({workings}, rounded up)")
    detail += _trap_text(claimed, max(tolerance, 0.5),
                         expected, traps)
    return [_issue("wrong_sample_size", claim, detail)]


def extract_sample_size(content: str) -> list[dict]:
    """Stated sample-size claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step sample-size issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_sample_size(step.content)
        results.append({
            "step": step,
            "sample_size_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def sample_size(traces, *,
                agent_name: str | None = None,
                tag: str | None = None,
                limit: int = 10) -> dict:
    """Audit output steps for wrong sizing maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in SAMPLE_SIZE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "sample_size_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["sample_size_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["sample_size_claims_checked"] += checked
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
                "sample_size_claims_checked": checked,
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
        checked = agent["sample_size_claims_checked"]
        by_agent.append({
            **agent, "sample_size_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["sample_size_error_rate"] is None,
        -(a["sample_size_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_sample_size_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_sample_size_claims": steps_with_claims,
        "sample_size_claims_checked": claims_checked,
        "sample_size_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "sample_size_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated sample-size claims in output steps "
            "are recomputed from the confidence level, "
            "margin of error, proportion / standard "
            "deviation and population stated with them "
            "-- so 95% confidence with a 5% margin at "
            "p = 0.5 needs 385 respondents (384.16 "
            "rounded up, not down; 96 is the 10%-margin "
            "size), a population of 1,000 brings that "
            "to 278 after the finite-population "
            "correction, and a sample of 100 achieves "
            "a 9.8% margin, not 5% (one standard "
            "error). Two-sample power, design effects "
            "and non-response inflation are not parsed. "
            "The judge checks that numbers appear in "
            "evidence, never rounds a sample size up, "
            "so wrong sizing passes judging whenever "
            "its numbers are grounded -- "
            "judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
