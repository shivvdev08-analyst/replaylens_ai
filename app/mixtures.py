"""Mixture audit: grounded volumes, wrong concentration maths.

The judge checks whether an answer's numbers appear in the
evidence. It never weights a concentration by volume. So "mixing
30 litres of a 10% salt solution with 10 litres of a 20% salt
solution gives a 15% salt solution" passes judging whenever 30,
10, 20 and 15 are grounded somewhere -- even though 15% is the
plain average of 10 and 20, and the true mixture is weighted by
volume: (30x10 + 10x20) / 40 = 12.5%. No other audit parses
mixture language: proportions divide part by whole, ratios split
a total, percentage-change compares two values; none combines
two solutions or dilutes one.

This audit extracts stated mixture claims from output steps and
recomputes them:

- ``wrong_mixture_concentration`` -- two solutions mixed; the
  result is the volume-weighted average, not the plain average
  (they only agree when the volumes are equal).
- ``wrong_dilution`` -- adding water spreads the same solute
  over more volume: 40 litres at 20% plus 10 litres of water is
  8/50 = 16%, not 10% (halving the percent needs doubling the
  volume).
- ``wrong_pure_addition`` -- adding pure solute: 40 litres at
  20% plus 10 litres pure is (8+10)/50 = 36%.
- ``wrong_solute_amount`` -- "40 litres of a 20% solution
  contains 10 litres of salt": it contains 8.
- ``impossible_mixture`` -- a concentration above 100%, a
  mixture stronger than its strongest ingredient (or weaker
  than its weakest), dilution that does not weaken, pure
  addition that does not strengthen, or more solute than
  solution.

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable mixture
claim has none checked, not a perfect score
(``mixture_error_rate`` is null then). Rounding to the decimals
shown is honoured and an explicitly approximate claim ("about
13%") gets a 5% tolerance. Litres/millilitres and
kilograms/grams convert exactly.

Honest scope: only explicit forms in one sentence are
recomputed -- two "<volume> of <percent>%" ingredients plus a
stated result percent, water/pure-solute added to one stated
solution plus a result, or one solution plus a stated solute
amount. A bare "the mixture is 15%" states no ingredients and
is not counted. Three or more ingredients, evaporation/repeated
replacement, molarity/moles and spelled-out numbers are not
parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
MIXTURE_KINDS = ("wrong_mixture_concentration", "wrong_dilution",
                 "wrong_pure_addition", "wrong_solute_amount",
                 "impossible_mixture")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)?\s*"
_UNIT = r"(?P<unit>litres?|liters?|millilitres?|milliliters?|ml|"
_UNIT += r"kilograms?|kg|grams?|g)\b"
# Base unit per dimension: litres for volume, kilograms for mass.
_UNIT_BASE = {"litre": 1.0, "liter": 1.0, "millilitre": 0.001,
              "milliliter": 0.001, "ml": 0.001, "kilogram": 1.0,
              "kg": 1.0, "gram": 0.001, "g": 0.001}
_UNIT_DIM = {"litre": "volume", "liter": "volume",
             "millilitre": "volume", "milliliter": "volume",
             "ml": "volume", "kilogram": "mass", "kg": "mass",
             "gram": "mass", "g": "mass"}

_INGREDIENT_RE = re.compile(
    rf"(?P<v>{_NUM})\s*{_UNIT}\s+of\s+(?:an?\s+)?{_APPROX}"
    rf"(?P<p>{_NUM})\s*(?:%|percent)",
    re.IGNORECASE)
_RESULT_RE = re.compile(
    rf"(?:gives?|giving|results?\s+in|produces?|makes?|yields?|"
    rf"mixture\s+is|concentration\s+is|solution\s+is|becomes?)\s+"
    rf"(?:an?\s+)?{_APPROX}(?P<p>{_NUM})\s*(?:%|percent)",
    re.IGNORECASE)
_ADD_WATER_FIRST_RE = re.compile(
    rf"add(?:ing|s|ed)?\s+(?P<w>{_NUM})\s*"
    rf"(?P<wunit>litres?|liters?|millilitres?|milliliters?|ml|"
    rf"kilograms?|kg|grams?|g)\b\s+of\s+water\s+to\s+",
    re.IGNORECASE)
_ADD_PURE_FIRST_RE = re.compile(
    rf"add(?:ing|s|ed)?\s+(?P<w>{_NUM})\s*"
    rf"(?P<wunit>litres?|liters?|millilitres?|milliliters?|ml|"
    rf"kilograms?|kg|grams?|g)\b\s+of\s+pure\s+\w+\s+to\s+",
    re.IGNORECASE)
_ADD_AFTER_RE = re.compile(
    rf"add(?:ing|s|ed)?\s+(?P<w>{_NUM})\s*"
    rf"(?P<wunit>litres?|liters?|millilitres?|milliliters?|ml|"
    rf"kilograms?|kg|grams?|g)\b\s+of\s+(?P<what>water|pure\s+\w+)",
    re.IGNORECASE)
_CONTAINS_RE = re.compile(
    rf"contains?\s+{_APPROX}(?P<v>{_NUM})\s*"
    rf"(?P<unit>litres?|liters?|millilitres?|milliliters?|ml|"
    rf"kilograms?|kg|grams?|g)\b\s+of\s+\w+",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _base(raw: str, unit: str) -> float:
    return (float(raw.replace(",", ""))
            * _UNIT_BASE[unit.lower().rstrip("s")])


def _dim(unit: str) -> str:
    return _UNIT_DIM[unit.lower().rstrip("s")]


def _verdict(claim: str, kind: str, claimed: float, raw: str,
             expected: float, label: str, suffix: str) -> dict:
    decimals = len(raw.lstrip("-").split(".")[1]) if "." in raw else 0
    tolerance = 0.5 * (10 ** -decimals)
    if re.search(r"\b(about|around|roughly|approximately)\b",
                 claim, re.IGNORECASE):
        tolerance = max(tolerance, abs(expected) * 0.05)
    if abs(claimed - expected) <= tolerance + 1e-9:
        return {"kind": None, "claim": claim}
    return {"kind": kind, "claim": claim,
            "detail": (f"{label} is {_fmt(expected)}{suffix}, "
                       f"not {_fmt(claimed)}{suffix}")}


def _impossible(claim: str, detail: str) -> dict:
    return {"kind": "impossible_mixture", "claim": claim,
            "detail": detail}


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    ingredients = list(_INGREDIENT_RE.finditer(sentence))
    result = _RESULT_RE.search(sentence)

    # Water / pure solute added to one stated solution.
    added = None
    kind = None
    for regex, k in ((_ADD_WATER_FIRST_RE, "wrong_dilution"),
                     (_ADD_PURE_FIRST_RE, "wrong_pure_addition")):
        match = regex.search(sentence)
        if match:
            added, kind = match, k
            break
    if added is None:
        match = _ADD_AFTER_RE.search(sentence)
        if match and ingredients and match.start() > ingredients[0].start():
            added = match
            kind = ("wrong_dilution"
                    if match.group("what").lower() == "water"
                    else "wrong_pure_addition")
    if added is not None and len(ingredients) == 1 and result:
        ing = ingredients[0]
        vol = _base(ing.group("v"), ing.group("unit"))
        pct = float(ing.group("p").replace(",", ""))
        extra = _base(added.group("w"), added.group("wunit"))
        raw = result.group("p")
        claimed = float(raw.replace(",", ""))
        if _dim(ing.group("unit")) != _dim(added.group("wunit")):
            return []
        if vol <= 0 or extra <= 0 or pct < 0 or pct > 100:
            return [_impossible(
                claim, "volumes must be positive and a "
                       "concentration cannot exceed 100%")]
        solute = vol * pct / 100
        if kind == "wrong_pure_addition":
            solute += extra
        expected = solute / (vol + extra) * 100
        if claimed > 100 or claimed < 0:
            return [_impossible(
                claim, "a concentration cannot exceed 100%")]
        if kind == "wrong_dilution" and claimed >= pct and pct > 0:
            return [_impossible(
                claim,
                f"adding water cannot keep or raise the "
                f"concentration; it falls to {_fmt(expected)}%, "
                f"not {_fmt(claimed)}%")]
        if kind == "wrong_pure_addition" and claimed <= pct and pct < 100:
            return [_impossible(
                claim,
                f"adding pure solute cannot keep or lower the "
                f"concentration; it rises to {_fmt(expected)}%, "
                f"not {_fmt(claimed)}%")]
        label = ("the diluted concentration (same solute, more "
                 "volume)" if kind == "wrong_dilution" else
                 "the concentration after adding pure solute")
        return [_verdict(claim, kind, claimed, raw, expected,
                         label, "%")]

    # Two solutions mixed: volume-weighted average.
    if len(ingredients) >= 2 and result:
        first, second = ingredients[0], ingredients[1]
        if _dim(first.group("unit")) != _dim(second.group("unit")):
            return []
        v1 = _base(first.group("v"), first.group("unit"))
        v2 = _base(second.group("v"), second.group("unit"))
        p1 = float(first.group("p").replace(",", ""))
        p2 = float(second.group("p").replace(",", ""))
        raw = result.group("p")
        claimed = float(raw.replace(",", ""))
        if v1 <= 0 or v2 <= 0 or not (0 <= p1 <= 100) \
                or not (0 <= p2 <= 100):
            return [_impossible(
                claim, "volumes must be positive and a "
                       "concentration cannot exceed 100%")]
        expected = (v1 * p1 + v2 * p2) / (v1 + v2)
        decimals = len(raw.lstrip("-").split(".")[1]) \
            if "." in raw else 0
        tol = 0.5 * (10 ** -decimals)
        if claimed > max(p1, p2) + tol or claimed < min(p1, p2) - tol:
            return [_impossible(
                claim,
                f"a mixture cannot be stronger than its "
                f"strongest ingredient or weaker than its "
                f"weakest; it is {_fmt(expected)}% (weighted by "
                f"volume), not {_fmt(claimed)}%")]
        return [_verdict(
            claim, "wrong_mixture_concentration", claimed, raw,
            expected,
            "the mixture concentration (weighted by volume, not "
            "the plain average)", "%")]

    # One solution, stated solute amount.
    if len(ingredients) == 1:
        contains = _CONTAINS_RE.search(sentence)
        if contains:
            ing = ingredients[0]
            if _dim(ing.group("unit")) != _dim(contains.group("unit")):
                return []
            vol = _base(ing.group("v"), ing.group("unit"))
            pct = float(ing.group("p").replace(",", ""))
            raw = contains.group("v")
            claimed_base = _base(raw, contains.group("unit"))
            unit = contains.group("unit")
            claimed = float(raw.replace(",", ""))
            if vol <= 0 or pct < 0 or pct > 100:
                return [_impossible(
                    claim, "volumes must be positive and a "
                           "concentration cannot exceed 100%")]
            expected_base = vol * pct / 100
            expected = expected_base / _UNIT_BASE[
                unit.lower().rstrip("s")]
            if claimed_base > vol + 1e-9:
                return [_impossible(
                    claim,
                    f"the solute cannot exceed the whole "
                    f"solution; it is {_fmt(expected)} {unit}, "
                    f"not {_fmt(claimed)} {unit}")]
            return [_verdict(
                claim, "wrong_solute_amount", claimed, raw,
                expected, "the solute amount", f" {unit}")]
    return []


def extract_mixtures(content: str) -> list[dict]:
    """Stated mixture claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.!?])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step mixture issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_mixtures(step.content)
        results.append({
            "step": step,
            "mixture_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def mixtures(traces, *, agent_name: str | None = None,
             tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated mixture claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in MIXTURE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "mixture_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["mixture_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["mixture_claims_checked"]
                agent["mixture_claims_checked"] += result[
                    "mixture_claims_checked"]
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
                "mixture_claims_checked": result[
                    "mixture_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong mixture maths is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["mixture_claims_checked"]
        by_agent.append({**agent, "mixture_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["mixture_error_rate"] is None,
        -(a["mixture_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_mixture_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_mixture_claims": steps_with_claims,
        "mixture_claims_checked": claims_checked,
        "mixture_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "mixture_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated mixture claims in output steps are "
            "recomputed: mixing two solutions weights each "
            "concentration by its volume (30 litres at 10% plus "
            "10 litres at 20% is 12.5%, not the plain average "
            "15%), adding water spreads the same solute over "
            "more volume (40 litres at 20% plus 10 litres of "
            "water is 16%), adding pure solute adds to the "
            "solute, and the solute in a solution is volume x "
            "percent. The judge checks that numbers appear in "
            "evidence, never weights by volume, so wrong "
            "mixture maths passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a worst step "
            "is exactly that case. Only explicit forms in one "
            "sentence are checked; a bare \"the mixture is 15%\" "
            "is not counted. A mixture stronger than its "
            "strongest ingredient, or dilution that does not "
            "weaken, is impossible. Correct claims are counted, "
            "so the rate is null -- not zero -- when none was "
            "stated. Three or more ingredients, evaporation and "
            "spelled-out numbers are not parsed."),
    }
