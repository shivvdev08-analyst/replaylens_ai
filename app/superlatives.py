"""Superlative audit: grounded numbers, wrong "largest".

The judge checks whether an answer's numbers appear in the evidence.
It never orders them. So "60 seats is the largest of 60, 100 and 40
seats" passes judging whenever those numbers are grounded -- even
though 100 is larger. The comparison audit recomputes stated
more/less and ratio claims between two quantities; it deliberately
does not parse superlatives, which rank one value against a set.

This audit extracts stated superlative/ranking claims from output
steps and recomputes them against the set the answer itself states:

- ``wrong_superlative`` -- "60 is the largest of 60, 100 and 40",
  "the smallest of 60, 100 and 40 is 60": the claimed extreme is
  not the extreme of the stated set.
- ``wrong_rank`` -- "100 is the second largest of 100, 60 and 40",
  or a rank beyond the set size ("the fourth largest of 60, 100
  and 40"): the claimed ordinal rank is not the value's rank.
  Tied values share a rank (competition ranking).
- ``tied_superlative`` -- "100 is the largest of 100, 100 and 40":
  the value is an extreme, but not the unique one "the largest"
  claims. "One of the largest" makes no uniqueness claim and is
  not parsed.
- ``incompatible_units`` -- "5 kg is the largest of 5 kg, 10 km and
  2 kg": the set mixes dimensions that cannot be ordered.

Correct claims are counted too, so the error rate has a denominator:
an agent that never states one has none checked, not a perfect score
(``superlative_error_rate`` is null then).

Honest scope: only explicit forms stating the claimed value, the
superlative (optionally with an ordinal rank) and the set of values
are recomputed; a bare "the largest hall" states no values and is
not counted, and neither are named-entity rankings with no numbers
("Hall A is the largest"). Units convert with the unit-conversion
audit's exact factors; bare values inherit the set's single unit
("60, 100 and 40 seats"), while distinct non-convertible nouns
("60 seats, 100 chairs") are skipped rather than guessed at.
Spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType
from .unit_conversions import _UNITS

_PREVIEW_CHARS = 160
SUPERLATIVE_KINDS = ("wrong_superlative", "wrong_rank",
                     "tied_superlative", "incompatible_units")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
# A value with an optional unit/noun ("60 seats", "90%", "2 hours").
# The noun may not be a grammar word that would swallow the claim.
_VALUE = (rf"(?P<v>{_NUM})"
          rf"(?:\s*(?P<u>%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?")
_STOP = {"is", "was", "are", "were", "the", "a", "an", "of", "among",
         "in", "and", "or", "which", "that", "than", "to"}
_HIGH = (r"(?:largest|biggest|highest|greatest|maximum|max|longest|"
         r"heaviest|fastest|oldest|tallest|widest|deepest|hottest|"
         r"warmest|strongest|richest|busiest|fullest)")
_LOW = (r"(?:smallest|lowest|minimum|min|shortest|lightest|slowest|"
        r"youngest|narrowest|shallowest|coldest|coolest|weakest|"
        r"poorest|emptiest|fewest|cheapest)")
_SUPER = rf"(?P<super>{_HIGH}|{_LOW})"
_ORDINAL = (r"(?:(?P<ord>first|second|third|fourth|fifth|sixth|"
            r"seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))\s+)?")
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4,
             "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
             "ninth": 9, "tenth": 10}
_HIGH_WORDS = {"largest", "biggest", "highest", "greatest", "maximum",
               "max", "longest", "heaviest", "fastest", "oldest",
               "tallest", "widest", "deepest", "hottest", "warmest",
               "strongest", "richest", "busiest", "fullest"}

# A stated set: "60, 100 and 40 seats", "60 seats, 100 seats and
# 40 seats", "2 hours, 90 minutes and 30 minutes". At least two
# values, comma/and separated; captured whole and split afterwards.
_SET = (rf"(?P<set>{_NUM}(?:\s*(?:%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?"
        rf"(?:\s*,\s*{_NUM}(?:\s*(?:%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?)+"
        rf"(?:\s*,?\s+(?:and|or)\s+{_NUM}"
        rf"(?:\s*(?:%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?)?"
        rf"|{_NUM}(?:\s*(?:%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?"
        rf"\s+(?:and|or)\s+{_NUM}(?:\s*(?:%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?)")

# "60 seats is the largest of 60, 100 and 40 seats"
_CLAIM_FIRST_RE = re.compile(
    rf"(?<!one of )(?P<claimed>{_NUM})"
    rf"(?:\s*(?P<cu>%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?"
    rf"\s+(?:is|was)\s+the\s+{_ORDINAL}{_SUPER}"
    rf"(?:\s+(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}})?\s+(?:of|among|in)\s+{_SET}",
    re.IGNORECASE)
# "the largest of 60, 100 and 40 seats is 60"
_SUPER_FIRST_RE = re.compile(
    rf"(?<!one of )the\s+{_ORDINAL}{_SUPER}"
    rf"(?:\s+(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}})?\s+(?:of|among|in)\s+{_SET}"
    rf"\s+(?:is|was)\s+(?P<claimed>{_NUM})"
    rf"(?:\s*(?P<cu>%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?",
    re.IGNORECASE)
# "Among 60, 100 and 40 seats, 60 is the largest"
_SET_FIRST_RE = re.compile(
    rf"(?:among|of|in)\s+{_SET}\s*,\s*"
    rf"(?P<claimed>{_NUM})(?:\s*(?P<cu>%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?"
    rf"\s+(?:is|was)\s+the\s+{_ORDINAL}{_SUPER}\b",
    re.IGNORECASE)

_VALUE_RE = re.compile(
    rf"(?P<v>{_NUM})(?:\s*(?P<u>%|(?!(?:and|or|is|was|are|were)\b)[a-z][a-z-]{{1,20}}))?",
    re.IGNORECASE)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS - 1].rstrip() + "…"


def _value(raw: str) -> float:
    return float(raw.replace(",", ""))


def _fmt(value: float) -> str:
    text = f"{value:,.4f}".rstrip("0").rstrip(".")
    return text if text not in ("-0", "") else "0"


def _unit(raw: str | None) -> str | None:
    if not raw:
        return None
    unit = raw.lower()
    return None if unit in _STOP else unit


def _parse_set(raw: str) -> list[tuple[float, str | None]]:
    values = []
    for match in _VALUE_RE.finditer(raw):
        unit = _unit(match.group("u"))
        values.append((_value(match.group("v")), unit))
    return values


def _normalise(claimed: tuple[float, str | None],
               values: list[tuple[float, str | None]]):
    """Values in one comparable scale, or a skip/incompatible marker.

    Returns (claimed_value, [values]) converted to a shared base,
    ``"incompatible"`` for mixed known dimensions, or ``None`` to
    skip (distinct non-convertible nouns -- not guessed at).
    """
    units = {u for _, u in [claimed, *values] if u}
    if len(units) <= 1:
        return claimed[0], [v for v, _ in values], values
    known = {u: _UNITS[u] for u in units if u in _UNITS}
    if len(known) != len(units):
        return None  # e.g. seats vs chairs: different measures
    dimensions = {dim for dim, _ in known.values()}
    if len(dimensions) > 1:
        return "incompatible"
    # Bare values inherit only when there is one unit; with several
    # convertible units a bare value's scale is unknown -- skip.
    if any(u is None for _, u in [claimed, *values]):
        return None

    def base(pair):
        value, unit = pair
        return value * _UNITS[unit][1]

    return base(claimed), [base(pair) for pair in values], values


def extract_superlatives(content: str) -> list[dict]:
    """Stated superlative/ranking claims in one output, each checked."""
    found = []
    for regex in (_CLAIM_FIRST_RE, _SUPER_FIRST_RE, _SET_FIRST_RE):
        for match in regex.finditer(content):
            found.append(match)
    found.sort(key=lambda m: m.start())

    results = []
    covered_until = -1
    for match in found:
        if match.start() < covered_until:
            continue  # same claim seen by two patterns
        covered_until = match.end()
        claim = _preview(match.group(0))
        word = match.group("super").lower()
        high = word in _HIGH_WORDS
        ordinal_raw = match.group("ord")
        if ordinal_raw is None:
            rank_claimed = 1
        elif ordinal_raw.lower() in _ORDINALS:
            rank_claimed = _ORDINALS[ordinal_raw.lower()]
        else:
            rank_claimed = int(re.match(r"\d+", ordinal_raw).group())
        claimed = (_value(match.group("claimed")),
                   _unit(match.group("cu")))
        values = _parse_set(match.group("set"))
        if len(values) < 2:
            continue
        normalised = _normalise(claimed, values)
        if normalised is None:
            continue
        if normalised == "incompatible":
            results.append({
                "kind": "incompatible_units", "claim": claim,
                "detail": ("the stated set mixes units that cannot "
                           "be ordered against each other")})
            continue
        claimed_value, scale, originals = normalised
        ordered = sorted(scale, reverse=high)
        extreme = ordered[0]
        # Detail names the extreme as the answer stated it ("2
        # hours"), not in the converted base scale.
        extreme_pair = originals[scale.index(extreme)]
        stated_units = {u for _, u in [claimed, *originals] if u}
        extreme_unit = extreme_pair[1] or (
            next(iter(stated_units)) if len(stated_units) == 1
            else None)
        extreme_text = _fmt(extreme_pair[0]) + (
            f" {extreme_unit}" if extreme_unit else "")
        claimed_text = _fmt(claimed[0]) + (
            f" {claimed[1]}" if claimed[1] else "")
        # Competition ranking: tied values share the better rank.
        if high:
            rank_actual = 1 + sum(1 for v in scale
                                  if v > claimed_value + 1e-9)
        else:
            rank_actual = 1 + sum(1 for v in scale
                                  if v < claimed_value - 1e-9)
        if rank_claimed > len(scale):
            results.append({
                "kind": "wrong_rank", "claim": claim,
                "detail": (f"rank {rank_claimed} does not exist in "
                           f"a set of {len(scale)} values")})
        elif rank_actual != rank_claimed:
            if rank_claimed == 1:
                results.append({
                    "kind": "wrong_superlative", "claim": claim,
                    "detail": (f"the {word} of the stated set is "
                               f"{extreme_text}, not "
                               f"{claimed_text}")})
            else:
                results.append({
                    "kind": "wrong_rank", "claim": claim,
                    "detail": (f"{claimed_text} ranks "
                               f"{rank_actual} in the stated set, "
                               f"not {rank_claimed}")})
        elif rank_claimed == 1 and sum(
                1 for v in scale
                if abs(v - claimed_value) <= 1e-9) > 1:
            results.append({
                "kind": "tied_superlative", "claim": claim,
                "detail": (f"{claimed_text} is tied for the "
                           f"{word} in the stated set, not the "
                           f"unique {word}")})
        else:
            results.append({"kind": None, "claim": claim})
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step superlative issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_superlatives(step.content)
        results.append({
            "step": step,
            "superlatives_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def superlatives(traces, *, agent_name: str | None = None,
                 tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated superlatives/rankings."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_superlatives = 0
    superlatives_checked = 0
    by_kind = {kind: 0 for kind in SUPERLATIVE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0, "superlatives_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["superlatives_checked"]:
                steps_with_superlatives += 1
                superlatives_checked += result["superlatives_checked"]
                agent["superlatives_checked"] += \
                    result["superlatives_checked"]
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
                "superlatives_checked": result["superlatives_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"]
                                 for i in result["issues"]}),
                # Passed judging with a wrong "largest" is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["superlatives_checked"]
        by_agent.append({**agent, "superlative_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (a["superlative_error_rate"] is None,
                                 -(a["superlative_error_rate"] or 0),
                                 -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif superlatives_checked == 0:
        verdict = "no_superlatives"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_superlatives": steps_with_superlatives,
        "superlatives_checked": superlatives_checked,
        "superlatives_correct": superlatives_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "superlative_error_rate": (
            round(total_errors / superlatives_checked, 3)
            if superlatives_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated superlatives in output steps (\"60 is the "
            "largest of 60, 100 and 40\", \"the smallest of 60, 100 "
            "and 40 is 60\", \"100 is the second largest of 100, 60 "
            "and 40\") are recomputed against the set the answer "
            "itself states. The judge checks that numbers appear "
            "in evidence, never orders them, so a wrong \"largest\" "
            "passes judging whenever the numbers are grounded -- "
            "judge_passed=true on a worst step is exactly that "
            "case. A tied extreme claimed as the unique one is "
            "tied_superlative; \"one of the largest\" is not "
            "parsed. Only explicit forms stating the claimed "
            "value, the superlative and the set are checked; a "
            "bare \"the largest hall\" is not counted. Units "
            "convert with exact factors; distinct non-convertible "
            "nouns are skipped. Correct claims are counted, so "
            "the rate is null -- not zero -- when none was "
            "stated. Spelled-out numbers are not parsed."),
    }
