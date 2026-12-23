"""LLM API-cost audit: grounded, wrong token-pricing maths.

The judge checks whether an answer's numbers appear in the
evidence. It never multiplies a price by a token count. So
"input $2.50 per 1M tokens, output $10 per 1M tokens,
4,000 input tokens and 500 output tokens, cost per request
$15" passes judging whenever 15 is grounded -- even though
the true cost is 4,000 * 2.50 / 1,000,000 + 500 * 10 /
1,000,000 = $0.01 + $0.005 = $0.015. $15 is the per-1M
price read as per-1K, a 1,000x error. The same gap covers
swapping the input and output prices (output usually costs
several times more), forgetting one side entirely, scaling
a daily cost to a month without the requests per day, and
reading the cost per request as requests per dollar instead
of taking its reciprocal.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same
sentence (only sentences in an API-cost context -- a price
per 1K/1M tokens, input/output token counts with a cost,
cost per request, requests per day/dollar, monthly cost --
so unrelated money is not flagged here):

- ``wrong_cost_per_request`` -- input tokens * input price
  + output tokens * output price, each price divided by
  its stated unit (per 1K or per 1M). Per-1M-as-per-1K,
  swapped-price and one-side-forgotten values are named.
- ``wrong_input_cost`` / ``wrong_output_cost`` -- the one
  side alone; quoting the other side, or the whole
  request, is named.
- ``wrong_daily_cost`` -- cost per request * requests
  per day.
- ``wrong_monthly_cost`` -- daily cost * days (30 unless
  the sentence states a day count); forgetting the
  requests per day or the days is named.
- ``wrong_max_requests`` -- floor(budget / cost per
  request); only an overstated maximum is flagged, since
  retries and overhead shrink what fits.
- ``wrong_requests_per_dollar`` -- 1 / cost per request;
  quoting the cost itself is named.
- ``invalid_configuration`` -- a non-positive price,
  requests-per-day or budget, a negative token count, or
  zero tokens on both sides (a free request has no finite
  requests-per-dollar).

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score
(``api_cost_error_rate`` is null then).

Honest scope: stated prices are taken as given -- this
checks arithmetic, not whether a provider really charges
that today. Cached-input discounts, batch-API discounts,
reasoning tokens billed as output, per-request minimums
and currency conversion are not parsed. "About" widens
tolerance to 5%; otherwise tolerance is half a unit of
the last decimal shown.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

API_COST_KINDS = (
    "wrong_cost_per_request",
    "wrong_input_cost",
    "wrong_output_cost",
    "wrong_daily_cost",
    "wrong_monthly_cost",
    "wrong_max_requests",
    "wrong_requests_per_dollar",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|equals?|of|comes?\s+to)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:per\s+(?:1\s*[mk]\b|million|thousand|"
    r"1,?000(?:,?000)?\b)[^.]{0,25}tokens?|"
    r"(?:input|output|prompt)\s+tokens?\b[^.]{0,40}"
    r"(?:\$|cost|price)|"
    r"cost\s+per\s+(?:request|call)|per[-\s]request\s+cost|"
    r"requests?\s+per\s+(?:day|dollar)|"
    r"(?:daily|monthly)\s+(?:api\s+)?cost|"
    r"token\s+(?:price|pricing|cost))\b",
    re.IGNORECASE)

_UNIT = (r"(1\s*m|1\s*k|million|thousand|"
         r"1,?000,?000|1,?000)\b")
_UNIT_SIZES = {"1m": 1_000_000.0, "million": 1_000_000.0,
               "1,000,000": 1_000_000.0,
               "1000000": 1_000_000.0,
               "1k": 1_000.0, "thousand": 1_000.0,
               "1,000": 1_000.0, "1000": 1_000.0}
_MONEY = _APPROX + rf"\$?\s*({_NUM})\s*(cents?|dollars?)?\b"

_PRICE_RE = re.compile(
    r"\b(input|output|prompt)\s+(?:token\s+)?"
    r"(?:price|cost|rate)\b" + _CONN
    + _APPROX + rf"\$?\s*({_NUM})\s*(?:dollars?\s+)?"
    r"(?:per|/)\s*" + _UNIT
    + r"\s*(?:input|output|prompt)?\s*tokens?\b"
    + r"|\$?\s*(" + _NUM + r")\s*(?:dollars?\s+)?"
    r"(?:per|/)\s*" + _UNIT
    + r"\s*(input|output|prompt)\s+tokens?\b"
    + r"|\b(input|output|prompt)\s+tokens?\s+"
    r"(?:cost|are\s+priced\s+at|priced\s+at)\s+"
    + _APPROX + rf"\$?\s*({_NUM})\s*(?:dollars?\s+)?"
    r"(?:per|/)\s*" + _UNIT,
    re.IGNORECASE)
_TOKENS_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*"
    r"(input|output|prompt)\s+tokens?\b"
    rf"|\b(input|output)\s+of\s+({_NUM})\s+tokens?\b",
    re.IGNORECASE)
_REQUESTS_PER_DAY_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s*requests?\s*"
    r"(?:per\s+day|/day|a\s+day)\b"
    rf"|\b({_NUM})\s+daily\s+requests?\b",
    re.IGNORECASE)
_BUDGET_RE = re.compile(
    r"\bbudget\s+of\s+" + _MONEY
    + r"|\$\s*(" + _NUM + r")\s+budget\b"
    + r"|\bwith\s+(?:a\s+)?\$\s*(" + _NUM + r")\b",
    re.IGNORECASE)
_DAYS_RE = re.compile(rf"(?<![\w.])({_NUM})\s*days?\b",
                      re.IGNORECASE)

_PER_REQUEST_RE = re.compile(
    r"\b(?:total\s+)?cost\s+per\s+(?:request|call)\b"
    + _CONN + _MONEY
    + r"|\bper[-\s]request\s+cost\b" + _CONN + _MONEY
    + r"|\beach\s+(?:request|call)\s+costs?\s+" + _MONEY,
    re.IGNORECASE)
_SIDE_COST_RE = re.compile(
    r"\b(input|output|prompt)\s+(?:token\s+)?cost\b"
    + _CONN + _MONEY
    + r"(?!\s*(?:per|/)\s*(?:1\s*[mk]\b|million|thousand|"
    r"1,?000))",
    re.IGNORECASE)
_DAILY_RE = re.compile(
    r"\b(?:daily\s+(?:api\s+)?cost|cost\s+per\s+day)\b"
    + _CONN + _MONEY
    + r"|\bcosts?\s+" + _MONEY + r"\s+per\s+day\b",
    re.IGNORECASE)
_MONTHLY_RE = re.compile(
    r"\b(?:monthly\s+(?:api\s+)?cost|cost\s+per\s+month)\b"
    + _CONN + _MONEY
    + r"|\bcosts?\s+" + _MONEY + r"\s+per\s+month\b",
    re.IGNORECASE)
_MAX_RE = re.compile(
    r"\b(?:maximum|max)\s+requests?\s+(?:is\s+)?"
    + _APPROX + rf"({_NUM})\b"
    + r"|\b(?:maximum|max|at\s+most)\s+(?:of\s+)?"
    + _APPROX + rf"({_NUM})\s*requests?\b"
    + r"|\bcan\s+(?:make|afford|run)\s+"
    + _APPROX + rf"({_NUM})\s*requests?\b",
    re.IGNORECASE)
_PER_DOLLAR_RE = re.compile(
    r"\brequests?\s+per\s+dollar\b" + _CONN
    + _APPROX + rf"({_NUM})\b"
    + rf"|(?<![\w.])({_NUM})\s*requests?\s+per\s+dollar\b",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _money(match):
    """(raw, factor, dollars) from a match ending _MONEY."""
    groups = [g for g in match.groups() if g is not None]
    if groups[-1].lower().startswith("cent"):
        raw, factor = groups[-2], 0.01
    elif groups[-1].lower().startswith("dollar"):
        raw, factor = groups[-2], 1.0
    else:
        raw, factor = groups[-1], 1.0
    return raw, factor, _num(raw) * factor


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    for match in _PRICE_RE.finditer(sentence):
        groups = match.groups()
        side = next(g for g in groups
                    if g and g.lower() in
                    ("input", "output", "prompt")).lower()
        side = "input" if side == "prompt" else side
        rest = [g for g in groups
                if g and g.lower() not in
                ("input", "output", "prompt")]
        raw, unit = rest[0], rest[1].lower().replace(" ", "")
        values[f"{side}_price"] = _num(raw)
        values[f"{side}_unit"] = _UNIT_SIZES[unit]
    for match in _TOKENS_RE.finditer(sentence):
        # "per 1,000 input tokens" is a price unit, not a
        # token count.
        if sentence[:match.start()].rstrip() \
                .lower().endswith("per"):
            continue
        groups = match.groups()
        if groups[0] is not None:
            raw, side = groups[0], groups[1].lower()
        else:
            side, raw = groups[2].lower(), groups[3]
        side = "input" if side == "prompt" else side
        values[f"{side}_tokens"] = _num(raw)
    match = _REQUESTS_PER_DAY_RE.search(sentence)
    if match:
        raw = next(g for g in match.groups() if g is not None)
        values["requests_per_day"] = _num(raw)
    match = _BUDGET_RE.search(sentence)
    if match:
        values["budget"] = _money(match)[2]
    match = _DAYS_RE.search(sentence)
    if match:
        values["days"] = _num(match.group(1))
    labels = {"input_price": "Input price",
              "output_price": "Output price",
              "requests_per_day": "Requests per day",
              "budget": "Budget", "days": "Day count"}
    for field, label in labels.items():
        value = values.get(field)
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{label} of {_fmt(value)} is not "
                f"positive: no such pricing exists")]
    for field in ("input_tokens", "output_tokens"):
        value = values.get(field)
        if value is not None and value < 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"{field.replace('_', ' ').capitalize()} "
                f"of {_fmt(value)} is negative")]
    return values, None


def _side_cost(values, side):
    return values[f"{side}_tokens"] \
        * values[f"{side}_price"] / values[f"{side}_unit"]


def _per_request(values):
    return _side_cost(values, "input") \
        + _side_cost(values, "output")


def _ready(values):
    return {"input_price", "output_price", "input_tokens",
            "output_tokens"} <= values.keys()


def _trap_text(claimed, tolerance, expected, traps):
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and abs(value - expected) > tolerance:
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _verdict(kind, label, claimed_raw, factor, claim,
             approx, expected, unit, workings, traps,
             mode="exact"):
    claimed = _num(claimed_raw) * factor
    tolerance = _tolerance(claimed_raw, factor, expected,
                           approx)
    if mode == "upper":
        correct = claimed <= expected + tolerance
    else:
        correct = abs(claimed - expected) <= tolerance
    if correct:
        return [{"kind": None, "claim": claim}]
    lead = (f"{label} is at most {_fmt(expected)} {unit}"
            if mode == "upper"
            else f"{label} is {_fmt(expected)} {unit}")
    detail = (f"{lead}, not {_fmt(claimed)} {unit} "
              f"({workings})")
    detail += _trap_text(claimed, tolerance, expected,
                         traps)
    return [_issue(kind, claim, detail)]


def _scaled_traps(values, scale):
    """Per-request trap values, scaled to a period."""
    per = _per_request(values)
    swapped = (values["input_tokens"]
               * values["output_price"]
               / values["output_unit"]
               + values["output_tokens"]
               * values["input_price"]
               / values["input_unit"])
    return [
        (per * 1000 * scale,
         "the per-1M price read as per-1K (or the "
         "per-1K price read as per-token) -- a 1,000x "
         "error: divide the price by its stated unit"),
        (per / 1000 * scale,
         "the price divided by 1,000 too much -- a "
         "per-1K price is not per-1M"),
        (swapped * scale,
         "the input and output prices swapped -- "
         "output tokens usually cost several times "
         "the input price"),
        (_side_cost(values, "input") * scale,
         "the input side alone -- output tokens are "
         "billed too"),
        (_side_cost(values, "output") * scale,
         "the output side alone -- input tokens are "
         "billed too"),
    ]


def _workings(values):
    return (
        f"{_fmt(values['input_tokens'])} input tokens * "
        f"${_fmt(values['input_price'])} / "
        f"{_fmt(values['input_unit'])} + "
        f"{_fmt(values['output_tokens'])} output tokens "
        f"* ${_fmt(values['output_price'])} / "
        f"{_fmt(values['output_unit'])}")


def _check_per_request(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values):
        return []
    raw, factor, _ = _money(match)
    return _verdict(
        "wrong_cost_per_request", "Cost per request", raw,
        factor, claim, approx, _per_request(values),
        "dollars", _workings(values),
        _scaled_traps(values, 1.0))


def _check_side_cost(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    side = match.group(1).lower()
    side = "input" if side == "prompt" else side
    other = "output" if side == "input" else "input"
    if not {f"{side}_price", f"{side}_tokens"} \
            <= values.keys():
        return []
    raw, factor, _ = _money(match)
    traps = []
    if _ready(values):
        traps = [
            (_side_cost(values, other),
             f"the {other} side's cost, not the {side} "
             f"side's"),
            (_per_request(values),
             "the whole request (both sides), not the "
             f"{side} side alone"),
            (_side_cost(values, side) * 1000,
             "the per-1M price read as per-1K -- a "
             "1,000x error"),
        ]
    return _verdict(
        f"wrong_{side}_cost",
        f"{side.capitalize()} cost", raw, factor, claim,
        approx, _side_cost(values, side), "dollars",
        f"{_fmt(values[f'{side}_tokens'])} {side} tokens "
        f"* ${_fmt(values[f'{side}_price'])} / "
        f"{_fmt(values[f'{side}_unit'])}", traps)


def _check_daily(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values) \
            or "requests_per_day" not in values:
        return []
    raw, factor, _ = _money(match)
    rpd = values["requests_per_day"]
    traps = _scaled_traps(values, rpd) + [
        (_per_request(values),
         "the cost of one request -- the requests per "
         "day were never multiplied in"),
        (_per_request(values) * rpd * 30,
         "a 30-day month of requests, not one day"),
    ]
    return _verdict(
        "wrong_daily_cost", "Daily cost", raw, factor,
        claim, approx, _per_request(values) * rpd,
        "dollars",
        f"cost per request ${_fmt(_per_request(values))} "
        f"* {_fmt(rpd)} requests/day", traps)


def _check_monthly(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values) \
            or "requests_per_day" not in values:
        return []
    raw, factor, _ = _money(match)
    rpd = values["requests_per_day"]
    days = values.get("days", 30.0)
    traps = _scaled_traps(values, rpd * days) + [
        (_per_request(values) * rpd,
         "one day of requests -- the days in the month "
         "were never multiplied in"),
        (_per_request(values) * days,
         "one request a day for the month -- the "
         "requests per day were never multiplied in"),
    ]
    return _verdict(
        "wrong_monthly_cost", "Monthly cost", raw, factor,
        claim, approx, _per_request(values) * rpd * days,
        "dollars",
        f"cost per request ${_fmt(_per_request(values))} "
        f"* {_fmt(rpd)} requests/day * {_fmt(days)} days",
        traps)


def _check_max(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values) or "budget" not in values:
        return []
    raw = next(g for g in match.groups() if g is not None)
    per = _per_request(values)
    if per <= 0:
        return [_issue(
            "invalid_configuration", claim,
            "Zero input and output tokens make the "
            "request free: no finite maximum fits a "
            "budget")]
    expected = math.floor(values["budget"] / per)
    traps = []
    for side in ("input", "output"):
        side_cost = _side_cost(values, side)
        if side_cost > 0:
            traps.append((
                float(math.floor(
                    values["budget"] / side_cost)),
                f"the sizing on the {side} side alone -- "
                f"both sides are billed per request"))
    return _verdict(
        "wrong_max_requests", "Maximum requests", raw,
        1.0, claim, approx, float(expected), "requests",
        f"floor(budget / cost per request) = "
        f"floor({_fmt(values['budget'])} / "
        f"{_fmt(per)}); retries and overhead shrink "
        f"this further", traps, mode="upper")


def _check_per_dollar(sentence, match, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if not _ready(values):
        return []
    raw = next(g for g in match.groups() if g is not None)
    per = _per_request(values)
    if per <= 0:
        return [_issue(
            "invalid_configuration", claim,
            "Zero input and output tokens make the "
            "request free: requests per dollar is not "
            "finite")]
    traps = [(
        per,
        "the cost per request itself -- requests per "
        "dollar is its reciprocal, 1 / cost")]
    return _verdict(
        "wrong_requests_per_dollar",
        "Requests per dollar", raw, 1.0, claim, approx,
        1.0 / per, "requests",
        f"1 / cost per request = 1 / {_fmt(per)}", traps)


_CHECKS = (
    (_MONTHLY_RE, _check_monthly),
    (_DAILY_RE, _check_daily),
    (_MAX_RE, _check_max),
    (_PER_DOLLAR_RE, _check_per_dollar),
    (_PER_REQUEST_RE, _check_per_request),
    (_SIDE_COST_RE, _check_side_cost),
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
            results.extend(check(
                sentence, match, claim, approx))
    return results


def extract_api_cost(content: str) -> list[dict]:
    """Stated LLM API-cost claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step API-cost issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_api_cost(step.content)
        results.append({
            "step": step,
            "api_cost_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def api_cost(traces, *,
             agent_name: str | None = None,
             tag: str | None = None,
             limit: int = 10) -> dict:
    """Audit output steps for wrong API-cost maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in API_COST_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "api_cost_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["api_cost_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["api_cost_claims_checked"] += checked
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
                "api_cost_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong cost maths
                # is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["api_cost_claims_checked"]
        by_agent.append({
            **agent, "api_cost_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["api_cost_error_rate"] is None,
        -(a["api_cost_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_api_cost_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_api_cost_claims": steps_with_claims,
        "api_cost_claims_checked": claims_checked,
        "api_cost_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "api_cost_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated LLM API-cost claims in output steps "
            "are recomputed from the input/output prices "
            "and token counts stated with them: cost per "
            "request is input tokens * input price / unit "
            "+ output tokens * output price / unit, so "
            "$2.50 per 1M input tokens and $10 per 1M "
            "output tokens for 4,000 input and 500 output "
            "tokens is $0.015, not $15 (the per-1M price "
            "read as per-1K, a 1,000x error) and not the "
            "swapped-price value. Daily cost multiplies "
            "by requests per day, monthly by days too "
            "(30 unless stated), a budget fits "
            "floor(budget / cost per request) requests, "
            "and requests per dollar is 1 / cost per "
            "request. The judge checks that numbers "
            "appear in evidence, never multiplies a price "
            "by a token count, so wrong cost maths passes "
            "judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero -- "
            "when none was stated."),
    }
