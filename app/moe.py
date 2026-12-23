"""Mixture-of-experts audit: grounded, wrong MoE maths.

The judge checks whether an answer's numbers appear in the
evidence. It never counts experts. So "a mixture-of-experts
model with 8 experts, top-2 routing, 1 billion parameters per
expert and 2 billion shared parameters has 10 billion active
parameters per token" passes judging whenever those numbers
are grounded -- even though 10 billion is the *total*
(2 + 8 * 1); only the shared weights plus the 2 routed
experts run per token, so active parameters are
2 + 2 * 1 = 4 billion. That total/active confusion is the
classic MoE interview trap: memory must hold every expert,
compute per token pays only for the routed ones. The same
gap covers forgetting the shared parameters, forgetting
top-k when counting tokens per expert (each token makes k
assignments, so balanced routing gives tokens * k / experts
per expert, not tokens / experts), and quoting expert
capacity without the capacity factor or the round-up.

This audit extracts stated claims from output steps and
recomputes them from the values stated in the same sentence
(only sentences in a mixture-of-experts context):

- ``wrong_total_parameters`` -- shared + layers * experts *
  per-expert parameters. The active count quoted as the
  total and the shared weights forgotten are named.
- ``wrong_active_parameters`` -- shared + layers * top_k *
  per-expert parameters. The total quoted as active, top-k
  forgotten (one expert), and shared forgotten are named.
- ``wrong_active_fraction`` -- active / total, as a fraction
  or a percent. The inactive share and the bare top_k /
  experts expert fraction (which ignores shared weights)
  are named.
- ``wrong_tokens_per_expert`` -- tokens * top_k / experts,
  the balanced-routing expectation. Top-k forgotten and
  experts forgotten are named.
- ``wrong_expert_capacity`` -- ceil(capacity_factor *
  tokens * top_k / experts): capacity is a whole number of
  token slots, so it rounds up. The unrounded value and
  capacity-factor-forgotten value are named.
- ``wrong_routing_assignments`` -- tokens * top_k total
  token-expert assignments; the token count alone (top-k
  forgotten) is named.
- ``invalid_configuration`` -- non-positive or non-integer
  experts/top-k/layers, top_k greater than the number of
  experts, or a non-positive parameter/token/capacity
  value.

Shared parameters are counted only when stated (otherwise
zero), and per-expert parameters are read as per expert per
layer when a layer count is stated, otherwise for the whole
model. Parameter claims may be plain or scaled ("4 billion",
"4B").

Correct claims are counted too, so the error rate has a
denominator: an agent that never states a checkable claim
has none checked, not a perfect score (``moe_error_rate``
is null then).

Honest scope: only explicit forms naming the claim and its
inputs in one sentence are recomputed, for uniform experts
under balanced routing. Shared experts counted inside the
routed pool, fine-grained expert segmentation, router/
embedding parameters not stated as shared, load-balancing
loss, expert parallelism/communication, dropped tokens
beyond the capacity formula, and spelled-out numbers are
not parsed. Tokens per expert is an expectation under
perfect balance, not a prediction for a real router.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

MOE_KINDS = (
    "wrong_total_parameters",
    "wrong_active_parameters",
    "wrong_active_fraction",
    "wrong_tokens_per_expert",
    "wrong_expert_capacity",
    "wrong_routing_assignments",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_CONN = r"\s*(?:is|are|=|:|of|equals?)\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:moe|mixture[-\s]of[-\s]experts|"
    r"routed\s+experts|expert\s+routing)\b",
    re.IGNORECASE)
_SCALE = r"(thousand|million|billion|trillion|[kKmMbBtT])?"
_SCALED = rf"({_NUM})\s*{_SCALE}\b"
_SCALES = {"thousand": 1e3, "million": 1e6,
           "billion": 1e9, "trillion": 1e12,
           "k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}

_TOTAL_RE = re.compile(
    r"\btotal\s+(?:parameter\s+count|parameters?|params?)"
    + _CONN + _APPROX + _SCALED
    + r"|\btotal\s+of\s+" + _APPROX + _SCALED
    + r"\s+(?:parameters?|params?)\b"
    + r"|" + _APPROX + _SCALED
    + r"\s+total\s+(?:parameters?|params?)\b",
    re.IGNORECASE)
_ACTIVE_RE = re.compile(
    r"\bactive\s+(?:parameters?|params?)"
    r"(?:\s+per\s+token)?" + _CONN + _APPROX + _SCALED
    + r"|\bparameters?\s+active\s+per\s+token"
    + _CONN + _APPROX + _SCALED
    + r"|" + _APPROX + _SCALED
    + r"\s+active\s+(?:parameters?|params?)\b",
    re.IGNORECASE)
_FRACTION_RE = re.compile(
    r"\bactive\s+(?:fraction|share|proportion)"
    + _CONN + _APPROX + rf"({_NUM})\s*(%)?"
    + rf"|\b({_NUM})\s*%\s+of\s+(?:the\s+)?"
    r"(?:parameters?|params?)\s+(?:are|is)\s+active\b",
    re.IGNORECASE)
_TPE_RE = re.compile(
    r"\btokens?\s+per\s+expert" + _CONN + _APPROX
    + rf"({_NUM})\b"
    + r"|\beach\s+expert\s+(?:receives?|gets?|processes?|"
    r"handles?)\s+" + _APPROX + rf"({_NUM})\s+tokens?\b"
    + r"|" + _APPROX + rf"({_NUM})\s+tokens?\s+per\s+expert\b",
    re.IGNORECASE)
_CAPACITY_RE = re.compile(
    r"\b(?:expert\s+capacity|capacity\s+per\s+expert)"
    + _CONN + _APPROX + rf"({_NUM})\s*(?:tokens?)?\b"
    + r"|\bcapacity\s+of\s+" + _APPROX
    + rf"({_NUM})\s+tokens?\s+per\s+expert\b",
    re.IGNORECASE)
_ASSIGNMENTS_RE = re.compile(
    r"\b(?:total\s+)?(?:routing|token[-\s]expert)\s+"
    r"assignments?" + _CONN + _APPROX + rf"({_NUM})\b"
    + r"|" + _APPROX + rf"({_NUM})\s+"
    r"(?:routing|token[-\s]expert)\s+assignments?\b",
    re.IGNORECASE)

_EXPERTS_RES = (
    re.compile(
        rf"\b(?:num_experts|number\s+of\s+(?:routed\s+)?"
        rf"experts|experts)\s*(?:is|=|:)\s*({_NUM})\b",
        re.IGNORECASE),
)
_EXPERTS_COUNT_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s+(?:routed\s+)?experts\b",
    re.IGNORECASE)
_TOPK_RES = (
    re.compile(
        rf"\btop[-_\s]?k\s*(?:is|=|:)?\s*({_NUM})\b",
        re.IGNORECASE),
    re.compile(rf"\btop[-_\s]({_NUM})\b", re.IGNORECASE),
    re.compile(
        rf"\b(?:activates?|selects?|uses?|chooses?|"
        rf"routes?\s+(?:each\s+token\s+)?to)\s+"
        rf"({_NUM})\s+experts?\s+per\s+token\b",
        re.IGNORECASE),
    re.compile(rf"\bk\s*=\s*({_NUM})\b", re.IGNORECASE),
)
_EXPERT_PARAMS_RES = (
    re.compile(
        r"\beach\s+expert\s+(?:has|contains?|holds?)\s+"
        + _APPROX + _SCALED + r"\s+(?:parameters?|params?)\b",
        re.IGNORECASE),
    re.compile(
        r"\b(?:per[-\s]expert|expert)\s+"
        r"(?:parameter\s+count|parameters?|params?|size)"
        + _CONN + _APPROX + _SCALED,
        re.IGNORECASE),
    re.compile(
        _SCALED + r"\s+(?:parameters?|params?)\s+per\s+expert\b",
        re.IGNORECASE),
)
_SHARED_RES = (
    re.compile(
        r"\b(?:shared|non[-\s]expert)\s+"
        r"(?:parameter\s+count|parameters?|params?)"
        + _CONN + _APPROX + _SCALED,
        re.IGNORECASE),
    re.compile(
        _SCALED + r"\s+(?:shared|non[-\s]expert)\s+"
        r"(?:parameters?|params?)\b",
        re.IGNORECASE),
)
_LAYERS_RES = (
    re.compile(
        rf"\b(?:num_layers|layers?)\s*(?:is|=|:)\s*({_NUM})\b",
        re.IGNORECASE),
    re.compile(
        rf"(?<![\w.])({_NUM})\s+(?:moe\s+)?layers?\b",
        re.IGNORECASE),
)
_TOKENS_RE = re.compile(
    rf"(?<![\w.])({_NUM})\s+tokens?\b(?!\s+per\s+expert)",
    re.IGNORECASE)
_CAPACITY_FACTOR_RE = re.compile(
    rf"\bcapacity[_\s]factor\s*(?:is|=|:)?\s*({_NUM})\b",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _scaled(groups):
    raw, scale = groups[0], groups[1]
    value = _num(raw)
    factor = _SCALES[scale.lower()] if scale else 1.0
    return value * factor, factor


def _first_scaled(sentence, patterns):
    for pattern in patterns:
        match = pattern.search(sentence)
        if match:
            return _scaled(match.groups())[0]
    return None


def _inputs(sentence, claim):
    """(values, error): stated inputs for one sentence."""
    values = {}
    for pattern in _EXPERTS_RES:
        match = pattern.search(sentence)
        if match:
            values["experts"] = _num(match.group(1))
            break
    if "experts" not in values:
        for match in _EXPERTS_COUNT_RE.finditer(sentence):
            before = sentence[max(0, match.start() - 32):
                              match.start()].lower()
            after = sentence[match.end():match.end() + 16]
            # "activates 2 experts per token" states top-k,
            # not the size of the expert pool.
            if re.search(r"(activat\w*|select\w*|uses?|"
                         r"choos\w*|routes?\b[^.]*to)\s*$",
                         before):
                continue
            if re.match(r"\s+per\s+token\b", after,
                        re.IGNORECASE):
                continue
            values["experts"] = _num(match.group(1))
            break
    for pattern in _TOPK_RES:
        match = pattern.search(sentence)
        if match:
            values["top_k"] = _num(match.group(1))
            break
    expert_params = _first_scaled(
        sentence, _EXPERT_PARAMS_RES)
    if expert_params is not None:
        values["expert_params"] = expert_params
    shared = _first_scaled(sentence, _SHARED_RES)
    if shared is not None:
        values["shared_params"] = shared
    for pattern in _LAYERS_RES:
        match = pattern.search(sentence)
        if match:
            values["layers"] = _num(match.group(1))
            break
    for match in _TOKENS_RE.finditer(sentence):
        before = sentence[max(0, match.start() - 40):
                          match.start()].lower()
        # A claimed capacity / tokens-per-expert value is
        # not the input token count.
        if any(word in before for word in (
                "capacity", "per expert", "each expert")):
            continue
        values["tokens"] = _num(match.group(1))
        break
    match = _CAPACITY_FACTOR_RE.search(sentence)
    if match:
        values["capacity_factor"] = _num(match.group(1))

    for field, label in (
            ("experts", "expert count"),
            ("top_k", "top-k"),
            ("layers", "layer count")):
        value = values.get(field)
        if value is None:
            continue
        if value <= 0 or value != int(value):
            return None, [_issue(
                "invalid_configuration", claim,
                f"MoE {label} of {_fmt(value)} is not a "
                f"positive whole number: routing chooses "
                f"whole experts in whole layers")]
    if values.get("top_k") is not None \
            and values.get("experts") is not None \
            and values["top_k"] > values["experts"]:
        return None, [_issue(
            "invalid_configuration", claim,
            f"MoE top-k of {_fmt(values['top_k'])} "
            f"exceeds the {_fmt(values['experts'])} "
            f"experts available: a token cannot be routed "
            f"to more distinct experts than exist")]
    for field, label in (
            ("expert_params", "per-expert parameter count"),
            ("shared_params", "shared parameter count"),
            ("tokens", "token count"),
            ("capacity_factor", "capacity factor")):
        value = values.get(field)
        if value is not None and value <= 0:
            return None, [_issue(
                "invalid_configuration", claim,
                f"MoE {label} of {_fmt(value)} is not "
                f"positive: no such model or batch exists")]
    return values, None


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


def _totals(values):
    layers = values.get("layers", 1.0)
    shared = values.get("shared_params", 0.0)
    per_expert = values["expert_params"]
    total = shared + layers * values["experts"] * per_expert
    active = None
    if "top_k" in values:
        active = shared + layers * values["top_k"] * per_expert
    return layers, shared, per_expert, total, active


def _check_total(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "experts" not in values \
            or "expert_params" not in values:
        return []
    layers, shared, per_expert, total, active = _totals(values)
    traps = [
        (active,
         "the active count per token, not the total -- "
         "memory must hold every expert even though only "
         "the routed ones run"),
        (total - shared if shared else None,
         "the expert weights alone, shared parameters "
         "forgotten -- shared weights are part of the "
         "model too"),
    ]
    return _verdict(
        "wrong_total_parameters", "Total parameters",
        groups[0], _SCALES[groups[1].lower()]
        if groups[1] else 1.0, claim, approx, total,
        f"shared + layers * experts * per-expert = "
        f"{_fmt(shared)} + {_fmt(layers)} * "
        f"{_fmt(values['experts'])} * {_fmt(per_expert)}",
        traps)


def _check_active(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "experts" not in values or "top_k" not in values \
            or "expert_params" not in values:
        return []
    layers, shared, per_expert, total, active = _totals(values)
    traps = [
        (total,
         "the total parameter count, not the active "
         "count -- only the shared weights plus the "
         "routed experts run per token, the rest sit "
         "in memory"),
        (shared + layers * per_expert
         if values["top_k"] != 1 else None,
         "one expert plus shared, top-k forgotten -- "
         f"each token routes to {_fmt(values['top_k'])} "
         "experts, not one"),
        (active - shared if shared else None,
         "the routed experts alone, shared parameters "
         "forgotten -- shared weights run for every "
         "token"),
    ]
    return _verdict(
        "wrong_active_parameters",
        "Active parameters per token",
        groups[0], _SCALES[groups[1].lower()]
        if groups[1] else 1.0, claim, approx, active,
        f"shared + layers * top_k * per-expert = "
        f"{_fmt(shared)} + {_fmt(layers)} * "
        f"{_fmt(values['top_k'])} * {_fmt(per_expert)}",
        traps)


def _check_fraction(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "experts" not in values or "top_k" not in values \
            or "expert_params" not in values:
        return []
    _layers, shared, _pe, total, active = _totals(values)
    percent = groups[1] == "%" or groups[0] is None
    claimed_raw = groups[0] if groups[0] is not None \
        else groups[2]
    # The "% of parameters are active" form captures the
    # number in the last group; it is always a percent.
    if groups[0] is None:
        percent = True
    expected = active / total * (100 if percent else 1)
    traps = [
        ((1 - active / total) * (100 if percent else 1),
         "the inactive share, not the active share -- "
         "the two sum to the whole model"),
        (values["top_k"] / values["experts"]
         * (100 if percent else 1)
         if shared else None,
         "top_k / experts, the expert fraction -- it "
         "ignores the shared weights, which are always "
         "active, so the active parameter share is "
         "higher"),
    ]
    return _verdict(
        "wrong_active_fraction",
        "Active fraction (percent)" if percent
        else "Active fraction",
        claimed_raw, 1.0, claim, approx, expected,
        f"active / total = {_fmt(active)} / {_fmt(total)}"
        + (" * 100" if percent else ""), traps)


def _check_tokens_per_expert(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "tokens" not in values or "top_k" not in values \
            or "experts" not in values:
        return []
    tokens, top_k = values["tokens"], values["top_k"]
    experts = values["experts"]
    expected = tokens * top_k / experts
    traps = [
        (tokens / experts if top_k != 1 else None,
         "tokens / experts, top-k forgotten -- each "
         f"token makes {_fmt(top_k)} assignments, so "
         "there are more assignments to spread than "
         "tokens"),
        (tokens * top_k,
         "the total assignments, not the per-expert "
         "share -- balanced routing spreads them over "
         "all experts"),
    ]
    return _verdict(
        "wrong_tokens_per_expert", "Tokens per expert",
        groups[0], 1.0, claim, approx, expected,
        f"tokens * top_k / experts = {_fmt(tokens)} * "
        f"{_fmt(top_k)} / {_fmt(experts)}", traps)


def _check_capacity(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "tokens" not in values or "top_k" not in values \
            or "experts" not in values \
            or "capacity_factor" not in values:
        return []
    tokens, top_k = values["tokens"], values["top_k"]
    experts = values["experts"]
    factor = values["capacity_factor"]
    balanced = tokens * top_k / experts
    expected = float(math.ceil(factor * balanced))
    traps = [
        (factor * balanced,
         "the unrounded capacity -- capacity is a "
         "whole number of token slots, so it rounds up"),
        (float(math.ceil(balanced)) if factor != 1 else None,
         "the balanced load, capacity factor forgotten "
         "-- the factor is the headroom above perfect "
         "balance before tokens are dropped"),
        (float(math.ceil(factor * tokens / experts))
         if top_k != 1 else None,
         "capacity with top-k forgotten -- each token "
         "makes multiple assignments that all need "
         "slots"),
    ]
    return _verdict(
        "wrong_expert_capacity", "Expert capacity",
        groups[0], 1.0, claim, approx, expected,
        f"ceil(capacity_factor * tokens * top_k / "
        f"experts) = ceil({_fmt(factor)} * {_fmt(tokens)}"
        f" * {_fmt(top_k)} / {_fmt(experts)})", traps)


def _check_assignments(sentence, groups, claim, approx):
    values, bad = _inputs(sentence, claim)
    if bad is not None:
        return bad
    if "tokens" not in values or "top_k" not in values:
        return []
    tokens, top_k = values["tokens"], values["top_k"]
    traps = [
        (tokens if top_k != 1 else None,
         "the token count, top-k forgotten -- each "
         f"token is assigned to {_fmt(top_k)} experts"),
    ]
    return _verdict(
        "wrong_routing_assignments",
        "Total routing assignments",
        groups[0], 1.0, claim, approx, tokens * top_k,
        f"tokens * top_k = {_fmt(tokens)} * "
        f"{_fmt(top_k)}", traps)


_CHECKS = (
    (_CAPACITY_RE, _check_capacity),
    (_TPE_RE, _check_tokens_per_expert),
    (_FRACTION_RE, _check_fraction),
    (_ACTIVE_RE, _check_active),
    (_TOTAL_RE, _check_total),
    (_ASSIGNMENTS_RE, _check_assignments),
)


def _sentence_claims(sentence: str) -> list[dict]:
    in_context = bool(_CONTEXT_RE.search(sentence)) or (
        re.search(r"\bexperts?\b", sentence, re.IGNORECASE)
        and re.search(r"\btop[-_\s]?\d", sentence,
                      re.IGNORECASE))
    if not in_context:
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
            # Collapse alternative groups: keep the first
            # captured (number, scale/percent) pair, but
            # _check_fraction needs to know which form.
            groups = match.groups()
            if pattern is _FRACTION_RE:
                results.extend(check(
                    sentence, groups, claim, approx))
                continue
            if pattern in (_TOTAL_RE, _ACTIVE_RE):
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


def extract_moe(content: str) -> list[dict]:
    """Stated mixture-of-experts claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step MoE issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_moe(step.content)
        results.append({
            "step": step,
            "moe_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def moe(traces, *, agent_name: str | None = None,
        tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated MoE maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in MOE_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "moe_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["moe_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["moe_claims_checked"] += checked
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
                "moe_claims_checked": checked,
                "error_count": len(result["issues"]),
                "kinds": sorted(
                    {i["kind"] for i in result["issues"]}),
                # Passed judging with wrong MoE maths is
                # the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["moe_claims_checked"]
        by_agent.append({**agent, "moe_error_rate": (
            round(agent["errors"] / checked, 3)
            if checked else None)})
    by_agent.sort(key=lambda a: (
        a["moe_error_rate"] is None,
        -(a["moe_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_moe_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_moe_claims": steps_with_claims,
        "moe_claims_checked": claims_checked,
        "moe_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "moe_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated mixture-of-experts claims in output "
            "steps are recomputed from the expert count, "
            "top-k, per-expert and shared parameters "
            "stated with them: total = shared + experts * "
            "per-expert, active per token = shared + "
            "top_k * per-expert -- so 8 experts, top-2, "
            "1 billion per expert and 2 billion shared is "
            "10 billion total but only 4 billion active, "
            "and quoting 10 billion as active confuses "
            "memory with compute. Tokens per expert under "
            "balanced routing is tokens * top_k / experts "
            "(top-k forgotten understates it), and expert "
            "capacity is ceil(capacity_factor * that). "
            "The judge checks that numbers appear in "
            "evidence, never counts experts, so wrong MoE "
            "maths passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a worst "
            "step is exactly that case. Correct claims "
            "are counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
