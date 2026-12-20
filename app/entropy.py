"""Entropy audit: grounded numbers, wrong uncertainty maths.

The judge checks whether an answer's numbers appear in the
evidence. It never takes a logarithm. So with the distribution
[0.5, 0.5], "the entropy is 0.5 bits" passes judging whenever
those numbers are grounded -- even though a fair coin carries
exactly 1 bit: H = -sum(p * log2 p) = 1. Entropy, cross-entropy
(the training loss) and perplexity are the numbers an AI answer
quotes to sound precise about uncertainty, and the classic
errors are quoting a probability as the entropy, forgetting
that a uniform distribution over n outcomes has entropy
log2(n) bits (not n), and stating a perplexity below 1.

This audit extracts stated claims from output steps and
recomputes them from the bracketed distribution(s) stated in
the same sentence:

- ``wrong_entropy`` -- H(p) = -sum(p log p); bits by default
  (log base 2), nats when the claim says nats (natural log).
  Zero-probability outcomes contribute 0, so a deterministic
  [1, 0] has entropy 0.
- ``wrong_cross_entropy`` -- H(p, q) = -sum(p log q) from the
  first two distributions stated (true p, predicted q); it is
  never below H(p), with equality only when q = p.
- ``wrong_perplexity`` -- 2 ** H in bits: the effective number
  of equally likely outcomes (fair coin = 2, deterministic = 1).
- ``invalid_distribution`` -- a negative probability, one above
  1, or probabilities that do not sum to 1 (a sum within 0.01
  is read as rounding and normalised).
- ``infinite_cross_entropy`` -- q assigns probability 0 to an
  outcome p says can happen: the loss is infinite, not large.
- ``dimension_mismatch`` -- cross-entropy over distributions
  with different numbers of outcomes.
- ``impossible_value`` -- negative entropy/cross-entropy, or
  perplexity below 1.

Percent distributions ([50%, 50%]) are read. Rounding to the
decimal places stated is honoured; an explicitly approximate
claim ("about 1.6 bits") gets a 5% tolerance. Correct claims
are counted too, so the error rate has a denominator: an agent
that never states a checkable claim has none checked, not a
perfect score (``entropy_error_rate`` is null then).

Honest scope: only explicit forms stating bracketed
distribution(s) and the claimed value in one sentence are
recomputed; entropy uses the first distribution stated,
cross-entropy the first two (p then q). KL divergence,
conditional/joint entropy, perplexity derived from a stated
cross-entropy without a distribution, and spelled-out numbers
are not parsed.
"""
from __future__ import annotations

import math
import re

from .models import StepType

_PREVIEW_CHARS = 160
ENTROPY_KINDS = (
    "wrong_entropy", "wrong_cross_entropy",
    "wrong_perplexity", "invalid_distribution",
    "infinite_cross_entropy", "dimension_mismatch",
    "impossible_value")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_APPROX = r"(?:about|around|roughly|approximately)"
_DIST_RE = re.compile(r"\[([-\d.,%\s]+)\]")

_CLAIM_RES = (
    ("cross_entropy", re.compile(
        r"\bcross[-\s]entropy\b\s*"
        r"(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*"
        r"(?P<unit>bits?|nats?)?",
        re.IGNORECASE)),
    ("entropy", re.compile(
        r"(?<!cross-)(?<!cross )\b(?:shannon\s+)?entropy\b\s*"
        r"(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})\s*"
        r"(?P<unit>bits?|nats?)?",
        re.IGNORECASE)),
    ("perplexity", re.compile(
        r"\bperplexity\b\s*"
        r"(?:=|is|equals?|of|:)?\s*"
        rf"(?P<approx>{_APPROX})?\s*"
        rf"(?P<claimed>{_NUM})",
        re.IGNORECASE)),
)

_LABEL = {"entropy": "Entropy",
          "cross_entropy": "Cross-entropy",
          "perplexity": "Perplexity"}
_KIND = {"entropy": "wrong_entropy",
         "cross_entropy": "wrong_cross_entropy",
         "perplexity": "wrong_perplexity"}


def _distributions(sentence: str) -> list[list[float]]:
    distributions = []
    for match in _DIST_RE.finditer(sentence):
        parts = [p for p in re.split(r"[,\s]+", match.group(1).strip())
                 if p]
        try:
            values = []
            for part in parts:
                if part.endswith("%"):
                    values.append(float(part[:-1]) / 100)
                else:
                    values.append(float(part))
        except ValueError:
            continue
        if values:
            distributions.append(values)
    return distributions


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e18:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _fmt_dist(distribution: list[float]) -> str:
    return "[" + ", ".join(_fmt(v) for v in distribution) + "]"


def _matches(raw: str, claimed: float, expected: float,
             approx: bool) -> bool:
    if approx:
        tolerance = max(abs(expected) * 0.05, 0.01) + 1e-9
    elif "." in raw:
        places = len(raw.split(".", 1)[1].strip())
        tolerance = 0.5 * 10 ** -places + 1e-12
    else:
        tolerance = 0.5 + 1e-12
    return abs(claimed - expected) <= tolerance


def _validate(distribution: list[float]) -> tuple[list[float] | None, str | None]:
    """Normalised distribution, or why it is not one."""
    for value in distribution:
        if value < 0 or value > 1:
            return None, (
                f"{_fmt(value)} in {_fmt_dist(distribution)} is "
                f"not a probability (probabilities lie between "
                f"0 and 1)")
    total = sum(distribution)
    if abs(total - 1) > 0.01:
        return None, (
            f"probabilities in {_fmt_dist(distribution)} sum "
            f"to {_fmt(total)}, not 1, so it is not a "
            f"distribution")
    if total == 0:
        return None, (
            f"probabilities in {_fmt_dist(distribution)} sum "
            f"to 0, not 1, so it is not a distribution")
    return [v / total for v in distribution], None


def _entropy(p: list[float], base: float) -> float:
    return -sum(v * math.log(v, base) for v in p if v > 0)


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    distributions = _distributions(sentence)
    results: list[dict] = []
    for metric, pattern in _CLAIM_RES:
        for match in pattern.finditer(sentence):
            label = _LABEL[metric]
            raw = match.group("claimed")
            approx = bool(match.group("approx"))
            claimed = float(raw.replace(",", ""))
            unit = (match.groupdict().get("unit") or "bits").lower()
            in_nats = unit.startswith("nat")
            base = math.e if in_nats else 2.0
            unit_label = "nats" if in_nats else "bits"

            if metric in ("entropy", "cross_entropy") and claimed < 0:
                results.append({
                    "kind": "impossible_value", "claim": claim,
                    "detail": f"{label} is never negative (0 means "
                              f"no uncertainty); {_fmt(claimed)} "
                              f"{unit_label} is impossible"})
                continue
            if metric == "perplexity" and claimed < 1:
                results.append({
                    "kind": "impossible_value", "claim": claim,
                    "detail": f"Perplexity is 2 raised to the "
                              f"entropy in bits, so it is never "
                              f"below 1 (1 = certain); "
                              f"{_fmt(claimed)} is impossible"})
                continue

            needed = 2 if metric == "cross_entropy" else 1
            if len(distributions) < needed:
                continue
            p, problem = _validate(distributions[0])
            if problem:
                results.append({
                    "kind": "invalid_distribution", "claim": claim,
                    "detail": f"{label} cannot be computed: "
                              f"{problem}"})
                continue

            if metric == "entropy":
                expected = _entropy(p, base)
                basis = (f"-sum(p log p) for "
                         f"{_fmt_dist(distributions[0])}")
            elif metric == "perplexity":
                expected = 2 ** _entropy(p, 2.0)
                basis = (f"2 ** entropy of "
                         f"{_fmt_dist(distributions[0])} "
                         f"({_fmt(_entropy(p, 2.0))} bits)")
            else:  # cross-entropy
                if len(distributions[0]) != len(distributions[1]):
                    results.append({
                        "kind": "dimension_mismatch",
                        "claim": claim,
                        "detail": f"Cross-entropy needs the same "
                                  f"outcomes on both sides, but "
                                  f"{_fmt_dist(distributions[0])} "
                                  f"has {len(distributions[0])} "
                                  f"and "
                                  f"{_fmt_dist(distributions[1])} "
                                  f"has {len(distributions[1])}"})
                    continue
                q, problem = _validate(distributions[1])
                if problem:
                    results.append({
                        "kind": "invalid_distribution",
                        "claim": claim,
                        "detail": f"Cross-entropy cannot be "
                                  f"computed: {problem}"})
                    continue
                if any(pi > 0 and qi == 0
                       for pi, qi in zip(p, q)):
                    results.append({
                        "kind": "infinite_cross_entropy",
                        "claim": claim,
                        "detail": f"Cross-entropy is infinite, "
                                  f"not {_fmt(claimed)} "
                                  f"{unit_label}: the predicted "
                                  f"distribution "
                                  f"{_fmt_dist(distributions[1])} "
                                  f"assigns probability 0 to an "
                                  f"outcome that can happen"})
                    continue
                expected = -sum(
                    pi * math.log(qi, base)
                    for pi, qi in zip(p, q) if pi > 0)
                basis = (f"-sum(p log q) for p = "
                         f"{_fmt_dist(distributions[0])}, q = "
                         f"{_fmt_dist(distributions[1])}")

            if _matches(raw, claimed, expected, approx):
                results.append({"kind": None, "claim": claim})
            else:
                suffix = (f" {unit_label}"
                          if metric != "perplexity" else "")
                results.append({
                    "kind": _KIND[metric], "claim": claim,
                    "detail": f"{label} ({basis}) is "
                              f"{_fmt(expected)}{suffix}, not "
                              f"{_fmt(claimed)}{suffix}"})
    return results


def extract_entropy(content: str) -> list[dict]:
    """Stated entropy claims in one output, checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step entropy issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_entropy(step.content)
        results.append({
            "step": step,
            "entropy_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def entropy(traces, *, agent_name: str | None = None,
            tag: str | None = None,
            limit: int = 10) -> dict:
    """Audit output steps for wrong stated entropy maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in ENTROPY_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "entropy_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["entropy_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["entropy_claims_checked"]
                agent["entropy_claims_checked"] += result[
                    "entropy_claims_checked"]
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
                "entropy_claims_checked": result[
                    "entropy_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with wrong entropy is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["entropy_claims_checked"]
        by_agent.append({**agent, "entropy_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["entropy_error_rate"] is None,
        -(a["entropy_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_entropy_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_entropy_claims": steps_with_claims,
        "entropy_claims_checked": claims_checked,
        "entropy_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "entropy_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated entropy, cross-entropy and perplexity "
            "claims in output steps are recomputed from the "
            "bracketed distribution(s) stated with them: a "
            "fair coin [0.5, 0.5] has entropy exactly 1 bit "
            "(not 0.5), a uniform distribution over n outcomes "
            "has log2(n) bits, and a deterministic [1, 0] has "
            "0. Cross-entropy -sum(p log q) is never below the "
            "entropy of p, and is infinite when q assigns "
            "probability 0 to an outcome that can happen. "
            "Perplexity is 2 ** entropy in bits, so it is "
            "never below 1. The judge checks that numbers "
            "appear in evidence, never takes a logarithm, so "
            "wrong entropy maths passes judging whenever its "
            "numbers are grounded -- judge_passed=true on a "
            "worst step is exactly that case. Rounding to the "
            "stated decimal places is honoured. Correct claims "
            "are counted, so the rate is null -- not zero -- "
            "when none was stated. KL divergence and "
            "conditional entropy are not parsed."),
    }
