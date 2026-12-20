"""Bayes audit: grounded numbers, wrong posterior maths.

The judge checks whether an answer's numbers appear in the
evidence. It never applies Bayes' theorem. So with 1%
prevalence, 99% sensitivity and a 5% false-positive rate,
"the probability of disease given a positive test is 99%"
passes judging whenever those numbers are grounded -- even
though the posterior is 0.99*0.01 / (0.99*0.01 + 0.05*0.99)
= 16.7%, not 99%. Confusing P(positive | disease) with
P(disease | positive) is the classic base-rate fallacy, and
it matters for ML/medical answers that quote test accuracy.

This audit extracts stated claims from output steps and
recomputes them:

- ``wrong_posterior`` -- P(A|B) from stated P(B|A), P(A) and
  P(B) (single-letter events, consistent letters required);
  the medical form (prevalence + sensitivity/true-positive
  rate + false-positive rate or specificity -> probability
  of disease given a positive test / posterior probability);
  and prior probability + likelihood ratio -> posterior
  probability (posterior odds = prior odds x LR).
- ``undefined_posterior`` -- conditioning on an impossible
  event: P(B) = 0, or a test that can never come back
  positive (zero sensitivity and zero false positives).
- ``impossible_probability`` -- a stated probability outside
  0..1 (or 0%..100%), which no event can have.

Percent and decimal forms are both read ("16.7%" = 0.167).
Rounding to the decimal places stated is honoured; an
explicitly approximate claim ("about 17%") gets a 5%
tolerance. Correct claims are counted too, so the error
rate has a denominator: an agent that never states a
checkable claim has none checked, not a perfect score
(``bayes_error_rate`` is null then).

Honest scope: only explicit forms stating every input and
the claimed posterior in one sentence (inputs stated
before the claimed posterior) are recomputed.
Multi-hypothesis Bayes, continuous densities, odds stated
without a prior, and spelled-out numbers are not parsed.
"""
from __future__ import annotations

import re

from .models import StepType

_PREVIEW_CHARS = 160
BAYES_KINDS = ("wrong_posterior", "undefined_posterior",
               "impossible_probability")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_PROB = rf"(?P<{{name}}>{_NUM})\s*(?P<{{name}}_pct>%|percent)?"
_APPROX = r"(?:about|around|roughly|approximately)"


def _prob(name: str) -> str:
    return _PROB.format(name=name)


# P(A|B) is/= claimed ; inputs searched separately by letter.
_POSTERIOR_RE = re.compile(
    rf"\bP\(\s*(?P<a>[A-Za-z])\s*\|\s*(?P<b>[A-Za-z])\s*\)\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"{_prob('claimed')}",
    re.IGNORECASE)
_MEDICAL_CLAIM_RE = re.compile(
    rf"\b(?:posterior\s+probability|probability\s+of\s+"
    rf"(?:having\s+)?(?:the\s+)?disease\s+given\s+a?\s*"
    rf"positive(?:\s+test(?:\s+result)?)?|"
    rf"probability\s+that\s+(?:a\s+)?patient\s+has\s+"
    rf"(?:the\s+)?disease\s+given\s+a?\s*positive"
    rf"(?:\s+test(?:\s+result)?)?)\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"{_prob('claimed')}",
    re.IGNORECASE)
_LR_CLAIM_RE = re.compile(
    rf"\bposterior\s+probability\s*"
    rf"(?:=|is|equals?)\s*(?P<approx>{_APPROX})?\s*"
    rf"{_prob('claimed')}",
    re.IGNORECASE)


def _component(sentence: str, labels: str, name: str):
    """First 'label is/= value' probability in the sentence."""
    match = re.search(
        rf"\b(?:{labels})\s*(?:=|is|equals?|of|:)?\s*"
        rf"{_prob(name)}",
        sentence, re.IGNORECASE)
    if not match:
        return None
    return match.group(name), bool(match.group(name + "_pct"))


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else (
        text[:_PREVIEW_CHARS - 1] + "…")


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e18:
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _pct(value: float) -> str:
    return f"{_fmt(value * 100)}%"


def _value(raw: str, is_pct: bool) -> float:
    value = float(raw.replace(",", ""))
    return value / 100 if is_pct else value


def _matches(raw: str, is_pct: bool, claimed: float,
             expected: float, approx: bool) -> bool:
    if approx:
        tolerance = max(abs(expected) * 0.05, 0.01)
    elif "." in raw:
        places = len(raw.split(".", 1)[1].strip())
        tolerance = 0.5 * 10 ** -places + 1e-12
        if is_pct:
            tolerance /= 100
    else:
        tolerance = 0.5 + 1e-12
        if is_pct:
            tolerance /= 100
    return abs(claimed - expected) <= tolerance


def _check(claim, label, expected, raw, is_pct, approx,
           undefined_detail=None):
    claimed = _value(raw, is_pct)
    if claimed < 0 or claimed > 1:
        return {"kind": "impossible_probability", "claim": claim,
                "detail": (f"a probability cannot be outside "
                           f"0 to 1 (0% to 100%), not "
                           f"{_fmt(claimed * 100) if is_pct else _fmt(claimed)}"
                           f"{'%' if is_pct else ''}")}
    if undefined_detail is not None:
        return {"kind": "undefined_posterior", "claim": claim,
                "detail": undefined_detail}
    if _matches(raw, is_pct, claimed, expected, approx):
        return {"kind": None, "claim": claim}
    return {"kind": "wrong_posterior", "claim": claim,
            "detail": (f"{label} is {_fmt(expected)} "
                       f"({_pct(expected)}), not "
                       f"{_fmt(claimed)} ({_pct(claimed)})")}


def _inputs_ok(claim, named):
    """named: [(label, raw, is_pct)] -> error dict or None."""
    for label, raw, is_pct in named:
        value = _value(raw, is_pct)
        if value < 0 or value > 1:
            return {"kind": "impossible_probability",
                    "claim": claim,
                    "detail": (f"{label} cannot be outside 0 to 1 "
                               f"(0% to 100%), not "
                               f"{_fmt(value)} ({_pct(value)})")}
    return None


def _sentence_claims(sentence: str) -> list[dict]:
    claim = _preview(sentence)
    results: list[dict] = []
    taken: list[tuple[int, int]] = []

    def overlaps(span) -> bool:
        return any(span[0] < end and start < span[1]
                   for start, end in taken)

    # 1. Formula form: P(A|B) from P(B|A), P(A), P(B).
    for match in _POSTERIOR_RE.finditer(sentence):
        if overlaps(match.span()):
            continue
        a, b = match.group("a"), match.group("b")
        # Inputs must be stated before the claim: otherwise
        # P(B|A) = 0.9 (an input) is indistinguishable from a
        # claimed posterior, since the formula is symmetric.
        before = sentence[:match.start()]
        likelihood = _component(
            before, rf"P\(\s*{b}\s*\|\s*{a}\s*\)", "lik")
        prior = _component(before, rf"P\(\s*{a}\s*\)", "pri")
        evidence = _component(before, rf"P\(\s*{b}\s*\)", "evi")
        if not (likelihood and prior and evidence):
            continue  # inputs not all stated; nothing to recompute
        taken.append(match.span())
        named = [(f"P({b}|{a})", *likelihood),
                 (f"P({a})", *prior), (f"P({b})", *evidence)]
        error = _inputs_ok(claim, named)
        if error:
            results.append(error)
            continue
        lik, pri, evi = (_value(r, p) for _, r, p in named)
        raw, is_pct = (match.group("claimed"),
                       bool(match.group("claimed_pct")))
        if evi == 0:
            results.append(_check(
                claim, f"P({a}|{b})", 0.0, raw, is_pct,
                bool(match.group("approx")),
                undefined_detail=(
                    f"P({a}|{b}) is undefined when P({b}) = 0 "
                    f"(conditioning on an impossible event), "
                    f"not {_fmt(_value(raw, is_pct))}")))
            continue
        expected = lik * pri / evi
        if expected > 1 + 1e-9:
            results.append({
                "kind": "impossible_probability", "claim": claim,
                "detail": (f"P({b}|{a}) = {_fmt(lik)}, P({a}) = "
                           f"{_fmt(pri)} and P({b}) = {_fmt(evi)} "
                           f"imply P({a}|{b}) = {_fmt(expected)}, "
                           f"outside 0 to 1 -- the stated inputs "
                           f"are inconsistent")})
            continue
        results.append(_check(
            claim, f"P({a}|{b}) = P({b}|{a})P({a})/P({b})",
            expected, raw, is_pct, bool(match.group("approx"))))

    # 2. Medical form: prevalence + sensitivity + FPR/specificity.
    for match in _MEDICAL_CLAIM_RE.finditer(sentence):
        if overlaps(match.span()):
            continue
        prevalence = _component(
            sentence,
            r"prevalence|prior\s+probability|base\s+rate", "prev")
        sensitivity = _component(
            sentence,
            r"sensitivity|true[-\s]positive\s+rate", "sens")
        fpr = _component(
            sentence, r"false[-\s]positive\s+rate", "fpr")
        specificity = _component(sentence, r"specificity", "spec")
        if not (prevalence and sensitivity
                and (fpr or specificity)):
            continue
        taken.append(match.span())
        named = [("prevalence", *prevalence),
                 ("sensitivity", *sensitivity)]
        if fpr:
            named.append(("false positive rate", *fpr))
        else:
            named.append(("specificity", *specificity))
        error = _inputs_ok(claim, named)
        if error:
            results.append(error)
            continue
        prev, sens = _value(*prevalence), _value(*sensitivity)
        false_pos = (_value(*fpr) if fpr
                     else 1 - _value(*specificity))
        raw, is_pct = (match.group("claimed"),
                       bool(match.group("claimed_pct")))
        denominator = sens * prev + false_pos * (1 - prev)
        label = ("probability of disease given a positive test "
                 f"(prevalence {_pct(prev)}, sensitivity "
                 f"{_pct(sens)}, false positive rate "
                 f"{_pct(false_pos)})")
        if denominator == 0:
            results.append(_check(
                claim, label, 0.0, raw, is_pct,
                bool(match.group("approx")),
                undefined_detail=(
                    "the probability of disease given a "
                    "positive test is undefined when the test "
                    "can never come back positive (sensitivity "
                    "and false positive rate both give no "
                    f"positives), not {_fmt(_value(raw, is_pct))}")))
            continue
        results.append(_check(
            claim, label, sens * prev / denominator, raw, is_pct,
            bool(match.group("approx"))))

    # 3. Prior + likelihood ratio -> posterior (odds form).
    for match in _LR_CLAIM_RE.finditer(sentence):
        if overlaps(match.span()):
            continue
        prior = _component(sentence, r"prior\s+probability", "pri")
        lr_match = re.search(
            rf"\blikelihood\s+ratio\s*(?:=|is|equals?|of|:)?\s*"
            rf"(?P<lr>{_NUM})",
            sentence, re.IGNORECASE)
        if not (prior and lr_match):
            continue
        taken.append(match.span())
        error = _inputs_ok(claim, [("prior probability", *prior)])
        if error:
            results.append(error)
            continue
        pri = _value(*prior)
        lr = float(lr_match.group("lr").replace(",", ""))
        raw, is_pct = (match.group("claimed"),
                       bool(match.group("claimed_pct")))
        if lr < 0:
            results.append({
                "kind": "impossible_probability", "claim": claim,
                "detail": (f"a likelihood ratio cannot be "
                           f"negative, not {_fmt(lr)}")})
            continue
        if pri == 1:
            expected = 1.0
        elif pri == 0 or lr == 0:
            expected = 0.0
        else:
            odds = pri / (1 - pri) * lr
            expected = odds / (1 + odds)
        results.append(_check(
            claim,
            f"posterior probability from prior {_pct(pri)} "
            f"and likelihood ratio {_fmt(lr)}",
            expected, raw, is_pct, bool(match.group("approx"))))
    return results


def extract_bayes(content: str) -> list[dict]:
    """Stated Bayes/posterior claims in one output, each checked."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step Bayes issues for one trace."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_bayes(step.content)
        results.append({
            "step": step,
            "bayes_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def bayes(traces, *, agent_name: str | None = None,
          tag: str | None = None, limit: int = 10) -> dict:
    """Audit output steps for wrong stated posterior claims."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {kind: 0 for kind in BAYES_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name, "steps_checked": 0,
            "steps_with_errors": 0,
            "bayes_claims_checked": 0, "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            if result["bayes_claims_checked"]:
                steps_with_claims += 1
                claims_checked += result["bayes_claims_checked"]
                agent["bayes_claims_checked"] += result[
                    "bayes_claims_checked"]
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
                "bayes_claims_checked": result[
                    "bayes_claims_checked"],
                "error_count": len(result["issues"]),
                "kinds": sorted({i["kind"] for i in result["issues"]}),
                # Passed judging with a wrong posterior is the point.
                "judge_passed": (step.judge_result.passed
                                 if step.judge_result else None),
                "examples": result["issues"]})

    steps_with_errors = sum(a["steps_with_errors"]
                            for a in per_agent.values())
    total_errors = sum(by_kind.values())
    by_agent = []
    for agent in per_agent.values():
        checked = agent["bayes_claims_checked"]
        by_agent.append({**agent, "bayes_error_rate": (
            round(agent["errors"] / checked, 3) if checked else None)})
    by_agent.sort(key=lambda a: (
        a["bayes_error_rate"] is None,
        -(a["bayes_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"], w["agent_name"],
                              w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_bayes_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_bayes_claims": steps_with_claims,
        "bayes_claims_checked": claims_checked,
        "bayes_claims_correct": claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "bayes_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated posterior claims in output steps are "
            "recomputed with Bayes' theorem: with prevalence "
            "1%, sensitivity 99% and a 5% false positive rate, "
            "the probability of disease given a positive test "
            "is 16.666667% (0.166667), not 99% -- sensitivity "
            "is P(positive | disease), not P(disease | "
            "positive), and the rare base rate dominates. The "
            "judge checks that numbers appear in evidence, "
            "never applies Bayes' theorem, so a wrong "
            "posterior passes judging whenever its numbers "
            "are grounded -- judge_passed=true on a worst "
            "step is exactly that case. Conditioning on an "
            "impossible event (P(B) = 0) is undefined, and a "
            "probability outside 0% to 100% is impossible. "
            "Rounding to the stated decimal places is "
            "honoured. Correct claims are counted, so the "
            "rate is null -- not zero -- when none was "
            "stated. Multi-hypothesis Bayes and spelled-out "
            "numbers are not parsed."),
    }
