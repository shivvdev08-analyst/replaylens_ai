"""Logistic regression audit: odds are not probability.

Logistic claims confuse the three scales the model
moves between: "intercept -1, coefficient 0.5, x = 4,
so the probability is 2.72" passes judging whenever
2.72 is grounded, even though 2.72 is the odds. The
log-odds are z = -1 + 0.5*4 = 1, the probability is
sigmoid(1) = 0.731, the odds are exp(1) = 2.718
(= p/(1-p)), and the odds ratio for a one-unit x
increase is exp(0.5) = 1.649 -- not 0.5 (that is the
change in log-odds) and not 1.5.

This audit extracts stated log-odds, odds, odds-ratio
and probability claims from output steps and
recomputes them from the intercept, coefficient and
x stated in the same sentence:

- ``wrong_log_odds`` -- z = b0 + beta*x; the
  probability or odds quoted as log-odds, beta*x
  (intercept dropped) and b0 + beta (x dropped) are
  named traps.
- ``wrong_odds`` -- exp(z) = p/(1-p); the probability,
  the log-odds and the odds ratio quoted as odds are
  named traps.
- ``wrong_odds_ratio`` -- exp(beta); beta itself (a
  log-odds change, not a ratio) and 1 + beta are
  named traps.
- ``wrong_probability`` -- sigmoid(z); the odds, the
  coefficient and sigmoid(-z) (sign flip) quoted as
  probability are named traps.
- ``invalid_configuration`` -- probability outside
  [0, 1], or odds / odds ratio not positive.

Correct claims are counted too, so the error rate has
a denominator (``logistic_regression_error_rate`` is
null when none was stated). Honest scope: one
predictor, intercept/coefficient/x and the claim in
one sentence; multinomial/ordinal models and
regularised fits are skipped. An odds-ratio claim
needs only the coefficient. "About" widens tolerance
to 5%.
"""
from __future__ import annotations

import math
import re

from .effect_size import _trap_text
from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

LOGISTIC_REGRESSION_KINDS = (
    "wrong_log_odds",
    "wrong_odds",
    "wrong_odds_ratio",
    "wrong_probability",
    "invalid_configuration")

_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_SKIP_RE = re.compile(
    r"multinomial|ordinal|softmax\s+regression|"
    r"ridge|lasso|elastic\s*net|probit",
    re.IGNORECASE)
_INTERCEPT_RE = re.compile(
    r"(?:intercept|b0|beta0|β0)\s*(?:is|was|=|:)?\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_COEF_RE = re.compile(
    r"(?:coefficient|beta(?![0-9])|b1|β1|β(?![0-9]))"
    r"(?:\s+for\s+\w+)?\s*(?:is|was|=|:)?\s*"
    rf"(?P<value>{_NUM})", re.IGNORECASE)
_X_RE = re.compile(
    rf"\bx\s*(?:=|is)\s*(?P<value>{_NUM})", re.IGNORECASE)
_LOG_ODDS_RE = re.compile(
    r"(?:log[-\s]?odds|logit)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_ODDS_RATIO_RE = re.compile(
    r"(?:odds\s+ratio|(?-i:\bOR\b))\s*"
    r"(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_ODDS_RE = re.compile(
    r"(?<![-\w])odds(?!\s+ratio)\s*(?:is|was|=|:)?\s*"
    rf"{_APPROX}(?P<value>{_NUM})", re.IGNORECASE)
_PROB_RE = re.compile(
    r"(?:predicted\s+probability|probability|"
    r"(?-i:\bp\b))\s*(?:is|was|=|:|of)?\s*"
    rf"{_APPROX}(?P<value>{_NUM}\s*%?)", re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _check(results, kind, label, raw, expected, claim,
           approx, workings, traps, percent=False):
    claimed = _num(raw.replace("%", "").strip())
    if percent:
        claimed /= 100.0
    tolerance = _tolerance(
        raw.replace("%", "").strip(), 1.0, expected, approx)
    if percent:
        tolerance /= 100.0
    if abs(claimed - expected) <= tolerance:
        results.append({"kind": None, "claim": claim})
        return
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(
        claimed, max(tolerance, 0.000001), expected, traps)
    results.append(_issue(kind, claim, detail))


def _sentence_claims(sentence: str) -> list[dict]:
    if _SKIP_RE.search(sentence):
        return []
    coef_match = _COEF_RE.search(sentence)
    if coef_match is None:
        return []
    log_odds_match = _LOG_ODDS_RE.search(sentence)
    odds_ratio_match = _ODDS_RATIO_RE.search(sentence)
    odds_match = _ODDS_RE.search(sentence)
    prob_match = _PROB_RE.search(sentence)
    if (log_odds_match is None and odds_ratio_match is None
            and odds_match is None and prob_match is None):
        return []
    beta = _num(coef_match.group("value"))
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    results = []

    # Odds ratio needs only the coefficient.
    if odds_ratio_match is not None:
        raw = odds_ratio_match.group("value")
        claimed = _num(raw)
        if claimed <= 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"an odds ratio of {_fmt(claimed)} is "
                "impossible: exp(beta) is always positive"))
        elif abs(beta) > 700:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a coefficient of {_fmt(beta)} makes "
                "exp(beta) overflow: no finite odds ratio"))
        else:
            _check(
                results, "wrong_odds_ratio", "the odds ratio",
                raw, math.exp(beta), claim, approx,
                f"odds ratio = exp(beta) = exp({_fmt(beta)})",
                [(beta,
                  "beta itself, the change in log-odds "
                  "per unit x -- the odds ratio is "
                  "exp(beta)"),
                 (1.0 + beta,
                  "1 + beta -- exp(beta) is not a "
                  "percentage-style add-on")])

    intercept_match = _INTERCEPT_RE.search(sentence)
    x_match = _X_RE.search(sentence)
    if intercept_match is None or x_match is None:
        return results
    b0 = _num(intercept_match.group("value"))
    x = _num(x_match.group("value"))
    z = b0 + beta * x
    if abs(z) > 700:
        if (log_odds_match is not None or odds_match is not None
                or prob_match is not None):
            results.append(_issue(
                "invalid_configuration", claim,
                f"log-odds of {_fmt(z)} overflow exp(z): "
                "the stated intercept/coefficient/x are "
                "not a usable logistic model"))
        return results
    p_value = _sigmoid(z)
    odds = math.exp(z)
    workings = (
        f"z = {_fmt(b0)} + {_fmt(beta)}*{_fmt(x)} = "
        f"{_fmt(z)}")

    if log_odds_match is not None:
        _check(
            results, "wrong_log_odds", "the log-odds",
            log_odds_match.group("value"), z, claim, approx,
            workings,
            [(p_value,
              "the probability sigmoid(z) quoted as "
              "log-odds -- log-odds are z itself, "
              "before the sigmoid"),
             (odds,
              "the odds exp(z) quoted as log-odds"),
             (beta * x,
              "beta*x with the intercept dropped -- "
              "z = b0 + beta*x"),
             (b0 + beta,
              "b0 + beta with x dropped -- the "
              "coefficient multiplies x")])
    if odds_match is not None:
        raw = odds_match.group("value")
        claimed = _num(raw)
        if claimed <= 0:
            results.append(_issue(
                "invalid_configuration", claim,
                f"odds of {_fmt(claimed)} are impossible: "
                "odds = p/(1-p) are always positive"))
        else:
            _check(
                results, "wrong_odds", "the odds",
                raw, odds, claim, approx,
                f"{workings}, odds = exp(z) = p/(1-p) "
                f"with p = {_fmt(p_value)}",
                [(p_value,
                  "the probability quoted as odds -- "
                  "odds divide p by 1-p"),
                 (z,
                  "the log-odds quoted as odds -- odds "
                  "are exp(z)"),
                 (math.exp(beta) if abs(beta) <= 700 else None,
                  "the odds ratio exp(beta) quoted as "
                  "the odds at this x, exp(z)")])
    if prob_match is not None:
        raw = prob_match.group("value")
        claimed = _num(raw.replace("%", "").strip())
        if "%" in raw:
            claimed /= 100.0
        if claimed < 0 or claimed > 1:
            results.append(_issue(
                "invalid_configuration", claim,
                f"a probability of {_fmt(claimed)} is "
                "impossible: probabilities lie between "
                f"0 and 1 ({workings}, so p = "
                f"sigmoid(z) = {_fmt(p_value)}; "
                f"{_fmt(odds)} would be the odds)"))
        else:
            _check(
                results, "wrong_probability",
                "the probability", raw, p_value, claim,
                approx,
                f"{workings}, p = sigmoid(z)",
                [(odds,
                  "the odds exp(z) quoted as a "
                  "probability -- p = odds/(1+odds)"),
                 (beta,
                  "the coefficient quoted as a "
                  "probability -- beta moves log-odds, "
                  "not probability directly"),
                 (_sigmoid(-z),
                  "sigmoid(-z), a sign flip -- the "
                  "probability uses +z")],
                percent="%" in raw)
    return results


def extract_logistic_regression(content: str) -> list[dict]:
    """Stated log-odds/odds/odds-ratio/probabilities."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step logistic-regression issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_logistic_regression(step.content)
        results.append({
            "step": step,
            "logistic_regression_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def logistic_regression(traces, *,
                        agent_name: str | None = None,
                        tag: str | None = None,
                        limit: int = 10) -> dict:
    """Audit output steps for wrong logistic maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in LOGISTIC_REGRESSION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "logistic_regression_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result[
                "logistic_regression_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["logistic_regression_claims_checked"] \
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
                "logistic_regression_claims_checked": checked,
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
        checked = agent["logistic_regression_claims_checked"]
        by_agent.append({
            **agent, "logistic_regression_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["logistic_regression_error_rate"] is None,
        -(a["logistic_regression_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_logistic_regression_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_logistic_regression_claims":
            steps_with_claims,
        "logistic_regression_claims_checked": claims_checked,
        "logistic_regression_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "logistic_regression_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated log-odds, odds, odds-ratio and "
            "probability claims in output steps are "
            "recomputed from the intercept, coefficient "
            "and x stated with them -- so intercept -1, "
            "coefficient 0.5 and x = 4 give log-odds "
            "z = 1, probability sigmoid(1) = 0.731, "
            "odds exp(1) = 2.718 and odds ratio "
            "exp(0.5) = 1.649, not probability = 2.72 "
            "(that is the odds) or odds ratio = 0.5 "
            "(that is beta, the log-odds change). "
            "Multinomial, ordinal and probit models are "
            "not parsed. The judge checks that numbers "
            "appear in evidence, never recomputes the "
            "sigmoid, so wrong logistic maths passes "
            "judging whenever its numbers are grounded "
            "-- judge_passed=true on a worst step is "
            "exactly that case. Correct claims are "
            "counted, so the rate is null -- not zero "
            "-- when none was stated."),
    }
