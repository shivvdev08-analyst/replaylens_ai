"""Cross-validation audit: grounded, swapped fold/training sizes.

The judge checks whether an answer's numbers appear in the
evidence. It never divides. So "with 5-fold cross-validation
on 1,000 rows, each model trains on 200 rows" passes judging
whenever 200 is grounded -- even though each model trains on
the other four folds, 800 rows; 200 is the validation fold
size. Swapping the two is the classic cross-validation
reporting error: it makes the training set look a quarter of
its real size (or the validation fold four times too big),
and every conclusion about data hunger is drawn from the
wrong number. The same gap covers a sample claimed tested
k times (it sits in the validation fold exactly once), a
sample claimed in training k times (it is held out once, so
k-1), and one model claimed for the whole run (k are trained,
one per fold).

This audit extracts stated claims from output steps and
recomputes them from the dataset size N and fold count k
stated in the same sentence (only sentences in a
cross-validation context -- cross-validation/k-fold/fold(s)/
LOOCV/leave-one-out -- so unrelated numbers are not flagged):

- ``wrong_fold_size`` -- validation fold size N/k. When N is
  not divisible by k the folds differ by at most 1, so either
  floor(N/k) or ceil(N/k) is correct. The training size
  N*(k-1)/k named.
- ``wrong_training_size`` -- training size per fold
  N*(k-1)/k (floor/ceil variants accepted when uneven). The
  fold size N/k named: the classic swap.
- ``wrong_times_tested`` -- each sample is in the validation
  fold exactly once across the whole run. k times named.
- ``wrong_times_trained`` -- each sample is in training for
  k-1 folds. k times and once named.
- ``wrong_models_trained`` -- k models are trained, one per
  fold. 1 (and k-1) named.
- ``invalid_configuration`` -- k < 2, k > N, N <= 0, or
  leave-one-out claimed with k != N when both are stated.

Correct claims are counted too, so the error rate has a
denominator (``cross_validation_error_rate`` is null when
none was stated). Honest scope: the stated N and k only --
stratified, grouped and time-series splits, repeated
cross-validation and nested cross-validation are not parsed
(repeated/nested sentences are skipped, since their counts
genuinely differ). Percentages for fold/training share are
accepted (1/k and (k-1)/k). "About" widens tolerance to 5%;
otherwise tolerance is half a unit of the last decimal shown.
"""
from __future__ import annotations

import math
import re

from .entropy import _fmt, _preview
from .kv_cache import _tolerance
from .models import StepType

CROSS_VALIDATION_KINDS = (
    "wrong_fold_size",
    "wrong_training_size",
    "wrong_times_tested",
    "wrong_times_trained",
    "wrong_models_trained",
    "invalid_configuration")

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_WORD_NUMS = {
    "once": 1.0, "twice": 2.0, "one": 1.0, "two": 2.0,
    "three": 3.0, "four": 4.0, "five": 5.0, "six": 6.0,
    "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "eleven": 11.0, "twelve": 12.0}
_COUNT = (rf"(?:{_NUM}|"
          + "|".join(_WORD_NUMS) + r")")
_APPROX_RE = re.compile(
    r"\b(?:about|approximately|approx\.?|around|roughly|~|≈)",
    re.IGNORECASE)
_OPT_CONN = r"\s*(?:is|are|=|:|of)?\s*"
_APPROX = r"(?:about|approximately|approx\.?|around|roughly)?\s*"
_CONTEXT_RE = re.compile(
    r"\b(?:cross[-\s]?validation|k[-\s]?fold|"
    r"\d+[-\s]fold|folds?|loocv|leave[-\s]one[-\s]out)\b",
    re.IGNORECASE)
_SKIP_RE = re.compile(
    r"\b(?:repeated|nested)\b[^.]{0,30}?"
    r"\b(?:cross[-\s]?validation|k[-\s]?fold|cv)\b"
    r"|\b(?:cross[-\s]?validation|k[-\s]?fold)\b[^.]{0,30}?"
    r"\b(?:repeated|nested)\b", re.IGNORECASE)
_LOOCV_RE = re.compile(
    r"\b(?:loocv|leave[-\s]one[-\s]out)\b", re.IGNORECASE)

_N_EXPLICIT_RE = re.compile(
    rf"\bN\s*=\s*({_NUM})\b"
    rf"|\bdataset\s+(?:of|with|has|contains)\s+({_NUM})\b"
    r"(?!\s*-?\s*folds?\b)"
    rf"|\b({_NUM})[-\s]rows?\s+(?:dataset|table)\b",
    re.IGNORECASE)
_N_GENERIC_RE = re.compile(
    rf"\b({_NUM})\s+(?:rows?|samples?|examples?|records?|"
    r"instances?|observations?|data\s*points?)\b",
    re.IGNORECASE)
_K_RE = re.compile(
    rf"\b({_NUM})[-\s]fold\b"
    rf"|\bk\s*=\s*({_NUM})\b"
    rf"|\b({_NUM})\s+folds\b",
    re.IGNORECASE)

_VALUE = _APPROX + rf"({_NUM})\s*(%?)"
_UNIT = (r"(?:\s+(?:rows?|samples?|examples?|records?|"
         r"instances?|observations?|data\s*points?))?"
         r"(?:\s+of\s+(?:the\s+)?(?:data|dataset))?")
_FOLD_SIZE_RE = re.compile(
    r"\b(?:(?:each\s+)?(?:validation\s+|test\s+|"
    r"held[-\s]?out\s+)?fold\s+size"
    r"|validation\s+(?:set|fold)\s+size"
    r"|(?:each\s+)?(?:validation\s+|test\s+)?fold\s+"
    r"(?:has|contains|holds|is)"
    r"|validation\s+(?:set|fold)\s+"
    r"(?:has|contains|holds|is))"
    + _OPT_CONN + _VALUE + _UNIT, re.IGNORECASE)
_FOLD_SHARE_RE = re.compile(
    r"\b(?:fold|validation(?:\s+(?:set|fold))?)\s+share\b"
    + _OPT_CONN + _VALUE, re.IGNORECASE)
_TRAINING_SIZE_RE = re.compile(
    r"\b(?:training\s+(?:set\s+)?size"
    r"|(?:each\s+)?training\s+set\s+"
    r"(?:has|contains|holds|is)"
    r"|(?:each\s+)?model\s+(?:trains|is\s+trained)\s+on"
    r"|(?:each\s+)?fold\s+trains\s+on"
    r"|trains\s+on)"
    + _OPT_CONN + _VALUE + _UNIT, re.IGNORECASE)
_TRAINING_SHARE_RE = re.compile(
    r"\btraining\s+share\b" + _OPT_CONN + _VALUE,
    re.IGNORECASE)
_SAMPLE = (r"each\s+(?:sample|example|row|record|"
           r"observation|data\s*point)")
_TIMES_TESTED_RE = re.compile(
    rf"\b{_SAMPLE}\s+is\s+"
    r"(?:tested|validated|evaluated|held\s+out)\s+"
    rf"(?:exactly\s+)?({_COUNT})(?:\s+times?)?\b"
    rf"|\b{_SAMPLE}\s+(?:is\s+|appears\s+)?in\s+"
    r"(?:the\s+)?(?:validation|test|held[-\s]?out)\s+"
    r"(?:fold|set)\s+"
    rf"(?:exactly\s+)?({_COUNT})(?:\s+times?)?\b",
    re.IGNORECASE)
_TIMES_TRAINED_RE = re.compile(
    rf"\b{_SAMPLE}\s+is\s+"
    r"(?:in\s+(?:the\s+)?training(?:\s+set)?|"
    r"trained\s+on|used\s+for\s+training)\s+"
    rf"(?:exactly\s+)?({_COUNT})(?:\s+times?)?\b",
    re.IGNORECASE)
_MODELS_RE = re.compile(
    rf"\b({_COUNT})\s+models?\s+"
    r"(?:are\s+|were\s+|is\s+)?trained\b"
    rf"|\b(?:train|trains|training|fit|fits|fitting)\s+"
    rf"({_COUNT})\s+models?\b",
    re.IGNORECASE)


def _issue(kind, claim, detail):
    return {"kind": kind, "claim": claim, "detail": detail}


def _num(raw):
    return float(raw.replace(",", ""))


def _count(raw):
    word = _WORD_NUMS.get(raw.lower())
    return word if word is not None else _num(raw)


def _first(match):
    return next(g for g in match.groups() if g is not None)


def _overlaps(span, spans):
    return any(span[0] < end and start < span[1]
               for start, end in spans)


def _inputs(sentence, claim, claim_spans):
    values = {}
    match = _N_EXPLICIT_RE.search(sentence)
    if match and not _overlaps(match.span(), claim_spans):
        values["n"] = _num(_first(match))
    else:
        for match in _N_GENERIC_RE.finditer(sentence):
            if not _overlaps(match.span(), claim_spans):
                values["n"] = _num(match.group(1))
                break
    match = _K_RE.search(sentence)
    explicit_k = _num(_first(match)) if match else None
    loocv = bool(_LOOCV_RE.search(sentence))
    n = values.get("n")
    if explicit_k is not None:
        values["k"] = explicit_k
    elif loocv and n is not None:
        values["k"] = n
    k = values.get("k")
    bad = None
    if n is not None and n <= 0:
        bad = (f"Dataset size of {_fmt(n)} is not positive: "
               f"there is nothing to split into folds")
    elif k is not None and k < 2:
        bad = (f"k of {_fmt(k)} is below 2: cross-validation "
               f"needs at least 2 folds to hold anything out")
    elif n is not None and k is not None and k > n:
        bad = (f"{_fmt(k)} folds on {_fmt(n)} rows: more "
               f"folds than rows, so some folds would be "
               f"empty")
    elif loocv and explicit_k is not None \
            and n is not None and explicit_k != n:
        bad = (f"Leave-one-out on {_fmt(n)} rows means "
               f"k = {_fmt(n)} (one fold per row), not "
               f"k = {_fmt(explicit_k)}")
    if bad:
        return None, [_issue("invalid_configuration",
                             claim, bad)]
    return values, None


def _trap_text(claimed, tolerance, expected_values, traps):
    best = None
    for value, description in traps:
        if value is not None \
                and abs(value - claimed) <= tolerance \
                and all(abs(value - e) > tolerance
                        for e in expected_values):
            gap = abs(value - claimed)
            if best is None or gap < best[0]:
                best = (gap, description)
    return f" -- the claimed value is {best[1]}" \
        if best is not None else ""


def _verdict(kind, label, raw, percent, claim, approx,
             expected_values, workings, traps):
    claimed = _num(raw) / (100.0 if percent else 1.0)
    tolerance = _tolerance(raw, 0.01 if percent else 1.0,
                           expected_values[0], approx)
    if any(abs(claimed - e) <= tolerance
           for e in expected_values):
        return [{"kind": None, "claim": claim}]
    if len(expected_values) == 1:
        shown = _fmt(expected_values[0])
    else:
        shown = " or ".join(_fmt(e) for e in expected_values)
    detail = (f"{label} is {shown}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance,
                         expected_values, traps)
    return [_issue(kind, claim, detail)]


def _count_verdict(kind, label, raw, claim, approx,
                   expected, workings, traps):
    claimed = _count(raw)
    tolerance = _tolerance(
        raw if raw[0].isdigit() or raw[0] == "-" else "1",
        1.0, expected, approx)
    if abs(claimed - expected) <= tolerance:
        return [{"kind": None, "claim": claim}]
    detail = (f"{label} is {_fmt(expected)}, not "
              f"{_fmt(claimed)} ({workings})")
    detail += _trap_text(claimed, tolerance, [expected],
                         traps)
    return [_issue(kind, claim, detail)]


def _sizes(v):
    """(fold sizes, training sizes) allowing uneven folds."""
    n, k = v["n"], v["k"]
    fold = sorted({math.floor(n / k), math.ceil(n / k)})
    training = sorted({n - size for size in fold})
    return fold, training


def _uneven_note(v):
    n, k = v["n"], v["k"]
    if n % k == 0:
        return ""
    return (f"; {_fmt(n)} is not divisible by {_fmt(k)}, "
            f"so folds differ by at most 1")


def _check_fold_size(sentence, match, claim, approx,
                     claim_spans, share=False):
    raw, pct = match.group(1), match.group(2) == "%"
    v, bad = _inputs(sentence, claim, claim_spans)
    if bad is not None:
        return bad
    if share or pct:
        if "k" not in v:
            return []
        k = v["k"]
        percent = pct or _num(raw) > 1
        return _verdict(
            "wrong_fold_size", "Validation fold share",
            raw, percent, claim, approx, [1 / k],
            f"1 / {_fmt(k)} folds",
            [((k - 1) / k,
              "the training share (k-1)/k -- the fold "
              "holds one part in k, the model trains on "
              "the rest")])
    if not {"n", "k"} <= v.keys():
        return []
    fold, training = _sizes(v)
    return _verdict(
        "wrong_fold_size", "Validation fold size",
        raw, pct, claim, approx, fold,
        f"{_fmt(v['n'])} rows / {_fmt(v['k'])} folds"
        + _uneven_note(v),
        [(v["n"] * (v["k"] - 1) / v["k"],
          "the training size N*(k-1)/k -- the validation "
          "fold is the one part held out, N/k")])


def _check_training_size(sentence, match, claim, approx,
                         claim_spans, share=False):
    raw, pct = match.group(1), match.group(2) == "%"
    v, bad = _inputs(sentence, claim, claim_spans)
    if bad is not None:
        return bad
    if share or pct:
        if "k" not in v:
            return []
        k = v["k"]
        percent = pct or _num(raw) > 1
        return _verdict(
            "wrong_training_size", "Training share",
            raw, percent, claim, approx, [(k - 1) / k],
            f"({_fmt(k)} - 1) / {_fmt(k)} folds",
            [(1 / k,
              "the validation fold share 1/k -- each "
              "model trains on the other k-1 folds")])
    if not {"n", "k"} <= v.keys():
        return []
    fold, training = _sizes(v)
    return _verdict(
        "wrong_training_size", "Training size per fold",
        raw, pct, claim, approx, training,
        f"{_fmt(v['n'])} rows * ({_fmt(v['k'])} - 1) / "
        f"{_fmt(v['k'])} folds" + _uneven_note(v),
        [(v["n"] / v["k"],
          "the validation fold size N/k -- each model "
          "trains on the other k-1 folds, not the one "
          "held out")])


def _check_times_tested(sentence, match, claim, approx,
                        claim_spans):
    v, bad = _inputs(sentence, claim, claim_spans)
    if bad is not None:
        return bad
    traps = []
    if "k" in v:
        traps.append(
            (v["k"],
             "k, the number of folds -- each sample sits "
             "in exactly one validation fold, so it is "
             "tested once, not once per fold"))
    return _count_verdict(
        "wrong_times_tested",
        "Times each sample is tested", _first(match),
        claim, approx, 1.0,
        "one validation fold per sample across the run",
        traps)


def _check_times_trained(sentence, match, claim, approx,
                         claim_spans):
    v, bad = _inputs(sentence, claim, claim_spans)
    if bad is not None:
        return bad
    if "k" not in v:
        return []
    k = v["k"]
    traps = [
        (k, "k, the number of folds -- the sample is "
            "held out of its own fold, so it trains in "
            "k-1 folds"),
        (1.0, "once -- that is how often the sample is "
              "tested; it is in training for every other "
              "fold, k-1 times")]
    return _count_verdict(
        "wrong_times_trained",
        "Times each sample is in training", _first(match),
        claim, approx, k - 1,
        f"{_fmt(k)} folds - its own validation fold",
        traps)


def _check_models(sentence, match, claim, approx,
                  claim_spans):
    v, bad = _inputs(sentence, claim, claim_spans)
    if bad is not None:
        return bad
    if "k" not in v:
        return []
    k = v["k"]
    traps = [
        (1.0, "one model -- cross-validation trains a "
              "fresh model per fold, k in total"),
        (k - 1, "k-1 -- that is how many folds each "
                "model trains on; k models are trained, "
                "one per fold")]
    return _count_verdict(
        "wrong_models_trained", "Models trained",
        _first(match), claim, approx, k,
        f"one model per fold, {_fmt(k)} folds", traps)


_CHECKS = (
    (_FOLD_SHARE_RE,
     lambda s, m, c, a, spans: _check_fold_size(
         s, m, c, a, spans, share=True)),
    (_TRAINING_SHARE_RE,
     lambda s, m, c, a, spans: _check_training_size(
         s, m, c, a, spans, share=True)),
    (_FOLD_SIZE_RE, _check_fold_size),
    (_TRAINING_SIZE_RE, _check_training_size),
    (_TIMES_TESTED_RE, _check_times_tested),
    (_TIMES_TRAINED_RE, _check_times_trained),
    (_MODELS_RE, _check_models),
)


def _sentence_claims(sentence: str) -> list[dict]:
    if not _CONTEXT_RE.search(sentence):
        return []
    if _SKIP_RE.search(sentence):
        return []
    claim = _preview(sentence)
    approx = bool(_APPROX_RE.search(sentence))
    found = []
    claimed_spans = []
    for pattern, check in _CHECKS:
        for match in pattern.finditer(sentence):
            if _overlaps(match.span(), claimed_spans):
                continue
            claimed_spans.append(match.span())
            found.append((match, check))
    results = []
    for match, check in found:
        results.extend(check(
            sentence, match, claim, approx, claimed_spans))
    return results


def extract_cross_validation(content: str) -> list[dict]:
    """Stated cross-validation claims in one output."""
    results = []
    for sentence in re.split(r"(?<=[.?!])\s+", content):
        results.extend(_sentence_claims(sentence))
    return results


def scan_trace(trace) -> list[dict]:
    """Per-output-step cross-validation issues."""
    results = []
    for step in trace.steps:
        if step.type != StepType.output:
            continue
        found = extract_cross_validation(step.content)
        results.append({
            "step": step,
            "cross_validation_claims_checked": len(found),
            "issues": [r for r in found if r["kind"]]})
    return results


def cross_validation(traces, *,
                     agent_name: str | None = None,
                     tag: str | None = None,
                     limit: int = 10) -> dict:
    """Audit output steps for wrong cross-validation maths."""
    if agent_name:
        needle = agent_name.lower()
        traces = [t for t in traces
                  if needle in t.agent_name.lower()]
    if tag:
        traces = [t for t in traces if tag in t.tags]

    steps_checked = 0
    steps_with_claims = 0
    claims_checked = 0
    by_kind = {k: 0 for k in CROSS_VALIDATION_KINDS}
    traces_affected: set[str] = set()
    per_agent: dict[str, dict] = {}
    worst: list[dict] = []

    for trace in traces:
        agent = per_agent.setdefault(trace.agent_name, {
            "agent_name": trace.agent_name,
            "steps_checked": 0, "steps_with_errors": 0,
            "cross_validation_claims_checked": 0,
            "errors": 0})
        for result in scan_trace(trace):
            step = result["step"]
            steps_checked += 1
            agent["steps_checked"] += 1
            checked = result["cross_validation_claims_checked"]
            if checked:
                steps_with_claims += 1
                claims_checked += checked
                agent["cross_validation_claims_checked"] \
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
                "cross_validation_claims_checked": checked,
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
        checked = agent["cross_validation_claims_checked"]
        by_agent.append({
            **agent, "cross_validation_error_rate": (
                round(agent["errors"] / checked, 3)
                if checked else None)})
    by_agent.sort(key=lambda a: (
        a["cross_validation_error_rate"] is None,
        -(a["cross_validation_error_rate"] or 0),
        -a["errors"], a["agent_name"]))
    worst.sort(key=lambda w: (-w["error_count"],
                              w["agent_name"], w["trace_id"]))

    if steps_checked == 0:
        verdict = "no_output_steps"
    elif total_errors:
        verdict = "errors_found"
    elif claims_checked == 0:
        verdict = "no_cross_validation_claims"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "total_traces": len(traces),
        "traces_with_errors": len(traces_affected),
        "steps_checked": steps_checked,
        "steps_with_cross_validation_claims":
            steps_with_claims,
        "cross_validation_claims_checked": claims_checked,
        "cross_validation_claims_correct":
            claims_checked - total_errors,
        "steps_with_errors": steps_with_errors,
        "total_errors": total_errors,
        "cross_validation_error_rate": (
            round(total_errors / claims_checked, 3)
            if claims_checked else None),
        "by_kind": by_kind,
        "by_agent": by_agent,
        "worst_steps": worst[:limit],
        "note": (
            "Stated cross-validation claims in output steps "
            "are recomputed from the dataset size N and "
            "fold count k stated with them: the validation "
            "fold is N/k and each model trains on "
            "N*(k-1)/k, so 5-fold cross-validation on "
            "1,000 rows has folds of 200 and training sets "
            "of 800 -- quoting 200 as the training size is "
            "the swap that makes the training set look a "
            "quarter of its real size. Each sample is "
            "tested exactly once, is in training for k-1 "
            "folds, and k models are trained; uneven folds "
            "differ by at most 1. Stated N/k only; "
            "stratified, grouped and time-series splits, "
            "repeated and nested cross-validation are not "
            "parsed. The judge checks that numbers appear "
            "in evidence, never divides, so wrong "
            "cross-validation maths passes judging whenever "
            "its numbers are grounded -- judge_passed=true "
            "on a worst step is exactly that case. Correct "
            "claims are counted, so the rate is null -- "
            "not zero -- when none was stated."),
    }
