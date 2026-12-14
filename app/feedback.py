"""Human feedback on judge verdicts: does a human agree with the judge?

The judge evaluation harness (app/judge_eval.py) scores the rule judge on
hand-labelled synthetic cases. This is the production counterpart: an
operator labels real judged steps agree/disagree, and the agreement rate
says whether the judge's verdicts on *this* traffic can be trusted.
Disagreements split by the judge's outcome, because the two directions
mean different things: disagreeing with a flag suggests a false positive
(good answer flagged), disagreeing with a pass suggests a false negative
(bad answer waved through) — the second is usually the expensive one.

Feedback lives inside the step's JudgeResult, so it persists in both
database stores and travels with trace export/import with no schema
change. Re-judging a step replaces its JudgeResult and therefore clears
the label: the human labelled the old verdict, not the new one.
"""
from __future__ import annotations

from .models import Trace


def feedback_summary(traces: list[Trace]) -> dict:
    """Agreement stats over every human-labelled judged step.

    ``agreement_rate`` is null until at least one step is labelled —
    never an invented 0 or 1 from no labels.
    """
    labelled = [
        step.judge_result
        for trace in traces
        for step in trace.steps
        if step.judge_result is not None
        and step.judge_result.human_feedback is not None
    ]
    agree = sum(
        1 for r in labelled if r.human_feedback.verdict == "agree"
    )
    disagreements = [
        r for r in labelled if r.human_feedback.verdict == "disagree"
    ]
    return {
        "labelled_steps": len(labelled),
        "agree": agree,
        "disagree": len(disagreements),
        "agreement_rate": (
            round(agree / len(labelled), 3) if labelled else None
        ),
        # Direction of disagreement: which judge outcome the human
        # overruled. passed=True overruled = suspected false negative;
        # passed=False overruled = suspected false positive.
        "disagreed_with_pass": sum(
            1 for r in disagreements if r.passed is True
        ),
        "disagreed_with_flag": sum(
            1 for r in disagreements if r.passed is False
        ),
    }
