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


DIRECTIONS = ("suspected_false_positive", "suspected_false_negative")


def disagreement_queue(
    traces: list[Trace],
    direction: str | None = None,
    agent_name: str | None = None,
    tag: str | None = None,
    limit: int = 50,
) -> dict:
    """The review queue behind the agreement rate: every step where a
    human overruled the judge, newest label first.

    /metrics says *how often* humans disagree; fixing the judge needs
    the actual cases — the answer, its evidence, the flagged claims
    (or the pass), and the human's note — split by direction, because
    a suspected false negative (bad answer waved through) is usually
    the expensive one and should be triaged first. ``direction``
    filters to one side; ``agent_name`` is a case-insensitive
    substring and ``tag`` an exact normalised tag, matching the other
    list endpoints. Counts describe the filtered queue, except
    ``labelled_steps``/``agreement_rate`` which describe all labels
    (agreement_rate null until someone labels a step). Agree labels
    never appear: the queue is only verdicts a human overruled.
    """
    tag_needle = "-".join(tag.strip().lower().split()) if tag else None
    items = []
    for trace in traces:
        if agent_name and agent_name.lower() not in trace.agent_name.lower():
            continue
        if tag_needle and tag_needle not in trace.tags:
            continue
        for step in trace.steps:
            result = step.judge_result
            if result is None or result.human_feedback is None:
                continue
            if result.human_feedback.verdict != "disagree":
                continue
            # passed is True/False for judged output steps; a labelled
            # step always has a verdict (labelling unjudged is a 422).
            item_direction = (
                "suspected_false_negative" if result.passed
                else "suspected_false_positive"
            )
            if direction and item_direction != direction:
                continue
            items.append({
                "trace_id": trace.id,
                "step_id": step.id,
                "agent_name": trace.agent_name,
                "trace_input": trace.input,
                "tags": list(trace.tags),
                "direction": item_direction,
                "judge": result.judge,
                "judge_passed": result.passed,
                "groundedness_score": result.groundedness_score,
                "relevance_score": result.relevance_score,
                "instruction_following_score":
                    result.instruction_following_score,
                "answer": step.content,
                "evidence_chunks": list(step.evidence_chunks),
                "flagged_claims": [
                    claim.model_dump() for claim in result.flagged_claims
                ],
                "human_note": result.human_feedback.note,
                "labelled_at": result.human_feedback.created_at.isoformat(),
                "_labelled_at_dt": result.human_feedback.created_at,
            })
    items.sort(key=lambda i: i["_labelled_at_dt"], reverse=True)
    summary = feedback_summary(traces)
    return {
        "labelled_steps": summary["labelled_steps"],
        "agreement_rate": summary["agreement_rate"],
        "disagreements": len(items),
        "suspected_false_positives": sum(
            1 for i in items
            if i["direction"] == "suspected_false_positive"),
        "suspected_false_negatives": sum(
            1 for i in items
            if i["direction"] == "suspected_false_negative"),
        "items": [
            {k: v for k, v in item.items() if not k.startswith("_")}
            for item in items[:limit]
        ],
        "note": (
            "Steps where a human overruled the judge, newest label "
            "first. Disagreeing with a flag = suspected false "
            "positive; disagreeing with a pass = suspected false "
            "negative. One label per verdict, no multi-reviewer "
            "consensus."
        ),
    }
