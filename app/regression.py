"""Regression-test runner.

A regression test captures a past failure: the agent input, the expected
behaviour, and the claims the judge originally flagged. Running it means
submitting a *candidate* answer (e.g. from a fixed agent/prompt) and
checking two things:

1. The configured judge passes the candidate against its evidence.
2. The candidate does not repeat any originally flagged claim.

ReplayLens does not call the agent itself — there is no agent endpoint to
call — so the candidate answer is supplied by the caller. That keeps the
runner honest: it verifies a supplied answer, it does not claim to have
re-run the agent. Evidence defaults to the evidence attached to the
original trace's output steps (the evidence the failure was judged
against); callers may supply fresh evidence instead.

Repeated-claim detection is a normalised substring check (case,
whitespace, and surrounding punctuation ignored). It catches a verbatim
repeat of the bad claim, not a paraphrase of it — paraphrases are the
judge's job, via the evidence check.
"""
from __future__ import annotations

import re

from .models import RegressionRun, RegressionTest, Step, StepType, Trace


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).strip(" .!?\"'")


def repeated_flagged_claims(test: RegressionTest, content: str) -> list[str]:
    """Originally flagged claims that appear again in the candidate."""
    candidate = _normalise(content)
    return [
        claim for claim in test.flagged_claims
        if _normalise(claim) and _normalise(claim) in candidate
    ]


def original_evidence(trace: Trace | None) -> list[str]:
    """Evidence from the original trace's output steps, de-duplicated."""
    if trace is None:
        return []
    seen: list[str] = []
    for step in trace.steps:
        if step.type is StepType.output:
            for chunk in step.evidence_chunks:
                if chunk not in seen:
                    seen.append(chunk)
    return seen


def run_regression_test(
    test: RegressionTest,
    content: str,
    evidence_chunks: list[str],
    judge,
) -> RegressionRun:
    """Judge a candidate answer against a regression test.

    ``judge`` is any object with
    ``judge_step(step, request, instructions) -> JudgeResult``; the
    candidate is scored for relevance/instructions against the original
    trace input captured in the test.
    (rule-based or LLM-with-fallback). The run passes only if the judge
    passes the candidate AND no originally flagged claim is repeated.
    """
    candidate_step = Step(
        trace_id=test.trace_id,
        type=StepType.output,
        content=content,
        evidence_chunks=evidence_chunks,
    )
    judge_result = judge.judge_step(
        candidate_step, request=test.input, instructions=test.input
    )
    repeated = repeated_flagged_claims(test, content)
    return RegressionRun(
        regression_test_id=test.id,
        trace_id=test.trace_id,
        content=content,
        evidence_chunks=evidence_chunks,
        judge_result=judge_result,
        repeated_flagged_claims=repeated,
        passed=judge_result.passed is True and not repeated,
    )
