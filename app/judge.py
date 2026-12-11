"""Judge engine.

MVP judge is deterministic and rule-based: it splits an output step into
claim sentences and checks how much of each claim's vocabulary is supported
by the retrieved evidence chunks attached to that step. Claims with low
evidence overlap, or containing numbers that never appear in the evidence,
are flagged as unsupported.

This is NOT an LLM judge and makes no accuracy claim. The `Judge` protocol
below is the plug-in point: an LLM-as-judge implementation can implement the
same `judge_step(step) -> JudgeResult` interface later (e.g. calling a model
to score groundedness/relevance) without changing the API or storage.
"""
from __future__ import annotations

import re
from typing import Protocol

from .models import FlaggedClaim, JudgeResult, Step, StepType

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "for", "on", "with",
    "as", "at", "by", "from", "you", "your", "we", "our", "can", "will",
    "may", "must", "should", "if", "than", "then", "so", "such", "into",
    "within", "per", "all", "any", "each", "also", "not", "no", "yes",
}

OVERLAP_THRESHOLD = 0.35


def _tokens(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) > 2 and t not in STOPWORDS
    }


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def split_claims(content: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", content.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3]


class Judge(Protocol):
    name: str

    def judge_step(self, step: Step) -> JudgeResult:
        ...


class RuleBasedJudge:
    """Deterministic evidence-overlap judge (MVP default)."""

    name = "rule-based-v1"

    def __init__(self, threshold: float = OVERLAP_THRESHOLD):
        self.threshold = threshold

    def judge_step(self, step: Step) -> JudgeResult:
        if step.type != StepType.output:
            return JudgeResult(step_id=step.id, judge=self.name)

        evidence_text = " ".join(step.evidence_chunks)
        evidence_tokens = _tokens(evidence_text)
        evidence_numbers = _numbers(evidence_text)
        claims = split_claims(step.content)

        if not claims:
            return JudgeResult(
                step_id=step.id, groundedness_score=1.0, passed=True, judge=self.name
            )

        flagged: list[FlaggedClaim] = []
        overlaps: list[float] = []
        for claim in claims:
            claim_tokens = _tokens(claim)
            if not claim_tokens:
                overlaps.append(1.0)
                continue
            overlap = len(claim_tokens & evidence_tokens) / len(claim_tokens)
            overlaps.append(overlap)

            unsupported_numbers = _numbers(claim) - evidence_numbers
            if unsupported_numbers:
                flagged.append(FlaggedClaim(
                    claim=claim,
                    overlap=round(overlap, 3),
                    reason=(
                        "Number(s) "
                        + ", ".join(sorted(unsupported_numbers))
                        + " not found in retrieved evidence"
                    ),
                ))
            elif not step.evidence_chunks:
                flagged.append(FlaggedClaim(
                    claim=claim,
                    overlap=0.0,
                    reason="No evidence chunks attached to this output step",
                ))
            elif overlap < self.threshold:
                flagged.append(FlaggedClaim(
                    claim=claim,
                    overlap=round(overlap, 3),
                    reason=(
                        f"Low evidence overlap ({overlap:.2f} < {self.threshold}); "
                        "claim is not supported by retrieved chunks"
                    ),
                ))

        score = round(sum(overlaps) / len(overlaps), 3) if overlaps else 1.0
        return JudgeResult(
            step_id=step.id,
            groundedness_score=score,
            flagged_claims=flagged,
            passed=len(flagged) == 0,
            judge=self.name,
        )


class LLMJudge:
    """Plug-in point for a future LLM-as-judge. Not implemented in the MVP."""

    name = "llm-judge (not implemented)"

    def judge_step(self, step: Step) -> JudgeResult:  # pragma: no cover
        raise NotImplementedError(
            "LLM judge is a future plug-in; the MVP uses RuleBasedJudge."
        )
