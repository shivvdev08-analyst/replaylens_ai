"""Judge engine.

MVP judge is deterministic and rule-based: it splits an output step into
claim sentences and checks how much of each claim's vocabulary is supported
by the retrieved evidence chunks attached to that step. Claims with low
evidence overlap, containing numbers that never appear in the evidence, or
naming entities (capitalised proper-noun phrases and acronyms) that never
appear in the evidence, are flagged as unsupported. Entity detection is a
capitalisation heuristic, not NER: it can miss lowercase invented names and
can flag title-case phrasing, which is why the reason names the entity.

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


# Capitalised word, including CamelCase brands (AcmePay). A phrase joins
# such words with small connectors: "Bank of America", "Globex Corporation".
_ENTITY_WORD = r"[A-Z][a-z]+(?:[A-Z][a-z]+)*"
_ENTITY_PHRASE_RE = re.compile(
    rf"\b{_ENTITY_WORD}(?:\s+(?:{_ENTITY_WORD}|of|the|and|de|for))*\b"
)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z]{2,})?\b")
_CONNECTORS = {"of", "the", "and", "de", "for"}
# Words that are capitalised only because they open a sentence.
_SENTENCE_STARTERS = {
    "the", "a", "an", "this", "that", "it", "you", "we", "our", "your",
    "according", "however", "additionally", "also", "note", "overall",
}


def extract_entities(claim: str) -> list[str]:
    """Proper-noun phrases and acronyms named in a claim, in order.

    A single capitalised word opening the claim is skipped: sentence-initial
    capitalisation alone is not evidence of a named entity ("Customers can
    request..."). A multi-word capitalised phrase opening the claim is kept
    ("Acme Corp offers..."), minus a leading sentence-starter word.
    """
    entities: list[str] = []
    seen: set[str] = set()

    def _add(entity: str) -> None:
        key = entity.lower()
        if entity and key not in seen:
            seen.add(key)
            entities.append(entity)

    for match in _ENTITY_PHRASE_RE.finditer(claim):
        words = match.group(0).split()
        while words and words[-1] in _CONNECTORS:
            words.pop()
        at_start = not claim[: match.start()].strip(' "\'\u201c\u201d-*\u2022')
        if at_start:
            if len(words) == 1:
                continue
            if words[0].lower() in _SENTENCE_STARTERS:
                words = words[1:]
                if len(words) == 1 and words[0].lower() in _SENTENCE_STARTERS:
                    continue
        _add(" ".join(words))
    for match in _ACRONYM_RE.finditer(claim):
        _add(match.group(0))
    return entities


def _entity_supported(entity: str, evidence_text: str) -> bool:
    """True if the entity appears in the evidence (case-insensitive).

    Either the whole phrase appears, or every significant word of it does
    (so "New York" is supported by evidence mentioning York and New ...
    separately, but "Acme Corp" is not supported by "Acme" alone).
    """
    evidence_lower = " ".join(evidence_text.lower().split())
    if entity.lower() in evidence_lower:
        return True
    words = [w for w in entity.lower().split() if w not in _CONNECTORS]
    evidence_tokens = set(re.findall(r"[a-z0-9]+", evidence_lower))
    return bool(words) and all(w in evidence_tokens for w in words)


def split_claims(content: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", content.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3]


class Judge(Protocol):
    name: str

    def judge_step(self, step: Step) -> JudgeResult:
        ...


class RuleBasedJudge:
    """Deterministic evidence-overlap judge (MVP default)."""

    name = "rule-based-v2"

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
            unsupported_entities = (
                [
                    e for e in extract_entities(claim)
                    if not _entity_supported(e, evidence_text)
                ]
                if step.evidence_chunks else []
            )
            reasons: list[str] = []
            kinds: list[str] = []
            if unsupported_numbers:
                kinds.append("unsupported_number")
                reasons.append(
                    "Number(s) "
                    + ", ".join(sorted(unsupported_numbers))
                    + " not found in retrieved evidence"
                )
            if unsupported_entities:
                kinds.append("invented_entity")
                reasons.append(
                    "Entit"
                    + ("y " if len(unsupported_entities) == 1 else "ies ")
                    + ", ".join(unsupported_entities)
                    + " not found in retrieved evidence"
                )
            if reasons:
                flagged.append(FlaggedClaim(
                    claim=claim,
                    overlap=round(overlap, 3),
                    reason="; ".join(reasons),
                    kind=(
                        "invented_entity" if "invented_entity" in kinds
                        else kinds[0]
                    ),
                ))
            elif not step.evidence_chunks:
                flagged.append(FlaggedClaim(
                    claim=claim,
                    overlap=0.0,
                    reason="No evidence chunks attached to this output step",
                    kind="missing_evidence",
                ))
            elif overlap < self.threshold:
                flagged.append(FlaggedClaim(
                    claim=claim,
                    overlap=round(overlap, 3),
                    reason=(
                        f"Low evidence overlap ({overlap:.2f} < {self.threshold}); "
                        "claim is not supported by retrieved chunks"
                    ),
                    kind="low_overlap",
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
