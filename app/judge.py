"""Judge engine.

MVP judge is deterministic and rule-based: it splits an output step into
claim sentences and checks how much of each claim's vocabulary is supported
by the retrieved evidence chunks attached to that step. Claims with low
evidence overlap, containing numbers that never appear in the evidence, or
naming entities (capitalised proper-noun phrases and acronyms) that never
appear in the evidence, or reversing the polarity of the best-matching
evidence sentence (a negation flip: "customers cannot request..." against
evidence saying they can), are flagged as unsupported. Numbers carrying a
unit are compared as quantities, so "720 hours" is supported by evidence
saying "30 days" while "30 hours" is not supported by "30 days". Entity detection is a
capitalisation heuristic, not NER: it can miss lowercase invented names and
can flag title-case phrasing, which is why the reason names the entity.

It also scores relevance (share of the request's topic terms the output
addresses) and instruction-following (explicit, mechanically checkable
instructions only: sentence/word limits, bullet/JSON format, quoted
include/exclude terms); both are None when there is nothing to measure.
This is NOT an LLM judge and makes no accuracy claim. The `Judge` protocol
below is the plug-in point: `app/llm_judge.py` implements the same
`judge_step(step, request, instructions) -> JudgeResult` interface against any OpenAI-compatible
endpoint, with this judge as its fallback.

Citation markers ([1], [Source 2]) are stripped before claim checks
(rule-based-v6): a marker's digit is not a claim number, and a valid
citation must not false-flag as an unsupported number. Whether the
marker resolves to a real chunk is the citation audit's job
(app/citations.py), not this judge's.
"""
from __future__ import annotations

import math
import re
from typing import Protocol

from .citations import strip_citations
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


# --- Unit-aware quantities (rule-based-v5) ---------------------------------
# A bare-number check gets units wrong in both directions: it false-flags
# "720 hours" against evidence "30 days" (same duration, different number)
# and false-passes "30 hours" against "30 days" (same number, different
# duration). So a number followed by a known unit is compared as a
# quantity converted to a per-dimension base unit. Only unambiguous units
# are listed: "month" is excluded (28-31 days) and single letters like
# "m"/"s" are excluded (minute vs metre); a year is taken as 365 days.
# Numbers without a unit keep the original bare-number check.
_UNIT_FACTORS: dict[str, tuple[str, float]] = {}
for _dim, _units in {
    "time": {  # base: seconds
        "second": 1, "seconds": 1, "sec": 1, "secs": 1,
        "minute": 60, "minutes": 60, "min": 60, "mins": 60,
        "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600,
        "day": 86400, "days": 86400,
        "week": 604800, "weeks": 604800,
        "year": 31536000, "years": 31536000,
    },
    "length": {  # base: metres
        "millimetre": 0.001, "millimetres": 0.001,
        "millimeter": 0.001, "millimeters": 0.001, "mm": 0.001,
        "centimetre": 0.01, "centimetres": 0.01,
        "centimeter": 0.01, "centimeters": 0.01, "cm": 0.01,
        "metre": 1, "metres": 1, "meter": 1, "meters": 1,
        "kilometre": 1000, "kilometres": 1000,
        "kilometer": 1000, "kilometers": 1000, "km": 1000,
        "inch": 0.0254, "inches": 0.0254,
        "foot": 0.3048, "feet": 0.3048,
        "mile": 1609.344, "miles": 1609.344,
    },
    "mass": {  # base: grams
        "gram": 1, "grams": 1,
        "kilogram": 1000, "kilograms": 1000, "kg": 1000,
        "pound": 453.59237, "pounds": 453.59237,
        "lb": 453.59237, "lbs": 453.59237,
    },
}.items():
    for _unit, _factor in _units.items():
        _UNIT_FACTORS[_unit] = (_dim, _factor)

_QUANTITY_RE = re.compile(
    r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|to)\s*(\d+(?:\.\d+)?))?"
    r"[\s-]*(" + "|".join(sorted(_UNIT_FACTORS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _quantities(text: str) -> list[tuple[str, float, str]]:
    """(dimension, value in base unit, raw label) per quantity in text.

    Ranges ("5-7 days", "5 to 7 days") yield both endpoints.
    """
    found = []
    for m in _QUANTITY_RE.finditer(text):
        dimension, factor = _UNIT_FACTORS[m.group(3).lower()]
        for value in (m.group(1), m.group(2)):
            if value is not None:
                found.append((
                    dimension, float(value) * factor,
                    f"{value} {m.group(3).lower()}",
                ))
    return found


def unsupported_numbers(claim: str, evidence_text: str) -> list[str]:
    """Claim numbers/quantities the evidence does not support, as labels.

    A quantity is supported only by an equal quantity (after conversion)
    in the evidence; the same bare number with a different unit does not
    support it. A bare number is supported by appearing in the evidence,
    as before.
    """
    evidence_quantities = _quantities(evidence_text)
    evidence_numbers = _numbers(evidence_text)
    covered: set[str] = set()
    unsupported: list[str] = []
    for dimension, base_value, label in _quantities(claim):
        covered.add(label.split()[0])
        if not any(
            dim == dimension
            and math.isclose(value, base_value, rel_tol=1e-9, abs_tol=1e-9)
            for dim, value, _ in evidence_quantities
        ):
            unsupported.append(label)
    for number in sorted(_numbers(claim) - covered - evidence_numbers):
        unsupported.append(number)
    return unsupported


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


# --- Negation polarity (rule-based-v4) -------------------------------------
# Word overlap cannot see polarity: "customers cannot request a refund
# within 30 days" overlaps almost perfectly with evidence saying they can.
# So each claim's negation polarity is compared with the best-matching
# evidence *sentence* (not the whole chunk: a chunk can affirm one thing
# and negate another). This is a cue-word heuristic, not scope parsing:
# double negation ("not uncommon") and a negation about an aspect the
# evidence never addresses can still fool it, which is why the flag reason
# quotes the evidence sentence it matched.

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|without|unable|ineligible)\b|n't\b",
    re.IGNORECASE,
)
# A polarity comparison is only meaningful when the claim and the evidence
# sentence are clearly about the same statement.
NEGATION_MIN_OVERLAP = 0.5
_NEGATION_TIE_MARGIN = 0.15


def has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text))


def negation_mismatch(
    claim: str, evidence_chunks: list[str]
) -> str | None:
    """Best-matching evidence sentence if its polarity reverses the claim's.

    Returns None when no evidence sentence matches the claim closely
    enough to compare polarity, or when a comparably close sentence
    agrees with the claim's polarity (the chunk may state both a rule
    and its exception).
    """
    claim_tokens = _tokens(claim)
    if not claim_tokens or not evidence_chunks:
        return None
    scored: list[tuple[float, int, str]] = []
    for chunk in evidence_chunks:
        for sentence in split_claims(chunk):
            shared = len(claim_tokens & _tokens(sentence))
            overlap = shared / len(claim_tokens)
            if overlap >= NEGATION_MIN_OVERLAP and (
                shared >= 3 or overlap == 1.0
            ):
                scored.append((overlap, shared, sentence))
    if not scored:
        return None
    best_overlap = max(s[0] for s in scored)
    claim_negated = has_negation(claim)
    # A close sentence agreeing with the claim supports it, even if an
    # equally close sentence states the opposite rule for another case.
    if any(
        overlap >= best_overlap - _NEGATION_TIE_MARGIN
        and has_negation(sentence) == claim_negated
        for overlap, _shared, sentence in scored
    ):
        return None
    best = max(scored, key=lambda s: (s[0], s[1]))
    return best[2]


# --- Relevance & instruction-following (rule-based-v3) ---------------------
# Both are deterministic heuristics, labelled as such, with the same honesty
# rule as groundedness: when there is nothing to measure (no recorded
# request, or no detectable explicit instruction) the score is None, never
# a fabricated 1.0.

RELEVANCE_THRESHOLD = 0.2

# Question/meta words carry no topic, so they must not dilute relevance:
# "What is the refund policy?" is about {refund, policy}, and a good answer
# is not penalised for not repeating "what".
_REQUEST_META_WORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "does", "did", "done", "long", "much", "many", "please", "tell", "give",
    "answer", "explain", "describe", "list", "write", "respond", "reply",
    "mention", "include", "including", "sentence", "sentences", "word",
    "words", "bullet", "bullets", "json", "briefly", "short", "using",
    "only", "exactly", "format", "question", "following",
}


def relevance_score(request: str | None, content: str) -> float | None:
    """Share of the request's topic terms that the output addresses.

    Topic terms are the request's significant tokens minus question/meta
    words. This is a lexical heuristic, not semantic relevance: a correct
    paraphrase using none of the request's words scores low, which is why
    the flag threshold is deliberately permissive. None when no request
    (or no topic terms) was recorded.
    """
    if not request:
        return None
    topic = _tokens(request) - _REQUEST_META_WORDS
    if not topic:
        return None
    addressed = topic & _tokens(content)
    return round(len(addressed) / len(topic), 3)


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUM = r"(\d+|" + "|".join(_NUMBER_WORDS) + r")"


def _num(text: str) -> int:
    return int(text) if text.isdigit() else _NUMBER_WORDS[text]


def instruction_checks(
    instructions: str | None, content: str
) -> list[tuple[str, bool]]:
    """Detect explicit, mechanically checkable instructions and verify them.

    Returns [(description, satisfied), ...] for each instruction found in
    ``instructions`` (the trace input plus any prompt steps). Only checks
    that can be decided deterministically are supported: sentence/word
    limits, bullet-list and JSON format, and quoted include/exclude terms.
    Anything else ("be friendly", "cite sources") is not guessed at — no
    detectable instruction means an empty list and a None score.
    """
    if not instructions:
        return []
    text = instructions.lower()
    checks: list[tuple[str, bool]] = []

    m = re.search(
        rf"\b(?:in|at most|maximum of|max(?:imum)?|no more than|under|within)"
        rf"\s+{_NUM}\s+sentences?\b"
        rf"|\b{_NUM}\s+sentences?\s+or\s+(?:less|fewer)\b"
        rf"|\b(?:a\s+)?single\s+sentence\b",
        text,
    )
    if m:
        limit = _num(m.group(1) or m.group(2) or "one")
        checks.append((
            f"at most {limit} sentence(s)",
            len(split_claims(content)) <= limit,
        ))

    m = re.search(
        rf"\b(?:in|at most|maximum of|max(?:imum)?|no more than|under|within)"
        rf"\s+{_NUM}\s+words?\b"
        rf"|\b{_NUM}\s+words?\s+or\s+(?:less|fewer)\b",
        text,
    )
    if m:
        limit = _num(m.group(1) or m.group(2))
        checks.append((
            f"at most {limit} words",
            len(re.findall(r"\S+", content)) <= limit,
        ))

    if re.search(r"\bbullet(?:ed)?\s+(?:list|points?)\b", text):
        checks.append((
            "bullet list",
            any(
                line.strip().startswith(("-", "*", "•"))
                for line in content.splitlines()
            ),
        ))

    if re.search(
        r"\b(?:as|in|with|using)\s+json\b|\bjson\s+format\b", text
    ):
        body = content.strip().strip("`")
        if body.lower().startswith("json"):
            body = body[4:].strip()
        try:
            import json as _json
            _json.loads(body)
            valid = True
        except ValueError:
            valid = False
        checks.append(("valid JSON", valid))

    for term in re.findall(
        r"\b(?:do not|don't|never)\s+(?:mention|include|use)\s+"
        r"(?:the\s+(?:word|term)\s+)?[\"'“]([^\"'”]+)[\"'”]",
        text,
    ):
        checks.append((
            f'do not mention "{term}"', term not in content.lower()
        ))
    for term in re.findall(
        r"(?<!not )(?<!n't )\b(?:mention|include)\s+"
        r"(?:the\s+(?:word|term)\s+)?[\"'“]([^\"'”]+)[\"'”]",
        text,
    ):
        # A term already covered by a do-not check is not also required.
        if not any(term in desc for desc, _ in checks):
            checks.append((
                f'mention "{term}"', term in content.lower()
            ))
    return checks


def instruction_following(
    instructions: str | None, content: str
) -> tuple[float | None, list[str]]:
    """(score, failed instruction descriptions); score None if unchecked."""
    checks = instruction_checks(instructions, content)
    if not checks:
        return None, []
    failed = [desc for desc, ok in checks if not ok]
    return round((len(checks) - len(failed)) / len(checks), 3), failed


class Judge(Protocol):
    name: str

    def judge_step(
        self, step: Step, request: str | None = None,
        instructions: str | None = None,
    ) -> JudgeResult:
        """Judge an output step.

        ``request`` is the recorded user input (for relevance);
        ``instructions`` is request + prompt-step text (for explicit
        instruction checks), defaulting to ``request``.
        """
        ...


class RuleBasedJudge:
    """Deterministic evidence-overlap judge (MVP default)."""

    name = "rule-based-v6"

    def __init__(self, threshold: float = OVERLAP_THRESHOLD):
        self.threshold = threshold

    def judge_step(
        self, step: Step, request: str | None = None,
        instructions: str | None = None,
    ) -> JudgeResult:
        if step.type != StepType.output:
            return JudgeResult(step_id=step.id, judge=self.name)

        relevance = relevance_score(request, step.content)
        instruction_score, failed_instructions = instruction_following(
            instructions if instructions is not None else request,
            step.content,
        )

        evidence_text = " ".join(step.evidence_chunks)
        evidence_tokens = _tokens(evidence_text)
        claims = split_claims(step.content)

        if not claims:
            return JudgeResult(
                step_id=step.id, groundedness_score=1.0,
                relevance_score=relevance,
                instruction_following_score=instruction_score,
                passed=True, judge=self.name,
            )

        flagged: list[FlaggedClaim] = []
        overlaps: list[float] = []
        for claim in claims:
            checked = strip_citations(claim)
            claim_tokens = _tokens(checked)
            if not claim_tokens:
                overlaps.append(1.0)
                continue
            overlap = len(claim_tokens & evidence_tokens) / len(claim_tokens)
            overlaps.append(overlap)

            claim_unsupported = unsupported_numbers(checked, evidence_text)
            unsupported_entities = (
                [
                    e for e in extract_entities(checked)
                    if not _entity_supported(e, evidence_text)
                ]
                if step.evidence_chunks else []
            )
            reasons: list[str] = []
            kinds: list[str] = []
            reversed_sentence = negation_mismatch(
                checked, step.evidence_chunks
            )
            if reversed_sentence is not None:
                kinds.append("negation_mismatch")
                reasons.append(
                    "Claim reverses the polarity of the evidence: \""
                    + reversed_sentence + "\""
                )
            if claim_unsupported:
                kinds.append("unsupported_number")
                reasons.append(
                    "Number(s) "
                    + ", ".join(claim_unsupported)
                    + " not supported by retrieved evidence"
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
                    kind=next(
                        k for k in (
                            "invented_entity", "negation_mismatch",
                            "unsupported_number",
                        ) if k in kinds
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

        # Relevance / instruction failures flag the whole output, not a
        # claim sentence: answering the wrong question, or breaking an
        # explicit format instruction, is a failure even when every claim
        # is grounded in evidence.
        if relevance is not None and relevance < RELEVANCE_THRESHOLD:
            flagged.append(FlaggedClaim(
                claim=step.content,
                overlap=relevance,
                reason=(
                    f"Low relevance ({relevance:.2f} < "
                    f"{RELEVANCE_THRESHOLD}): output addresses almost none "
                    "of the request's topic terms"
                ),
                kind="low_relevance",
            ))
        for desc in failed_instructions:
            flagged.append(FlaggedClaim(
                claim=step.content,
                overlap=instruction_score or 0.0,
                reason=f"Instruction not followed: {desc}",
                kind="instruction_violation",
            ))

        score = round(sum(overlaps) / len(overlaps), 3) if overlaps else 1.0
        return JudgeResult(
            step_id=step.id,
            groundedness_score=score,
            relevance_score=relevance,
            instruction_following_score=instruction_score,
            flagged_claims=flagged,
            passed=len(flagged) == 0,
            judge=self.name,
        )


