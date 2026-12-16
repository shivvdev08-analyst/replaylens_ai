from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _id() -> str:
    return uuid4().hex[:12]


class StepType(str, Enum):
    prompt = "prompt"
    tool = "tool"
    retrieval = "retrieval"
    output = "output"


MAX_TAGS = 20
MAX_TAG_LENGTH = 50


def normalize_tags(tags: list[str]) -> list[str]:
    """Normalise trace tags: trim, lowercase, spaces to '-', dedupe.

    Tags label runs for later filtering (e.g. "prod", "prompt-v2",
    "experiment:rag-2"). Normalising on the way in means the tag filter
    can be an exact match instead of guessing at case/spacing variants.
    Empty tags are dropped; too many/too long raise ValueError (-> 422).
    """
    out: list[str] = []
    for raw in tags:
        tag = "-".join(raw.strip().lower().split())
        if not tag:
            continue
        if len(tag) > MAX_TAG_LENGTH:
            raise ValueError(
                f"tag {tag!r} is longer than {MAX_TAG_LENGTH} characters")
        if tag not in out:
            out.append(tag)
    if len(out) > MAX_TAGS:
        raise ValueError(f"at most {MAX_TAGS} tags per trace")
    return out


class _Tagged(BaseModel):
    tags: list[str] = Field(default_factory=list)

    @field_validator("tags", mode="after")
    @classmethod
    def _normalize(cls, value: list[str]) -> list[str]:
        return normalize_tags(value)


class TraceCreate(_Tagged):
    agent_name: str = Field(min_length=1)
    input: str = Field(min_length=1)
    status: str = "completed"


class StepCreate(BaseModel):
    type: StepType
    content: str = Field(min_length=1)
    evidence_chunks: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0, ge=0)
    cost: float = Field(default=0, ge=0)  # estimated cost in USD, as reported by the agent


class FlaggedClaim(BaseModel):
    claim: str
    overlap: float
    reason: str
    # unsupported_number | invented_entity | missing_evidence | low_overlap |
    # low_relevance | instruction_violation | negation_mismatch |
    # llm_flagged
    # (default keeps judge results persisted before kinds existed readable)
    kind: str = "unsupported_claim"


class HumanFeedback(BaseModel):
    # An operator's label on one judge verdict (see app/feedback.py).
    # Stored inside JudgeResult so it persists/exports with the verdict;
    # re-judging replaces the result and clears the label.
    verdict: str  # "agree" | "disagree"
    note: str = ""
    created_at: datetime = Field(default_factory=_now)


class FeedbackCreate(BaseModel):
    verdict: str = Field(pattern="^(agree|disagree)$")
    note: str = Field(default="", max_length=2000)


class JudgeResult(BaseModel):
    step_id: str
    groundedness_score: Optional[float] = None  # None = not judged (non-output step)
    # None = not applicable (no request recorded / no detectable instruction),
    # never a fabricated 1.0. Defaults keep older persisted results readable.
    relevance_score: Optional[float] = None
    instruction_following_score: Optional[float] = None
    flagged_claims: list[FlaggedClaim] = Field(default_factory=list)
    passed: Optional[bool] = None
    judge: str = "rule-based-v6"
    # None = no human has labelled this verdict (default keeps older
    # persisted results readable).
    human_feedback: Optional[HumanFeedback] = None


class Step(BaseModel):
    id: str = Field(default_factory=_id)
    trace_id: str
    type: StepType
    content: str
    evidence_chunks: list[str] = Field(default_factory=list)
    latency_ms: float = 0
    cost: float = 0
    created_at: datetime = Field(default_factory=_now)
    judge_result: Optional[JudgeResult] = None


class Trace(_Tagged):
    id: str = Field(default_factory=_id)
    agent_name: str
    input: str
    status: str = "completed"
    created_at: datetime = Field(default_factory=_now)
    steps: list[Step] = Field(default_factory=list)


class RegressionTestCreate(BaseModel):
    expected_behavior: Optional[str] = None
    judge_criteria: Optional[str] = None


class RegressionTest(BaseModel):
    id: str = Field(default_factory=_id)
    trace_id: str
    agent_name: str
    input: str
    expected_behavior: str
    judge_criteria: str
    flagged_claims: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_now)


class RegressionRunCreate(BaseModel):
    # Candidate answer to verify (ReplayLens does not call the agent).
    content: str = Field(min_length=1)
    # None = reuse evidence from the original trace's output steps;
    # an explicit list (even empty) is used as given.
    evidence_chunks: Optional[list[str]] = None


class RegressionRun(BaseModel):
    id: str = Field(default_factory=_id)
    regression_test_id: str
    trace_id: str
    content: str
    evidence_chunks: list[str] = Field(default_factory=list)
    judge_result: JudgeResult
    repeated_flagged_claims: list[str] = Field(default_factory=list)
    passed: bool
    created_at: datetime = Field(default_factory=_now)


class RegressionSuiteCreate(BaseModel):
    # Run many regression tests in one call (POST /regression-tests/run-all):
    # candidate answers keyed by regression-test id. A selected test with
    # no candidate is reported skipped and the suite is incomplete, never
    # passed; candidate ids matching no selected test are rejected (422)
    # before anything runs.
    candidates: dict[str, RegressionRunCreate] = Field(
        default_factory=dict, max_length=200)
    # Case-insensitive agent-name substring; None = every agent's tests.
    agent_name: Optional[str] = None


class BatchJudgeCreate(BaseModel):
    # Judge a backlog of traces in one call (POST /traces/judge-all).
    # only_unjudged=True (default) skips traces whose output steps all
    # have verdicts; False re-judges everything matching, e.g. after a
    # judge upgrade — with an LLM judge that spends provider calls.
    only_unjudged: bool = True
    # Case-insensitive agent-name substring; None = every agent.
    agent_name: Optional[str] = None
    # Cap on traces judged in this call, oldest first.
    limit: int = Field(default=50, ge=1, le=200)


class PurgeCreate(BaseModel):
    # Retention purge (POST /traces/purge): delete traces older than this
    # many days. dry_run defaults True -- report only, delete nothing --
    # so a retention call must opt in to actually deleting.
    older_than_days: int = Field(ge=1, le=3650)
    agent_name: Optional[str] = None
    dry_run: bool = True


class TraceCompareCreate(BaseModel):
    # Baseline trace and the trace diffed against it (deltas are b - a).
    trace_a_id: str = Field(min_length=1)
    trace_b_id: str = Field(min_length=1)


class ImportedStep(BaseModel):
    # One step of an imported trace export. IDs from the file are ignored
    # on purpose (see app/trace_io.py): imports always get fresh IDs.
    type: StepType
    content: str = Field(min_length=1)
    evidence_chunks: list[str] = Field(default_factory=list, max_length=100)
    latency_ms: float = Field(default=0, ge=0)
    cost: float = Field(default=0, ge=0)
    judge_result: Optional[JudgeResult] = None


class ImportedTrace(_Tagged):
    agent_name: str = Field(min_length=1)
    input: str = Field(min_length=1)
    status: str = "completed"
    steps: list[ImportedStep] = Field(default_factory=list, max_length=500)


class TraceTagsUpdate(_Tagged):
    """Replace a trace's tags wholesale (PUT /traces/{id}/tags)."""


class TraceImportCreate(BaseModel):
    # Versioned envelope produced by GET /traces/{id}/export.
    format: str
    format_version: int
    trace: ImportedTrace
