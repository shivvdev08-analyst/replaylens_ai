"""RAG chunking audit: grounded, wrong stride."""
from fastapi.testclient import TestClient

from app import __version__
from app.chunking import chunking, extract_chunking
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Stride 1,000 - 200 = 800; 1 + ceil(9,000 / 800) = 13 chunks.
# 10 is 10,000 / 1,000: the overlap forgotten.
BASE = ("A 10,000-token document with chunk size 1,000 "
        "tokens and overlap 200 tokens, ")
EVIDENCE = BASE + "that is 10 chunks."
WRONG = EVIDENCE
RIGHT = BASE + "that is 13 chunks."
REQUEST = "How many chunks will the document make?"


def _trace(steps, agent="rag-agent", tags=(),
           input_text=REQUEST):
    trace = Trace(agent_name=agent, input=input_text,
                  tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type,
                    content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed,
                groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kinds(text):
    return [f["kind"] for f in extract_chunking(text)]


def test_grounded_value_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_chunking(WRONG)
    assert [f["kind"] for f in found] == ["wrong_chunk_count"]
    assert "13 chunks" in found[0]["detail"]
    assert "overlap forgotten" in found[0]["detail"]


def test_chunk_count_traps():
    assert _kinds(RIGHT) == [None]
    # Rounded down: floor(9,000 / 800) + 1 = 12.
    found = extract_chunking(BASE + "that is 12 chunks.")
    assert found[0]["kind"] == "wrong_chunk_count"
    assert "rounded down" in found[0]["detail"]
    # Document fits in one chunk.
    assert _kinds(
        "A 500-token document with chunk size 1,000 "
        "tokens and overlap 200 tokens, that is "
        "1 chunks.") == [None]
    # No overlap: plain division.
    assert _kinds(
        "A 10,000-token document with chunk size 1,000 "
        "tokens and overlap 0 tokens, that is "
        "10 chunks.") == [None]


def test_stride():
    assert _kinds(BASE + "the stride is 800 tokens.") == [None]
    found = extract_chunking(
        BASE + "the stride is 1,200 tokens.")
    assert found[0]["kind"] == "wrong_stride"
    assert "plus overlap" in found[0]["detail"]
    found = extract_chunking(
        BASE + "the stride is 1,000 tokens.")
    assert "chunk size alone" in found[0]["detail"]


def test_overlap_percent():
    assert _kinds(
        BASE + "the overlap is 20% of each chunk.") == [None]
    # 200 / 800 = 25%: share of the stride.
    found = extract_chunking(
        BASE + "the overlap is 25% of each chunk.")
    assert found[0]["kind"] == "wrong_overlap_percent"
    assert "share of the stride" in found[0]["detail"]
    # 800 / 1,000 = 80%: the new material, not the overlap.
    found = extract_chunking(
        BASE + "the overlap is 80% of each chunk.")
    assert "new material" in found[0]["detail"]


def test_total_embedded():
    # 12 full chunks + last chunk of 400 = 12,400.
    assert _kinds(
        BASE + "the total embedded tokens is "
        "12,400.") == [None]
    # Every chunk priced as full: 13 * 1,000.
    found = extract_chunking(
        BASE + "the total embedded tokens is 13,000.")
    assert found[0]["kind"] == "wrong_total_embedded"
    assert "priced as full" in found[0]["detail"]
    # Document length alone: overlap re-embedded for free.
    found = extract_chunking(
        BASE + "the total embedded tokens is 10,000.")
    assert "document length alone" in found[0]["detail"]


def test_unrelated_counts_not_flagged():
    assert _kinds(
        "The recipe makes 10 chunks of fudge.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_invalid_configuration():
    found = extract_chunking(
        "A 10,000-token document with chunk size 1,000 "
        "tokens and overlap 1,000 tokens, that is "
        "10 chunks.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "never advances" in found[0]["detail"]


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["rag"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = chunking(traces)
    assert report["verdict"] == "errors_found"
    assert report["chunking_claims_checked"] == 2
    assert report["chunking_claims_correct"] == 1
    assert report["chunking_error_rate"] == 0.5
    assert report["by_kind"]["wrong_chunk_count"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert chunking(traces, tag="rag")["total_traces"] == 1
    empty = chunking([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_chunking_claims"
    assert empty["chunking_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/chunking").json()
        assert "chunking_claims_checked" in body
        assert "wrong_chunk_count" in body["by_kind"]
