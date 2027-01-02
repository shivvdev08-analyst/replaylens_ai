"""Vector-store audit: grounded, wrong sizing."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.vector_store import extract_vector_store, vector_store

# 1,000,000 * 1,536 * 4 bytes = 6.144 GB raw.
# 0.768 GB is the 32 bits read as bytes: 8x too small.
BASE = ("With 1,000,000 vectors of 1,536 dimensions "
        "in float32, ")
EVIDENCE = BASE + "the total memory is 0.768 GB."
WRONG = EVIDENCE
RIGHT = BASE + "the total memory is 6.144 GB."
REQUEST = "How much memory do the vectors take?"


def _trace(steps, agent="ml-agent", tags=(),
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
    return [f["kind"] for f in extract_vector_store(text)]


def test_grounded_value_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_vector_store(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_total_memory"]
    assert "6,144,000,000 bytes" in found[0]["detail"]
    assert "8x too small" in found[0]["detail"]


def test_total_memory_traps():
    assert _kinds(RIGHT) == [None]
    # Binary units as stated: 6,144,000,000 / 2**30.
    assert _kinds(BASE + "the total memory is "
                  "about 5.72 GiB.") == [None]
    # Dimension forgotten: 1,000,000 * 4 bytes.
    found = extract_vector_store(
        BASE + "the total memory is 4 MB.")
    assert found[0]["kind"] == "wrong_total_memory"
    assert "one dimension alone" in found[0]["detail"]
    # float32 priced as float16: half the true size.
    found = extract_vector_store(
        BASE + "the total memory is 3.072 GB.")
    assert "half the true size" in found[0]["detail"]
    # Same size stated with an explicit byte width.
    assert _kinds(
        "With 1,000,000 vectors of 1,536 dimensions "
        "at 4 bytes per dimension, the total memory "
        "is 6.144 GB.") == [None]


def test_memory_per_vector():
    assert _kinds(BASE + "the memory per vector is "
                  "6,144 bytes.") == [None]
    found = extract_vector_store(
        BASE + "the memory per vector is 4 bytes.")
    assert found[0]["kind"] == "wrong_memory_per_vector"
    assert "one value alone" in found[0]["detail"]


def test_max_vectors_in_budget():
    base = ("At 1,536 dimensions in float32, with "
            "8 GB of memory, ")
    # floor(8,000,000,000 / 6,144) = 1,302,083.
    assert _kinds(base + "the maximum vectors is "
                  "1,302,083.") == [None]
    # Fewer fits too; overhead shrinks what fits.
    assert _kinds(base + "the maximum vectors is "
                  "1,000,000.") == [None]
    # Sized on one dimension alone: 8e9 / 4.
    found = extract_vector_store(
        base + "the maximum vectors is 2,000,000,000.")
    assert found[0]["kind"] == "wrong_max_vectors"
    assert "one dimension alone" in found[0]["detail"]


def test_vectors_per_gb():
    # 1e9 / 6,144 = 162,760.4...
    assert _kinds(BASE + "that is about 162,760 "
                  "vectors per GB.") == [None]
    found = extract_vector_store(
        BASE + "that is 6,144 vectors per GB.")
    assert found[0]["kind"] == "wrong_vectors_per_gb"
    assert "bytes per vector itself" in found[0]["detail"]


def test_unrelated_memory_not_flagged():
    assert _kinds(
        "The laptop has 16 GB of memory and a nice "
        "screen.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_invalid_configuration():
    found = extract_vector_store(
        "With 1,000,000 vectors of 0 dimensions in "
        "float32, the total memory is 0 GB.")
    assert found[0]["kind"] == "invalid_configuration"


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["vectors"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = vector_store(traces)
    assert report["verdict"] == "errors_found"
    assert report["vector_store_claims_checked"] == 2
    assert report["vector_store_claims_correct"] == 1
    assert report["vector_store_error_rate"] == 0.5
    assert report["by_kind"]["wrong_total_memory"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert vector_store(traces, tag="vectors")[
        "total_traces"] == 1
    empty = vector_store([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_vector_store_claims"
    assert empty["vector_store_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/vector-store").json()
        assert "vector_store_claims_checked" in body
        assert "wrong_total_memory" in body["by_kind"]
