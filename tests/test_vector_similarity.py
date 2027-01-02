"""Vector-similarity audit: grounded, wrong cosine."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.vector_similarity import (
    extract_vector_similarity, vector_similarity)

EVIDENCE = ("The embedding table lists vector a = [1, 0] and "
            "vector b = [1, 1] with cosine similarity 1.0.")
WRONG = ("For vector a = [1, 0] and vector b = [1, 1], "
         "the cosine similarity is 1.0.")
RIGHT = WRONG.replace("is 1.0", "is 0.71")
REQUEST = "What is the cosine similarity of the embeddings?"


def _trace(steps, agent="rag-agent", tags=(), input_text=REQUEST):
    trace = Trace(agent_name=agent, input=input_text, tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type, content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed, groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kinds(text):
    return [f["kind"] for f in extract_vector_similarity(text)]


def test_dot_quoted_as_cosine_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding
    # passes; only the formula sees cosine = 1/sqrt(2) =
    # 0.707 and 1 is the dot product.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_vector_similarity(WRONG)
    assert [f["kind"] for f in found] == ["wrong_cosine_similarity"]
    assert "is 0.707107, not 1" in found[0]["detail"]


def test_cosine_forms():
    assert _kinds(RIGHT) == [None]
    assert _kinds(WRONG.replace("is 1.0", "is 70.7%")) == [None]
    # Scaling does not change cosine: [2, 0] vs [1, 1] is
    # still 0.707, even though the dot product doubles.
    assert _kinds(
        "For a = [2, 0] and b = [1, 1], the cosine "
        "similarity is 0.71 and the dot product is 2."
    ) == [None, None]
    # Perpendicular vectors: cosine 0, dot 0.
    assert _kinds(
        "For a = [1, 0] and b = [0, 5], the cosine "
        "similarity is 0.") == [None]
    # Opposite directions: cosine -1.
    assert _kinds(
        "For a = [1, 2] and b = [-2, -4], the cosine "
        "similarity is -1.") == [None]
    assert _kinds(
        "For a = [1, 0] and b = [1, 1], the dot product "
        "is 0.71.") == ["wrong_dot_product"]


def test_magnitude_and_distance():
    # [3, 4] magnitude is 5, not the component sum 7.
    assert _kinds("The magnitude of [3, 4] is 5.") == [None]
    assert _kinds("The magnitude of [3, 4] is 7.") == ["wrong_magnitude"]
    assert _kinds(
        "For vector a = [3, 4], the norm is 5.") == [None]
    # Distance [0, 0] to [3, 4] is 5.
    assert _kinds(
        "Between [0, 0] and [3, 4], the Euclidean "
        "distance is 5.") == [None]
    assert _kinds(
        "Between [0, 0] and [3, 4], the Euclidean "
        "distance is 7.") == ["wrong_euclidean_distance"]


def test_undefined_mismatch_and_impossible():
    # Zero vector has no direction.
    assert _kinds(
        "For a = [0, 0] and b = [1, 1], the cosine "
        "similarity is 0.") == ["undefined_similarity"]
    assert _kinds(
        "For a = [1, 0, 2] and b = [1, 1], the cosine "
        "similarity is 0.5.") == ["dimension_mismatch"]
    assert _kinds(
        "For a = [1, 0] and b = [1, 1], the cosine "
        "similarity is 1.4.") == ["impossible_value"]
    assert _kinds(
        "The magnitude of [3, 4] is -5.") == ["impossible_value"]


def test_rounding_and_bare_claim():
    # Integer rounding honoured: 0.707 rounds to 1.
    assert _kinds(WRONG.replace("is 1.0", "is 1")) == [None]
    # About = 5% tolerance.
    assert _kinds(
        "For a = [1, 0] and b = [1, 1], the cosine "
        "similarity is about 0.73.") == [None]
    assert _kinds(
        "For a = [1, 0] and b = [1, 1], the cosine "
        "similarity is about 0.9.") == ["wrong_cosine_similarity"]
    # No vectors stated: not a checkable claim.
    assert extract_vector_similarity(
        "The cosine similarity is 0.71.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = vector_similarity(traces)
    assert result["verdict"] == "errors_found"
    assert result["vector_claims_checked"] == 2
    assert result["vector_claims_correct"] == 1
    assert result["vector_error_rate"] == 0.5
    assert result["by_kind"]["wrong_cosine_similarity"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert vector_similarity(
        traces, agent_name="good")["verdict"] == "clean"
    assert vector_similarity(traces, tag="eval")["total_traces"] == 1
    quiet = vector_similarity([traces[2]])
    assert quiet["verdict"] == "no_vector_claims"
    assert quiet["vector_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "vector-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/vector-similarity").json()
    assert result["by_kind"]["wrong_cosine_similarity"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
