"""RAG retrieval audit: grounded, swapped P/R."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.retrieval import extract_retrieval, retrieval

# Precision@10 = 3/10 = 0.3; recall@10 = 3/5 = 0.6.
BASE = ("Retrieval returned the top 10 chunks, 3 relevant "
        "among them, 5 relevant chunks in total, ")
EVIDENCE = BASE + "so precision@10 is 0.6."
WRONG = EVIDENCE
RIGHT = BASE + "so precision@10 is 0.3."
REQUEST = "What is retrieval precision for relevant chunks?"


def _trace(steps, agent="rag-agent", tags=()):
    trace = Trace(agent_name=agent, input=REQUEST,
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
    return [f["kind"] for f in extract_retrieval(text)]


def test_grounded_swap_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_retrieval(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_precision_at_k"]
    assert "0.3" in found[0]["detail"]
    assert "recall@k" in found[0]["detail"]


def test_precision_and_recall():
    assert _kinds(RIGHT) == [None]
    assert _kinds(BASE + "precision is 30%.") == [None]
    assert _kinds(BASE + "recall@10 is 60%.") == [None]
    found = extract_retrieval(BASE + "recall@10 is 30%.")
    assert found[0]["kind"] == "wrong_recall_at_k"
    assert "precision@k" in found[0]["detail"]
    # Irrelevant share: 7/10 = 0.7.
    found = extract_retrieval(BASE + "precision@10 is 0.7.")
    assert "irrelevant share" in found[0]["detail"]


def test_f1_harmonic_not_average():
    # 2*0.3*0.6/0.9 = 0.4; plain average is 0.45.
    assert _kinds(BASE + "F1@10 is 0.4.") == [None]
    found = extract_retrieval(BASE + "F1@10 is 0.45.")
    assert found[0]["kind"] == "wrong_f1_at_k"
    assert "plain average" in found[0]["detail"]


def test_reciprocal_rank_and_hit():
    assert _kinds(
        "Retrieval: first relevant result at rank 4, so "
        "reciprocal rank is 0.25.") == [None]
    found = extract_retrieval(
        "Retrieval: first relevant result at rank 4, so "
        "reciprocal rank is 4.")
    assert found[0]["kind"] == "wrong_reciprocal_rank"
    assert "rank itself" in found[0]["detail"]
    assert _kinds(BASE + "hit@10 is 1.") == [None]
    found = extract_retrieval(BASE + "hit@10 is 0.3.")
    assert found[0]["kind"] == "wrong_hit_at_k"
    assert "yes/no" in found[0]["detail"]


def test_unrelated_not_flagged():
    assert _kinds("The recipe precision is 0.6.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_invalid_configuration():
    found = extract_retrieval(
        "Retrieval returned the top 10 chunks, 12 relevant "
        "among them, so precision@10 is 1.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "more relevant retrieved than retrieved" in \
        found[0]["detail"]


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["rag"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = retrieval(traces)
    assert report["verdict"] == "errors_found"
    assert report["retrieval_claims_checked"] == 2
    assert report["retrieval_claims_correct"] == 1
    assert report["retrieval_error_rate"] == 0.5
    assert report["by_kind"]["wrong_precision_at_k"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert retrieval(traces, tag="rag")["total_traces"] == 1
    empty = retrieval([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_retrieval_claims"
    assert empty["retrieval_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/retrieval").json()
        assert "retrieval_claims_checked" in body
        assert "wrong_precision_at_k" in body["by_kind"]
