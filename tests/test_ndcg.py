"""nDCG audit: grounded, unnormalized score."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.ndcg import extract_ndcg, ndcg

# Grades [3, 2, 3, 0, 1, 2]: DCG 13.85, IDCG 14.60,
# nDCG 0.949 (exponential gain 2^rel - 1).
BASE = "For relevance grades [3, 2, 3, 0, 1, 2], "
EVIDENCE = BASE + "the nDCG is 13.85."
WRONG = EVIDENCE
RIGHT = BASE + "the nDCG is 0.949."
REQUEST = "What is the nDCG of this ranking?"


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
    return [f["kind"] for f in extract_ndcg(text)]


def test_grounded_raw_dcg_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_ndcg(WRONG)
    assert [f["kind"] for f in found] == ["wrong_ndcg"]
    assert "0.948811" in found[0]["detail"]
    assert "raw DCG" in found[0]["detail"]
    assert "[0, 1]" in found[0]["detail"]


def test_dcg_idcg_ndcg_values():
    assert _kinds(RIGHT) == [None]
    assert _kinds(BASE + "the DCG is 13.85.") == [None]
    assert _kinds(BASE + "the IDCG is 14.6.") == [None]
    assert _kinds(
        BASE + "the DCG is 13.85 and the IDCG is 14.6 "
        "and the nDCG is 0.949.") == [None, None, None]
    assert _kinds(BASE + "the nDCG is 94.9%.") == [None]
    # Linear-gain convention is also accepted.
    assert _kinds(BASE + "the DCG is 6.86.") == [None]
    assert _kinds(BASE + "the nDCG is 0.961.") == [None]
    # Perfect ranking: nDCG exactly 1.
    assert _kinds(
        "For relevance grades [3, 3, 2, 1], the nDCG "
        "is 1.") == [None]


def test_traps_named():
    found = extract_ndcg(BASE + "the DCG is 21.")
    assert found[0]["kind"] == "wrong_dcg"
    assert "undiscounted sum" in found[0]["detail"]
    found = extract_ndcg(BASE + "the IDCG is 13.85.")
    assert found[0]["kind"] == "wrong_idcg"
    assert "sorts the grades descending" in \
        found[0]["detail"]
    found = extract_ndcg(BASE + "the nDCG is 1.054.")
    assert found[0]["kind"] == "wrong_ndcg"
    assert "ratio inverted" in found[0]["detail"]
    found = extract_ndcg(BASE + "the DCG is 14.6.")
    assert found[0]["kind"] == "wrong_dcg"
    assert "ideal DCG" in found[0]["detail"]


def test_cutoff():
    # nDCG@3: DCG 12.39 / IDCG 12.92 = 0.959.
    assert _kinds(BASE + "nDCG@3 is 0.96.") == [None]
    assert _kinds(BASE + "the DCG@3 is 12.39.") == [None]
    found = extract_ndcg(BASE + "nDCG@3 is 0.949.")
    assert found[0]["kind"] == "wrong_ndcg"
    assert "0.959454" in found[0]["detail"]
    assert _kinds(
        BASE + "for the top 3, the nDCG is 0.96.") == [None]


def test_invalid_and_undefined():
    found = extract_ndcg(
        "For relevance grades [3, -1, 2], the nDCG "
        "is 0.9.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "cannot be negative" in found[0]["detail"]
    # All-zero grades: IDCG 0, nDCG undefined; 0 accepted.
    assert _kinds(
        "For relevance grades [0, 0, 0], the nDCG "
        "is 0.") == [None]
    found = extract_ndcg(
        "For relevance grades [0, 0, 0], the nDCG "
        "is 0.5.")
    assert found[0]["kind"] == "wrong_ndcg"
    assert "undefined" in found[0]["detail"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "Relevance scores are [3, 2, 3, 0, 1, 2] and "
        "the discounted cumulative gain is 13.85.") == \
        [None]
    # No grade list stated: nothing to recompute from.
    assert _kinds("The nDCG is 0.85 for this query.") == []
    assert _kinds("Hello, the answer is 42.") == []
    # A definition, not a claimed IDCG value.
    assert _kinds(
        BASE + "nDCG is DCG / IDCG.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["rag"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = ndcg(traces)
    assert report["verdict"] == "errors_found"
    assert report["ndcg_claims_checked"] == 2
    assert report["ndcg_claims_correct"] == 1
    assert report["ndcg_error_rate"] == 0.5
    assert report["by_kind"]["wrong_ndcg"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert ndcg(traces, tag="rag")["total_traces"] == 1
    empty = ndcg([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_ndcg_claims"
    assert empty["ndcg_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/ndcg").json()
        assert "ndcg_claims_checked" in body
        assert "wrong_ndcg" in body["by_kind"]
