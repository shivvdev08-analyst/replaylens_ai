"""Superlative audit (v1.61.0): grounded numbers, wrong "largest"."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.superlatives import extract_superlatives, superlatives

EVIDENCE = ("The hall has 100 seats, the annex has 60 seats and "
            "the studio has 40 seats.")
WRONG = "60 seats is the largest of 60, 100 and 40 seats."
RIGHT = "100 seats is the largest of 60, 100 and 40 seats."


def _trace(steps, agent="rag-agent", tags=(), input_text="largest?"):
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


def test_wrong_superlative_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only ordering sees 100 is larger than 60.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="which is largest?")
    assert result.passed is True
    found = extract_superlatives(WRONG)
    assert [f["kind"] for f in found] == ["wrong_superlative"]
    assert "100 seats" in found[0]["detail"]


def test_claim_forms():
    assert extract_superlatives(RIGHT)[0]["kind"] is None
    found = extract_superlatives(
        "Among 60, 100 and 40 seats, 60 is the largest.")
    assert found[0]["kind"] == "wrong_superlative"
    found = extract_superlatives(
        "The largest of 60, 100 and 40 seats is 60.")
    assert found[0]["kind"] == "wrong_superlative"
    assert extract_superlatives(
        "40 is the smallest of 60, 100 and 40.")[0]["kind"] is None
    found = extract_superlatives(
        "60 is the smallest of 60, 100 and 40.")
    assert found[0]["kind"] == "wrong_superlative"
    assert "40" in found[0]["detail"]


def test_ordinal_rankings():
    assert extract_superlatives(
        "60 seats is the second largest of 100, 60 and 40 seats."
    )[0]["kind"] is None
    found = extract_superlatives(
        "100 seats is the second largest of 100, 60 and 40 seats.")
    assert found[0]["kind"] == "wrong_rank"
    assert "ranks 1" in found[0]["detail"]
    found = extract_superlatives(
        "60 is the fourth largest of 60, 100 and 40.")
    assert found[0]["kind"] == "wrong_rank"
    assert "does not exist" in found[0]["detail"]
    # Tied values share a rank: both 100s rank first, 40 ranks third.
    assert extract_superlatives(
        "40 is the third largest of 100, 100 and 40."
    )[0]["kind"] is None


def test_tied_superlative_and_one_of():
    found = extract_superlatives(
        "100 is the largest of 100, 100 and 40.")
    assert found[0]["kind"] == "tied_superlative"
    # "One of the largest" claims no uniqueness: not parsed.
    assert extract_superlatives(
        "100 is one of the largest of 100, 100 and 40.") == []


def test_units_convert_and_incompatible():
    found = extract_superlatives(
        "90 minutes is the longest of 2 hours, 90 minutes and "
        "30 minutes.")
    assert found[0]["kind"] == "wrong_superlative"
    assert "2 hours" in found[0]["detail"]
    assert extract_superlatives(
        "2 hours is the longest of 2 hours, 90 minutes and "
        "30 minutes.")[0]["kind"] is None
    found = extract_superlatives(
        "5 kg is the largest of 5 kg, 10 km and 2 kg.")
    assert found[0]["kind"] == "incompatible_units"
    # Distinct non-convertible nouns are skipped, not guessed at.
    assert extract_superlatives(
        "60 seats is the largest of 60 seats and 40 chairs.") == []


def test_not_parsed_without_stated_set():
    assert extract_superlatives(
        "The largest hall has 100 seats.") == []
    assert extract_superlatives(
        "Hall A is the largest of the three halls.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("No superlative here.")], agent="quiet-agent"),
    ]
    result = superlatives(traces)
    assert result["verdict"] == "errors_found"
    assert result["superlatives_checked"] == 2
    assert result["superlatives_correct"] == 1
    assert result["superlative_error_rate"] == 0.5
    assert result["by_kind"]["wrong_superlative"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_superlative"]


def test_no_superlatives_rate_is_null():
    result = superlatives([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_superlatives"
    assert result["superlative_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "largest?"}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/superlatives").json()
    assert body["by_kind"]["wrong_superlative"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
