"""Sequences audit: grounded numbers, wrong AP/GP."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.sequences import extract_sequences, sequences

EVIDENCE = ("An arithmetic progression has first term 2 and "
            "common difference 3. Its 10th term is listed as "
            "32 in the table.")
WRONG = ("For an arithmetic progression with first term 2 and "
         "common difference 3, the 10th term is 32.")
RIGHT = WRONG.replace("is 32", "is 29")
REQUEST = "What is the 10th term of the arithmetic progression?"


def _trace(steps, agent="maths-agent", tags=(),
           input_text=REQUEST):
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


def _kind(text):
    found = extract_sequences(text)
    assert len(found) == 1, (text, found)
    return found[0]["kind"]


def test_wrong_nth_term_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding
    # passes; only the formula sees 2 + 9*3 = 29, not 32.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_sequences(WRONG)
    assert [f["kind"] for f in found] == ["wrong_nth_term"]
    assert "is 29, not 32" in found[0]["detail"]


def test_arithmetic_forms():
    assert _kind(RIGHT) is None
    # Sum of first 10: 10/2 * (4 + 27) = 155.
    assert _kind(
        "For an arithmetic progression with first term 2 and "
        "common difference 3, the sum of the first 10 terms "
        "is 155.") is None
    assert _kind(
        "For an arithmetic progression with first term 2 and "
        "common difference 3, the sum of the first 10 terms "
        "is 170.") == "wrong_series_sum"
    # Listed sequence: 2, 5, 8, ... is AP with d = 3.
    assert _kind(
        "In the sequence 2, 5, 8, ..., the 10th term is 29."
    ) is None
    assert _kind(
        "In the sequence 2, 5, 8, ..., the 10th term is 32."
    ) == "wrong_nth_term"
    # First term itself: n = 1 needs zero steps.
    assert _kind(
        "For an arithmetic progression with first term 2 and "
        "common difference 3, the 1st term is 2.") is None


def test_geometric_forms():
    # 3 * 2^4 = 48; sum first 5 = 3*(32-1) = 93.
    assert _kind(
        "For a geometric progression with first term 3 and "
        "common ratio 2, the 5th term is 48.") is None
    assert _kind(
        "For a geometric progression with first term 3 and "
        "common ratio 2, the 5th term is 96."
    ) == "wrong_nth_term"
    assert _kind(
        "For a geometric progression with first term 3 and "
        "common ratio 2, the sum of the first 5 terms is 93."
    ) is None
    # r = 1: every term is a, sum is n*a (no division by r-1).
    assert _kind(
        "For a geometric progression with first term 7 and "
        "common ratio 1, the sum of the first 4 terms is 28."
    ) is None
    # Listed GP: 3, 6, 12, ... ratio 2.
    assert _kind(
        "In the sequence 3, 6, 12, ..., the 5th term is 48."
    ) is None


def test_infinite_sum():
    # a/(1-r) = 8/(1-0.5) = 16.
    assert _kind(
        "For a geometric progression with first term 8 and "
        "common ratio 0.5, the sum to infinity is 16.") is None
    assert _kind(
        "For a geometric progression with first term 8 and "
        "common ratio 0.5, the sum to infinity is 24."
    ) == "wrong_series_sum"
    # |r| >= 1 diverges: no finite sum exists.
    assert _kind(
        "For a geometric progression with first term 8 and "
        "common ratio 2, the sum to infinity is -8."
    ) == "undefined_infinite_sum"
    assert _kind(
        "For a geometric progression with first term 8 and "
        "common ratio -1, the infinite sum is 4."
    ) == "undefined_infinite_sum"


def test_invalid_index_and_rounding():
    assert _kind(
        "For an arithmetic progression with first term 2 and "
        "common difference 3, the 0th term is -1."
    ) == "invalid_term_index"
    # About = 5% tolerance.
    assert _kind(RIGHT.replace("is 29", "is about 30")) is None
    assert _kind(RIGHT.replace("is 29", "is about 40")
                 ) == "wrong_nth_term"


def test_bare_claim_not_counted():
    assert extract_sequences("The 10th term is 32.") == []
    # Neither AP nor GP list: not inferred.
    assert extract_sequences(
        "In the sequence 2, 5, 9, ..., the 10th term is 32."
    ) == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = sequences(traces)
    assert result["verdict"] == "errors_found"
    assert result["sequence_claims_checked"] == 2
    assert result["sequence_claims_correct"] == 1
    assert result["sequence_error_rate"] == 0.5
    assert result["by_kind"]["wrong_nth_term"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert sequences(traces, agent_name="good")["verdict"] == "clean"
    assert sequences(traces, tag="eval")["total_traces"] == 1
    quiet = sequences([traces[2]])
    assert quiet["verdict"] == "no_sequence_claims"
    assert quiet["sequence_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "sequences-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/sequences").json()
    assert result["by_kind"]["wrong_nth_term"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
