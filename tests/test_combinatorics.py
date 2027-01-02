"""Combinatorics audit: grounded numbers, wrong counts."""
from fastapi.testclient import TestClient

from app import __version__
from app.combinatorics import combinatorics, extract_combinatorics
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The values 5 and 100 appear in the counting table.")
WRONG = "5 factorial is 100."
RIGHT = "5 factorial is 120."
REQUEST = "What is 5 factorial?"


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
    found = extract_combinatorics(text)
    assert len(found) == 1, (text, found)
    return found[0]["kind"]


def test_wrong_factorial_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only counting maths sees 5! = 120, not 100.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_combinatorics(WRONG)
    assert [f["kind"] for f in found] == ["wrong_factorial"]
    assert "is 120, not 100" in found[0]["detail"]


def test_factorial_forms_and_zero_trap():
    assert _kind(RIGHT) is None
    assert _kind("5! is 120.") is None
    assert _kind("5! = 100.") == "wrong_factorial"
    assert _kind("The factorial of 6 is 720.") is None
    assert _kind("10 factorial is 3,628,800.") is None
    # The classic trap: 0! = 1 (one way to arrange nothing).
    assert _kind("0 factorial is 1.") is None
    assert _kind("0! is 0.") == "wrong_factorial"
    assert _kind("1 factorial is 1.") is None


def test_combination_forms_and_order_trap():
    assert _kind("10 choose 3 is 120.") is None
    # 720 is 10P3: order matters there, not in a combination.
    found = extract_combinatorics("10 choose 3 is 720.")
    assert found[0]["kind"] == "wrong_combination"
    assert "10C3 is 120, not 720" in found[0]["detail"]
    assert _kind("10C3 = 120.") is None
    assert _kind("C(10, 3) is 120.") is None
    assert _kind(
        "The number of ways to choose 3 from 10 is 120.") is None
    assert _kind(
        "Combinations of 10 taken 3 at a time is 120.") is None
    # Edge traps: nC0 = nCn = 1, nC1 = n, symmetry nCr = nC(n-r).
    assert _kind("10 choose 0 is 1.") is None
    assert _kind("10 choose 10 is 10.") == "wrong_combination"
    assert _kind("10 choose 1 is 10.") is None
    assert _kind("10 choose 7 is 120.") is None


def test_permutation_forms():
    assert _kind("10P3 is 720.") is None
    assert _kind("10P3 is 120.") == "wrong_permutation"
    assert _kind("P(10, 3) = 720.") is None
    assert _kind(
        "Permutations of 10 taken 3 at a time is 720.") is None
    assert _kind(
        "The number of ways to arrange 3 out of 10 is 720.") is None
    assert _kind("5P5 is 120.") is None


def test_more_than_available_and_impossible():
    # Choosing more than is available gives 0 ways.
    assert _kind("5 choose 7 is 0.") is None
    assert _kind("5 choose 7 is 10.") == "wrong_combination"
    assert _kind("5P7 is 0.") is None
    assert _kind("-3 factorial is -6.") == "impossible_count"
    assert _kind("10 choose -1 is 10.") == "impossible_count"


def test_about_tolerance_and_not_parsed():
    assert _kind("10 factorial is about 3,600,000.") is None
    assert _kind("10 factorial is about 1,000,000.") == \
        "wrong_factorial"
    # A bare result states no counts: not counted.
    assert extract_combinatorics("The answer is 120.") == []
    # Non-integer factorial has a gamma value: not parsed,
    # never flagged impossible.
    assert extract_combinatorics("2.5! is 3.32.") == []
    # Counts above 100 are not parsed (hundreds of digits).
    assert extract_combinatorics("200 factorial is 5.") == []
    assert extract_combinatorics("No counting claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = combinatorics(traces)
    assert result["verdict"] == "errors_found"
    assert result["combinatorics_claims_checked"] == 2
    assert result["combinatorics_claims_correct"] == 1
    assert result["combinatorics_error_rate"] == 0.5
    assert result["by_kind"]["wrong_factorial"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_factorial"]


def test_no_combinatorics_claims_rate_is_null():
    result = combinatorics([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_combinatorics_claims"
    assert result["combinatorics_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "maths-agent", "input": REQUEST}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/combinatorics").json()
    assert body["by_kind"]["wrong_factorial"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
