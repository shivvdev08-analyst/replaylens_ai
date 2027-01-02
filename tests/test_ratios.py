"""Ratio audit (v1.61.0): grounded numbers, wrong ratio."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.ratios import extract_ratios, ratios

EVIDENCE = ("Group 1 has 30 boys and 10 girls. "
            "Group 2 has 20 boys and 20 girls.")
WRONG = "The ratio of 30 boys to 10 girls is 2:1."
RIGHT = "The ratio of 30 boys to 10 girls is 3:1."


def _trace(steps, agent="rag-agent", tags=(), input_text="ratio?"):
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


def test_wrong_ratio_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only dividing sees 30:10 is 3:1, not 2:1.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request="ratio?")
    assert result.passed is True
    found = extract_ratios(WRONG)
    assert [f["kind"] for f in found] == ["wrong_ratio"]
    assert "3:1" in found[0]["detail"]


def test_claim_forms_and_equivalence():
    assert extract_ratios(RIGHT)[0]["kind"] is None
    # Equivalent but unreduced is the same ratio: clean.
    assert extract_ratios(
        "The ratio of 30 to 10 is 6:2.")[0]["kind"] is None
    found = extract_ratios(
        "30 boys and 10 girls is a ratio of 2:1.")
    assert found[0]["kind"] == "wrong_ratio"
    assert extract_ratios(
        "30 to 10 is a 3:1 ratio.")[0]["kind"] is None
    assert extract_ratios(
        "The ratio between 2.5 and 1 is 5:2.")[0]["kind"] is None


def test_simplifies_to_promises_reduced_form():
    found = extract_ratios("30:10 simplifies to 6:2.")
    assert found[0]["kind"] == "not_simplest"
    assert "3:1" in found[0]["detail"]
    assert extract_ratios(
        "30:10 simplifies to 3:1.")[0]["kind"] is None
    found = extract_ratios(
        "The ratio 30:10 in simplest form is 6:2.")
    assert found[0]["kind"] == "not_simplest"
    found = extract_ratios("30:10 simplifies to 2:1.")
    assert found[0]["kind"] == "wrong_ratio"


def test_ratio_split_of_total():
    found = extract_ratios(
        "Splitting 50 in the ratio 3:2 gives 25 and 25.")
    assert found[0]["kind"] == "wrong_ratio_part"
    assert "30 and 20" in found[0]["detail"]
    assert extract_ratios(
        "Splitting 50 in the ratio 3:2 gives 30 and 20."
    )[0]["kind"] is None
    assert extract_ratios(
        "A 3:2 split of 50 gives 30 and 20.")[0]["kind"] is None
    # Rounding to the decimals shown is honoured.
    assert extract_ratios(
        "Splitting 100 in the ratio 1:2 gives 33 and 67."
    )[0]["kind"] is None


def test_impossible_and_not_parsed():
    found = extract_ratios("The ratio of 30 to 0 is 3:1.")
    assert found[0]["kind"] == "impossible_ratio"
    # Bare ratio, time and three-term ratio state nothing checkable.
    assert extract_ratios("A 3:1 ratio is common.") == []
    assert extract_ratios("The meeting is at 12:30.") == []
    assert extract_ratios("The mix is 3:2:1 by volume.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("No ratio here.")], agent="quiet-agent"),
    ]
    result = ratios(traces)
    assert result["verdict"] == "errors_found"
    assert result["ratios_checked"] == 2
    assert result["ratios_correct"] == 1
    assert result["ratio_error_rate"] == 0.5
    assert result["by_kind"]["wrong_ratio"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_ratio"]


def test_no_ratios_rate_is_null():
    result = ratios([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_ratios"
    assert result["ratio_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "rag-agent", "input": "ratio?"}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/ratios").json()
    assert body["by_kind"]["wrong_ratio"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
