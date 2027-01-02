"""Probability audit (v1.63.0): grounded numbers, wrong probability."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.probability import extract_probability, probability

EVIDENCE = ("The bag has 3 red marbles out of 10 marbles in total. "
            "The blue chance is 40%.")
WRONG = ("With 3 favourable outcomes out of 10 total outcomes, the "
         "probability of drawing a red marble is 40%.")
RIGHT = ("With 3 favourable outcomes out of 10 total outcomes, the "
         "probability of drawing a red marble is 30%.")


def _trace(steps, agent="marble-agent", tags=(),
           input_text="What is the probability of drawing a red marble?"):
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


def test_wrong_probability_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only favourable/total sees the probability is 30%, not 40%.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="What is the probability of drawing a red marble?")
    assert result.passed is True
    found = extract_probability(WRONG)
    assert [f["kind"] for f in found] == ["wrong_probability"]
    assert "30%" in found[0]["detail"]


def test_favourable_forms_and_rounding():
    assert extract_probability(RIGHT)[0]["kind"] is None
    found = extract_probability(
        "The probability of drawing red is 3 out of 10, which is 0.4.")
    assert found[0]["kind"] == "wrong_probability"
    # 1/3 stated to the decimals shown is correct, not an error.
    assert extract_probability(
        "With 1 favourable outcome out of 3 total outcomes, the "
        "probability is 33%.")[0]["kind"] is None
    assert extract_probability(
        "With 1 favourable outcome out of 3 total outcomes, the "
        "probability is about 33%.")[0]["kind"] is None


def test_complement_joint_and_either():
    found = extract_probability(
        "The probability of rain is 30%, so the probability of not "
        "rain is 60%.")
    assert found[0]["kind"] == "wrong_complement"
    assert "70%" in found[0]["detail"]
    assert extract_probability(
        "The probability of rain is 30%, so the probability it does "
        "not rain is 70%.")[0]["kind"] is None
    found = extract_probability(
        "For independent events with probabilities 50% and 40%, the "
        "probability both occur is 30%.")
    assert found[0]["kind"] == "wrong_joint_probability"
    assert "20%" in found[0]["detail"]
    assert extract_probability(
        "For independent events with probabilities 0.5 and 0.4, the "
        "probability both occur is 0.2.")[0]["kind"] is None
    found = extract_probability(
        "For mutually exclusive events with probabilities 30% and "
        "20%, the probability either occurs is 60%.")
    assert found[0]["kind"] == "wrong_either_probability"
    assert "50%" in found[0]["detail"]


def test_impossible_and_not_parsed():
    found = extract_probability(
        "With 12 favourable outcomes out of 10 total outcomes, the "
        "probability is 90%.")
    assert found[0]["kind"] == "impossible_probability"
    found = extract_probability(
        "With 3 favourable outcomes out of 10 total outcomes, the "
        "probability is 130%.")
    assert found[0]["kind"] == "impossible_probability"
    found = extract_probability(
        "For mutually exclusive events with probabilities 70% and "
        "50%, the probability either occurs is 90%.")
    assert found[0]["kind"] == "impossible_probability"
    # A bare chance states nothing checkable.
    assert extract_probability("The chance is 40%.") == []
    assert extract_probability("No probability claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = probability(traces)
    assert result["verdict"] == "errors_found"
    assert result["probability_claims_checked"] == 2
    assert result["probability_claims_correct"] == 1
    assert result["probability_error_rate"] == 0.5
    assert result["by_kind"]["wrong_probability"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_probability"]


def test_no_probability_claims_rate_is_null():
    result = probability([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_probability_claims"
    assert result["probability_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "marble-agent",
        "input": "What is the probability of drawing a red marble?"
    }).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/probability").json()
    assert body["by_kind"]["wrong_probability"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
