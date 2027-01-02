"""Mixture audit: grounded volumes, wrong weighting."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.mixtures import extract_mixtures, mixtures
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Mixing 30 litres of a 10% salt solution with 10 "
            "litres of a 20% salt solution. A 15% figure was "
            "reported.")
WRONG = ("Mixing 30 litres of a 10% salt solution with 10 litres "
         "of a 20% salt solution gives a 15% salt solution.")
RIGHT = ("Mixing 30 litres of a 10% salt solution with 10 litres "
         "of a 20% salt solution gives a 12.5% salt solution.")
REQUEST = "What concentration salt solution results from mixing litres?"


def _trace(steps, agent="lab-agent", tags=(),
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


def test_plain_average_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only volume-weighting sees 12.5%, not the plain average 15%.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_mixtures(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_mixture_concentration"]
    assert "12.5%" in found[0]["detail"]


def test_mixture_correct_units_and_rounding():
    assert extract_mixtures(RIGHT)[0]["kind"] is None
    # Equal volumes: plain average really is right; ml converts.
    assert extract_mixtures(
        "Mixing 500 ml of a 10% solution with 0.5 litres of a "
        "20% solution gives a 15% solution.")[0]["kind"] is None
    assert extract_mixtures(
        "Mixing 30 litres of a 10% solution with 10 litres of a "
        "20% solution gives about 13% solution.")[0]["kind"] is None


def test_dilution_and_pure_addition():
    # 40L at 20% = 8L solute; +10L water -> 8/50 = 16%, not 10%.
    found = extract_mixtures(
        "Adding 10 litres of water to 40 litres of a 20% "
        "solution gives a 10% solution.")
    assert found[0]["kind"] == "wrong_dilution"
    assert "16%" in found[0]["detail"]
    assert extract_mixtures(
        "Adding 10 litres of water to 40 litres of a 20% "
        "solution gives a 16% solution.")[0]["kind"] is None
    # +10L pure -> (8+10)/50 = 36%.
    found = extract_mixtures(
        "Adding 10 litres of pure alcohol to 40 litres of a 20% "
        "solution gives a 30% solution.")
    assert found[0]["kind"] == "wrong_pure_addition"
    assert "36%" in found[0]["detail"]


def test_solute_amount():
    found = extract_mixtures(
        "40 litres of a 20% salt solution contains 10 litres "
        "of salt.")
    assert found[0]["kind"] == "wrong_solute_amount"
    assert "8 litres" in found[0]["detail"]
    assert extract_mixtures(
        "40 litres of a 20% salt solution contains 8 litres "
        "of salt.")[0]["kind"] is None


def test_impossible_and_not_parsed():
    found = extract_mixtures(
        "Mixing 10 litres of a 10% solution with 10 litres of a "
        "20% solution gives a 25% solution.")
    assert found[0]["kind"] == "impossible_mixture"
    found = extract_mixtures(
        "Adding 10 litres of water to 40 litres of a 20% "
        "solution gives a 20% solution.")
    assert found[0]["kind"] == "impossible_mixture"
    # A bare result states no ingredients: not counted.
    assert extract_mixtures("The mixture is 15%.") == []
    assert extract_mixtures("No mixture claim here.") == []


def test_aggregation_rate_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="other-agent"),
        _trace([_out("Plain answer.")], agent="quiet-agent"),
    ]
    result = mixtures(traces)
    assert result["verdict"] == "errors_found"
    assert result["mixture_claims_checked"] == 2
    assert result["mixture_claims_correct"] == 1
    assert result["mixture_error_rate"] == 0.5
    assert result["by_kind"]["wrong_mixture_concentration"] == 1
    worst = result["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["kinds"] == ["wrong_mixture_concentration"]


def test_no_mixture_claims_rate_is_null():
    result = mixtures([_trace([_out("Plain answer.")])])
    assert result["verdict"] == "no_mixture_claims"
    assert result["mixture_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=None))
    assert client.get("/health").json()["version"] == __version__
    created = client.post("/traces", json={
        "agent_name": "lab-agent", "input": REQUEST}).json()
    client.post(f"/traces/{created['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    client.post(f"/traces/{created['id']}/judge")
    body = client.get("/metrics/mixtures").json()
    assert body["by_kind"]["wrong_mixture_concentration"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
