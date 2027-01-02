"""Proportion audit (v1.55.0): grounded numbers, wrong share."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.proportions import extract_proportions, proportions

EVIDENCE = ("The survey covered 4 teams and 3 teams replied. "
            "Half the budget, 50%, was spent.")
WRONG = "3 out of 4 teams replied, which is 50%."
RIGHT = "3 out of 4 teams replied, which is 75%."


def _trace(steps, agent="rag-agent", tags=(), input_text="replies?"):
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


def test_wrong_proportion_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding passes;
    # only dividing sees 3/4 is 75%, not 50%.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="how many teams replied?")
    assert result.passed is True
    found = extract_proportions(WRONG)
    assert [f["kind"] for f in found] == ["wrong_proportion"]
    assert "75%" in found[0]["detail"]


def test_out_of_and_in_forms():
    assert extract_proportions(RIGHT)[0]["kind"] is None
    found = extract_proportions("1 in 4 users (50%) churned.")
    assert found[0]["kind"] == "wrong_proportion"
    assert "25%" in found[0]["detail"]
    assert extract_proportions(
        "1 in 4 users churned, which is 25%.")[0]["kind"] is None
    assert extract_proportions(
        "9 out of 10 (90%) passed.")[0]["kind"] is None


def test_fraction_percent_and_decimal_forms():
    assert extract_proportions("3/4 is 75%.")[0]["kind"] is None
    found = extract_proportions("3/4 is 50%.")
    assert found[0]["kind"] == "wrong_fraction"
    assert extract_proportions("3/4 = 0.75")[0]["kind"] is None
    assert extract_proportions(
        "3/4 = 0.5")[0]["kind"] == "wrong_fraction"
    assert extract_proportions(
        "3 out of 4 is 0.75.")[0]["kind"] is None


def test_share_first_and_percent_as_fraction():
    assert extract_proportions(
        "75% (3 out of 4) replied.")[0]["kind"] is None
    found = extract_proportions("50% (3 out of 4) replied.")
    assert found[0]["kind"] == "wrong_proportion"
    assert extract_proportions("75% is 3/4.")[0]["kind"] is None
    assert extract_proportions(
        "75% is 2/3.")[0]["kind"] == "wrong_fraction"


def test_impossible_proportions():
    found = extract_proportions("5 out of 4 is 125%.")
    assert found[0]["kind"] == "impossible_proportion"
    found = extract_proportions("3 out of 0 is 0%.")
    assert found[0]["kind"] == "impossible_proportion"
    # An improper fraction is fine as a fraction, not a share.
    assert extract_proportions("5/4 is 125%.")[0]["kind"] is None


def test_rounding_and_approx_tolerance():
    assert extract_proportions("1/3 is 33%.")[0]["kind"] is None
    assert extract_proportions("1/3 is 33.3%.")[0]["kind"] is None
    assert extract_proportions(
        "1/3 is about 32%.")[0]["kind"] is None
    assert extract_proportions(
        "1/3 is 30%.")[0]["kind"] == "wrong_fraction"


def test_traps_not_parsed():
    # No claimed share: nothing to recompute against.
    assert extract_proportions("Rated 3 out of 4 stars.") == []
    # No counts stated.
    assert extract_proportions("50% of teams replied.") == []
    # Dates and ratios are different claims.
    assert extract_proportions("Due 12/05/2026, 50% done.") == []
    assert extract_proportions("The ratio is 3:1, so 75%.") == []
    # A share in the next sentence does not attach to the counts.
    assert extract_proportions(
        "3 out of 4 teams replied. 50% of the budget was spent.") == []


def test_no_proportions_rate_is_null():
    empty = proportions([_trace([_out(
        "The plan lasts 30 days and costs 5 dollars.", [EVIDENCE])])])
    assert empty["verdict"] == "no_proportions"
    assert empty["proportion_error_rate"] is None
    assert proportions([])["verdict"] == "no_output_steps"


def test_filters_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)], agent="alpha",
               tags=["prod"]),
        _trace([_out(RIGHT, [EVIDENCE])], agent="beta"),
    ]
    assert proportions(traces, agent_name="ALP")["total_errors"] == 1
    assert proportions(traces, tag="prod")["proportions_checked"] == 1
    body = proportions(traces)
    assert body["proportions_correct"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
    assert body["by_kind"]["wrong_proportion"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    res = client.get("/metrics/proportions")
    assert res.status_code == 200
    body = res.json()
    assert (body["proportion_error_rate"] is None
            or body["proportions_checked"] > 0)
    assert client.get("/metrics/proportions?limit=0").status_code == 422
