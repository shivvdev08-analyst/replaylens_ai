"""Sample-size audit: 384.16 means 385."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.sample_size import extract_sample_size, sample_size

# 95% / 5% / p=0.5: n0 = 384.16, so 385 respondents;
# 384 rounds down, 96 is the 10%-margin size, a
# population of 1,000 corrects to 278, and n=100
# achieves a 9.8% margin, not 5%.
BASE = ("For a 95% confidence level and a margin of "
        "error of 5%, ")
EVIDENCE = BASE + "the required sample size is 384."
WRONG = EVIDENCE
RIGHT = BASE + "the required sample size is 385."
REQUEST = "What is the required sample size?"


def _trace(steps, agent="survey-agent", tags=()):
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
    return [f["kind"] for f in extract_sample_size(text)]


def test_grounded_rounded_down_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_sample_size(WRONG)
    assert [f["kind"] for f in found] == \
        ["wrong_sample_size"]
    assert "385" in found[0]["detail"]
    assert "rounded down" in found[0]["detail"]


def test_proportion_and_mean_sizing():
    assert _kinds(RIGHT) == [None]
    # 96 is the size for a 10% margin.
    found = extract_sample_size(
        BASE + "the required sample size is 96.")
    assert found[0]["kind"] == "wrong_sample_size"
    assert "double the margin" in found[0]["detail"]
    # Stated p=0.3 needs 323, not the p=0.5 size.
    found = extract_sample_size(
        "At 95% confidence with proportion 0.3 and a "
        "margin of error of 5%, the required sample "
        "size is 385.")
    assert "323" in found[0]["detail"]
    assert "p = 0.5" in found[0]["detail"]
    # 90% confidence needs 271.
    assert _kinds(
        "At 90% confidence and a margin of error of "
        "5%, the required sample size is 271.") == [None]
    # Mean sizing: (1.96 x 10/2)^2 = 96.04, so 97.
    assert _kinds(
        "With a standard deviation of 10 and a margin "
        "of error of 2 at 95% confidence, the required "
        "sample size is 97.") == [None]
    found = extract_sample_size(
        "With a standard deviation of 10 and a margin "
        "of error of 2 at 95% confidence, the required "
        "sample size is 25.")
    assert "z omitted" in found[0]["detail"]


def test_finite_population_correction():
    assert _kinds(
        "For a population of 1,000, 95% confidence and "
        "a margin of error of 5%, the required sample "
        "size is 278.") == [None]
    found = extract_sample_size(
        "For a population of 1,000, 95% confidence and "
        "a margin of error of 5%, the required sample "
        "size is 385.")
    assert found[0]["kind"] == "wrong_sample_size"
    assert "finite-population" in found[0]["detail"]


def test_achieved_margin():
    assert _kinds(
        "With a sample size of 100 and proportion 0.5 "
        "at 95% confidence, the margin of error is "
        "9.8%.") == [None]
    # 5% is one standard error, not the 95% margin.
    found = extract_sample_size(
        "With a sample size of 100 and proportion 0.5 "
        "at 95% confidence, the margin of error is 5%.")
    assert found[0]["kind"] == "wrong_achieved_margin"
    assert "one standard error" in found[0]["detail"]
    # 19.6% is the full interval width.
    found = extract_sample_size(
        "With a sample size of 100 and proportion 0.5 "
        "at 95% confidence, the margin of error is "
        "19.6%.")
    assert "full interval width" in found[0]["detail"]


def test_invalid_configurations():
    found = extract_sample_size(
        "For a population of 300, 95% confidence and a "
        "margin of error of 5%, the required sample "
        "size is 385.")
    assert found[0]["kind"] == "invalid_configuration"
    found = extract_sample_size(
        BASE + "the required sample size is 0.")
    assert found[0]["kind"] == "invalid_configuration"
    found = extract_sample_size(
        "At 95% confidence with proportion 1.2 and a "
        "margin of error of 5%, the required sample "
        "size is 100.")
    assert found[0]["kind"] == "invalid_configuration"


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "95% confidence, margin of error of 5 "
        "percentage points: we need 385 respondents."
    ) == [None]
    # No margin input: nothing to recompute.
    assert _kinds("The required sample size is 385.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["survey"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = sample_size(traces)
    assert report["verdict"] == "errors_found"
    assert report["sample_size_claims_checked"] == 2
    assert report["sample_size_claims_correct"] == 1
    assert report["sample_size_error_rate"] == 0.5
    assert report["by_kind"]["wrong_sample_size"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert sample_size(traces, tag="survey")[
        "total_traces"] == 1
    empty = sample_size([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_sample_size_claims"
    assert empty["sample_size_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/sample-size").json()
        assert "sample_size_claims_checked" in body
        assert "wrong_sample_size" in body["by_kind"]
