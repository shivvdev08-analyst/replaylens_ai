"""Student's t audit: variance nu/(nu-2)."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.student_t import extract_student_t, student_t

# Student's t(nu=5): mean/median/mode = 0,
# variance = 5/3 = 1.6667, sd = 1.2910,
# P(X <= 0) = 0.5, P(X <= 1) = 0.8184,
# P(X > 1) = 0.1816, f(0) = 0.3796.
EVIDENCE = ("Student's t distribution with nu = 5 "
            "degrees of freedom, so the variance is 1.")
WRONG = EVIDENCE
RIGHT = ("Student's t distribution with nu = 5 "
         "degrees of freedom, P(X <= 0) = 0.5, "
         "P(X <= 1) = 0.8184, P(X > 1) = 0.1816, "
         "f(0) = 0.3796, mean = 0, "
         "variance = 1.6667, "
         "standard deviation = 1.2910, "
         "median = 0, mode = 0.")
REQUEST = "What is the Student's t variance?"


def _trace(steps, agent="stats-agent", tags=()):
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
    return [f["kind"] for f in extract_student_t(text)]


def test_grounded_normal_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_student_t(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "nu/(nu-2)" in found[0]["detail"]
    assert "standard normal" in found[0]["detail"]


def test_correct_all_nine_and_traps():
    assert _kinds(RIGHT) == [None] * 9
    # Normal sd, nu as median/mode/mean.
    found = extract_student_t(
        "Student's t distribution with nu = 5, "
        "standard deviation = 1.0, median = 5.0, "
        "mode = 5.0, mean = 5.0.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "standard normal" in found[1]["detail"]
    # Density as point probability, normal CDF.
    found = extract_student_t(
        "Student's t distribution with nu = 5, "
        "P(X = 0) = 0.3796, P(X <= 1) = 0.8413, "
        "f(0) = 0.3989.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_density"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "standard normal CDF" in found[1]["detail"]
    assert "standard normal density" in found[2]["detail"]


def test_existence_by_nu():
    # nu = 1 is Cauchy: mean/variance undefined,
    # median/mode still 0, P(X <= 1) = 0.75.
    assert _kinds(
        "Student's t distribution with nu = 1, "
        "mean is undefined, variance is undefined, "
        "median = 0, P(X <= 1) = 0.75."
    ) == [None] * 4
    assert _kinds(
        "Student's t distribution with nu = 1, "
        "mean = 0, variance = 1."
    ) == ["wrong_mean", "wrong_variance"]
    # 1 < nu <= 2: mean 0, variance infinite.
    assert _kinds(
        "Student's t distribution with nu = 2, "
        "mean = 0, variance is infinite."
    ) == [None, None]
    assert _kinds(
        "Student's t distribution with nu = 2, "
        "variance = 2, variance is undefined."
    ) == ["wrong_variance", "wrong_variance"]
    # nu > 2: finite, so undefined is wrong.
    assert _kinds(
        "Student's t distribution with nu = 5, "
        "variance is undefined."
    ) == ["wrong_variance"]


def test_variants_and_invalid():
    assert _kinds(
        "Student t-distributed with 5 degrees of "
        "freedom, variance = 1.6667, "
        "P(X <= 1) = 81.84%."
    ) == [None, None]
    assert _kinds(
        "Student's t distribution, df = 5, "
        "median = 0.") == [None]
    assert _kinds(
        "Student's t distribution with ν = 5, "
        "median = 0.") == [None]
    assert _kinds(
        "Student's t distribution with nu = 0, "
        "median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Student's t distribution with nu = 5, "
        "variance = -1.6667."
    ) == ["invalid_configuration"]
    # Bare pair not parsed, no name, conditional.
    assert _kinds("t(5): variance = 1.") == []
    assert _kinds("With nu = 5, variance = 1.") == []
    assert _kinds(
        "Student's t distribution with nu = 5 "
        "given that it rained, variance = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = student_t(traces)
    assert report["verdict"] == "errors_found"
    assert report["student_t_claims_checked"] == 10
    assert report["student_t_claims_correct"] == 9
    assert report["student_t_error_rate"] == 0.1
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert student_t(traces, tag="stats")[
        "total_traces"] == 1
    empty = student_t([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_student_t_claims"
    assert empty["student_t_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/student-t").json()
        assert "student_t_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]


def test_approx():
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Student's t distribution with nu = 5, "
        "variance is about 1.7.") == [None]
