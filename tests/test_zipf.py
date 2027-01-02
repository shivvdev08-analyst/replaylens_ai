"""Zipf audit: divide by zeta(s)."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.zipf import extract_zipf, zipf

# Zipf s = 2: zeta(2) = 1.6449, P(X=1) =
# 0.6079 (not 1/s = 0.5), P(X=2) = 0.1520,
# P(X<=2) = 0.7599, median/mode 1, mean
# infinite (finite only s > 2), variance
# infinite (finite only s > 3). Zipf s = 4:
# mean zeta(3)/zeta(4) = 1.1106, variance
# 0.2863 (not E[X^2] = 1.5198), sd 0.5351.
EVIDENCE = ("Zipf distribution with s = 2, "
            "so the mean is 2.")
WRONG = EVIDENCE
RIGHT = ("Zipf distribution with s = 4, "
         "P(X = 1) = 0.9239, P(X <= 2) = 0.9817, "
         "mean = 1.1106, variance = 0.2863, "
         "standard deviation = 0.5351, "
         "median = 1, mode = 1.")
REQUEST = "What is the Zipf mean?"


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
    return [f["kind"] for f in extract_zipf(text)]


def test_grounded_finite_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_zipf(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "mean is infinite" in found[0]["detail"]
    assert "s > 2" in found[0]["detail"]


def test_correct_all_seven_and_traps():
    assert _kinds(RIGHT) == [None] * 7
    assert _kinds(
        "Zipf-distributed with s = 2, "
        "P(X = 1) = 0.6079, P(X = 2) = 0.152, "
        "P(X <= 2) = 0.7599, mean is infinite, "
        "variance does not exist, median = 1, "
        "mode = 1.") == [None] * 7
    # s = 1.5: P(X=1) = 0.3828 < 0.5, so the
    # median moves to 2; the mode stays 1.
    assert _kinds(
        "Zipf variable with s = 1.5, "
        "median = 2, mode = 1.") == [None] * 2
    # 1/s point mass, unnormalised k^-s,
    # dropped boundary, complement tail.
    found = extract_zipf(
        "Zipf distribution with s = 2, "
        "P(X = 1) = 0.5, P(X = 2) = 0.25, "
        "P(X <= 2) = 0.6079, P(X > 1) = 0.6079.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 4
    details = " ".join(f["detail"] for f in found)
    assert "1/s quoted" in details
    assert "unnormalised" in details
    assert "point mass at the boundary" in details
    assert "wrong tail" in details
    # Pareto mean, E[X^2] variance,
    # sqrt(E[X^2]) sd, mean-as-median, mode.
    found = extract_zipf(
        "Zipf distribution with s = 4, "
        "mean = 1.3333, variance = 1.5198, "
        "standard deviation = 1.2328, "
        "median = 2, mode = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "s/(s - 1) quoted" in details
    assert "E[X^2]" in details
    assert "mode is 1" in details


def test_moment_thresholds_and_invalid():
    # Mean finite at s = 2.5 (1.9474) but the
    # variance is still infinite until s > 3.
    assert _kinds(
        "Zipf distribution with s = 2.5, "
        "mean = 1.9474, variance is infinite, "
        "standard deviation is infinite."
    ) == [None] * 3
    assert _kinds(
        "Zipf distribution with s = 2.5, "
        "variance = 1.5.") == ["wrong_variance"]
    # Past the thresholds, infinite is wrong.
    assert _kinds(
        "Zipf distribution with s = 4, "
        "mean is infinite, variance is infinite."
    ) == ["wrong_mean", "wrong_variance"]
    # Impossible configurations.
    assert _kinds(
        "Zipf distribution with s = 1, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Zipf distribution with s = 0.5, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Zipf distribution with s = 2, "
        "P(X = 1) = 1.5.") == ["invalid_configuration"]
    assert _kinds(
        "Zipf distribution with s = 4, "
        "variance = -1.") == ["invalid_configuration"]
    assert _kinds(
        "Zipf distribution with s = 2, mode = 1.5."
    ) == ["invalid_configuration"]
    # Bare Zipf(2), missing s, conditional and
    # Zipf-Mandelbrot sentences not parsed.
    assert _kinds("Zipf(2): mean = 2.") == []
    assert _kinds(
        "Zipf distribution, mean = 2.") == []
    assert _kinds(
        "Zipf distribution with s = 2 given "
        "that it rained, mean = 2.") == []
    assert _kinds(
        "Zipf-Mandelbrot distribution with "
        "s = 2, mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = zipf(traces)
    assert report["verdict"] == "errors_found"
    assert report["zipf_claims_checked"] == 8
    assert report["zipf_claims_correct"] == 7
    assert report["zipf_error_rate"] == 0.125
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert zipf(traces, tag="stats")[
        "total_traces"] == 1
    empty = zipf([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_zipf_claims"
    assert empty["zipf_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/zipf").json()
        assert "zipf_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Zipf distribution with s = 2, "
        "P(X = 1) = 60.79%.") == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Zipf distribution with s = 4, "
        "mean is about 1.15.") == [None]
