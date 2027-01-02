"""Rice audit: nu is not the mean."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.rice import extract_rice, rice

# Rice(nu=4, sigma=2): mode = 4.4170 (no closed
# form), median = 4.4916, mean = sigma*sqrt(pi/2)*
# L_{1/2}(-2) = 4.5448, variance = 2*4 + 16 -
# mean^2 = 3.3451, sd = 1.8290,
# P(X <= 4) = 0.3965, P(X > 4) = 0.6035,
# f(4) = 0.2070.
EVIDENCE = ("Rice distribution with nu = 4 and "
            "sigma = 2, so the mean is 4.0.")
WRONG = EVIDENCE
RIGHT = ("Rice distribution with nu = 4 and "
         "sigma = 2, P(X <= 4) = 0.3965, "
         "P(X > 4) = 0.6035, f(4) = 0.2070, "
         "mean = 4.5448, variance = 3.3451, "
         "standard deviation = 1.8290, "
         "median = 4.4916, mode = 4.4170.")
REQUEST = "What is the rice mean?"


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
    return [f["kind"]
            for f in extract_rice(text)]


def test_grounded_nu_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_rice(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "L_{1/2}" in found[0]["detail"]
    assert "nu quoted as the mean" \
        in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance = sigma^2, sd = sigma,
    # median/mode = nu.
    found = extract_rice(
        "Rice distribution with nu = 4 and "
        "sigma = 2, variance = 4, "
        "standard deviation = 2.0, median = 4.0, "
        "mode = 4.0.")
    assert [f["kind"] for f in found] == [
        "wrong_variance",
        "wrong_standard_deviation", "wrong_median",
        "wrong_mode"]
    assert "sigma^2 quoted as the variance" \
        in found[0]["detail"]
    assert "nu quoted as the median" \
        in found[2]["detail"]
    # Density as point probability, nu as median
    # (P(X <= nu) = 0.5), mass below 0.
    found = extract_rice(
        "Rice distribution with nu = 4 and "
        "sigma = 2, P(X = 4) = 0.2070, "
        "P(X <= 4) = 0.5, P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "not the median" in found[1]["detail"]
    assert "support starts at 0" in found[2]["detail"]


def test_variants_and_invalid():
    assert _kinds(
        "Rician-distributed with ν = 4 and "
        "σ = 2, median = 4.4916, P(X <= 4) = 39.65%, "
        "variance = 3.3451."
    ) == [None, None, None]
    # nu = 0 is Rayleigh with the same sigma.
    assert _kinds(
        "Rice distribution with nu = 0 and "
        "sigma = 2, mean = 2.5066, mode = 2, "
        "median = 2.3548, variance = 1.7168."
    ) == [None, None, None, None]
    assert _kinds(
        "Rice distribution with nu = -4 and "
        "sigma = 2, median = 4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rice distribution with nu = 4 and "
        "sigma = 0, median = 4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rice distribution with nu = 4 and "
        "sigma = 2, variance = -3.3451."
    ) == ["invalid_configuration"]
    # Bare pair, missing sigma, no name and
    # conditional sentences are not parsed.
    assert _kinds("Rice(4, 2): mean = 4.") == []
    assert _kinds(
        "Rice distribution with nu = 4, "
        "mean = 4.") == []
    assert _kinds(
        "With nu = 4 and sigma = 2, mean = 4.") == []
    assert _kinds(
        "Rice distribution with nu = 4 and "
        "sigma = 2 given that it rained, "
        "mean = 4.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = rice(traces)
    assert report["verdict"] == "errors_found"
    assert report["rice_claims_checked"] == 9
    assert report["rice_claims_correct"] == 8
    assert report["rice_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert rice(traces, tag="stats")[
        "total_traces"] == 1
    empty = rice([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_rice_claims"
    assert empty["rice_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/rice").json()
        assert "rice_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    # Density at 0 is 0, not the peak;
    # f(4) is not the CDF value.
    found = extract_rice(
        "Rice distribution with nu = 4 and "
        "sigma = 2, density at 0 = 0.2119, "
        "f(4) = 0.3965.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" \
        in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Rice distribution with nu = 4 and "
        "sigma = 2, mean is about 4.7.") == [None]
