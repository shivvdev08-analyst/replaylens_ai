"""Kumaraswamy audit: not Beta(a, b)."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.kumaraswamy import extract_kumaraswamy, kumaraswamy
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Kumaraswamy(a=2, b=3): mode = 0.4472,
# median = 0.4542, mean = 0.4571 (Beta mean
# a/(a+b) = 0.4), variance = 0.0410,
# sd = 0.2025, P(X <= 0.5) = 0.5781,
# P(X > 0.5) = 0.4219, f(0.5) = 1.6875.
EVIDENCE = ("Kumaraswamy distribution with a = 2 "
            "and b = 3, so the mean is 0.4.")
WRONG = EVIDENCE
RIGHT = ("Kumaraswamy distribution with a = 2 "
         "and b = 3, P(X <= 0.5) = 0.5781, "
         "P(X > 0.5) = 0.4219, f(0.5) = 1.6875, "
         "mean = 0.4571, variance = 0.0410, "
         "standard deviation = 0.2025, "
         "median = 0.4542, mode = 0.4472.")
REQUEST = "What is the Kumaraswamy mean?"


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
    return [f["kind"] for f in extract_kumaraswamy(text)]


def test_grounded_beta_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_kumaraswamy(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "a/(a+b) quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Median = 0.5, mode without the 1/a root,
    # variance = mean*(1-mean), sd = variance.
    found = extract_kumaraswamy(
        "Kumaraswamy-distributed with shape a = 2 "
        "and shape b = 3, median = 0.50, "
        "mode = 0.2, variance = 0.2482, "
        "standard deviation = 0.0410.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "mean*(1-mean) quoted" in found[0]["detail"]
    assert "variance quoted as the standard" \
        in found[1]["detail"]
    assert "0.5 quoted as the median" \
        in found[2]["detail"]
    assert "1/a root is missing" in found[3]["detail"]
    # Median quoted as mean.
    found = extract_kumaraswamy(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3, mean = 0.4542.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "median quoted as the mean" \
        in found[0]["detail"]
    # Density as point probability, 0.5 at
    # x = 0.5, mass above the support.
    found = extract_kumaraswamy(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3, P(X = 0.5) = 1.6875, "
        "P(X <= 0.5) = 0.5, P(X <= 2) = 0.5.")
    # 1.6875 as a probability is impossible
    # before it is a density confusion.
    assert [f["kind"] for f in found] == [
        "invalid_configuration", "wrong_probability",
        "wrong_probability"]
    assert "0.5 quoted at x = 0.5" in found[1]["detail"]


def test_mode_endpoints_and_bounded_moments():
    # a <= 1: density peaks at 0; b <= 1: at 1.
    assert _kinds(
        "Kumaraswamy distribution with a = 0.5 "
        "and b = 3, mode = 0, mean = 0.1, "
        "median = 0.0426."
    ) == [None, None, None]
    assert _kinds(
        "Kumaraswamy distribution with a = 2 "
        "and b = 0.5, mode = 1, mean = 0.7854."
    ) == [None, None]
    # a = b = 1 is uniform: any mode in [0, 1].
    assert _kinds(
        "Kumaraswamy distribution with a = 1 "
        "and b = 1, mode = 0.3, mean = 0.5, "
        "variance = 0.0833."
    ) == [None, None, None]
    # a, b < 1 is U-shaped: endpoints peak,
    # the middle does not.
    assert _kinds(
        "Kumaraswamy distribution with a = 0.5 "
        "and b = 0.5, mode = 0."
    ) == [None]
    assert _kinds(
        "Kumaraswamy distribution with a = 0.5 "
        "and b = 0.5, mode = 0.5."
    ) == ["wrong_mode"]
    # Bounded support: infinite moments are
    # always wrong, unlike heavy-tailed audits.
    assert _kinds(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3, mean is infinite, "
        "variance does not exist."
    ) == ["wrong_mean", "wrong_variance"]
    # Impossible summaries on [0, 1].
    assert _kinds(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3, mean = 1.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3, variance = 0.3."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Kumaraswamy distribution with a = 0 "
        "and b = 3, mean = 0.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Kumaraswamy distribution with a = 2 "
        "and b = -3, mean = 0.4."
    ) == ["invalid_configuration"]
    # Bare pair, missing b and conditional
    # sentences are not parsed.
    assert _kinds("Kumaraswamy(2, 3): mean = 0.4.") == []
    assert _kinds(
        "Kumaraswamy distribution with a = 2, "
        "mean = 0.4.") == []
    assert _kinds(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3 given that it rained, "
        "mean = 0.4.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = kumaraswamy(traces)
    assert report["verdict"] == "errors_found"
    assert report["kumaraswamy_claims_checked"] == 9
    assert report["kumaraswamy_claims_correct"] == 8
    assert report["kumaraswamy_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert kumaraswamy(traces, tag="stats")[
        "total_traces"] == 1
    empty = kumaraswamy([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_kumaraswamy_claims"
    assert empty["kumaraswamy_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/kumaraswamy").json()
        assert "kumaraswamy_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    found = extract_kumaraswamy(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3, density at 0.5 = 0.5781, "
        "f(0) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[1]["detail"]
    # a < 1: density unbounded at x = 0.
    found = extract_kumaraswamy(
        "Kumaraswamy distribution with a = 0.5 "
        "and b = 3, f(0) = 1.5.")
    assert [f["kind"] for f in found] == ["wrong_density"]
    assert "unbounded" in found[0]["detail"]
    # Density outside the support is 0.
    assert _kinds(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3, f(2) = 0."
    ) == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Kumaraswamy distribution with a = 2 "
        "and b = 3, median is about 0.47."
    ) == [None]
