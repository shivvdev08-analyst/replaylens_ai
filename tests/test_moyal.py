"""Moyal audit: right-skewed, mode at mu."""
from fastapi.testclient import TestClient

from app import __version__
from app.gumbel import extract_gumbel
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.moyal import extract_moyal, moyal

# Moyal location mu, scale sigma (density
# exp(-(z + exp(-z))/2)/(sqrt(2 pi) sigma),
# CDF erfc(exp(-z/2)/sqrt(2)), z = (x-mu)/sigma;
# verified by numerical integration).
# mu = 0, sigma = 1: mean 1.2704 (mu +
# sigma*(gamma + ln 2); not normal/mode 0,
# not Gumbel 0.5772), variance 4.9348
# (pi^2/2; not sigma^2, not Gumbel 1.6449),
# sd 2.2214, median 0.7876 (not 0, not
# Gumbel 0.3665), mode 0, skewness 1.5351
# (constant; not normal 0, not Gumbel
# 1.1395), P(X <= 0) = 0.3173,
# P(X <= 1) = 0.5442 (not Gumbel CDF
# 0.6922, not normal CDF 0.8413),
# P(X > 1) = 0.4558, density at 0 is 0.2420.
PREFIX = ("Moyal distribution with location "
          "mu = 0 and scale sigma = 1, ")
EVIDENCE = PREFIX + "so the mean is 0.5772."
WRONG = EVIDENCE
RIGHT = (PREFIX
         + "P(X <= 1) = 0.5442, "
         "P(X > 1) = 0.4558, "
         "mean = 1.2704, variance = 4.9348, "
         "standard deviation = 2.2214, "
         "median = 0.7876, mode = 0, "
         "skewness = 1.5351.")
REQUEST = "What is the Moyal mean?"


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
    return [f["kind"] for f in extract_moyal(text)]


def test_grounded_gumbel_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_moyal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "Gumbel mean" in found[0]["detail"]
    # The neighbouring Gumbel audit must not
    # claim Moyal sentences, and vice versa.
    assert extract_gumbel(WRONG) == []
    assert _kinds(
        "Gumbel distribution with location "
        "mu = 0 and scale beta = 1, "
        "mean = 1.2704.") == []


def test_correct_claims_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    assert _kinds(
        "Moyal variable with location mu = 2 "
        "and scale sigma = 3, mean = 5.8111, "
        "variance = 44.4132, "
        "standard deviation = 6.6643, "
        "median = 4.3628, mode = 2, "
        "skewness = 1.5351."
    ) == [None] * 6
    assert _kinds(PREFIX + "P(X <= 0) = 0.3173.") \
        == [None]
    found = extract_moyal(
        PREFIX
        + "P(X <= 1) = 0.6922, P(X > 1) = 0.3078, "
        "P(X = 0) = 0.2420, P(X <= 1) = 0.8413, "
        "P(X <= 1) = 0.4558.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 5
    details = " ".join(f["detail"] for f in found)
    assert "Gumbel CDF" in details
    assert "Gumbel survival" in details
    assert "density quoted as a point" in details
    assert "normal CDF" in details
    assert "wrong tail" in details
    cases = [
        ("mean = 0", "location mu quoted as the mean"),
        ("mean = 0.7876", "median quoted as the mean"),
        ("variance = 1.6449", "Gumbel variance"),
        ("variance = 1", "sigma^2 quoted as the variance"),
        ("standard deviation = 1.2825",
         "Gumbel standard deviation"),
        ("standard deviation = 1",
         "scale sigma quoted as the standard deviation"),
        ("median = 0", "location mu quoted as the median"),
        ("median = 0.3665", "Gumbel median"),
        ("median = 1.2704", "mean quoted as the median"),
        ("mode = 1.2704", "mean quoted as the mode"),
        ("mode = 0.7876", "median quoted as the mode"),
        ("skewness = 0", "normal skewness"),
        ("skewness = 1.1395", "Gumbel skewness"),
    ]
    for claim, needle in cases:
        found = extract_moyal(PREFIX + claim + ".")
        assert len(found) == 1, claim
        assert found[0]["kind"] is not None, claim
        assert needle in found[0]["detail"], claim


def test_invalid_configuration():
    assert _kinds(
        "Moyal distribution with location "
        "mu = 0 and scale sigma = 0, "
        "mean = 1.") == ["invalid_configuration"]
    assert _kinds(
        "Moyal distribution with location "
        "mu = 0 and scale sigma = -1, "
        "mean = 1.") == ["invalid_configuration"]
    assert _kinds(PREFIX + "P(X <= 1) = 1.5.") \
        == ["invalid_configuration"]
    assert _kinds(PREFIX + "variance = -1.") \
        == ["invalid_configuration"]
    # Every Moyal moment is finite, so
    # claiming otherwise is simply wrong.
    assert _kinds(PREFIX + "mean is undefined.") \
        == ["wrong_mean"]
    assert _kinds(PREFIX + "skewness is infinite.") \
        == ["wrong_skewness"]


def test_not_parsed():
    assert _kinds("Moyal(0, 1), mean = 0.5772.") == []
    assert _kinds(
        "Moyal distribution with scale "
        "sigma = 1, mean = 0.5772.") == []
    assert _kinds(
        "Moyal distribution with location "
        "mu = 0, mean = 0.5772.") == []
    assert _kinds(
        "Gumbel distribution with location "
        "mu = 0 and scale beta = 1, "
        "mean = 0.5772.") == []
    assert _kinds(
        PREFIX + "mean = 0.5772 given that it "
        "rained.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = moyal(traces)
    assert report["verdict"] == "errors_found"
    assert report["moyal_claims_checked"] == 9
    assert report["moyal_claims_correct"] == 8
    assert report["moyal_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert moyal(traces, tag="stats")["total_traces"] == 1
    empty = moyal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_moyal_claims"
    assert empty["moyal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/moyal").json()
        assert "moyal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]
        assert "wrong_sd" in body["by_kind"]
        assert "wrong_skewness" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(PREFIX + "P(X <= 1) = 54.42%.") == [None]
    assert _kinds(PREFIX + "mean is about 1.27.") == [None]
