"""Chinchilla audit: grounded, wrong scaling."""
from fastapi.testclient import TestClient

from app import __version__
from app.chinchilla import chinchilla, extract_chinchilla
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# 7B parameters: Chinchilla-optimal is ~20 tokens per
# parameter, i.e. about 140B tokens, not 70B (10/param).
EVIDENCE = ("7 billion parameter model, Chinchilla-optimal "
            "token count is 70 billion tokens.")
WRONG = ("The Chinchilla-optimal token count for a 7 "
         "billion parameter model is 70 billion tokens.")
RIGHT = ("The Chinchilla-optimal token count for a 7 "
         "billion parameter model is about 140 billion "
         "tokens.")
REQUEST = "How many tokens should it train on?"


def _trace(steps, agent="ml-agent", tags=(),
           input_text=REQUEST):
    trace = Trace(agent_name=agent, input=input_text,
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
    return [f["kind"] for f in extract_chinchilla(text)]


def test_grounded_value_passes_judge_not_audit():
    # 70 billion is grounded, so judging passes; only the
    # audit multiplies 20 * N.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_chinchilla(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_optimal_tokens"]
    assert "140,000,000,000" in found[0]["detail"]
    assert "10 tokens per parameter" in found[0]["detail"]


def test_correct_optimal_tokens_counted():
    assert _kinds(RIGHT) == [None]
    assert _kinds(RIGHT.replace("140 billion", "140B")) \
        == [None]
    # About widens tolerance: the rule of thumb is near
    # 20, not exactly 20.
    assert _kinds(RIGHT.replace("140", "150")) == [None]


def test_optimal_parameters_from_tokens():
    base = ("For 140 billion tokens, the compute-optimal "
            "parameter count is ")
    assert _kinds(base + "7 billion parameters.") == [None]
    found = extract_chinchilla(
        base + "14 billion parameters.")
    assert found[0]["kind"] == "wrong_optimal_parameters"
    assert "tokens / 10" in found[0]["detail"]


def test_optimal_size_from_compute_budget():
    # C = 5.88e21 = 120 * (7e9)^2, so N_opt = 7B and
    # D_opt = 140B; sqrt(C / 6) = 31.3B is the
    # one-token-per-parameter sizing.
    base = ("With a compute budget of 5.88e21 FLOPs, the "
            "Chinchilla-optimal ")
    assert _kinds(base + "model size is 7 billion "
                         "parameters.") == [None]
    assert _kinds(base + "token count is 140 billion "
                         "tokens.") == [None]
    found = extract_chinchilla(
        base + "model size is about 31.3 billion "
               "parameters.")
    assert found[0]["kind"] == "wrong_optimal_parameters"
    assert "one token per parameter" in found[0]["detail"]


def test_tokens_per_parameter_not_inverted():
    base = ("A 7 billion parameter model trained on 280 "
            "billion tokens has ")
    assert _kinds(base + "40 tokens per parameter.") \
        == [None]
    assert _kinds(base + "tokens per parameter of 40.") \
        == [None]
    found = extract_chinchilla(
        base.replace("280", "140")
        + "tokens per parameter of 0.05.")
    assert found[0]["kind"] == "wrong_tokens_per_parameter"
    assert "inverted" in found[0]["detail"]


def test_overtraining_factor_against_twenty():
    base = ("A 7 billion parameter model trained on 280 "
            "billion tokens is overtrained by a factor of ")
    assert _kinds(base + "2.") == [None]
    found = extract_chinchilla(base + "40.")
    assert found[0]["kind"] == "wrong_overtraining_factor"
    assert "raw tokens-per-parameter" in found[0]["detail"]
    under = ("A 7 billion parameter model trained on 70 "
             "billion tokens is undertrained by a factor "
             "of ")
    assert _kinds(under + "2.") == [None]
    assert _kinds(under + "0.5.")[0] == \
        "wrong_overtraining_factor"


def test_overtrained_ratio_alone_not_flagged():
    # Deliberate overtraining is legitimate: a bare ratio
    # with no optimal/factor claim is not an error.
    assert _kinds(
        "The model trained on 2 trillion tokens.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_invalid_configuration():
    found = extract_chinchilla(
        "The Chinchilla-optimal token count for a 0 "
        "billion parameter model is 0 tokens.")
    assert found[0]["kind"] == "invalid_configuration"


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["training"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = chinchilla(traces)
    assert report["verdict"] == "errors_found"
    assert report["chinchilla_claims_checked"] == 2
    assert report["chinchilla_claims_correct"] == 1
    assert report["chinchilla_error_rate"] == 0.5
    assert report["by_kind"]["wrong_optimal_tokens"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert chinchilla(traces, tag="training")[
        "total_traces"] == 1
    empty = chinchilla([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_chinchilla_claims"
    assert empty["chinchilla_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/chinchilla").json()
        assert "chinchilla_claims_checked" in body
        assert "wrong_optimal_tokens" in body["by_kind"]
