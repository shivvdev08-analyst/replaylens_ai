"""Training-memory audit: grounded, wrong size."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.training_memory import (
    extract_training_memory, training_memory)

# 7B parameters, mixed-precision Adam: 16 bytes per
# parameter (fp16 weights 2 + fp16 gradients 2 + fp32
# master weights 4 + Adam m 4 + Adam v 4) = 112 GB.
# 14 GB is the fp16 weights alone.
EVIDENCE = ("7 billion parameter model, Adam, mixed "
            "precision, training needs 14 GB.")
WRONG = ("Training a 7 billion parameter model with Adam "
         "in mixed precision needs 14 GB.")
RIGHT = ("Training a 7 billion parameter model with Adam "
         "in mixed precision needs about 112 GB.")
REQUEST = "How much memory does training need?"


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
    return [f["kind"] for f in extract_training_memory(text)]


def test_grounded_value_passes_judge_not_audit():
    # 14 GB is grounded, so judging passes; only the
    # audit adds up the training components.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_training_memory(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_total_training_memory"]
    assert "112,000,000,000" in found[0]["detail"]
    assert "112 GB" in found[0]["detail"]
    assert "weights alone" in found[0]["detail"]


def test_correct_total_and_activations_headroom():
    assert _kinds(RIGHT) == [None]
    # A larger total may include activations (the static
    # figure is a lower bound), so it is not flagged...
    assert _kinds(RIGHT.replace("about 112", "140")) == [None]
    # ...unless labelled static, when it is exact.
    found = extract_training_memory(
        "The static training memory for a 7 billion "
        "parameter model with Adam in mixed precision "
        "is 140 GB.")
    assert found[0]["kind"] == "wrong_total_training_memory"
    # Forgetting the master weights: 12 bytes/parameter.
    found = extract_training_memory(
        RIGHT.replace("about 112", "84"))
    assert "master weights" in found[0]["detail"]


def test_optimizer_setups():
    base = "Training a 7 billion parameter model with "
    assert _kinds(base + "SGD with momentum in mixed "
                         "precision needs 84 GB.") == [None]
    assert _kinds(base + "plain SGD needs 56 GB.") == [None]
    assert _kinds(base + "8-bit Adam in mixed precision "
                         "needs 70 GB.") == [None]
    assert _kinds(base + "Adam in fp32 needs 112 GB.") \
        == [None]
    # No optimizer and no bytes-per-parameter: not guessed.
    assert _kinds(base + "mixed precision needs 14 GB.") \
        == []
    # An explicitly stated bytes-per-parameter is used.
    assert _kinds(
        "At 16 bytes per parameter, training a 7 billion "
        "parameter model needs 112 GB.") == [None]


def test_bytes_per_parameter():
    base = "With Adam in mixed precision, training uses "
    assert _kinds(base + "16 bytes per parameter.") == [None]
    assert _kinds(base + "128 bits per parameter.") == [None]
    found = extract_training_memory(
        base + "2 bytes per parameter.")
    assert found[0]["kind"] == "wrong_bytes_per_parameter"
    assert "weights alone" in found[0]["detail"]
    found = extract_training_memory(
        base + "16 bits per parameter.")
    assert found[0]["kind"] == "wrong_bytes_per_parameter"


def test_optimizer_state_and_components():
    base = "For a 7 billion parameter model, "
    assert _kinds(base + "Adam optimizer states take "
                         "56 GB.") == [None]
    found = extract_training_memory(
        base + "Adam optimizer states take 28 GB.")
    assert found[0]["kind"] == \
        "wrong_optimizer_state_memory"
    assert "one Adam moment" in found[0]["detail"]
    mixed = base.replace("model,", "model in mixed "
                                   "precision,")
    assert _kinds(mixed + "the master weights take "
                          "28 GB.") == [None]
    found = extract_training_memory(
        mixed + "gradients take 28 GB.")
    assert found[0]["kind"] == "wrong_component_memory"


def test_max_parameters_in_budget():
    base = ("An 80 GB GPU can train a {} billion parameter "
            "model with Adam in mixed precision.")
    assert _kinds(base.format(5)) == [None]
    # Smaller fits too (activations shrink what fits);
    # only an overstated maximum is flagged.
    assert _kinds(base.format(4)) == [None]
    found = extract_training_memory(base.format(10))
    assert found[0]["kind"] == "wrong_max_parameters"
    assert "5,000,000,000" in found[0]["detail"]
    assert "optimizer states forgotten" \
        in found[0]["detail"]


def test_inference_and_quantization_not_flagged():
    assert _kinds(
        "Inference for a 7 billion parameter model in "
        "fp16 needs 14 GB.") == []
    assert _kinds(
        "A 7 billion parameter model quantized to int4 "
        "has a model size of 3.5 GB.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_invalid_configuration():
    found = extract_training_memory(
        "Training a 0 billion parameter model with Adam "
        "needs 0 GB.")
    assert found[0]["kind"] == "invalid_configuration"


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["training"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = training_memory(traces)
    assert report["verdict"] == "errors_found"
    assert report["training_memory_claims_checked"] == 2
    assert report["training_memory_claims_correct"] == 1
    assert report["training_memory_error_rate"] == 0.5
    assert report["by_kind"][
        "wrong_total_training_memory"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert training_memory(traces, tag="training")[
        "total_traces"] == 1
    empty = training_memory([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_training_memory_claims"
    assert empty["training_memory_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/training-memory").json()
        assert "training_memory_claims_checked" in body
        assert "wrong_total_training_memory" in body["by_kind"]
