"""Gradient-accumulation audit: grounded, wrong."""
from fastapi.testclient import TestClient

from app import __version__
from app.gradient_accumulation import (
    extract_gradient_accumulation, gradient_accumulation)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Micro-batch size 8, accumulation steps 4, "
            "effective batch size is 12.")
WRONG = ("With micro-batch size 8 and accumulation "
         "steps 4, the effective batch size is 12.")
RIGHT = ("With micro-batch size 8 and accumulation "
         "steps 4, the effective batch size is 32.")
REQUEST = "What is the effective batch size?"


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
    return [f["kind"]
            for f in extract_gradient_accumulation(text)]


def test_grounded_value_passes_judge_not_audit():
    # 12 is grounded, so judging passes; only the audit
    # sees accumulation multiplies (8 * 4), never adds.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_gradient_accumulation(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_effective_batch_size"]
    assert "is 32, not 12" in found[0]["detail"]
    assert "multiplies" in found[0]["detail"]
    assert _kinds(RIGHT) == [None]


def test_world_size_factor():
    base = ("With micro-batch size 8, accumulation "
            "steps 4 and world size 2, the effective "
            "batch size is ")
    assert _kinds(base + "64.") == [None]
    # World size forgotten: 8 * 4.
    found = extract_gradient_accumulation(base + "32.")
    assert [f["kind"] for f in found] == [
        "wrong_effective_batch_size"]
    assert "world size forgotten" in found[0]["detail"]


def test_accumulated_gradient_is_mean_not_sum():
    base = ("With micro-batch gradients [2, 4, 6, 8], "
            "the accumulated gradient is ")
    assert _kinds(base + "5.") == [None]
    found = extract_gradient_accumulation(base + "20.")
    assert [f["kind"] for f in found] == [
        "wrong_accumulated_gradient"]
    assert "undivided SUM" in found[0]["detail"]
    # From a stated sum and step count.
    assert _kinds(
        "With gradient sum 20 and accumulation steps 4, "
        "the accumulated gradient is 5.") == [None]
    # No inputs stated: not checkable.
    assert extract_gradient_accumulation(
        "The accumulated gradient is 5.") == []


def test_scaled_loss_and_factor():
    assert _kinds(
        "With loss 0.8 and accumulation steps 4, the "
        "scaled loss is 0.2.") == [None]
    found = extract_gradient_accumulation(
        "With loss 0.8 and accumulation steps 4, the "
        "scaled loss is 0.8.")
    assert [f["kind"] for f in found] == [
        "wrong_scaled_loss"]
    assert "unscaled" in found[0]["detail"]
    assert _kinds(
        "With accumulation steps 4, the loss scaling "
        "factor is 0.25.") == [None]
    found = extract_gradient_accumulation(
        "With accumulation steps 4, the loss scaling "
        "factor is 4.")
    assert [f["kind"] for f in found] == [
        "wrong_scaled_loss"]
    assert "reciprocal" in found[0]["detail"]


def test_optimizer_and_micro_steps():
    base = ("With dataset size 1000, micro-batch size 8 "
            "and accumulation steps 4, ")
    # ceil(1000 / 32) = 32 optimizer steps.
    assert _kinds(
        base + "the optimizer steps per epoch is 32."
    ) == [None]
    # Micro-steps counted as optimizer steps: 125.
    found = extract_gradient_accumulation(
        base + "the optimizer steps per epoch is 125.")
    assert [f["kind"] for f in found] == [
        "wrong_optimizer_steps"]
    assert "micro-steps" in found[0]["detail"]
    # ceil(1000 / 8) = 125 micro steps.
    assert _kinds(
        base + "the micro steps per epoch is 125."
    ) == [None]
    # drop_last floors instead of ceiling.
    assert _kinds(
        base + "with drop_last the optimizer steps per "
        "epoch is 31.") == [None]


def test_updated_weight_uses_mean():
    base = ("With weight 2, micro-batch gradients "
            "[2, 4, 6, 8] and learning rate 0.1, with "
            "accumulation the updated weight is ")
    assert _kinds(base + "1.5.") == [None]
    # Stepping with the sum: 2 - 0.1 * 20 = 0.
    found = extract_gradient_accumulation(base + "0.")
    assert [f["kind"] for f in found] == [
        "wrong_updated_weight"]
    assert "summed gradient" in found[0]["detail"]


def test_invalid_configuration():
    assert _kinds(
        "With micro-batch size 8 and accumulation "
        "steps 0, the effective batch size is 0.") == [
        "invalid_configuration"]
    assert _kinds(
        "With micro-batch size 2.5 and accumulation "
        "steps 4, the effective batch size is 10.") == [
        "invalid_configuration"]


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = gradient_accumulation(traces)
    assert result["verdict"] == "errors_found"
    assert result[
        "gradient_accumulation_claims_checked"] == 2
    assert result[
        "gradient_accumulation_claims_correct"] == 1
    assert result["gradient_accumulation_error_rate"] == 0.5
    assert result["by_kind"][
        "wrong_effective_batch_size"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert gradient_accumulation(
        traces, agent_name="good")["verdict"] == "clean"
    assert gradient_accumulation(traces, tag="eval")[
        "total_traces"] == 1
    quiet = gradient_accumulation([traces[2]])
    assert quiet["verdict"] == (
        "no_gradient_accumulation_claims")
    assert quiet["gradient_accumulation_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "accum-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get(
        "/metrics/gradient-accumulation").json()
    assert result["by_kind"][
        "wrong_effective_batch_size"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
