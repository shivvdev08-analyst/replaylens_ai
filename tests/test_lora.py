"""LoRA audit: grounded, wrong adapter maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.lora import extract_lora, lora
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("LoRA rank 8, input dimension 4096, output "
            "dimension 4096, trainable parameters are 8192.")
WRONG = ("With LoRA rank 8, input dimension 4096, output "
         "dimension 4096, trainable parameters are 8192.")
RIGHT = ("With LoRA rank 8, input dimension 4096, output "
         "dimension 4096, trainable parameters are 65536.")
REQUEST = "How many trainable parameters does LoRA add?"
BASE = ("LoRA rank 8, input dimension 4096, output "
        "dimension 4096, ")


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
    return [f["kind"] for f in extract_lora(text)]


def test_grounded_value_passes_judge_not_audit():
    # 8192 is grounded, so judging passes; only the audit
    # sees r * (d_in + d_out) = 8 * 8192 = 65,536.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_lora(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_trainable_parameters"]
    assert "is 65,536, not 8,192" in found[0]["detail"]
    assert "rank forgotten" in found[0]["detail"]
    assert _kinds(RIGHT) == [None]
    # Commas in the claimed count are accepted.
    assert _kinds(BASE + "trainable parameters are "
                  "65,536.") == [None]


def test_one_matrix_only_is_named():
    # A only: 8 * 4096 = 32,768; B is trained too.
    found = extract_lora(
        BASE + "trainable parameters are 32768.")
    assert [f["kind"] for f in found] == [
        "wrong_trainable_parameters"]
    assert "matrix A only" in found[0]["detail"]


def test_full_matrix_parameters():
    assert _kinds(BASE + "full matrix parameters are "
                  "16777216.") == [None]
    found = extract_lora(
        BASE + "full matrix parameters are 65536.")
    assert [f["kind"] for f in found] == [
        "wrong_full_parameters"]
    assert "adapter" in found[0]["detail"]


def test_trainable_fraction_and_reduction():
    # 65,536 / 16,777,216 = 0.390625%; reduction = 256x.
    assert _kinds(BASE + "the trainable fraction is "
                  "0.39%.") == [None]
    assert _kinds(BASE + "the reduction factor is "
                  "256.") == [None]
    # r / d counts one matrix: 8 / 4096 = 0.195%.
    found = extract_lora(
        BASE + "the trainable fraction is 0.195%.")
    assert [f["kind"] for f in found] == [
        "wrong_trainable_fraction"]
    assert "one adapter matrix" in found[0]["detail"]
    found = extract_lora(
        BASE + "it uses 512 times fewer parameters.")
    assert [f["kind"] for f in found] == [
        "wrong_reduction_factor"]


def test_scaling_is_alpha_over_rank():
    base = "LoRA rank 8, alpha 16, the scaling factor is "
    assert _kinds(base + "2.") == [None]
    found = extract_lora(base + "16.")
    assert [f["kind"] for f in found] == [
        "wrong_scaling_factor"]
    assert "alpha itself" in found[0]["detail"]
    assert _kinds(base + "0.5.") == ["wrong_scaling_factor"]


def test_merged_delta_entry_is_scaled():
    base = ("LoRA rank 8, alpha 16, BA entry is 0.03, "
            "the merged delta entry is ")
    # (16 / 8) * 0.03 = 0.06.
    assert _kinds(base + "0.06.") == [None]
    found = extract_lora(base + "0.03.")
    assert [f["kind"] for f in found] == [
        "wrong_delta_entry"]
    assert "unscaled" in found[0]["detail"]


def test_total_across_layers():
    base = BASE + "32 layers, total trainable parameters is "
    # 32 * 65,536 = 2,097,152.
    assert _kinds(base + "2097152.") == [None]
    found = extract_lora(base + "65536.")
    assert [f["kind"] for f in found] == [
        "wrong_total_trainable"]
    assert "per-matrix" in found[0]["detail"]


def test_no_lora_context_no_claims():
    assert extract_lora(
        "Rank 8, input dimension 4096, output dimension "
        "4096, trainable parameters are 8192.") == []


def test_invalid_configuration():
    assert _kinds(
        "LoRA rank 0, input dimension 4096, output "
        "dimension 4096, trainable parameters are 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "LoRA rank 8, alpha 0, the scaling factor is 0."
    ) == ["invalid_configuration"]


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = lora(traces)
    assert result["verdict"] == "errors_found"
    assert result["lora_claims_checked"] == 2
    assert result["lora_claims_correct"] == 1
    assert result["lora_error_rate"] == 0.5
    assert result["by_kind"][
        "wrong_trainable_parameters"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert lora(traces, agent_name="good")["verdict"] == (
        "clean")
    assert lora(traces, tag="eval")["total_traces"] == 1
    quiet = lora([traces[2]])
    assert quiet["verdict"] == "no_lora_claims"
    assert quiet["lora_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "lora-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/lora").json()
    assert result["by_kind"][
        "wrong_trainable_parameters"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
