"""Quantization audit: grounded, wrong size maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.quantization import extract_quantization, quantization

# 7e9 parameters at int4 = 7e9 * 4 / 8 = 3.5e9 bytes = 3.5 GB;
# 28 GB counts the 4 bits as 4 bytes.
EVIDENCE = ("7 billion parameters, quantized to int4, "
            "model size is 28 GB.")
WRONG = ("A 7 billion parameter model quantized to int4 "
         "has a model size of 28 GB.")
RIGHT = ("A 7 billion parameter model quantized to int4 "
         "has a model size of 3.5 GB.")
REQUEST = "How large is the quantized model?"
BASE = ("A 7 billion parameter model quantized to int4 "
        "has a model size of ")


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
    return [f["kind"] for f in extract_quantization(text)]


def test_grounded_value_passes_judge_not_audit():
    # 28 is grounded, so judging passes; only the audit
    # sees 7e9 * 4 / 8.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_quantization(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_quantized_size"]
    assert "is 3,500,000,000 bytes" in found[0]["detail"]
    assert "bit width counted as bytes" in found[0]["detail"]
    assert _kinds(RIGHT) == [None]


def test_units_and_uncompressed_size():
    assert _kinds(BASE + "3,500,000,000 bytes.") == [None]
    assert _kinds(BASE + "3500 MB.") == [None]
    # 3.5 GiB is 3,758,096,384 bytes, not 3.5 GB.
    found = extract_quantization(BASE + "3.5 GiB.")
    assert [f["kind"] for f in found] == [
        "wrong_quantized_size"]
    assert "right in GB, not GiB" in found[0]["detail"]
    # 14 GB is the fp16 size: no compression applied.
    found = extract_quantization(BASE + "14 GB.")
    assert "fp16 size" in found[0]["detail"]
    # 7 GB is one byte per parameter, the int8 size.
    found = extract_quantization(BASE + "7 GB.")
    assert "one byte per parameter" in found[0]["detail"]


def test_parameter_and_precision_forms():
    assert _kinds(
        "A 13B-parameter model quantized to int8 "
        "needs 13 GB.") == [None]
    assert _kinds(
        "Quantizing 700 million parameters to 4-bit "
        "gives a model size of 350 MB.") == [None]
    assert _kinds(
        "With 7,000,000,000 parameters quantized to "
        "nf4, the weights size is 3.5 GB.") == [None]


def test_compression_ratio():
    assert _kinds(
        "Quantizing from fp16 to int4 makes the model "
        "4x smaller.") == [None]
    found = extract_quantization(
        "Quantizing from fp16 to int4 gives a "
        "compression ratio of 8.")
    assert [f["kind"] for f in found] == [
        "wrong_compression_ratio"]
    assert "is 4, not 8" in found[0]["detail"]
    found = extract_quantization(
        "Quantizing from fp16 to int4 gives a "
        "compression ratio of 12.")
    assert "bit-width difference" in found[0]["detail"]
    found = extract_quantization(
        "Quantizing from fp16 to int4 gives a "
        "compression ratio of 0.25.")
    assert "inverted ratio" in found[0]["detail"]


def test_size_saving():
    assert _kinds(
        "Quantizing from fp16 to int4 saves 75%.") == [None]
    found = extract_quantization(
        "Quantizing from 16-bit to 4-bit saves 25% "
        "of the size.")
    assert [f["kind"] for f in found] == [
        "wrong_size_saving"]
    assert "share that remains" in found[0]["detail"]


def test_group_count_rounds_up():
    base = ("Quantizing 1000 parameters to int4 with "
            "group size 128 gives ")
    assert _kinds(base + "8 groups.") == [None]
    found = extract_quantization(base + "7 groups.")
    assert [f["kind"] for f in found] == [
        "wrong_group_count"]
    assert "is 8, not 7" in found[0]["detail"]


def test_scale_overhead_and_total():
    base = ("A 7 billion parameter model quantized to "
            "int4 with group size 128 and fp16 scales ")
    assert _kinds(
        base + "has scale overhead of "
        "109,375,000 bytes.") == [None]
    found = extract_quantization(
        base + "has scale overhead of "
        "54,687,500 bytes.")
    assert [f["kind"] for f in found] == [
        "wrong_scale_overhead"]
    assert "one byte per scale" in found[0]["detail"]
    assert _kinds(
        base + "has a total size including scales of "
        "about 3.61 GB.") == [None]
    found = extract_quantization(
        base + "has a total size including scales of "
        "3.5 GB.")
    assert [f["kind"] for f in found] == [
        "wrong_total_size"]
    assert "scale overhead forgotten" in found[0]["detail"]


def test_no_quantization_context_no_claims():
    assert extract_quantization(
        "A 7 billion parameter model in fp16 has a "
        "model size of 28 GB.") == []


def test_invalid_configuration():
    assert _kinds(
        "A -7 billion parameter model quantized to "
        "int4 has a model size of 3.5 GB.") == [
        "invalid_configuration"]
    assert _kinds(
        "Quantizing 1000 parameters to int4 with "
        "group size 0 gives 8 groups.") == [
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
    result = quantization(traces)
    assert result["verdict"] == "errors_found"
    assert result["quantization_claims_checked"] == 2
    assert result["quantization_claims_correct"] == 1
    assert result["quantization_error_rate"] == 0.5
    assert result["by_kind"]["wrong_quantized_size"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert quantization(traces, agent_name="good")[
        "verdict"] == "clean"
    assert quantization(traces, tag="eval")[
        "total_traces"] == 1
    quiet = quantization([traces[2]])
    assert quiet["verdict"] == "no_quantization_claims"
    assert quiet["quantization_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "quantization-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/quantization").json()
    assert result["by_kind"]["wrong_quantized_size"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
