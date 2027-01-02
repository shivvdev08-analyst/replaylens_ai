"""FLOPs/MFU audit: grounded, wrong compute."""
from fastapi.testclient import TestClient

from app import __version__
from app.flops import extract_flops, flops
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# 7B params, 140B tokens: 6 * N * D = 5.88e21 FLOPs;
# forward-only 2 * N * D = 1.96e21.
EVIDENCE = ("7 billion parameter model, 140 billion "
            "tokens, training compute of 1.96e21 FLOPs.")
WRONG = ("A 7 billion parameter model trained on 140 "
         "billion tokens needs training compute of "
         "1.96e21 FLOPs.")
RIGHT = ("A 7 billion parameter model trained on 140 "
         "billion tokens needs training compute of "
         "5.88e21 FLOPs.")
REQUEST = "How much training compute does it need?"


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
    return [f["kind"] for f in extract_flops(text)]


def test_grounded_value_passes_judge_not_audit():
    # 1.96e21 is grounded, so judging passes; only the
    # audit multiplies 6 * N * D.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_flops(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_training_flops"]
    assert "5.88e+21" in found[0]["detail"]
    assert "forward pass alone" in found[0]["detail"]


def test_correct_training_flops_counted():
    assert _kinds(RIGHT) == [None]
    # ZettaFLOPs and rounded forms mean the same total.
    assert _kinds(RIGHT.replace("5.88e21 FLOPs",
                                "5.88 ZFLOPs")) == [None]
    assert _kinds(RIGHT.replace("5.88e21", "5.9e21")) \
        == [None]
    found = extract_flops(RIGHT.replace("5.88e21",
                                        "0.98e21"))
    assert found[0]["kind"] == "wrong_training_flops"
    assert "no per-parameter factor" in found[0]["detail"]


def test_per_token_factors_by_mode():
    base = "For a 7B-parameter model, "
    assert _kinds(base + "inference FLOPs per token is "
                         "14 billion FLOPs.") == [None]
    assert _kinds(base + "training FLOPs per token is "
                         "42 billion FLOPs.") == [None]
    found = extract_flops(
        base + "inference FLOPs per token is 42 billion "
               "FLOPs.")
    assert found[0]["kind"] == "wrong_flops_per_token"
    assert "training cost" in found[0]["detail"]
    found = extract_flops(
        base + "training FLOPs per token is 14 billion "
               "FLOPs.")
    assert "forward-pass" in found[0]["detail"]


def test_mfu_charges_every_gpu():
    # 800 TFLOPS achieved over 8 GPUs peaking at 1000
    # TFLOPS each: MFU = 800 / 8000 = 0.1, not 0.8.
    text = ("With achieved 800 TFLOPS across 8 GPUs at a "
            "peak of 1000 TFLOPS per GPU, the MFU is 0.1.")
    assert _kinds(text) == [None]
    assert _kinds(text.replace("0.1", "10%")) == [None]
    found = extract_flops(text.replace("0.1", "0.8"))
    assert found[0]["kind"] == "wrong_mfu"
    assert "GPU count forgotten" in found[0]["detail"]


def test_mfu_from_training_time():
    # 5.88e21 FLOPs in 1.7 days over 100 GPUs peaking at
    # 1000 TFLOPS each is MFU ~0.4; the time stated first
    # is the input, the MFU the claim.
    text = ("A 7 billion parameter model trained on 140 "
            "billion tokens with a training time of 1.7 "
            "days on 100 GPUs at peak 1000 TFLOPS per GPU "
            "reached an MFU of 0.4.")
    assert _kinds(text) == [None]
    found = extract_flops(text.replace("0.4", "0.13"))
    assert [f["kind"] for f in found] == ["wrong_mfu"]
    assert "forward-only" in found[0]["detail"]


def test_training_time_charges_mfu_and_gpus():
    # 5.88e21 / (0.4 * 1e15 * 100) = 147,000 s = 1.70 days;
    # MFU stated first is the input, the time the claim.
    base = ("A 7 billion parameter model trained on 140 "
            "billion tokens at MFU 0.4 on 100 GPUs with "
            "peak 1000 TFLOPS per GPU has a training "
            "time of ")
    assert _kinds(base + "1.7 days.") == [None]
    found = extract_flops(base + "0.68 days.")
    assert [f["kind"] for f in found] == [
        "wrong_training_time"]
    assert "MFU forgotten" in found[0]["detail"]
    found = extract_flops(base + "170 days.")
    assert "GPU count forgotten" in found[0]["detail"]


def test_invalid_configuration():
    found = extract_flops(
        "With achieved 400 TFLOPS at a peak of 1000 "
        "TFLOPS, the MFU is 40.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "percent sign" in found[0]["detail"]
    found = extract_flops(
        "With achieved 400 TFLOPS across 2.5 GPUs at a "
        "peak of 1000 TFLOPS per GPU, the MFU is 0.16.")
    assert found[0]["kind"] == "invalid_configuration"


def test_no_context_no_claim():
    assert _kinds("The training time is 2 days.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["training"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = flops(traces)
    assert report["verdict"] == "errors_found"
    assert report["flops_claims_checked"] == 2
    assert report["flops_claims_correct"] == 1
    assert report["flops_error_rate"] == 0.5
    assert report["by_kind"]["wrong_training_flops"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert flops(traces, tag="training")["total_traces"] == 1
    empty = flops([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_flops_claims"
    assert empty["flops_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/flops").json()
        assert "flops_claims_checked" in body
        assert "wrong_training_flops" in body["by_kind"]
