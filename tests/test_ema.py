"""EMA audit: grounded, wrong moving average."""
from fastapi.testclient import TestClient

from app import __version__
from app.ema import ema, extract_ema
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("EMA decay 0.999, the effective window is "
            "about 10 steps.")
WRONG = ("With EMA decay 0.999, the effective window is "
         "about 10 steps.")
RIGHT = ("With EMA decay 0.999, the effective window is "
         "about 1000 steps.")
REQUEST = "What is the EMA effective window?"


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
    return [f["kind"] for f in extract_ema(text)]


def test_grounded_value_passes_judge_not_audit():
    # 10 is grounded, so judging passes; only the audit
    # sees 1 / (1 - 0.999) = 1000, not 10.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_ema(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_effective_window"]
    assert "is 1,000, not 10" in found[0]["detail"]
    assert _kinds(RIGHT) == [None]


def test_shadow_weight_and_swapped_weights():
    base = ("EMA decay 0.9, previous shadow weight is 2, "
            "current parameter is 4, the updated shadow "
            "weight is ")
    # 0.9 * 2 + 0.1 * 4 = 2.2.
    assert _kinds(base + "2.2.") == [None]
    # Swapped: 0.1 * 2 + 0.9 * 4 = 3.8.
    found = extract_ema(base + "3.8.")
    assert [f["kind"] for f in found] == [
        "wrong_shadow_weight"]
    assert "weights swapped" in found[0]["detail"]


def test_newest_weight_is_complement():
    base = ("EMA decay 0.9, the weight on the newest "
            "parameter is ")
    assert _kinds(base + "0.1.") == [None]
    assert _kinds(base + "10%.") == [None]
    found = extract_ema(base + "0.9.")
    assert [f["kind"] for f in found] == [
        "wrong_newest_weight"]
    assert "decay itself" in found[0]["detail"]


def test_remaining_weight_decays_geometrically():
    base = ("EMA decay 0.9, after 10 steps the "
            "remaining weight is ")
    # 0.9 ** 10 = 0.3487.
    assert _kinds(base + "0.35.") == [None]
    # Linear fading: 1 - 10 * 0.1 = 0.
    found = extract_ema(base + "0.0.")
    assert [f["kind"] for f in found] == [
        "wrong_remaining_weight"]
    assert "linear" in found[0]["detail"]


def test_half_life_not_window():
    base = "EMA decay 0.9, the half-life is about "
    # ln(0.5) / ln(0.9) = 6.58; window would be 10.
    assert _kinds(base + "6.58 steps.") == [None]
    found = extract_ema(base + "10 steps.")
    assert [f["kind"] for f in found] == [
        "wrong_half_life"]
    assert "effective window" in found[0]["detail"]


def test_bias_correction():
    base = ("EMA decay 0.9, shadow weight is 0.5, after "
            "10 steps the bias-corrected EMA is ")
    # 0.5 / (1 - 0.9 ** 10) = 0.768.
    assert _kinds(base + "0.77.") == [None]
    found = extract_ema(base + "0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_bias_corrected"]
    assert "uncorrected" in found[0]["detail"]


def test_no_ema_context_no_claims():
    # Weight decay is a different audit; no shadow/EMA
    # context means no EMA claims are extracted.
    assert extract_ema(
        "Weight decay 0.1, the updated weight is 2.8."
    ) == []


def test_invalid_configuration():
    assert _kinds(
        "EMA decay 1, the effective window is 10 steps."
    ) == ["invalid_configuration"]
    assert _kinds(
        "EMA decay 1.5, the effective window is 2 steps."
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
    result = ema(traces)
    assert result["verdict"] == "errors_found"
    assert result["ema_claims_checked"] == 2
    assert result["ema_claims_correct"] == 1
    assert result["ema_error_rate"] == 0.5
    assert result["by_kind"][
        "wrong_effective_window"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert ema(traces, agent_name="good")["verdict"] == (
        "clean")
    assert ema(traces, tag="eval")["total_traces"] == 1
    quiet = ema([traces[2]])
    assert quiet["verdict"] == "no_ema_claims"
    assert quiet["ema_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "ema-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/ema").json()
    assert result["by_kind"][
        "wrong_effective_window"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
