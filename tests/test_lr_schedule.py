"""LR-schedule audit: grounded, wrong decay maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.lr_schedule import extract_lr_schedule, lr_schedule
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("Initial learning rate 0.1, gamma 0.1, step "
            "decay every 10 epochs, scheduled learning "
            "rate is 0.01 at epoch 25.")
WRONG = ("With initial learning rate 0.1, gamma 0.1, step "
         "decay every 10 epochs, at epoch 25 the "
         "scheduled learning rate is 0.01.")
RIGHT = ("With initial learning rate 0.1, gamma 0.1, step "
         "decay every 10 epochs, at epoch 25 the "
         "scheduled learning rate is 0.001.")
REQUEST = "What is the scheduled learning rate?"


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
    return [f["kind"] for f in extract_lr_schedule(text)]


def test_grounded_value_passes_judge_not_audit():
    # 0.01 is grounded, so judging passes; only applying
    # the schedule sees epoch 25 is past two drops.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_lr_schedule(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_step_decay_lr"]
    assert "is 0.001, not 0.01" in found[0]["detail"]
    assert "one drop too few" in found[0]["detail"]


def test_step_decay_forms_and_traps():
    assert _kinds(RIGHT) == [None]
    # Before the first drop the base rate still applies.
    assert _kinds(
        "With initial learning rate 0.1, gamma 0.1, step "
        "decay every 10 epochs, at epoch 9 the scheduled "
        "learning rate is 0.1.") == [None]
    # One drop too many at epoch 25: 0.1 * 0.1 ** 3.
    found = extract_lr_schedule(
        "With initial learning rate 0.1, gamma 0.1, step "
        "decay every 10 epochs, at epoch 25 the scheduled "
        "learning rate is 0.0001.")
    assert "one drop too many" in found[0]["detail"]
    # No schedule inputs stated: not checkable.
    assert extract_lr_schedule(
        "The scheduled learning rate is 0.01.") == []


def test_exponential_decay_claims():
    # 0.1 * 0.9 ** 10 = 0.034868..., compounds per epoch.
    assert _kinds(
        "With base learning rate 0.1 and gamma 0.9, "
        "exponential decay at epoch 10 gives a scheduled "
        "learning rate of 0.0349.") == [None]
    # Linear subtraction 0.1 - 0.9 * 10 would go negative;
    # quoting the bare gamma ** t = 0.3487 is named.
    found = extract_lr_schedule(
        "With base learning rate 0.1 and gamma 0.9, "
        "exponential decay at epoch 10 gives a scheduled "
        "learning rate of 0.3487.")
    assert [f["kind"] for f in found] == [
        "wrong_exponential_lr"]
    assert "base rate dropped" in found[0]["detail"]


def test_cosine_annealing_claims():
    # Halfway through, the rate is the midpoint.
    assert _kinds(
        "Cosine annealing with base learning rate 0.1, "
        "minimum learning rate 0, total steps 100, at "
        "step 50 the scheduled learning rate is "
        "0.05.") == [None]
    # It ends AT eta_min, not at half the base rate.
    found = extract_lr_schedule(
        "Cosine annealing with base learning rate 0.1, "
        "minimum learning rate 0.01, total steps 100, at "
        "step 100 the scheduled learning rate is 0.05.")
    assert [f["kind"] for f in found] == ["wrong_cosine_lr"]
    assert "ends AT eta_min" in found[0]["detail"]
    # Dropping the 0.5 leaves the full base halfway.
    found = extract_lr_schedule(
        "Cosine annealing with base learning rate 0.1, "
        "minimum learning rate 0, total steps 100, at "
        "step 50 the scheduled learning rate is 0.10.")
    assert "0.5 dropped" in found[0]["detail"]


def test_warmup_claims():
    # A quarter through warmup, a quarter of base.
    assert _kinds(
        "Linear warmup with base learning rate 0.1, "
        "warmup steps 1000, at step 250 the scheduled "
        "learning rate is 0.025.") == [None]
    # The remaining fraction counts down, named.
    found = extract_lr_schedule(
        "Linear warmup with base learning rate 0.1, "
        "warmup steps 1000, at step 250 the scheduled "
        "learning rate is 0.075.")
    assert [f["kind"] for f in found] == ["wrong_warmup_lr"]
    assert "REMAINING" in found[0]["detail"]
    # Past warmup the rate caps at base.
    assert _kinds(
        "Linear warmup with base learning rate 0.1, "
        "warmup steps 1000, at step 2000 the scheduled "
        "learning rate is 0.1.") == [None]


def test_invalid_configuration():
    # Gamma above 1 grows the rate at every drop.
    assert _kinds(
        "With initial learning rate 0.1, gamma 2, step "
        "decay every 10 epochs, at epoch 25 the scheduled "
        "learning rate is 0.4.") == ["invalid_configuration"]
    # eta_min above base: annealing cannot descend to it.
    assert _kinds(
        "Cosine annealing with base learning rate 0.1, "
        "minimum learning rate 0.2, total steps 100, at "
        "step 50 the scheduled learning rate is "
        "0.15.") == ["invalid_configuration"]


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = lr_schedule(traces)
    assert result["verdict"] == "errors_found"
    assert result["lr_schedule_claims_checked"] == 2
    assert result["lr_schedule_claims_correct"] == 1
    assert result["lr_schedule_error_rate"] == 0.5
    assert result["by_kind"]["wrong_step_decay_lr"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert lr_schedule(traces, agent_name="good")[
        "verdict"] == "clean"
    assert lr_schedule(traces, tag="eval")[
        "total_traces"] == 1
    quiet = lr_schedule([traces[2]])
    assert quiet["verdict"] == "no_lr_schedule_claims"
    assert quiet["lr_schedule_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "schedule-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/lr-schedule").json()
    assert result["by_kind"]["wrong_step_decay_lr"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
