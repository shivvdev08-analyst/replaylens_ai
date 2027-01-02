"""Speculative-decoding audit: grounded, wrong maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.speculative_decoding import (
    extract_speculative_decoding, speculative_decoding)

# Draft length 5, acceptance rate 0.8: expected tokens per
# step = (1 - 0.8^6) / 0.2 = 3.68928, accepted draft tokens
# 2.68928, all-accepted 0.8^5 = 0.32768.
EVIDENCE = ("draft length of 5, acceptance rate of 0.8, "
            "expected tokens per step is 4.0.")
WRONG = ("With speculative decoding, a draft length of 5 "
         "and an acceptance rate of 0.8, the expected "
         "tokens per step is 4.0.")
RIGHT = ("With speculative decoding, a draft length of 5 "
         "and an acceptance rate of 0.8, the expected "
         "tokens per step is 3.69.")
REQUEST = "How many tokens per step does it yield?"
BASE = ("With speculative decoding, a draft length of 5 "
        "and an acceptance rate of 0.8, ")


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
            for f in extract_speculative_decoding(text)]


def test_grounded_value_passes_judge_not_audit():
    # 4.0 is grounded, so judging passes; only the audit
    # runs the geometric series.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_speculative_decoding(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_expected_tokens"]
    assert "3.68928" in found[0]["detail"]
    assert "gamma * alpha" in found[0]["detail"]


def test_correct_expected_tokens_counted():
    assert _kinds(RIGHT) == [None]
    # Percent acceptance rate means the same alpha.
    assert _kinds(BASE.replace("0.8", "80%")
                  + "the expected tokens per step is "
                    "3.689.") == [None]


def test_expected_traps_named():
    found = extract_speculative_decoding(
        BASE + "the expected tokens per step is 6.")
    assert "best case" in found[0]["detail"]
    found = extract_speculative_decoding(
        BASE + "the expected tokens per step is 5.")
    assert "infinite-draft limit" in found[0]["detail"]
    found = extract_speculative_decoding(
        BASE + "the expected tokens per step is 2.69.")
    assert "bonus token forgotten" in found[0]["detail"]


def test_accepted_tokens_exclude_bonus():
    assert _kinds(BASE + "the expected accepted draft "
                         "tokens is 2.69.") == [None]
    found = extract_speculative_decoding(
        BASE + "the expected accepted draft tokens "
               "is 3.69.")
    assert found[0]["kind"] == "wrong_accepted_tokens"
    assert "bonus token" in found[0]["detail"]


def test_all_accepted_probability():
    assert _kinds(BASE + "the probability all draft "
                         "tokens are accepted is 0.328."
                  ) == [None]
    assert _kinds(BASE + "the probability all draft "
                         "tokens are accepted is 32.8%."
                  ) == [None]
    found = extract_speculative_decoding(
        BASE + "the probability all draft tokens are "
               "accepted is 0.8.")
    assert found[0]["kind"] == \
        "wrong_all_accepted_probability"
    assert "chances multiply" in found[0]["detail"]


def test_speedup_charges_drafting_time():
    # Cycle = 5*2 + 20 = 30 ms; speedup =
    # 3.68928 * 20 / 30 = 2.45952.
    text = (BASE + "each draft token takes 2 ms and the "
            "target model takes 20 ms, so the speedup "
            "is 2.46x.")
    assert _kinds(text) == [None]
    found = extract_speculative_decoding(
        text.replace("2.46x", "3.69x"))
    assert found[0]["kind"] == "wrong_speedup"
    assert "drafting time ignored" in found[0]["detail"]


def test_throughput_is_tokens_per_second():
    # 3.68928 tokens / 0.030 s = 122.976 tokens/second;
    # baseline target-only is 50.
    text = (BASE + "each draft token takes 2 ms and the "
            "target model takes 20 ms, so the throughput "
            "is 123 tokens per second.")
    assert _kinds(text) == [None]
    found = extract_speculative_decoding(
        text.replace("123 tokens", "50 tokens"))
    assert found[0]["kind"] == "wrong_throughput"
    assert "baseline" in found[0]["detail"]


def test_invalid_configuration():
    found = extract_speculative_decoding(
        "With speculative decoding, a draft length of 5 "
        "and an acceptance rate of 80, the expected "
        "tokens per step is 4.0.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "percent sign" in found[0]["detail"]
    found = extract_speculative_decoding(
        "With speculative decoding, a draft length of "
        "2.5 and an acceptance rate of 0.8, the expected "
        "tokens per step is 2.")
    assert found[0]["kind"] == "invalid_configuration"


def test_certain_acceptance_and_no_context():
    assert _kinds(
        "With speculative decoding, a draft length of 5 "
        "and an acceptance rate of 1, the expected "
        "tokens per step is 6.") == [None]
    # No speculative-decoding context: not audited.
    assert _kinds("The expected tokens per step is 4."
                  ) == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["serving"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = speculative_decoding(traces)
    assert report["verdict"] == "errors_found"
    assert report["speculative_decoding_claims_checked"] == 2
    assert report["speculative_decoding_claims_correct"] == 1
    assert report["speculative_decoding_error_rate"] == 0.5
    assert report["by_kind"]["wrong_expected_tokens"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert speculative_decoding(
        traces, tag="serving")["total_traces"] == 1
    empty = speculative_decoding([_trace([_out("Hello.")])])
    assert empty["verdict"] == \
        "no_speculative_decoding_claims"
    assert empty["speculative_decoding_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get(
            "/metrics/speculative-decoding").json()
        assert "speculative_decoding_claims_checked" in body
        assert "wrong_expected_tokens" in body["by_kind"]
