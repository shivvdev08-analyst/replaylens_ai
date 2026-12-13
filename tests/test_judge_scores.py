"""Relevance + instruction-following scores (v1.7.0).

Rule-based judge: relevance is request topic-term coverage, instruction
checks are deterministic and only fire on explicit instructions; both
scores are None when there is nothing to measure. LLM judge: scores are
parsed/validated from model JSON, missing/null stays None, and very low
scores flag even if the model forgot to. API: judging a trace scores
against its input (+ prompt steps for instructions), /metrics and
/agents/comparison average only scored steps.
"""
import json

from fastapi.testclient import TestClient

from app.judge import RuleBasedJudge, instruction_checks, relevance_score
from app.llm_judge import LLMJudge
from app.main import create_app
from app.models import Step, StepType

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase."
]
GROUNDED = "Customers can request a full refund within 30 days of purchase."


def _step(content=GROUNDED, evidence=EVIDENCE):
    return Step(trace_id="t1", type=StepType.output, content=content,
                evidence_chunks=evidence)


# --- rule-based relevance ---------------------------------------------------

def test_relevance_is_topic_term_coverage():
    # Topic terms {refund, policy}; the answer addresses refund only.
    assert relevance_score("What is the refund policy?", GROUNDED) == 0.5
    assert relevance_score(
        "What is the refund policy?",
        "The refund policy allows a refund within 30 days.",
    ) == 1.0


def test_relevance_none_without_request_or_topic_terms():
    assert relevance_score(None, GROUNDED) is None
    assert relevance_score("", GROUNDED) is None
    assert relevance_score("What is it?", GROUNDED) is None


def test_off_topic_grounded_answer_flags_low_relevance():
    result = RuleBasedJudge().judge_step(
        _step(), request="How do I reset my account password?"
    )
    assert result.relevance_score == 0.0
    assert result.passed is False
    assert [f.kind for f in result.flagged_claims] == ["low_relevance"]


def test_no_request_means_no_relevance_flag_or_score():
    result = RuleBasedJudge().judge_step(_step())
    assert result.relevance_score is None
    assert result.instruction_following_score is None
    assert result.passed is True
    assert result.judge == "rule-based-v4"


# --- rule-based instruction checks ------------------------------------------

def test_sentence_and_word_limits():
    checks = dict(instruction_checks(
        "Answer in one sentence, in at most 10 words.", GROUNDED))
    assert checks == {"at most 1 sentence(s)": True,
                      "at most 10 words": False}  # grounded answer: 11 words
    two = GROUNDED + " Refunds take 5 days."
    assert dict(instruction_checks("Reply in 2 sentences or less.", two)) == {
        "at most 2 sentence(s)": True}


def test_bullet_and_json_format_checks():
    assert dict(instruction_checks(
        "Answer as a bullet list.", "- refund within 30 days")
    ) == {"bullet list": True}
    assert dict(instruction_checks(
        "Answer as a bullet list.", GROUNDED)) == {"bullet list": False}
    assert dict(instruction_checks(
        "Respond in JSON format.", '{"refund_days": 30}')
    ) == {"valid JSON": True}
    assert dict(instruction_checks(
        "Respond in JSON format.", GROUNDED)) == {"valid JSON": False}


def test_include_and_exclude_terms():
    checks = dict(instruction_checks(
        'Mention "30 days" and do not mention "AcmePay".', GROUNDED))
    assert checks == {'mention "30 days"': True,
                      'do not mention "acmepay"': True}
    bad = dict(instruction_checks(
        'Do not mention "refund".', GROUNDED))
    assert bad == {'do not mention "refund"': False}


def test_no_detectable_instruction_means_none_score():
    result = RuleBasedJudge().judge_step(
        _step(), request="What is the refund policy? Be friendly.")
    assert result.instruction_following_score is None
    assert result.passed is True


def test_instruction_violation_flags_and_scores():
    result = RuleBasedJudge().judge_step(
        _step(content=GROUNDED + " Refunds are processed after approval."),
        request="What is the refund policy? Answer in one sentence.",
    )
    assert result.instruction_following_score == 0.0
    assert result.passed is False
    assert "instruction_violation" in [f.kind for f in result.flagged_claims]


# --- LLM judge scores ---------------------------------------------------------

def _llm(payload_dict):
    def transport(payload):
        assert "User request:" in payload["messages"][1]["content"]
        return {"choices": [{"message": {
            "content": json.dumps(payload_dict)}}]}
    return LLMJudge("http://x/v1", "m", transport=transport)


def test_llm_scores_parsed():
    judge = _llm({"groundedness_score": 0.9, "relevance_score": 0.8,
                  "instruction_following_score": 1.0, "flagged_claims": []})
    result = judge.judge_step(_step(), request="Refund policy?",
                              instructions="Answer in one sentence.")
    assert result.relevance_score == 0.8
    assert result.instruction_following_score == 1.0
    assert result.passed is True


def test_llm_missing_or_null_scores_stay_none():
    judge = _llm({"groundedness_score": 0.9,
                  "instruction_following_score": None, "flagged_claims": []})
    result = judge.judge_step(_step(), request="Refund policy?")
    assert result.relevance_score is None
    assert result.instruction_following_score is None
    assert result.passed is True


def test_llm_low_scores_flag_even_without_model_flags():
    judge = _llm({"groundedness_score": 0.95, "relevance_score": 0.1,
                  "instruction_following_score": 0.0, "flagged_claims": []})
    result = judge.judge_step(_step(), request="Password reset?")
    assert result.passed is False
    assert {f.kind for f in result.flagged_claims} == {
        "low_relevance", "instruction_violation"}


def test_llm_out_of_range_score_is_malformed():
    judge = _llm({"groundedness_score": 0.9, "relevance_score": 1.5,
                  "flagged_claims": []})
    try:
        judge.judge_step(_step(), request="Refund policy?")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass  # FallbackJudge turns this into a labelled rule-based result


# --- API wiring ----------------------------------------------------------------

def _client_with_trace(input_text, content, prompt=None):
    client = TestClient(create_app(seed=False))
    trace = client.post("/traces", json={
        "agent_name": "document-qa-agent", "input": input_text}).json()
    if prompt:
        client.post(f"/traces/{trace['id']}/steps", json={
            "type": "prompt", "content": prompt})
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": content, "evidence_chunks": EVIDENCE})
    return client, trace["id"]


def test_api_judge_scores_against_trace_input_and_prompt():
    client, trace_id = _client_with_trace(
        "What is the refund policy?",
        GROUNDED + " Refunds are processed after approval.",
        prompt="Answer in one sentence.",
    )
    judged = client.post(f"/traces/{trace_id}/judge").json()
    output = [s for s in judged["steps"] if s["type"] == "output"][0]
    result = output["judge_result"]
    assert result["relevance_score"] == 0.5
    assert result["instruction_following_score"] == 0.0
    assert judged["status"] == "flagged"
    metrics = client.get("/metrics").json()
    assert metrics["avg_relevance"] == 0.5
    assert metrics["avg_instruction_following"] == 0.0
    assert metrics["failure_types"]["instruction_violation"] == 1
    rows = client.get("/agents/comparison",
                      params={"sort": "avg_relevance"}).json()
    assert rows[0]["avg_relevance"] == 0.5
    assert rows[0]["failure_types"]["instruction_violation"] == 1


def test_metrics_null_when_nothing_scored():
    client = TestClient(create_app(seed=False))
    metrics = client.get("/metrics").json()
    assert metrics["avg_groundedness"] is None
    assert metrics["avg_relevance"] is None
    assert metrics["avg_instruction_following"] is None
