"""LLM judge: provider-agnostic config, parsing, and rule-based fallback.

All tests use a fake transport -- no network, no API key, and no claim
that a live provider has been verified.
"""
import json

from fastapi.testclient import TestClient

from app.judge import RuleBasedJudge
from app.llm_judge import FallbackJudge, LLMJudge, build_judge, load_env_file
from app.main import create_app
from app.models import Step, StepType

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase."
]
BAD_OUTPUT = (
    "Customers can request a full refund within 90 days of purchase "
    "through AcmePay."
)


def _step(content=BAD_OUTPUT, type=StepType.output):
    return Step(trace_id="t1", type=type, content=content,
                evidence_chunks=EVIDENCE)


def _transport_returning(content, captured=None):
    def transport(payload):
        if captured is not None:
            captured.update(payload)
        return {"choices": [{"message": {"content": content}}]}
    return transport


def test_llm_judge_flags_claims_from_model_json():
    captured = {}
    judge = LLMJudge(
        base_url="https://example.invalid/v1", model="test-model",
        transport=_transport_returning(json.dumps({
            "groundedness_score": 0.4,
            "flagged_claims": [{
                "claim": "refund within 90 days through AcmePay",
                "reason": "90 days and AcmePay are not in the evidence",
                "kind": "invented_entity",
            }],
        }), captured),
    )
    result = judge.judge_step(_step())
    assert result.passed is False
    assert result.groundedness_score == 0.4
    assert result.flagged_claims[0].kind == "invented_entity"
    assert result.judge == "llm-judge:test-model"
    # Provider-agnostic OpenAI-compatible payload shape.
    assert captured["model"] == "test-model"
    assert captured["temperature"] == 0
    assert "90 days" in captured["messages"][1]["content"]


def test_llm_judge_passes_and_tolerates_fenced_json():
    judge = LLMJudge(
        base_url="https://example.invalid/v1", model="m",
        transport=_transport_returning(
            '```json\n{"groundedness_score": 0.95, "flagged_claims": []}\n```'
        ),
    )
    result = judge.judge_step(_step(
        "Customers can request a full refund within 30 days of purchase."))
    assert result.passed is True
    assert result.flagged_claims == []


def test_llm_judge_low_score_without_flags_still_fails():
    judge = LLMJudge(
        base_url="https://example.invalid/v1", model="m",
        transport=_transport_returning(
            '{"groundedness_score": 0.2, "flagged_claims": []}'),
    )
    result = judge.judge_step(_step())
    assert result.passed is False
    assert result.flagged_claims[0].kind == "llm_flagged"


def test_fallback_on_transport_error_uses_rule_judge_and_says_so():
    def boom(payload):
        raise TimeoutError("provider timed out")

    judge = FallbackJudge(LLMJudge(
        base_url="https://example.invalid/v1", model="m", transport=boom))
    result = judge.judge_step(_step())
    # Rule judge still catches the 90-day / AcmePay problems.
    assert result.passed is False
    assert result.flagged_claims
    assert result.judge == "rule-based-v4 (llm fallback: TimeoutError)"


def test_fallback_on_malformed_model_output():
    judge = FallbackJudge(LLMJudge(
        base_url="https://example.invalid/v1", model="m",
        transport=_transport_returning("not json at all")))
    result = judge.judge_step(_step())
    assert result.passed is False
    assert "llm fallback" in result.judge


def test_non_output_step_never_calls_the_model():
    def boom(payload):  # pragma: no cover - must not be called
        raise AssertionError("transport called for a prompt step")

    judge = LLMJudge(base_url="https://example.invalid/v1", model="m",
                     transport=boom)
    result = judge.judge_step(_step("What is the refund policy?",
                                   type=StepType.prompt))
    assert result.passed is None


def test_build_judge_defaults_to_rule_based():
    assert isinstance(build_judge({}), RuleBasedJudge)
    # LLM requested but incompletely configured: still rule-based.
    assert isinstance(
        build_judge({"REPLAYLENS_JUDGE": "llm"}), RuleBasedJudge)
    assert isinstance(build_judge({
        "REPLAYLENS_JUDGE": "llm",
        "REPLAYLENS_LLM_BASE_URL": "https://example.invalid/v1",
    }), RuleBasedJudge)


def test_build_judge_llm_when_fully_configured():
    judge = build_judge({
        "REPLAYLENS_JUDGE": "llm",
        "REPLAYLENS_LLM_BASE_URL": "https://example.invalid/v1/",
        "REPLAYLENS_LLM_MODEL": "some-model",
        "REPLAYLENS_LLM_TIMEOUT_SECONDS": "not-a-number",
    }, transport=_transport_returning(
        '{"groundedness_score": 1.0, "flagged_claims": []}'))
    assert isinstance(judge, FallbackJudge)
    assert judge.primary.model == "some-model"
    assert judge.primary.base_url == "https://example.invalid/v1"
    assert judge.primary.timeout_seconds == 30.0  # invalid value ignored
    assert judge.primary.api_key is None  # optional (local servers)


def test_env_file_loaded_but_real_env_wins(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nREPLAYLENS_JUDGE=llm\n"
        "REPLAYLENS_LLM_MODEL='from-file'\n"
        "REPLAYLENS_LLM_BASE_URL=https://example.invalid/v1\n"
    )
    merged = load_env_file(env_file, {"REPLAYLENS_LLM_MODEL": "from-env"})
    assert merged["REPLAYLENS_JUDGE"] == "llm"
    assert merged["REPLAYLENS_LLM_MODEL"] == "from-env"
    assert load_env_file(tmp_path / "missing.env", {"A": "1"}) == {"A": "1"}


def test_api_uses_injected_judge_and_health_names_it():
    judge = FallbackJudge(LLMJudge(
        base_url="https://example.invalid/v1", model="api-model",
        transport=_transport_returning(json.dumps({
            "groundedness_score": 0.1,
            "flagged_claims": [{
                "claim": "90 days", "reason": "not in evidence",
                "kind": "unsupported_number",
            }],
        }))))
    client = TestClient(create_app(seed=False, judge=judge))
    assert "llm-judge:api-model" in client.get("/health").json()["judge"]
    trace = client.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "What is the refund policy?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": BAD_OUTPUT,
        "evidence_chunks": EVIDENCE,
    })
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["status"] == "flagged"
    result = judged["steps"][0]["judge_result"]
    assert result["judge"] == "llm-judge:api-model"
    assert result["flagged_claims"][0]["kind"] == "unsupported_number"
