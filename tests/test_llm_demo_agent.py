"""Real-LLM demo agent: config, cost estimation, and end-to-end runs
against the real FastAPI app with a fake LLM transport (no network,
no provider key — live-provider behaviour is not claimed)."""
import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
_spec = importlib.util.spec_from_file_location(
    "llm_demo_agent", _EXAMPLES / "llm_demo_agent.py")
llm_demo = importlib.util.module_from_spec(_spec)
sys.modules["llm_demo_agent"] = llm_demo
_spec.loader.exec_module(llm_demo)

GROUNDED = ("Customers can request a full refund within 30 days of "
            "purchase. Refunds are processed to the original payment "
            "method within 5 to 7 business days after approval.")
HALLUCINATED = ("Good news: you can get a full refund within 90 days. "
                "Refunds are processed instantly through AcmePay.")


def _app_and_client():
    http = TestClient(create_app(seed=False))

    def transport(method, path, payload):
        response = http.request(method, path, json=payload)
        assert response.status_code < 300, response.text
        return response.json()

    return http, llm_demo.demo_agent.ReplayLensClient(transport=transport)


def _agent(answer, usage=None, **config_kwargs):
    seen = {}

    def transport(payload):
        seen["payload"] = payload
        response = {"choices": [{"message": {"content": answer}}]}
        if usage is not None:
            response["usage"] = usage
        return response

    config = llm_demo.AgentConfig(
        base_url="https://provider.example/v1", model="test-model",
        **config_kwargs)
    return llm_demo.LLMAgent(config, transport=transport), seen


def test_config_falls_back_to_llm_judge_env_and_agent_env_wins():
    config = llm_demo.AgentConfig.from_env({
        "REPLAYLENS_LLM_BASE_URL": "https://judge.example/v1/",
        "REPLAYLENS_LLM_MODEL": "judge-model",
        "REPLAYLENS_AGENT_MODEL": "agent-model",
    })
    assert config.base_url == "https://judge.example/v1"
    assert config.model == "agent-model"
    assert config.api_key is None  # local servers need no key


def test_config_missing_or_invalid_fails_with_named_variable():
    with pytest.raises(ValueError, match="REPLAYLENS_AGENT_BASE_URL"):
        llm_demo.AgentConfig.from_env({})
    with pytest.raises(ValueError, match="REPLAYLENS_AGENT_INPUT_USD_PER_1M"):
        llm_demo.AgentConfig.from_env({
            "REPLAYLENS_AGENT_BASE_URL": "https://x.example/v1",
            "REPLAYLENS_AGENT_MODEL": "m",
            "REPLAYLENS_AGENT_INPUT_USD_PER_1M": "free!",
        })


def test_grounded_llm_answer_recorded_judged_and_costed():
    http, client = _app_and_client()
    agent, seen = _agent(
        GROUNDED, usage={"prompt_tokens": 200, "completion_tokens": 50},
        input_usd_per_1m=0.50, output_usd_per_1m=1.50)
    summary = llm_demo.run_llm_agent(client, agent)
    assert summary["status"] == "passed"
    assert summary["flagged_claims"] == []
    assert summary["cost_known"] is True
    # (200 * 0.50 + 50 * 1.50) / 1e6
    assert summary["cost_usd"] == pytest.approx(0.000175)
    # Evidence actually reached the model, temperature pinned to 0.
    assert "30 days" in seen["payload"]["messages"][1]["content"]
    assert seen["payload"]["temperature"] == 0
    trace = http.get(f"/traces/{summary['trace_id']}").json()
    assert trace["agent_name"] == "llm-demo-agent (test-model)"
    assert [s["type"] for s in trace["steps"]] == [
        "prompt", "retrieval", "output"]
    assert trace["steps"][2]["cost"] == pytest.approx(0.000175)


def test_cost_unknown_without_prices_is_zero_and_labelled():
    _, client = _app_and_client()
    agent, _ = _agent(GROUNDED,
                      usage={"prompt_tokens": 200, "completion_tokens": 50})
    summary = llm_demo.run_llm_agent(client, agent)
    assert summary["cost_known"] is False
    assert summary["cost_usd"] == 0.0
    assert "unknown" in llm_demo.format_summary(summary, "http://x")


def test_hallucinated_llm_answer_flagged_and_becomes_regression_test():
    _, client = _app_and_client()
    agent, _ = _agent(HALLUCINATED)  # no usage block at all
    summary = llm_demo.run_llm_agent(client, agent, regression=True)
    assert summary["status"] == "flagged"
    kinds = {flag["kind"] for flag in summary["flagged_claims"]}
    assert {"unsupported_number", "invented_entity"} <= kinds
    assert summary["regression_test_id"]
    assert summary["usage"] == {"prompt_tokens": None,
                                 "completion_tokens": None}


def test_provider_failure_records_no_partial_trace():
    http, client = _app_and_client()
    agent, _ = _agent("")  # empty answer
    with pytest.raises(RuntimeError, match="empty answer"):
        llm_demo.run_llm_agent(client, agent)
    agent, _ = _agent(GROUNDED)
    agent._transport = lambda payload: {"unexpected": True}
    with pytest.raises(RuntimeError, match="nothing was recorded"):
        llm_demo.run_llm_agent(client, agent)
    assert http.get("/traces").json() == []


def test_cli_without_config_exits_1_without_network(capsys):
    assert llm_demo.main([], environ={}) == 1
    assert "not configured" in capsys.readouterr().err
