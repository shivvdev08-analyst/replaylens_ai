"""Demo agent that emits real traces to a running ReplayLens API.

This is a deliberately small, deterministic stand-in for an LLM agent: a
keyword retriever over a tiny policy knowledge base plus a template
"generator". It exists so you can watch the full ReplayLens loop with a
live client instead of only the seeded trace:

    retrieve -> answer -> POST trace + steps -> judge -> (regression test)

Two scenarios:

- ``grounded``     the answer only restates retrieved evidence (judge passes)
- ``hallucinated`` the answer invents a 90-day refund window and an
  "AcmePay" processor that appear nowhere in the evidence (judge flags
  an unsupported number and an invented entity)

Honest scope: no LLM is called, so reported cost is 0.0 and latency is
the measured local time for retrieval/generation. Point it at a real
agent by replacing ``retrieve``/``generate_answer`` and reporting that
agent's real latency/cost in the step payloads.

Usage (server first: ``uvicorn app.main:app --reload``)::

    python examples/demo_agent.py                  # both scenarios
    python examples/demo_agent.py --scenario hallucinated --regression
    python examples/demo_agent.py --base-url http://127.0.0.1:8000

Standard library only — no extra dependency to talk to the API.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Optional

# A tiny stand-in knowledge base. In a real agent these chunks would come
# from a vector store; here keyword overlap is enough to demo retrieval.
KNOWLEDGE_BASE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase. Refunds are processed to the original payment method within "
    "5 to 7 business days after approval.",
    "Support hours: the support team is available Monday to Friday, "
    "9am to 6pm IST, via email and in-app chat.",
    "Shipping policy: orders are dispatched within 2 business days and "
    "delivered within 5 business days for metro cities.",
]

QUESTION = "What is the refund policy and how long does a refund take?"

# transport(method, path, payload) -> parsed JSON response dict.
# Injectable so tests can drive the real FastAPI app in-process.
Transport = Callable[[str, str, Optional[dict]], dict]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve(question: str, top_k: int = 2) -> list[str]:
    """Return the knowledge-base chunks with the most keyword overlap."""
    query_words = _words(question)
    scored = sorted(
        KNOWLEDGE_BASE,
        key=lambda chunk: len(query_words & _words(chunk)),
        reverse=True,
    )
    return [c for c in scored[:top_k] if query_words & _words(c)]


def generate_answer(question: str, evidence: list[str], hallucinate: bool) -> str:
    """Template 'generation'. The hallucinated variant invents facts that
    are absent from the evidence, which is exactly what the judge flags."""
    if hallucinate:
        # Two sentences on purpose: the judge flags per claim, so the
        # invented number and the invented entity surface as two flags.
        return (
            "Good news: you can get a full refund within 90 days. "
            "Refunds are processed instantly through AcmePay."
        )
    return (
        "Customers can request a full refund within 30 days of purchase. "
        "Refunds are processed to the original payment method within "
        "5 to 7 business days after approval."
    )


class ReplayLensClient:
    """Minimal JSON client for the ReplayLens API (stdlib urllib)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000",
                 transport: Optional[Transport] = None, timeout: float = 10.0,
                 api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key
        self._transport = transport or self._urllib_transport

    def _urllib_transport(self, method: str, path: str,
                          payload: Optional[dict]) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json",
                     **({"X-API-Key": self.api_key} if self.api_key else {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise RuntimeError(
                f"ReplayLens API {method} {path} failed: "
                f"HTTP {exc.code} {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach ReplayLens at {self.base_url} ({exc.reason}). "
                "Is the server running? Start it with: "
                "uvicorn app.main:app --reload"
            ) from exc

    def post(self, path: str, payload: Optional[dict] = None) -> dict:
        return self._transport("POST", path, payload if payload is not None else {})


def run_scenario(client: ReplayLensClient, scenario: str,
                 judge: bool = True, regression: bool = False) -> dict:
    """Run one demo-agent question end to end and record it in ReplayLens.

    Returns a summary dict: trace_id, scenario, answer, evidence count,
    and (when judged) trace status plus flagged claims; when a regression
    test is created, its id.
    """
    hallucinate = scenario == "hallucinated"

    started = time.perf_counter()
    evidence = retrieve(QUESTION)
    retrieval_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    answer = generate_answer(QUESTION, evidence, hallucinate)
    generation_ms = (time.perf_counter() - started) * 1000

    trace = client.post("/traces", {
        "agent_name": f"demo-agent ({scenario})",
        "input": QUESTION,
    })
    trace_id = trace["id"]

    steps = [
        {"type": "prompt",
         "content": "Answer the customer question using only the retrieved "
                    "policy documents.",
         "latency_ms": 0, "cost": 0.0},
        {"type": "retrieval",
         "content": f"Retrieved {len(evidence)} chunks from the policy "
                    "knowledge base.",
         "evidence_chunks": evidence,
         "latency_ms": round(retrieval_ms, 2), "cost": 0.0},
        {"type": "output",
         "content": answer,
         "evidence_chunks": evidence,
         # No LLM is called by this demo, so cost is honestly 0.
         "latency_ms": round(generation_ms, 2), "cost": 0.0},
    ]
    for step in steps:
        client.post(f"/traces/{trace_id}/steps", step)

    summary: dict = {
        "scenario": scenario,
        "trace_id": trace_id,
        "answer": answer,
        "evidence_chunks": len(evidence),
        "status": trace.get("status", "completed"),
        "flagged_claims": [],
    }

    if judge:
        judged = client.post(f"/traces/{trace_id}/judge")
        summary["status"] = judged["status"]
        summary["flagged_claims"] = [
            {"claim": flag["claim"], "kind": flag["kind"],
             "reason": flag["reason"]}
            for step in judged["steps"]
            if step.get("judge_result")
            for flag in step["judge_result"]["flagged_claims"]
        ]

    if regression:
        if not summary["flagged_claims"]:
            raise ValueError(
                "Regression test needs a judged failure; run the "
                "hallucinated scenario with judging enabled."
            )
        test = client.post(f"/traces/{trace_id}/regression-test", {})
        summary["regression_test_id"] = test["id"]

    return summary


def format_summary(summary: dict, base_url: str) -> str:
    lines = [
        f"[{summary['scenario']}] trace {summary['trace_id']} "
        f"-> status: {summary['status']}",
        f"  answer: {summary['answer']}",
    ]
    for flag in summary["flagged_claims"]:
        lines.append(f"  FLAGGED ({flag['kind']}): {flag['reason']}")
    if "regression_test_id" in summary:
        lines.append(
            f"  regression test created: {summary['regression_test_id']}")
    lines.append(f"  view it: {base_url}/  (search: {summary['trace_id']})")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Demo agent that emits traces to a running ReplayLens API.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("REPLAYLENS_URL", "http://127.0.0.1:8000"),
        help="ReplayLens API base URL (default: %(default)s, "
             "or $REPLAYLENS_URL)")
    parser.add_argument(
        "--scenario", choices=["grounded", "hallucinated", "both"],
        default="both")
    parser.add_argument(
        "--api-key", default=os.environ.get("REPLAYLENS_API_KEY") or None,
        help="API key if the server has REPLAYLENS_API_KEY set "
             "(default: $REPLAYLENS_API_KEY)")
    parser.add_argument("--no-judge", action="store_true",
                        help="record traces without judging them")
    parser.add_argument("--regression", action="store_true",
                        help="convert the hallucinated failure into a "
                             "regression test")
    args = parser.parse_args(argv)

    scenarios = (["grounded", "hallucinated"] if args.scenario == "both"
                 else [args.scenario])
    client = ReplayLensClient(args.base_url, api_key=args.api_key)
    try:
        for scenario in scenarios:
            summary = run_scenario(
                client, scenario,
                judge=not args.no_judge,
                regression=args.regression and scenario == "hallucinated",
            )
            print(format_summary(summary, args.base_url))
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
