"""Example agent instrumented with the ReplayLens Python client.

Deterministic stand-in (no LLM called, cost honestly 0): keyword retrieval
over a tiny policy KB, then a template answer. ``--hallucinate`` makes the
answer invent a 90-day refund window so judging flags it.

Run the server first (uvicorn app.main:app), then:
    python examples/instrumented_agent.py [--hallucinate] [--regression]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sdk"))

from replaylens_client import ReplayLensClient, ReplayLensError  # noqa: E402

KB = [
    "Refund policy: customers can request a full refund within 30 days "
    "of purchase.",
    "Shipping policy: standard shipping takes 5 to 7 business days.",
]
QUESTION = "What is the refund policy?"


def retrieve(question: str) -> list[str]:
    words = {w.strip("?.").lower() for w in question.split()}
    return [chunk for chunk in KB
            if words & {w.strip(":.").lower() for w in chunk.split()}]


def run(client: ReplayLensClient, hallucinate: bool = False,
        regression: bool = False) -> dict:
    """Record one agent run via the client; return the judged trace."""
    with client.trace("instrumented-demo-agent", QUESTION,
                      judge_on_exit=True) as rec:
        rec.prompt("Answer using only the retrieved policy text.")
        with rec.timed_step("retrieval") as step:
            chunks = retrieve(QUESTION)
            step.content = f"Retrieved {len(chunks)} chunk(s) for: {QUESTION}"
            step.evidence_chunks = chunks
        with rec.timed_step("output") as step:
            days = 90 if hallucinate else 30
            step.content = (f"Customers can request a full refund within "
                            f"{days} days of purchase.")
            step.evidence_chunks = chunks
            step.cost = 0.0  # no LLM called; never invent a cost
    judged = rec.judged
    if regression and judged["status"] == "flagged":
        test = rec.create_regression_test()
        print(f"Regression test created: {test['id']} "
              f"(flagged claims: {test['flagged_claims']})")
    return judged


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hallucinate", action="store_true",
                        help="invent a 90-day window so judging flags it")
    parser.add_argument("--regression", action="store_true",
                        help="convert a flagged run into a regression test")
    args = parser.parse_args(argv)
    client = ReplayLensClient()  # REPLAYLENS_URL / REPLAYLENS_API_KEY env
    try:
        judged = run(client, hallucinate=args.hallucinate,
                     regression=args.regression)
    except ReplayLensError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(f"Trace {judged['id']}: status={judged['status']}")
    for step in judged["steps"]:
        result = step.get("judge_result") or {}
        for flag in result.get("flagged_claims", []):
            print(f"  flagged ({flag['kind']}): {flag['claim']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
