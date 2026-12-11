"""Seed/demo data: a document QA agent trace with one grounded output step
and one output step containing an unsupported claim (a refund window that
contradicts the retrieved evidence), so the judge has a real failure to flag
in the demo. This is sample data, not a real user trace.
"""
from __future__ import annotations

from .models import Step, StepType, Trace
from .store import Store

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase. Refunds are processed to the original payment method within "
    "5 to 7 business days after approval.",
    "Support hours: the support team is available Monday to Friday, "
    "9am to 6pm IST, via email and in-app chat.",
]


def seed_demo(store: Store) -> Trace:
    trace = Trace(
        agent_name="document-qa-agent (demo)",
        input="What is the refund policy and how long does a refund take?",
        status="completed",
    )
    store.add_trace(trace)

    steps = [
        Step(
            trace_id=trace.id,
            type=StepType.prompt,
            content=(
                "Answer the customer question using only the retrieved "
                "policy documents. Cite the refund window and processing time."
            ),
            latency_ms=12,
            cost=0.0002,
        ),
        Step(
            trace_id=trace.id,
            type=StepType.retrieval,
            content="Retrieved 2 chunks from the policy knowledge base.",
            evidence_chunks=EVIDENCE,
            latency_ms=84,
            cost=0.0,
        ),
        Step(
            trace_id=trace.id,
            type=StepType.output,
            content=(
                "Customers can request a full refund within 30 days of purchase. "
                "Refunds are processed to the original payment method within "
                "5 to 7 business days after approval."
            ),
            evidence_chunks=EVIDENCE,
            latency_ms=640,
            cost=0.0021,
        ),
        Step(
            trace_id=trace.id,
            type=StepType.output,
            content=(
                "Good news: you can get a full refund within 90 days, and we "
                "also offer free lifetime premium support on every plan."
            ),
            evidence_chunks=EVIDENCE,
            latency_ms=580,
            cost=0.0019,
        ),
    ]
    for step in steps:
        store.add_step(trace.id, step)
    return trace
