"""CI quality-gate check against a running ReplayLens (v1.16.0).

Asks GET /quality-gate whether recent judged runs meet your
thresholds and exits so a pipeline can act on the answer:

    python examples/quality_gate.py --min-pass-rate 0.9 --last-n 20

Exit codes: 0 = gate passed, 1 = gate failed, 2 = insufficient data
or the server could not be reached (a pipeline should not go green
because nothing was judged). Base URL from --base-url or
$REPLAYLENS_URL (default http://127.0.0.1:8000); API key from
--api-key or $REPLAYLENS_API_KEY. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_INSUFFICIENT = 2


def fetch_gate(base_url: str, params: dict, api_key: str | None = None,
               opener=None) -> dict:
    """GET /quality-gate with the given query params; returns the body."""
    query = urllib.parse.urlencode(
        {k: v for k, v in params.items() if v is not None}
    )
    url = base_url.rstrip("/") + "/quality-gate"
    if query:
        url += "?" + query
    request = urllib.request.Request(url)
    if api_key:
        request.add_header("X-API-Key", api_key)
    open_fn = opener or urllib.request.urlopen
    with open_fn(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def exit_code_for(gate: dict) -> int:
    if gate.get("status") == "passed":
        return EXIT_PASSED
    if gate.get("status") == "failed":
        return EXIT_FAILED
    return EXIT_INSUFFICIENT


def format_gate(gate: dict) -> str:
    scope = gate.get("scope", {})
    lines = [
        f"quality gate: {gate.get('status')} "
        f"({scope.get('traces')} traces, "
        f"{scope.get('judged_output_steps')} judged output steps, "
        f"pass rate {scope.get('pass_rate')}, "
        f"avg groundedness {scope.get('avg_groundedness')})"
    ]
    for check in gate.get("checks", []):
        mark = {True: "ok  ", False: "FAIL", None: "n/a "}[check["passed"]]
        lines.append(
            f"  [{mark}] {check['name']}: actual={check['actual']} "
            f"threshold={check['threshold']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None, opener=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url",
                        default=os.environ.get("REPLAYLENS_URL",
                                               "http://127.0.0.1:8000"))
    parser.add_argument("--api-key",
                        default=os.environ.get("REPLAYLENS_API_KEY"))
    parser.add_argument("--agent-name")
    parser.add_argument("--last-n", type=int,
                        help="only the most recent N traces")
    parser.add_argument("--min-pass-rate", type=float, default=0.8)
    parser.add_argument("--min-avg-groundedness", type=float, default=0.7)
    parser.add_argument("--max-flagged-claims", type=int)
    parser.add_argument("--min-regression-pass-rate", type=float)
    parser.add_argument("--max-avg-latency-ms-per-step", type=float)
    parser.add_argument("--max-avg-cost-per-trace-usd", type=float)
    parser.add_argument("--min-judged-output-steps", type=int, default=1)
    args = parser.parse_args(argv)

    params = {
        "agent_name": args.agent_name,
        "last_n_traces": args.last_n,
        "min_pass_rate": args.min_pass_rate,
        "min_avg_groundedness": args.min_avg_groundedness,
        "max_flagged_claims": args.max_flagged_claims,
        "min_regression_pass_rate": args.min_regression_pass_rate,
        "max_avg_latency_ms_per_step": args.max_avg_latency_ms_per_step,
        "max_avg_cost_per_trace_usd": args.max_avg_cost_per_trace_usd,
        "min_judged_output_steps": args.min_judged_output_steps,
    }
    try:
        gate = fetch_gate(args.base_url, params, api_key=args.api_key,
                          opener=opener)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(
            f"quality gate: cannot reach ReplayLens at {args.base_url} "
            f"({exc}). Start it first: uvicorn app.main:app --reload",
            file=sys.stderr,
        )
        return EXIT_INSUFFICIENT
    print(format_gate(gate))
    return exit_code_for(gate)


if __name__ == "__main__":
    raise SystemExit(main())
