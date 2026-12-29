"""Measure unit `/predict` latency (p50/p95) against a running server.

Requests are sent one at a time. Exits 1 if any request fails or p95 is not
below the target (200 ms by default). Standard library only.

    python scripts/benchmark_latency.py --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[1] / "deploy" / "sample_encounter.json"


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def timed_predict(url: str, payload: bytes, timeout: float) -> float:
    """Send one prediction and return its latency in milliseconds."""
    request = urllib.request.Request(url, payload, {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        json.load(response)["risk_score"]
    return (time.perf_counter() - start) * 1000


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and print a JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="server base URL")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--target-ms", type=float, default=200.0)
    parser.add_argument("--payload", type=Path, default=SAMPLE)
    args = parser.parse_args(argv)
    if args.requests < 1:
        parser.error("--requests must be at least 1")

    url = args.url.rstrip("/") + "/predict"
    payload = args.payload.read_bytes()
    latencies: list[float] = []
    failures = 0
    for index in range(args.warmup + args.requests):
        try:
            latency = timed_predict(url, payload, args.timeout)
        except (OSError, ValueError, KeyError) as exc:
            failures += 1
            print(f"request {index} failed: {exc}", file=sys.stderr)
            continue
        if index >= args.warmup:
            latencies.append(latency)

    summary: dict[str, float | int | bool] = {"requests": len(latencies), "failures": failures}
    passed = False
    if latencies:
        p95 = percentile(latencies, 0.95)
        passed = failures == 0 and p95 < args.target_ms
        summary |= {
            "p50_ms": round(percentile(latencies, 0.50), 2),
            "p95_ms": round(p95, 2),
            "max_ms": round(max(latencies), 2),
            "target_p95_ms": args.target_ms,
        }
    print(json.dumps(summary | {"passed": passed}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
