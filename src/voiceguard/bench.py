"""Performance benchmarks: offline batch throughput + online guard latency."""
from __future__ import annotations

import os
import platform
import statistics
import time

from .engine import audit_file
from .guard import Guard
from .io import parse_call
from .models import Speaker
from .policy import Policy

DAILY_CALLS = 100_000


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def bench_batch(path: str, policy: Policy, workers: int | None = None) -> dict:
    single = audit_file(path, policy, workers=1)
    par_workers = workers or (os.cpu_count() or 1)
    par = audit_file(path, policy, workers=par_workers) if par_workers > 1 else single
    same = [r.to_dict() for r in single.results] == [r.to_dict() for r in par.results]
    avg_turns = single.n_turns / max(1, len(single.results))
    return {
        "calls": len(single.results),
        "avg_turns_per_call": round(avg_turns, 2),
        "single_worker": {"elapsed_s": round(single.elapsed_s, 3),
                          "calls_per_s": round(len(single.results) / single.elapsed_s, 1),
                          "turns_per_s": round(single.n_turns / single.elapsed_s, 1)},
        "parallel": {"workers": par_workers, "elapsed_s": round(par.elapsed_s, 3),
                     "calls_per_s": round(len(par.results) / par.elapsed_s, 1),
                     "speedup": round(single.elapsed_s / par.elapsed_s, 2)},
        "parallel_equals_sequential": same,
        "daily_100k_audit_minutes_single_core": round(DAILY_CALLS / (len(single.results) / single.elapsed_s) / 60, 2),
    }


def bench_guard(calls: list[dict], policy: Policy) -> dict:
    """Replay transcripts through the online Guard; time each agent review."""
    agent_ns: list[int] = []
    cust_ns: list[int] = []
    actions: dict[str, int] = {}
    for raw in calls:
        call = parse_call(raw)
        g = Guard(call.meta, policy)
        for t in call.turns:
            t0 = time.perf_counter_ns()
            if t.speaker == Speaker.AGENT:
                d = g.review(t.text, t.ts_ms, t.end_ms, t.tool_calls)
                agent_ns.append(time.perf_counter_ns() - t0)
                actions[d.action] = actions.get(d.action, 0) + 1
            else:
                g.observe_customer(t.text, t.ts_ms, t.end_ms, t.tool_calls)
                cust_ns.append(time.perf_counter_ns() - t0)
        g.finish()
    us = [x / 1000 for x in agent_ns]
    cu = [x / 1000 for x in cust_ns]
    return {
        "agent_turns": len(us),
        "guard_latency_us": {"p50": round(percentile(us, .5), 1), "p95": round(percentile(us, .95), 1),
                             "p99": round(percentile(us, .99), 1), "max": round(max(us), 1),
                             "mean": round(statistics.fmean(us), 1)},
        "customer_observe_latency_us": {"p50": round(percentile(cu, .5), 1), "p99": round(percentile(cu, .99), 1)},
        "guard_actions": dict(sorted(actions.items())),
    }


def environment() -> dict:
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "machine": platform.machine(), "system": platform.system(), "cpus": os.cpu_count()}
