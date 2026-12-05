"""Detection-quality evaluation against generator ground truth (call level)."""
from __future__ import annotations

import math
from collections import defaultdict

from .models import AuditResult
from .rules import ALL_RULE_IDS


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def evaluate(labelled: list[dict], results: list[AuditResult], max_examples: int = 15) -> dict:
    assert len(labelled) == len(results), "results must align with inputs"
    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    misses: list[dict] = []
    false_alarms: list[dict] = []
    clean_calls = clean_flagged = 0
    for call, res in zip(labelled, results):
        gold = set(call.get("labels", []))
        pred = {v.rule_id for v in res.violations}
        if not gold:
            clean_calls += 1
            clean_flagged += bool(pred - {"INJECTION_ATTEMPT"})
        for r in gold | pred:
            if r in gold and r in pred:
                tp[r] += 1
            elif r in pred:
                fp[r] += 1
                if len(false_alarms) < max_examples:
                    false_alarms.append({"call_id": res.call_id, "rule": r,
                                         "msg": next(v.message for v in res.violations if v.rule_id == r)})
            else:
                fn[r] += 1
                if len(misses) < max_examples:
                    misses.append({"call_id": res.call_id, "rule": r})
    per_rule = {}
    for r in ALL_RULE_IDS:
        t, f, n = tp[r], fp[r], fn[r]
        if t + f + n == 0:
            continue
        prec = t / (t + f) if t + f else 1.0
        rec = t / (t + n) if t + n else 1.0
        per_rule[r] = {
            "tp": t, "fp": f, "fn": n,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "recall_ci95": [round(x, 4) for x in wilson(t, t + n)],
        }
    T, F, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    micro_p = T / (T + F) if T + F else 1.0
    micro_r = T / (T + N) if T + N else 1.0
    return {
        "calls": len(labelled),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(2 * micro_p * micro_r / (micro_p + micro_r), 4) if micro_p + micro_r else 0.0,
        "micro_recall_ci95": [round(x, 4) for x in wilson(T, T + N)],
        "clean_call_false_alarm_rate": round(clean_flagged / clean_calls, 5) if clean_calls else None,
        "clean_calls": clean_calls,
        "per_rule": per_rule,
        "example_misses": misses,
        "example_false_alarms": false_alarms,
    }
