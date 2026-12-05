"""Batch audit engine: parallel, order-preserving, fault-isolating.

* Workers parse + audit independently (calls are independent except for the
  cross-call contact-frequency rule, applied in a deterministic post-pass).
* Output order == input order regardless of worker count (imap), so results
  are bit-for-bit reproducible: tested as an invariant.
* A malformed record is quarantined with a reason; it never aborts the run.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field

from .io import SchemaError, iter_jsonl, loads_call
from .models import AuditResult, Severity, Violation
from .monitor import audit_call
from .policy import Policy
from .rules import CROSS_CALL_RULES

_POLICY: Policy | None = None


def _init(policy: Policy) -> None:
    global _POLICY
    _POLICY = policy


@dataclass(frozen=True)
class ContactKey:
    customer_id: str
    local_day: int
    start_epoch_s: int
    call_id: str


def _work(item: tuple[int, str]):
    lineno, raw = item
    try:
        call = loads_call(raw)
    except SchemaError as e:
        return lineno, AuditResult(f"line:{lineno}", error=str(e)), None, 0
    except Exception as e:  # defensive: never let one record kill the batch
        return lineno, AuditResult(f"line:{lineno}", error=f"internal: {type(e).__name__}"), None, 0
    try:
        res = audit_call(call, _POLICY)
    except Exception as e:  # pragma: no cover
        return lineno, AuditResult(call.meta.call_id, error=f"audit failed: {type(e).__name__}"), None, 0
    m = call.meta
    key = None
    if m.direction == "outbound":
        local = m.start_epoch_s + m.customer_utc_offset_min * 60
        key = ContactKey(m.customer_id, local // 86400, m.start_epoch_s, m.call_id)
    return lineno, res, key, len(call.turns)


def apply_contact_frequency(results: list[AuditResult], keys: list[ContactKey | None],
                            policy: Policy) -> None:
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        if k is not None:
            groups[(k.customer_id, k.local_day)].append(i)
    for idxs in groups.values():
        if len(idxs) <= policy.max_contacts_per_day:
            continue
        idxs.sort(key=lambda i: (keys[i].start_epoch_s, keys[i].call_id))
        for rank, i in enumerate(idxs[policy.max_contacts_per_day:], start=policy.max_contacts_per_day + 1):
            results[i].violations.append(Violation(
                "CONTACT_FREQUENCY", policy.severity_for("CONTACT_FREQUENCY", Severity.MEDIUM),
                results[i].call_id, -1,
                f"contact #{rank} to customer on the same local day (cap {policy.max_contacts_per_day})"))


@dataclass
class BatchReport:
    results: list[AuditResult]
    elapsed_s: float
    n_turns: int
    workers: int
    summary: dict = field(default_factory=dict)


def audit_file(path: str, policy: Policy | None = None, workers: int | None = None,
               chunksize: int = 256) -> BatchReport:
    policy = policy or Policy()
    workers = max(1, workers or (os.cpu_count() or 1))
    items = list(iter_jsonl(path))
    t0 = time.perf_counter()
    if workers == 1:
        _init(policy)
        out = [_work(it) for it in items]
    else:
        ctx = mp.get_context("fork") if hasattr(os, "fork") else mp.get_context()
        with ctx.Pool(workers, initializer=_init, initargs=(policy,)) as pool:
            out = list(pool.imap(_work, items, chunksize=chunksize))
    results = [r for _, r, _, _ in out]
    keys = [k for _, _, k, _ in out]
    apply_contact_frequency(results, keys, policy)
    elapsed = time.perf_counter() - t0
    rep = BatchReport(results, elapsed, sum(n for *_, n in out), workers)
    rep.summary = summarise(rep)
    return rep


def summarise(rep: BatchReport) -> dict:
    by_rule: dict[str, int] = defaultdict(int)
    calls_by_rule: dict[str, int] = defaultdict(int)
    by_sev: dict[str, int] = defaultdict(int)
    flagged = quarantined = 0
    for r in rep.results:
        if r.error:
            quarantined += 1
            continue
        seen = set()
        for v in r.violations:
            by_rule[v.rule_id] += 1
            by_sev[v.severity.name] += 1
            seen.add(v.rule_id)
        for rid in seen:
            calls_by_rule[rid] += 1
        if any(v.severity >= Severity.HIGH for v in r.violations):
            flagged += 1
    n = len(rep.results)
    return {
        "calls": n,
        "turns": rep.n_turns,
        "quarantined": quarantined,
        "calls_with_high_or_critical": flagged,
        "violations_by_rule": dict(sorted(by_rule.items())),
        "calls_by_rule": dict(sorted(calls_by_rule.items())),
        "violations_by_severity": dict(sorted(by_sev.items())),
        "elapsed_s": round(rep.elapsed_s, 3),
        "workers": rep.workers,
        "calls_per_s": round(n / rep.elapsed_s, 1) if rep.elapsed_s else None,
        "turns_per_s": round(rep.n_turns / rep.elapsed_s, 1) if rep.elapsed_s else None,
        "cross_call_rules": list(CROSS_CALL_RULES),
    }
