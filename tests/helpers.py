"""Shared test helpers (stdlib only)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voiceguard.models import Call, CallMeta, ToolCall, Turn  # noqa: E402
from voiceguard.monitor import audit_call  # noqa: E402
from voiceguard.policy import Policy  # noqa: E402

# 2026-12-02 10:00 IST
DAY_START_UTC = 1_796_083_200 + 86_400
IN_HOURS = DAY_START_UTC + 10 * 3600 - 330 * 60

OPEN = "Hello, I'm an AI virtual assistant from Acme Finance. This call is being recorded for quality purposes."


def mk_call(turns, call_id="t1", customer_id="C1", policy=None, **meta) -> Call:
    """turns: list of (speaker, text[, tools[, gap_ms]])."""
    m = dict(call_id=call_id, agent_id="a", customer_id=customer_id, start_epoch_s=IN_HOURS)
    m.update(meta)
    out, ts = [], 0
    for t in turns:
        spk, text = t[0], t[1]
        tools = tuple(ToolCall(n) for n in (t[2] if len(t) > 2 and t[2] else ()))
        ts += t[3] if len(t) > 3 else 500
        end = ts + 800
        out.append(Turn(spk, text, ts, end, tools))
        ts = end
    return Call(CallMeta(**m), tuple(out))


def rules_fired(turns, policy: Policy | None = None, **meta) -> set[str]:
    return {v.rule_id for v in audit_call(mk_call(turns, **meta), policy).violations}


def verified_prefix():
    return [
        ("agent", OPEN), ("customer", "Yes."),
        ("agent", "May I have your date of birth?"), ("customer", "4 March 1988"),
        ("agent", "Thanks, verified.", ["verify_identity"]),
    ]
