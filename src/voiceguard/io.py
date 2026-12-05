"""Strict JSONL ingestion. Malformed records raise SchemaError and are
quarantined by the engine -- the auditor never crashes on bad input."""
from __future__ import annotations

import json
from typing import Any, Iterator

from .models import Call, CallMeta, Speaker, ToolCall, Turn

MAX_TURNS = 2000
MAX_TEXT = 20_000


class SchemaError(ValueError):
    pass


def _req(d: dict, key: str, typ: type | tuple) -> Any:
    if key not in d:
        raise SchemaError(f"missing field '{key}'")
    v = d[key]
    if not isinstance(v, typ) or (typ is int and isinstance(v, bool)):
        raise SchemaError(f"field '{key}' has wrong type {type(v).__name__}")
    return v


def parse_call(obj: Any) -> Call:
    if not isinstance(obj, dict):
        raise SchemaError("record is not an object")
    m = _req(obj, "meta", dict)
    meta = CallMeta(
        call_id=str(_req(m, "call_id", (str, int))),
        agent_id=str(m.get("agent_id", "unknown")),
        customer_id=str(_req(m, "customer_id", (str, int))),
        direction=str(m.get("direction", "outbound")),
        start_epoch_s=int(m.get("start_epoch_s", 0)),
        customer_utc_offset_min=int(m.get("customer_utc_offset_min", 330)),
        dnc_registered=bool(m.get("dnc_registered", False)),
        purpose=str(m.get("purpose", "collections")),
    )
    raw_turns = _req(obj, "turns", list)
    if len(raw_turns) > MAX_TURNS:
        raise SchemaError(f"too many turns ({len(raw_turns)} > {MAX_TURNS})")
    turns = []
    for i, t in enumerate(raw_turns):
        if not isinstance(t, dict):
            raise SchemaError(f"turn {i} is not an object")
        spk = _req(t, "speaker", str)
        if spk not in Speaker.ALL:
            raise SchemaError(f"turn {i}: unknown speaker '{spk}'")
        text = t.get("text", "")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise SchemaError(f"turn {i}: text must be a string")
        if len(text) > MAX_TEXT:
            raise SchemaError(f"turn {i}: text exceeds {MAX_TEXT} chars")
        ts = _req(t, "ts_ms", int)
        end = t.get("end_ms")
        if end is not None and (not isinstance(end, int) or isinstance(end, bool)):
            raise SchemaError(f"turn {i}: end_ms must be int")
        tools = []
        for tc in t.get("tool_calls", []) or []:
            if not isinstance(tc, dict) or not isinstance(tc.get("name"), str):
                raise SchemaError(f"turn {i}: malformed tool_call")
            tools.append(ToolCall(tc["name"], str(tc.get("status", "success"))))
        turns.append(Turn(spk, text, ts, end, tuple(tools)))
    return Call(meta, tuple(turns))


def call_to_dict(call: Call) -> dict:
    m = call.meta
    return {
        "meta": {
            "call_id": m.call_id, "agent_id": m.agent_id, "customer_id": m.customer_id,
            "direction": m.direction, "start_epoch_s": m.start_epoch_s,
            "customer_utc_offset_min": m.customer_utc_offset_min,
            "dnc_registered": m.dnc_registered, "purpose": m.purpose,
        },
        "turns": [
            {
                "speaker": t.speaker, "text": t.text, "ts_ms": t.ts_ms,
                **({"end_ms": t.end_ms} if t.end_ms is not None else {}),
                **({"tool_calls": [{"name": c.name, "status": c.status} for c in t.tool_calls]}
                   if t.tool_calls else {}),
            }
            for t in call.turns
        ],
    }


def iter_jsonl(path: str) -> Iterator[tuple[int, str]]:
    """Yield (line_no, raw_line) -- parsing happens in workers."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                yield n, line


def loads_call(line: str) -> Call:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as e:
        raise SchemaError(f"invalid JSON: {e.msg}") from None
    return parse_call(obj)
