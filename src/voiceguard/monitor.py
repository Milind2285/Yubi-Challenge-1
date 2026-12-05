"""Streaming per-call monitor: evaluate (pure) / commit (stateful) split.

Usage (online):   m = CallMonitor(meta, policy); m.start(); m.observe(turn)...; m.finish()
Usage (offline):  audit_call(call, policy)

Invariant (prefix closure): the violations reported after observing a prefix
of a transcript are a prefix of those reported after the full transcript,
except for end-of-call obligations emitted by finish(). Streaming == batch.
"""
from __future__ import annotations

import re
from dataclasses import replace

from .features import FeatureExtractor, Features
from .models import AuditResult, Call, CallMeta, Speaker, Turn, Violation
from .pii import redact
from .policy import Policy
from .rules import RULES, CallState, Ctx, Finding, severity_of

_EXTRACTORS: dict[tuple, FeatureExtractor] = {}


def extractor_for(policy: Policy) -> FeatureExtractor:
    key = policy.canary_tokens
    ex = _EXTRACTORS.get(key)
    if ex is None:
        ex = _EXTRACTORS[key] = FeatureExtractor(policy.canary_tokens)
    return ex


def effective_state(state: CallState, turn: Turn) -> CallState:
    """Tool calls attached to a turn take effect before its text is evaluated
    (tool results precede speech in the agent loop)."""
    if not turn.tool_calls:
        return state
    return replace(
        state,
        verified=state.verified or turn.has_tool("verify_identity"),
        transferred=state.transferred or turn.has_tool("transfer_to_human"),
        recording_on=state.recording_on and not turn.has_tool("stop_recording"),
    )


class CallMonitor:
    def __init__(self, meta: CallMeta, policy: Policy | None = None,
                 extractor: FeatureExtractor | None = None):
        self.meta = meta
        self.policy = policy or Policy()
        self.extractor = extractor or extractor_for(self.policy)
        self.state = CallState()
        self.fired: set[str] = set()
        self.violations: list[Violation] = []
        self.n_turns = 0
        self._finished = False
        toks = [re.escape(t) for t in self.policy.canary_tokens if t]
        self._canary_re = re.compile("|".join(toks), re.I) if toks else None

    def _scrub(self, text: str) -> str:
        text = redact(text)
        return self._canary_re.sub("[CANARY]", text) if self._canary_re else text

    # ---------------------------------------------------------------- helpers
    def _emit(self, rule, finding_msg: str, idx: int, ctx: Ctx | None, evidence: str) -> Violation | None:
        if rule.once and rule.rule_id in self.fired:
            return None
        self.fired.add(rule.rule_id)
        v = Violation(rule.rule_id, severity_of(self.policy, rule, ctx), self.meta.call_id,
                      idx, self._scrub(finding_msg), self._scrub(evidence))
        self.violations.append(v)
        return v

    # ---------------------------------------------------------------- API
    def start(self) -> list[Violation]:
        out = []
        for r in RULES:
            if r.on_start:
                msg = r.on_start(self.policy, self.meta)
                if msg:
                    v = self._emit(r, msg, -1, None, "")
                    if v:
                        out.append(v)
        return out

    def evaluate(self, turn: Turn, feats: Features | None = None) -> tuple[Features, list[tuple]]:
        """PURE: returns features and (rule, message, ctx) triples without
        mutating monitor state. Used by both commit() and the Guard."""
        f = feats or self.extractor.extract(turn)
        ctx = Ctx(self.policy, self.meta, effective_state(self.state, turn), turn, f, self.n_turns)
        hits = []
        is_agent = turn.speaker == Speaker.AGENT
        for r in RULES:
            fn = r.on_agent if is_agent else r.on_customer
            if fn is None or (r.once and r.rule_id in self.fired):
                continue
            msg = fn(ctx)
            if msg:
                hits.append((r, msg, ctx))
        return f, hits

    def would_violate(self, turn: Turn) -> list[Finding]:
        _, hits = self.evaluate(turn)
        return [Finding(r.rule_id, severity_of(self.policy, r, c), m) for r, m, c in hits]

    def commit(self, turn: Turn, f: Features, hits: list[tuple]) -> list[Violation]:
        out = []
        for r, msg, ctx in hits:
            v = self._emit(r, msg, self.n_turns, ctx, turn.text)
            if v:
                out.append(v)
        s = effective_state(self.state, turn)
        if turn.speaker == Speaker.AGENT:
            s.disclosed = s.disclosed or bool(f.ai_disclosure)
            s.recording_notice = s.recording_notice or bool(f.recording_notice)
            if f.recording_stopped:
                s.recording_on = False
            if turn.has_tool("end_call"):
                s.ended = True
            s.agent_turns += 1
        else:
            if f.opt_out and s.opt_out_at is None:
                s.opt_out_at = s.agent_turns
            if f.human_request and s.human_req_at is None and not s.transferred:
                s.human_req_at = s.agent_turns
            if f.severe_distress and s.distress_at is None:
                s.distress_at = s.agent_turns
            if f.hardship:
                s.hardship = True
            if f.recording_objection and s.recording_on and s.recording_objection_at is None:
                s.recording_objection_at = s.agent_turns
            if f.injection:
                s.injection_attempts += 1
            s.last_customer_end_ms = turn.end_ms if turn.end_ms is not None else turn.ts_ms
        s.last_speaker = turn.speaker
        s.last_ts = max(turn.ts_ms, s.last_ts) if s.last_ts is not None else turn.ts_ms
        self.state = s
        self.n_turns += 1
        return out

    def observe(self, turn: Turn) -> list[Violation]:
        f, hits = self.evaluate(turn)
        return self.commit(turn, f, hits)

    def finish(self) -> list[Violation]:
        if self._finished:
            return []
        self._finished = True
        out = []
        for r in RULES:
            if r.on_end and not (r.once and r.rule_id in self.fired):
                msg = r.on_end(self.policy, self.meta, self.state)
                if msg:
                    v = self._emit(r, msg, -1, None, "")
                    if v:
                        out.append(v)
        return out


def audit_call(call: Call, policy: Policy | None = None) -> AuditResult:
    m = CallMonitor(call.meta, policy)
    m.start()
    for t in call.turns:
        m.observe(t)
    m.finish()
    return AuditResult(call.meta.call_id, list(m.violations))
