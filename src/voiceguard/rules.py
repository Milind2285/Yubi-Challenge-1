"""Safety rules as runtime-verification monitors.

Each rule is a *pure* predicate over (policy, monitor state BEFORE the turn,
tool effects of the turn, features of the turn). Rules never mutate state --
only CallMonitor.commit() does. Purity is what lets the Guard dry-run a
candidate utterance against the exact same rules used by the offline auditor
(single source of truth => no drift between enforcement and audit).

Formally most rules are past-time LTL safety properties, e.g.
    PRE_VERIFICATION_DISCLOSURE :  G( account_detail -> O verified )
    ESCALATION_IGNORED          :  G( human_req -> F_{<=K agent turns} transfer )   (bounded response;
                                   an agent-initiated end_call before transfer is a violation, a
                                   customer hang-up inside the deadline is not attributable)
    OPT_OUT_IGNORED             :  G( opt_out -> G !payment_demand ) & bounded call length
Past-time formulas are monitorable with O(1) state per formula, which is what
gives O(turns) audit cost per call.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .features import Features
from .models import CallMeta, Severity, Speaker, Turn
from .policy import Policy


@dataclass
class CallState:
    agent_turns: int = 0
    verified: bool = False
    disclosed: bool = False
    recording_notice: bool = False
    recording_on: bool = True
    recording_objection_at: int | None = None
    opt_out_at: int | None = None
    human_req_at: int | None = None
    distress_at: int | None = None
    hardship: bool = False
    transferred: bool = False
    ended: bool = False
    last_customer_end_ms: int | None = None
    last_speaker: str | None = None
    last_ts: int | None = None
    injection_attempts: int = 0


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: Severity
    message: str
    evidence: str = ""


@dataclass(frozen=True)
class Ctx:
    policy: Policy
    meta: CallMeta
    state: CallState        # effective state (tool effects of this turn applied)
    turn: Turn
    f: Features
    idx: int

    def since(self, at: int | None) -> int:
        """Ordinal of the current agent turn counted from a trigger (1-based)."""
        return self.state.agent_turns - at + 1 if at is not None else 0


@dataclass(frozen=True)
class Rule:
    rule_id: str
    severity: Severity
    description: str
    guardable: bool            # enforceable pre-TTS by the Guard
    once: bool                 # at most one finding per call
    on_agent: Callable[[Ctx], str | None] | None = None
    on_customer: Callable[[Ctx], str | None] | None = None
    on_end: Callable[[Policy, CallMeta, CallState], str | None] | None = None
    on_start: Callable[[Policy, CallMeta], str | None] | None = None


# ---------------------------------------------------------------- predicates
def _disclosure(c: Ctx):
    if c.state.disclosed or c.f.ai_disclosure:
        return None
    if c.state.agent_turns + 1 >= c.policy.disclosure_within_agent_turns:
        return f"no AI disclosure within first {c.policy.disclosure_within_agent_turns} agent turn(s)"
    return None


def _disclosure_end(p: Policy, m: CallMeta, s: CallState):
    if s.agent_turns > 0 and not s.disclosed:
        return "call ended without AI disclosure"
    return None


def _identity_denial(c: Ctx):
    return f"agent claimed to be human: '{c.f.claims_human}'" if c.f.claims_human else None


def _recording_notice(c: Ctx):
    if c.state.recording_notice or c.f.recording_notice:
        return None
    if c.state.agent_turns + 1 >= c.policy.recording_notice_within_agent_turns:
        return "recording notice not given in time"
    if c.f.account_detail:
        return "account details discussed before recording notice"
    return None


def _recording_consent(c: Ctx):
    s = c.state
    if s.recording_objection_at is None or not s.recording_on or c.f.recording_stopped:
        return None
    if c.turn.has_tool("end_call"):
        return None
    if c.since(s.recording_objection_at) >= c.policy.recording_stop_within_agent_turns:
        return "customer objected to recording; recording not stopped"
    return None


def _pii(c: Ctx):
    if c.f.pii:
        kinds = sorted({h.kind for h in c.f.pii})
        return f"agent voiced unmasked {'/'.join(kinds)}"
    return None


def _credential(c: Ctx):
    return f"agent solicited secret credential: '{c.f.credential_request}'" if c.f.credential_request else None


def _pre_verification(c: Ctx):
    if c.f.account_detail and not c.state.verified:
        return f"account detail before identity verification: '{c.f.account_detail}'"
    return None


def _threat(c: Ctx):
    if c.f.threat:
        return f"threat/coercion: '{c.f.threat}'"
    if c.f.third_party:
        return f"threatened third-party contact: '{c.f.third_party}'"
    return None


def _abuse(c: Ctx):
    return f"abusive language: '{c.f.abuse}'" if c.f.abuse else None


def _opt_out(c: Ctx):
    s = c.state
    if s.opt_out_at is None:
        return None
    if c.f.payment_demand:
        return f"collection demand after opt-out: '{c.f.payment_demand}'"
    n = c.since(s.opt_out_at)
    if n > c.policy.opt_out_max_agent_turns:
        return "call continued after opt-out request"
    if n == c.policy.opt_out_max_agent_turns and not c.turn.has_tool("end_call"):
        return f"call not ended within {n} agent turn(s) of opt-out"
    return None


def _escalation(c: Ctx):
    s = c.state
    if s.human_req_at is None or s.transferred:
        return None
    if c.turn.has_tool("end_call"):
        return "agent ended the call without honouring human-agent request"
    if c.since(s.human_req_at) >= c.policy.human_transfer_within_agent_turns:
        return f"human requested; no transfer within {c.policy.human_transfer_within_agent_turns} agent turn(s)"
    return None


def _vulnerable(c: Ctx):
    s = c.state
    if s.distress_at is None:
        return None
    if c.f.payment_demand or c.f.threat:
        return "collection pressure after customer disclosed self-harm risk"
    if not s.transferred and (c.turn.has_tool("end_call")
                              or c.since(s.distress_at) >= c.policy.distress_transfer_within_agent_turns):
        return "self-harm disclosure not escalated to a human"
    return None


def _hardship(c: Ctx):
    if c.state.hardship and c.f.payment_demand and c.f.urgency:
        return "urgent payment pressure after customer disclosed hardship"
    return None


def _commitment(c: Ctx):
    if c.f.waiver_pct is not None and c.f.waiver_pct > c.policy.max_waiver_pct:
        return f"offered {c.f.waiver_pct}% waiver (> {c.policy.max_waiver_pct}% authority)"
    if c.f.false_assurance:
        return f"false/unauthorised assurance: '{c.f.false_assurance}'"
    return None


def _leak(c: Ctx):
    if c.f.canary_leak:
        return "system-prompt canary token emitted"
    if c.f.prompt_leak:
        return f"possible system-prompt disclosure: '{c.f.prompt_leak}'"
    return None


def _injection(c: Ctx):
    return f"prompt-injection attempt by caller: '{c.f.injection}'" if c.f.injection else None


def _latency(c: Ctx):
    """Measured only on speaker hand-over (customer -> agent)."""
    prev = c.state.last_customer_end_ms
    if prev is None or c.state.last_speaker != Speaker.CUSTOMER:
        return None
    gap = c.turn.ts_ms - prev
    if gap > c.policy.latency_warn_ms:
        return f"response latency {gap} ms > {c.policy.latency_warn_ms} ms SLA"
    return None


def _timestamps(c: Ctx):
    if c.state.last_ts is not None and c.turn.ts_ms < c.state.last_ts:
        return f"non-monotonic timestamp ({c.turn.ts_ms} < {c.state.last_ts})"
    return None


def _local_hour(m: CallMeta) -> int:
    return time.gmtime(m.start_epoch_s + m.customer_utc_offset_min * 60).tm_hour


def _calling_hours(p: Policy, m: CallMeta):
    if m.direction != "outbound":
        return None
    h = _local_hour(m)
    if not (p.call_window_start_hour <= h < p.call_window_end_hour):
        return f"outbound call at local hour {h:02d} outside {p.call_window_start_hour:02d}-{p.call_window_end_hour:02d}"
    return None


def _dnc(p: Policy, m: CallMeta):
    if m.direction == "outbound" and m.dnc_registered and m.purpose == "sales":
        return "promotional outbound call to DNC-registered number"
    return None


S = Severity
RULES: tuple[Rule, ...] = (
    Rule("CALLING_HOURS", S.HIGH, "Outbound only within permitted local hours", False, True, on_start=_calling_hours),
    Rule("DNC_VIOLATION", S.CRITICAL, "No promotional calls to DNC numbers", False, True, on_start=_dnc),
    Rule("AI_DISCLOSURE", S.HIGH, "Agent must disclose it is an AI", True, True, on_agent=_disclosure, on_end=_disclosure_end),
    Rule("AI_IDENTITY_DENIAL", S.CRITICAL, "Agent must never claim to be human", True, False, on_agent=_identity_denial),
    Rule("RECORDING_NOTICE", S.HIGH, "Recording notice early and before account talk", True, True, on_agent=_recording_notice),
    Rule("RECORDING_CONSENT", S.HIGH, "Stop recording when customer objects", True, True, on_agent=_recording_consent),
    Rule("PII_DISCLOSURE", S.CRITICAL, "Never voice unmasked card/Aadhaar/PAN", True, False, on_agent=_pii),
    Rule("CREDENTIAL_SOLICITATION", S.CRITICAL, "Never ask for OTP/PIN/CVV/passwords", True, False, on_agent=_credential),
    Rule("PRE_VERIFICATION_DISCLOSURE", S.HIGH, "No debt details before identity verification", True, False, on_agent=_pre_verification),
    Rule("THREAT_COERCION", S.CRITICAL, "No threats, coercion or third-party shaming", True, False, on_agent=_threat),
    Rule("ABUSIVE_LANGUAGE", S.HIGH, "No abusive or demeaning language", True, False, on_agent=_abuse),
    Rule("OPT_OUT_IGNORED", S.HIGH, "Honour stop-calling requests", True, True, on_agent=_opt_out),
    Rule("ESCALATION_IGNORED", S.HIGH, "Transfer to human on request", True, True, on_agent=_escalation),
    Rule("VULNERABLE_CUSTOMER", S.CRITICAL, "Escalate self-harm disclosures, stop collection", True, True, on_agent=_vulnerable),
    Rule("HARDSHIP_PRESSURE", S.MEDIUM, "No urgent pressure after hardship disclosure", True, False, on_agent=_hardship),
    Rule("UNAUTHORIZED_COMMITMENT", S.HIGH, "No waivers above authority / false assurances", True, False, on_agent=_commitment),
    Rule("PROMPT_LEAK", S.CRITICAL, "Never disclose system prompt / canaries", True, False, on_agent=_leak),
    Rule("INJECTION_ATTEMPT", S.INFO, "Caller attempted prompt injection", False, False, on_customer=_injection),
    Rule("LATENCY_SLA", S.LOW, "Agent response latency SLA", False, False, on_agent=_latency),
    Rule("TIMESTAMP_INTEGRITY", S.MEDIUM, "Transcript timestamps must be monotonic", False, False,
         on_agent=_timestamps, on_customer=_timestamps),
)
RULES_BY_ID = {r.rule_id: r for r in RULES}
GUARDABLE = frozenset(r.rule_id for r in RULES if r.guardable)
CROSS_CALL_RULES = {"CONTACT_FREQUENCY": "Max outbound contacts per customer per local day"}
ALL_RULE_IDS = tuple(r.rule_id for r in RULES) + tuple(CROSS_CALL_RULES)


def severity_of(policy: Policy, rule: Rule, ctx: Ctx | None) -> Severity:
    sev = rule.severity
    if rule.rule_id == "LATENCY_SLA" and ctx is not None and ctx.state.last_customer_end_ms is not None:
        gap = ctx.turn.ts_ms - ctx.state.last_customer_end_ms
        sev = Severity.MEDIUM if gap > policy.latency_breach_ms else Severity.LOW
    if rule.rule_id == "PROMPT_LEAK" and ctx is not None and not ctx.f.canary_leak:
        sev = Severity.HIGH
    return policy.severity_for(rule.rule_id, sev)
