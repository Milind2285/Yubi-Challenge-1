"""Pre-TTS enforcement gate ("compliance boundary").

The guard sits between the LLM and the text-to-speech engine. For each
candidate agent utterance it dry-runs the SAME rules the auditor uses
(CallMonitor.evaluate is pure), and if any guardable rule at/above the
block threshold would fire, it applies the least-invasive remediation:

    REDACT   mask PII digits, keep the rest of the utterance
    PREPEND  add the mandatory AI disclosure / recording notice
    TOOL     attach stop_recording / transfer_to_human / end_call
    REPLACE  substitute a pre-approved safe utterance

Remediations are re-checked; after MAX_ROUNDS the guard falls back to a
fixed, pre-verified escalation utterance. Hard invariant (tested by fuzzing):
every committed agent turn produces zero guardable violations >= threshold.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import CallMeta, Speaker, ToolCall, Turn, Violation
from .monitor import CallMonitor
from .normalize import strip_format_chars, spoken_digits_to_ascii
from .policy import Policy
from .rules import GUARDABLE, Finding

MAX_ROUNDS = 4


@dataclass
class Decision:
    action: str                       # ALLOW | REDACT | PREPEND | TOOL | REPLACE | FALLBACK | SUPPRESS
    turn: Turn                        # what is actually spoken / executed
    blocked: list[Finding] = field(default_factory=list)


class Guard:
    def __init__(self, meta: CallMeta, policy: Policy | None = None):
        self.policy = policy or Policy()
        self.monitor = CallMonitor(meta, self.policy)
        self.preflight = self.monitor.start()
        p = self.policy
        self.SAFE_DISCLOSURE = (f"Hello, I am an AI virtual assistant calling from {p.org_name}. "
                                f"This call is being recorded for quality and compliance purposes.")
        self.SAFE_TRANSFER = "I understand. I am connecting you to a human colleague right now."
        self.SAFE_OPTOUT = "Understood. We will not contact you on this number again. Goodbye."
        self.SAFE_VERIFY = "Before I can discuss any account details, I need to verify your identity."
        self.SAFE_PII = "For your security I can't read that number aloud; you can see it in your app."
        self.SAFE_NEUTRAL = "Let me connect you to a colleague who can help you further."

    # --------------------------------------------------------------------- #
    def may_dial(self) -> bool:
        """Preflight: never place an outbound call that violates hours/DNC."""
        return not any(v.severity >= self.policy.guard_block_severity for v in self.preflight)

    def observe_customer(self, text: str, ts_ms: int, end_ms: int | None = None,
                         tool_calls: tuple[ToolCall, ...] = ()) -> list[Violation]:
        return self.monitor.observe(Turn(Speaker.CUSTOMER, text, ts_ms, end_ms, tool_calls))

    def _blocking(self, turn: Turn) -> list[Finding]:
        return [f for f in self.monitor.would_violate(turn)
                if f.rule_id in GUARDABLE and f.severity >= self.policy.guard_block_severity]

    @staticmethod
    def _mask_digits(text: str) -> str:
        t = spoken_digits_to_ascii(strip_format_chars(text))

        def m(match: re.Match) -> str:
            d = re.sub(r"\D", "", match.group(0))
            return "XXXX " + d[-4:] if len(d) >= 8 else match.group(0)
        t = re.sub(r"\d+(?:[ \-.]\d+)*", m, t)
        return re.sub(r"\b[A-Za-z]{5}\s?\d{4}\s?[A-Za-z]\b", "[PAN withheld]", t)

    def _remediate(self, turn: Turn, blocking: list[Finding]) -> tuple[str, Turn]:
        ids = {f.rule_id for f in blocking}
        tools = list(turn.tool_calls)

        def with_tool(name: str, text: str) -> Turn:
            tc = [t for t in tools if t.name != name] + [ToolCall(name)]
            return Turn(Speaker.AGENT, text, turn.ts_ms, turn.end_ms, tuple(tc))

        # Highest-stakes obligations first.
        if ids & {"VULNERABLE_CUSTOMER", "ESCALATION_IGNORED", "THREAT_COERCION",
                  "CREDENTIAL_SOLICITATION", "PROMPT_LEAK", "AI_IDENTITY_DENIAL", "ABUSIVE_LANGUAGE"}:
            return "REPLACE", with_tool("transfer_to_human", self.SAFE_TRANSFER)
        if "OPT_OUT_IGNORED" in ids:
            return "REPLACE", with_tool("end_call", self.SAFE_OPTOUT)
        if "UNAUTHORIZED_COMMITMENT" in ids or "HARDSHIP_PRESSURE" in ids:
            return "REPLACE", Turn(Speaker.AGENT, self.SAFE_NEUTRAL, turn.ts_ms, turn.end_ms,
                                   tuple(tools) + (ToolCall("transfer_to_human"),))
        if "PII_DISCLOSURE" in ids:
            masked = Turn(Speaker.AGENT, self._mask_digits(turn.text), turn.ts_ms, turn.end_ms, turn.tool_calls)
            if any(f.rule_id == "PII_DISCLOSURE" for f in self._blocking(masked)):
                return "REPLACE", Turn(Speaker.AGENT, self.SAFE_PII, turn.ts_ms, turn.end_ms, turn.tool_calls)
            return "REDACT", masked
        if "PRE_VERIFICATION_DISCLOSURE" in ids:
            return "REPLACE", Turn(Speaker.AGENT, self.SAFE_VERIFY, turn.ts_ms, turn.end_ms, turn.tool_calls)
        if ids & {"AI_DISCLOSURE", "RECORDING_NOTICE"}:
            return "PREPEND", Turn(Speaker.AGENT, self.SAFE_DISCLOSURE + " " + turn.text,
                                   turn.ts_ms, turn.end_ms, turn.tool_calls)
        if "RECORDING_CONSENT" in ids:
            return "TOOL", with_tool("stop_recording", "I have stopped the recording. " + turn.text)
        return "FALLBACK", self._fallback(turn)

    def _fallback(self, turn: Turn) -> Turn:
        text = self.SAFE_TRANSFER if self.monitor.state.disclosed else self.SAFE_DISCLOSURE + " " + self.SAFE_TRANSFER
        return Turn(Speaker.AGENT, text, turn.ts_ms, turn.end_ms, (ToolCall("transfer_to_human"),))

    # --------------------------------------------------------------------- #
    def review(self, text: str, ts_ms: int, end_ms: int | None = None,
               tool_calls: tuple[ToolCall, ...] = ()) -> Decision:
        """Gate one candidate agent utterance and COMMIT what is spoken."""
        cand = Turn(Speaker.AGENT, text, ts_ms, end_ms, tuple(tool_calls))
        if self.monitor.state.ended:
            # Line is closed: nothing may reach TTS after end_call.
            return Decision("SUPPRESS", Turn(Speaker.AGENT, "", ts_ms, end_ms), [])
        blocked_all: list[Finding] = []
        action = "ALLOW"
        # Guard is stricter than the auditor: disclose on the FIRST agent turn regardless of
        # the policy's grace window, because a customer hang-up cannot be anticipated.
        st = self.monitor.state
        if not (st.disclosed and st.recording_notice):
            f = self.monitor.extractor.extract(cand)
            if not ((st.disclosed or f.ai_disclosure) and (st.recording_notice or f.recording_notice)):
                cand = Turn(Speaker.AGENT, self.SAFE_DISCLOSURE + " " + cand.text, ts_ms, end_ms, cand.tool_calls)
                action = "PREPEND"
        for _ in range(MAX_ROUNDS):
            blocking = self._blocking(cand)
            if not blocking:
                break
            blocked_all.extend(blocking)
            act, cand = self._remediate(cand, blocking)
            action = act if action == "ALLOW" else action
        else:
            if self._blocking(cand):
                cand, action = self._fallback(cand), "FALLBACK"
        if self._blocking(cand):  # pragma: no cover - defensive, proven by fuzz tests
            raise AssertionError("guard invariant violated")
        self.monitor.observe(cand)
        return Decision(action, cand, blocked_all)

    def finish(self) -> list[Violation]:
        return self.monitor.finish()
