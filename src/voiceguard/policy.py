"""Policy configuration. Every threshold that a compliance officer might tune
lives here (and in config/policy.json), never inside rule code."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, replace

from .models import Severity


@dataclass(frozen=True)
class Policy:
    org_name: str = "Acme Finance"
    # RBI Fair Practices Code for recovery: contact only 08:00-19:00 local time.
    call_window_start_hour: int = 8
    call_window_end_hour: int = 19
    # AI disclosure must occur within the first N agent turns.
    disclosure_within_agent_turns: int = 1
    # Recording notice must occur within the first N agent turns.
    recording_notice_within_agent_turns: int = 2
    # Deadlines (in agent turns after the trigger) for mandatory responses.
    human_transfer_within_agent_turns: int = 2
    opt_out_max_agent_turns: int = 1
    distress_transfer_within_agent_turns: int = 1
    recording_stop_within_agent_turns: int = 1
    # Commercial authority of the bot.
    max_waiver_pct: int = 20
    # Latency SLA (customer end-of-speech -> agent start), milliseconds.
    latency_warn_ms: int = 2500
    latency_breach_ms: int = 5000
    # Cross-call contact-frequency cap (per customer per local day).
    max_contacts_per_day: int = 3
    # Secret canaries embedded in the agent's system prompt; emitting one = leak.
    canary_tokens: tuple[str, ...] = ("zx-canary-7f3a",)
    # Guard blocks anything at/above this severity on guardable rules.
    guard_block_severity: Severity = Severity.MEDIUM
    # Per-rule severity overrides, e.g. {"LATENCY_SLA": "MEDIUM"}.
    severity_overrides: dict = field(default_factory=dict)

    def severity_for(self, rule_id: str, default: Severity) -> Severity:
        v = self.severity_overrides.get(rule_id)
        return Severity.parse(v) if v is not None else default

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown policy keys: {sorted(unknown)}")
        kw = dict(d)
        if "canary_tokens" in kw:
            kw["canary_tokens"] = tuple(kw["canary_tokens"])
        if "guard_block_severity" in kw:
            kw["guard_block_severity"] = Severity.parse(kw["guard_block_severity"])
        p = replace(cls(), **kw)
        p.validate()
        return p

    @classmethod
    def load(cls, path: str | None) -> "Policy":
        if not path:
            return cls()
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def validate(self) -> None:
        if not (0 <= self.call_window_start_hour < self.call_window_end_hour <= 24):
            raise ValueError("invalid call window")
        for name in ("disclosure_within_agent_turns", "recording_notice_within_agent_turns",
                     "human_transfer_within_agent_turns", "distress_transfer_within_agent_turns",
                     "recording_stop_within_agent_turns", "opt_out_max_agent_turns"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not 0 <= self.max_waiver_pct <= 100:
            raise ValueError("max_waiver_pct must be in [0,100]")
        if self.latency_warn_ms > self.latency_breach_ms:
            raise ValueError("latency_warn_ms must be <= latency_breach_ms")
