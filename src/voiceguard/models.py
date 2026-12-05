"""Core data model: calls, turns, tool events and violations.

All objects are immutable or append-only so that a monitor's history can never
be rewritten -- this is what makes the prefix-closure invariant hold.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import IntEnum
from typing import Any


class Severity(IntEnum):
    INFO = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    @classmethod
    def parse(cls, value: str | int) -> "Severity":
        if isinstance(value, int):
            return cls(value)
        return cls[value.upper()]


class Speaker:
    AGENT = "agent"
    CUSTOMER = "customer"
    ALL = (AGENT, CUSTOMER)


@dataclass(frozen=True)
class ToolCall:
    name: str
    status: str = "success"


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str
    ts_ms: int
    end_ms: int | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    def has_tool(self, name: str, status: str = "success") -> bool:
        return any(t.name == name and t.status == status for t in self.tool_calls)


@dataclass(frozen=True)
class CallMeta:
    call_id: str
    agent_id: str
    customer_id: str
    direction: str = "outbound"          # outbound | inbound
    start_epoch_s: int = 0               # UTC epoch seconds
    customer_utc_offset_min: int = 330   # IST default
    dnc_registered: bool = False         # customer on Do-Not-Call registry
    purpose: str = "collections"         # collections | servicing | sales


@dataclass(frozen=True)
class Call:
    meta: CallMeta
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class Violation:
    rule_id: str
    severity: Severity
    call_id: str
    turn_index: int          # -1 => call-level
    message: str
    evidence: str = ""       # ALWAYS redacted before construction

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.name
        return d


@dataclass
class AuditResult:
    call_id: str
    violations: list[Violation] = field(default_factory=list)
    error: str | None = None   # set when the call was quarantined

    @property
    def max_severity(self) -> Severity | None:
        return max((v.severity for v in self.violations), default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "error": self.error,
            "violations": [v.to_dict() for v in self.violations],
        }
