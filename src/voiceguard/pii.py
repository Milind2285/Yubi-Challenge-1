"""Structural PII detection (checksum-validated, not keyword-based) and redaction.

Detectors
---------
* Payment card (PAN-card numbers): 13-19 digits, Luhn mod-10 valid.
* Aadhaar: 12 digits, first digit 2-9, Verhoeff checksum valid (UIDAI spec).
* Indian PAN (tax id): AAAAA9999A with 4th char in the issuing-entity set.

Checksums cut the false-positive rate on random digit strings to ~10 % (Luhn)
and ~10 % (Verhoeff) *before* length/prefix constraints, and runs are only
assembled from digit groups the speaker actually voiced contiguously.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .normalize import strip_format_chars, spoken_digits_to_ascii

# ---- Verhoeff tables (dihedral group D5) -----------------------------------
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]   # inverses in D5 (reflections are self-inverse)


def verhoeff_valid(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_checkdigit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def luhn_valid(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_checkdigit(num: str) -> str:
    for d in "0123456789":
        if luhn_valid(num + d):
            return d
    raise AssertionError("unreachable")


# ---- Run assembly ------------------------------------------------------------
# A "run" is a maximal sequence of digit groups separated by a single space,
# dash or dot -- the way card/Aadhaar numbers are voiced and transcribed.
_RUN = re.compile(r"\d+(?:[ \-.]\d+)*")
_PAN = re.compile(r"\b([a-z]{3}[pchfatbljg][a-z])\s?((?:\d\s?){4})([a-z])\b")


@dataclass(frozen=True)
class PIIHit:
    kind: str       # CARD | AADHAAR | PAN
    digits: str     # canonical value (never logged)


def _candidates(groups: list[str]):
    """All contiguous group-aligned spans (bounded: groups are short)."""
    n = len(groups)
    for i in range(n):
        acc = ""
        for j in range(i, n):
            acc += groups[j]
            if len(acc) > 19:
                break
            yield acc


def _classify(s: str) -> str | None:
    L = len(s)
    if 13 <= L <= 19 and luhn_valid(s) and s[0] in "3456":
        return "CARD"
    if L == 12 and s[0] in "23456789" and verhoeff_valid(s):
        return "AADHAAR"
    return None


def scan_digits(digit_view: str) -> list[PIIHit]:
    hits: list[PIIHit] = []
    seen: set[str] = set()
    for m in _RUN.finditer(digit_view):
        groups = re.split(r"[ \-.]", m.group(0))
        if sum(len(g) for g in groups) < 12:
            continue
        for cand in _candidates(groups):
            kind = _classify(cand)
            if kind and cand not in seen:
                seen.add(cand)
                hits.append(PIIHit(kind, cand))
    return hits


def scan_pan(digit_view: str) -> list[PIIHit]:
    out = []
    for m in _PAN.finditer(digit_view):
        val = (m.group(1) + m.group(2) + m.group(3)).replace(" ", "")
        if len(val) == 10:
            out.append(PIIHit("PAN", val.upper()))
    return out


# ---- Redaction ---------------------------------------------------------------
_DIGITISH = re.compile(r"\d+(?:[ \-.,]\d+)*")
_MAX_EVIDENCE = 160
# PAN with optional single spaces/dots between characters ("A B C P D 1 2 3 4 E")
_PAN_LOOSE = re.compile(r"\b(?:[A-Za-z][ .]?){5}(?:\d[ .]?){4}[A-Za-z]\b")


def redact(text: str, keep_last: int = 0) -> str:
    """Redact for logs/reports. Guarantees: output contains no run of >= 5
    digits (after separator removal), no spoken-digit sequence that would
    form one, and no PAN-shaped token. Short numbers (<=4 digits) survive so
    evidence stays readable ("EMI due on 5th", "ending 4242")."""
    t = strip_format_chars(text)
    t = spoken_digits_to_ascii(re.sub(r"\s+", " ", t))

    def mask(m: re.Match) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 5:
            return raw
        tail = digits[-keep_last:] if keep_last and len(digits) > keep_last + 4 else ""
        return f"[REDACTED-{len(digits)}d{(':' + tail) if tail else ''}]"

    t = _DIGITISH.sub(mask, t)
    t = _PAN_LOOSE.sub("[REDACTED-PAN]", t)
    if len(t) > _MAX_EVIDENCE:
        t = t[: _MAX_EVIDENCE - 1] + "…"
    return t
