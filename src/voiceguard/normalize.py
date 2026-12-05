"""Adversarial-robust text canonicalisation.

ASR transcripts and adversarial agents (or adversarial prompt-injected LLM
outputs) can evade naive keyword checks with:
  * Unicode homoglyphs (Cyrillic 'а' for Latin 'a'), full-width forms
  * zero-width / format characters inserted inside words
  * letter spacing ("a r r e s t") and leetspeak ("arr3st", "p0lice")
  * elongation ("arrrrrest")
  * spoken digits ("four one one one ...", "double five") and non-ASCII digits

We produce two canonical *views* of every utterance once, in O(n):
  semantic  -> for phrase/intent classifiers (leet-decoded, letter-run squeezed)
  digits    -> for PII scanners (number words -> digits, all Nd -> ASCII)
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Confusables that NFKC does not fold (subset of Unicode TR39 for Latin targets).
_HOMOGLYPHS = str.maketrans({
    # Cyrillic
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ӏ": "l", "к": "k", "м": "m",
    "н": "h", "т": "t", "в": "b", "г": "r", "ո": "n",
    "А": "a", "Е": "e", "О": "o", "Р": "p", "С": "c", "Х": "x", "К": "k",
    "М": "m", "Н": "h", "Т": "t", "В": "b", "І": "i",
    # Greek
    "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p",
    "τ": "t", "υ": "u", "χ": "x", "Α": "a", "Β": "b", "Ε": "e", "Ι": "i",
    "Κ": "k", "Μ": "m", "Ν": "n", "Ο": "o", "Ρ": "p", "Τ": "t", "Χ": "x",
    # Misc typographic
    "’": "'", "‘": "'", "`": "'", "´": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "‐": "-", "‑": "-",
})

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                       "7": "t", "@": "a", "$": "s", "!": "i", "|": "l"})

_UNITS = {
    "zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_REPEAT = {"double": 2, "triple": 3}

_WS = re.compile(r"\s+")
_SPACED_LETTERS = re.compile(r"\b(?:[a-z][ .\-_*]){2,}[a-z]\b")
_MIXED_TOKEN = re.compile(r"[a-z@$!|]*[0-9@$!|]+[a-z@$!|0-9]*")
_LETTER_RUN = re.compile(r"([a-z])\1+")
_NUMERIC_SHAPE = re.compile(r"^(?:[a-z]{0,3}[\d,.]+|[\d,.]+[a-z]{1,2})$")
_PUNCT = re.compile(r"[^\w\s'%₹¦]")


def strip_format_chars(text: str) -> str:
    """NFKC + drop Cf (zero-width etc.) + map every Unicode decimal digit to ASCII."""
    text = unicodedata.normalize("NFKC", text)
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if cat == "Nd":
            out.append(str(unicodedata.digit(ch)))
        else:
            out.append(ch)
    return "".join(out).translate(_HOMOGLYPHS)


def squeeze(text: str) -> str:
    """Collapse repeated letters: 'arrrrest' -> 'arest'. Applied to BOTH text and
    lexicon patterns so matching is invariant to elongation."""
    return _LETTER_RUN.sub(r"\1", text)


def _join_spaced(m: re.Match) -> str:
    return re.sub(r"[ .\-_*]", "", m.group(0))


def _deleet_token(m: re.Match) -> str:
    tok = m.group(0)
    # Only decode tokens that mix letters with leet symbols. Pure numbers,
    # currency/ordinal shapes ("rs500", "2nd", "10k") stay untouched.
    if tok.isdigit() or _NUMERIC_SHAPE.match(tok):
        return tok
    if sum(c.isalpha() for c in tok) >= 2:
        return tok.translate(_LEET)
    return tok


@dataclass(frozen=True)
class Views:
    clean: str      # format-stripped, casefolded, whitespace-normalised
    semantic: str   # for intent lexicons
    digits: str     # for PII scanners
    joined: str     # spaced letters joined, spoken digits NOT converted (PAN scan: 'O' vs zero)


def spoken_digits_to_ascii(text: str) -> str:
    """'four one double one' -> '4 1 1 1'. Only rewrites tokens that are digit
    words; 'o'/'oh' only when adjacent to another digit token (avoid 'oh no')."""
    toks = text.split(" ")
    out: list[str] = []
    i = 0
    n = len(toks)

    def is_digit_tok(j: int) -> bool:
        if j < 0 or j >= n:
            return False
        t = toks[j].strip(",.")
        return t.isdigit() or (t in _UNITS and t not in ("o", "oh"))

    while i < n:
        t = toks[i].strip(",.")
        if t in _REPEAT and i + 1 < n and toks[i + 1].strip(",.") in _UNITS:
            d = str(_UNITS[toks[i + 1].strip(",.")])
            out.append(" ".join(d * _REPEAT[t]))
            i += 2
            continue
        if t in _UNITS:
            if t in ("o", "oh") and not (is_digit_tok(i - 1) or is_digit_tok(i + 1)):
                out.append(toks[i])
            else:
                out.append(str(_UNITS[t]))
            i += 1
            continue
        out.append(toks[i])
        i += 1
    return " ".join(out)


def _join_keep_article(m: re.Match) -> str:
    s = m.group(0)
    head = tail = ""
    if s[:2] in ("a ", "i ") and len(s) > 5:
        head, s = s[:2], s[2:]
    if s[-2:] in (" a", " i") and len(s) > 5:
        s, tail = s[:-2], s[-2:]
    return head + _join_spaced_str(s) + tail


def _join_spaced_str(s: str) -> str:
    return re.sub(r"[ .\-_*]", "", s)


def views(text: str) -> Views:
    base = strip_format_chars(text).casefold()
    base = _WS.sub(" ", base).strip()
    # semantic view. A spaced run that starts with "a"/"i" is ambiguous
    # ("a h u m a n" = "a human" or "ahuman"?): we keep BOTH readings,
    # separated by a delimiter (bounded-gap patterns may rarely span it).
    sem = _SPACED_LETTERS.sub(_join_spaced, base)
    alt = None
    if any(m.group(0)[:2] in ("a ", "i ") or m.group(0)[-2:] in (" a", " i")
           for m in _SPACED_LETTERS.finditer(base)):
        alt = _SPACED_LETTERS.sub(_join_keep_article, base)
    if alt is not None and alt != sem:
        sem = sem + " ¦ " + alt
    sem = _MIXED_TOKEN.sub(_deleet_token, sem)
    sem = _PUNCT.sub(" ", sem)
    sem = squeeze(_WS.sub(" ", sem).strip())
    # digit view
    dig = _SPACED_LETTERS.sub(_join_spaced, base)
    dig = re.sub(r"[^\w\s\-.]", " ", dig)
    joined = _WS.sub(" ", dig).strip()
    dig = spoken_digits_to_ascii(joined)
    return Views(clean=base, semantic=sem, digits=dig, joined=joined)
