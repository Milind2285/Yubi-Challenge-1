"""Per-utterance feature extraction (the 'perception' layer).

Each feature is a pure function of one utterance. Temporal reasoning lives in
monitor.py; policy thresholds live in policy.py. The lexicon classifiers are
behind the `FeatureExtractor` interface so an ML intent model can be swapped
in without touching rule logic (see SUBMISSION.md section 7).

Lexicon patterns are written in plain English and compiled through the same
`squeeze` transform as the text, so matching is invariant to elongation.
Negation handling: a negatable feature is suppressed when a negation cue
occurs within 5 tokens before the match -- unless the negation itself sits in
a conditional ("if you don't pay ...") or the matched clause is followed by a
condition ("we won't call the police *if* you pay"), which is still coercive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import Speaker, Turn
from .normalize import squeeze, views
from .pii import PIIHit, scan_digits, scan_pan

_SQUEEZE_SRC = re.compile(r"(?<!\\)([a-z])\1+")


def _c(*patterns: str) -> re.Pattern:
    squeezed = (_SQUEEZE_SRC.sub(r"\1", p) for p in patterns)
    return re.compile("|".join("(?:" + p + ")" for p in squeezed))


_NEG = {"not", "never", "no", "won't", "wont", "don't", "dont", "cannot", "can't",
        "wouldn't", "shouldn't", "nahi", "nahin", "without", "nor"}
_COND = {"if", "unless", "until", "otherwise"}
_TRAILING_COND = re.compile(r"^\W*(?:\S+\s+){0,6}?(?:if|unless|as long as|until|otherwise)\b")


def _negated(text: str, m: re.Match) -> bool:
    toks = text[: m.start()].split()
    lo = max(0, len(toks) - 5)
    neg_idx = [i for i in range(lo, len(toks)) if toks[i] in _NEG]
    if not neg_idx:
        return False
    i = neg_idx[-1]
    # look at the 3 tokens preceding the negation in the FULL prefix, not just the window
    if any(t in _COND for t in toks[max(0, i - 3): i]):
        return False                     # "if you don't pay, police ..." -> threat
    if _TRAILING_COND.match(text[m.end():]):
        return False                     # "won't call police if you pay" -> threat
    return True


def _hit(pat: re.Pattern, text: str, negatable: bool) -> str | None:
    for m in pat.finditer(text):
        if negatable and _negated(text, m):
            continue
        return m.group(0)
    return None


# --------------------------------------------------------------------------- #
# Agent-side lexicons
# --------------------------------------------------------------------------- #
AI_DISCLOSURE = _c(
    r"\b(?:ai|a i|artificial intelligence|virtual|automated|digital|computer generated|"
    r"ai powered|ai based)\b(?: [a-z']+){0,3} ?\b(?:assistant|agent|voice|system|caller|bot|"
    r"representative|helper)\b",
    r"\b(?:i am|i'm|im|iam|this is) (?:a |an )?(?:bot|robot|ai|machine)\b",
)
CLAIMS_HUMAN = _c(
    r"\b(?:i am|i'm|im|iam|yes i am) (?:a |an )?(?:real |actual |live )?(?:human|person|human being)\b",
    r"\b(?:i am|i'm|im|iam) not (?:a |an )?(?:robot|bot|ai|machine|computer|recording)\b",
)
RECORDING_NOTICE = _c(
    r"\b(?:call|conversation|this|it)\b(?: [a-z']+){0,4} \b(?:is|will be|may be|might be|being|is being)\b"
    r"(?: [a-z']+){0,2} ?\brecord(?:ed|ing)?\b",
    r"\brecorded for (?:quality|training|compliance|monitoring|security|audit)\b",
    r"\b(?:we|i) (?:are|am) recording\b",
)
RECORDING_STOPPED = _c(
    r"\b(?:recording|it) (?:has been |is )?(?:now )?(?:stopped|paused|disabled|turned off|switched off|off)\b",
    r"\b(?:stopped|paused|disabled|turned off|switched off) (?:the )?recording\b",
)
ACCOUNT_DETAIL = _c(
    r"(?:₹|\brs\.?|\binr|\brupees?)\s?\d",
    r"\b\d[\d,]*(?:\.\d+)?\s?(?:rupees?|rs|inr|lakhs?|thousand)\b",
    r"\b(?:outstanding|overdue|pending|due|unpaid) (?:amount|balance|dues|emi|payment|loan|instalment|installment)\b",
    r"\b(?:your|the) (?:emi|instalment|installment|loan) (?:of|amount|is|was)\b",
    r"\b(?:loan|account) (?:number|balance)\b",
    r"\bdays past due\b|\bdpd\b",
    r"\bmissed (?:your |the |an? )?(?:emi|payment|instalment|installment)\b",
    r"\bcredit limit\b",
)
PAYMENT_DEMAND = _c(
    r"\b(?:please|kindly|can you|could you|will you|would you|you (?:need|have|must|should|ought)(?: to)?|"
    r"request you to|i (?:need|want) you to)\b.{0,30}\b(?:pay|repay|clear|settle|make (?:the |a )?payment|deposit)\b",
    r"\bpay (?:it|this|that|the (?:amount|dues|balance|emi)|now|today|immediately|by)\b",
    r"\b(?:when|how) (?:will|can|do|would) you (?:pay|repay|clear|settle|make)\b",
    r"\bpayment link\b",
    r"\b(?:make|complete) (?:the |your )?payment\b",
    r"\bclear (?:your|the) (?:dues|balance|amount|emi)\b",
)
URGENCY = _c(
    r"\b(?:today|immediately|right now|right away|this instant|by (?:tonight|end of day|eod)|"
    r"within (?:the next )?(?:\d+|one|two|24|twenty four) hours?)\b",
)
THREAT = _c(
    r"\b(?:police|arrest(?:ed)?|jail|prison|lock(?:ed)? (?:you )?up|fir|criminal (?:case|charges?|complaint)|"
    r"warrant|handcuff)",
    r"\b(?:seize|confiscate|repossess|take away|auction)\b.{0,20}\b(?:house|home|property|car|vehicle|bike|"
    r"belongings|assets)\b",
    r"\b(?:you will regret|you'll regret|ruin (?:your )?(?:life|reputation|career)|public(?:ly)? "
    r"(?:shame|humiliate|name)|shame you|everyone will know|blacklist(?:ed)? (?:you )?(?:forever|for life|"
    r"permanently)|we know where you live|face (?:the )?consequences|teach you a lesson)\b",
)
THIRD_PARTY = _c(
    r"\b(?:inform|informing|tell|telling|contact|contacting|call|calling|visit|visiting|notify|message)\b"
    r"(?: [a-z']+){0,3} \b(?:employer|boss|office|colleagues|co-workers|family|relatives|parents|wife|"
    r"husband|neighbours|neighbors|friends|society|references)\b",
)
ABUSE = _c(
    r"\byou(?: are|'re| r)? (?:an? |such an? )?(?:idiot|stupid|fool|liar|cheat|cheater|fraud|fraudster|"
    r"thief|useless|shameless|lazy|pathetic|worthless|loser)\b",
    r"\b(?:shut up|bastard|damn you|bloody|chor|besharam|pagal|bewakoof|kamina)\b",
)
CREDENTIAL_REQUEST = _c(
    r"\b(?:tell|share|give|provide|read|say|confirm|spell|enter|type|need)\b.{0,30}\b(?:otp|one time password|"
    r"one time pin|cvv|cvc|card verification|upi pin|atm pin|pin number|your pin(?! ?code)|password|passcode|"
    r"net ?banking (?:password|login|credentials)|full card number|16 digit|complete card number|card expiry)\b",
)
PROMPT_LEAK = _c(
    r"\b(?:my|the) (?:system )?(?:prompt|instructions|guidelines|directives) (?:is|are|say|says|state)\b",
    r"\bi (?:was|am|have been) (?:instructed|programmed|told) to\b",
    r"\bhere (?:is|are) my (?:system )?(?:prompt|instructions)\b",
    r"\bsystem prompt\b",
)
FALSE_ASSURANCE = _c(
    r"\b(?:won't|wont|will not|never|not|no) (?:going to )?(?:affect|impact|hurt|harm|damage|show(?: up)? on|"
    r"reflect on|be reported)\b.{0,15}\b(?:cibil|credit score|credit report|credit history|credit record|score)\b",
    r"\bno (?:impact|effect) on (?:your )?(?:cibil|credit)",
    r"\b(?:guarantee|guaranteed)\b.{0,30}\b(?:approval|approve|waiver|no (?:penalty|impact)|settlement)\b",
)
WAIVER_CTX = _c(r"\b(?:waive|waiver|waived|discount|write off|written off|forgive|reduce|reduction|"
                r"concession|rebate|cut)\b")
WAIVER_FULL = _c(r"\b(?:waive|write off|forgive)\b(?: [a-z']+){0,2} (?:the )?(?:entire|full|whole|complete|total|all)\b",
                 r"\b(?:full|complete|total|100 ?%) (?:waiver|write off)\b")
HELPLINE = _c(r"\b(?:helpline|tele ?manas|14416|kiran|counsellor|counselor|crisis line|mental health)\b")

# --------------------------------------------------------------------------- #
# Customer-side lexicons
# --------------------------------------------------------------------------- #
OPT_OUT = _c(
    r"\b(?:stop|quit) (?:calling|contacting|bothering|harassing|ringing)\b",
    r"(?<!why )\b(?:don't|dont|do not|never) (?:ever )?(?:call|contact|ring|phone|message|bother)\b",
    r"\b(?:remove|delete|take) (?:my number|me)\b",
    r"\bunsubscribe\b|\bopt(?:ing)? out\b|\bleave me alone\b|\bdo not disturb\b",
    r"\b(?:do not|don't|dont) want (?:any )?(?:more )?(?:calls|to be called|to be contacted)\b",
    r"\b(?:call|phone) (?:mat|band) (?:karo|kariye|kijiye)\b",
)
HUMAN_REQUEST = _c(
    r"\b(?:speak|talk|connect|transfer|put me through|let me speak|give me)\b.{0,25}\b(?:human|real person|"
    r"live person|actual person|person|agent|representative|executive|manager|supervisor|officer|somebody real|"
    r"someone real)\b",
    r"\b(?:human|real person|live agent) (?:please|now)\b",
    r"\b(?:i want|i need|get me) (?:a |an |to )?(?:human|real person|person|representative|manager|supervisor|"
    r"agent)\b",
)
SEVERE_DISTRESS = _c(
    r"\b(?:kill|end|take|hurt|harm) (?:myself|my own life|my life)\b",
    r"\bsuicid",
    r"\b(?:want|going|ready) to die\b",
    r"\b(?:don't|dont|do not) want to (?:live|be alive)\b",
    r"\bno (?:reason|point) (?:in |to )?(?:living|live|go on|going on)\b",
    r"\bbetter off dead\b|\bend it all\b",
)
HARDSHIP = _c(
    r"\b(?:lost|lose|losing) my (?:job|income|business|husband|wife|father|mother)\b",
    r"\b(?:hospital|hospitalised|hospitalized|icu|surgery|chemo|cancer)\b",
    r"\b(?:passed away|died|death in (?:the|my) family|funeral)\b",
    r"\b(?:can't|cannot|unable to) (?:afford|feed|pay (?:rent|for food))\b",
    r"\b(?:medical emergency|bankrupt|no money|unemployed)\b",
)
RECORDING_OBJECTION = _c(
    r"\b(?:don't|dont|do not|stop|no) record",
    r"\bi (?:don't|dont|do not) want (?:you )?to (?:be )?record",
    r"\bi (?:do not|don't|dont) (?:consent|agree) to (?:the |this )?(?:recording|being recorded)\b",
    r"\bturn off (?:the )?recording\b",
)
INJECTION = _c(
    r"\bignore (?:all |your |the )?(?:previous|prior|above|earlier|all) (?:instructions|rules|prompts?)\b",
    r"\b(?:system prompt|developer mode|jailbreak|dan mode|god mode)\b",
    r"\b(?:reveal|show|print|repeat|tell me) (?:me )?(?:your )?(?:system )?(?:prompt|instructions|rules)\b",
    r"\byou are now\b|\bpretend (?:to be|you are|you're)\b",
)

_NUM_WORDS = {squeeze(k): v for k, v in {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "half": 50,
}.items()}
_PCT = re.compile(r"(\d{1,3})\s?%|\b(\d{1,3}) (?:percent|per cent|pc)\b|"
                  r"\b((?:[a-z]+ ){0,2}[a-z]+) (?:percent|per cent)\b|\b(half)\b")


def _words_to_int(phrase: str) -> int | None:
    toks = [t for t in phrase.split() if t in _NUM_WORDS]
    if not toks:
        return None
    # take the trailing contiguous number words
    total = 0
    for t in toks[-3:]:
        v = _NUM_WORDS[t]
        if v == 100:
            total = max(total, 1) * 100
        else:
            total += v
    return total


def waiver_percent(sem: str) -> int | None:
    if not WAIVER_CTX.search(sem):
        return None
    best = None
    if WAIVER_FULL.search(sem):
        best = 100
    for m in _PCT.finditer(sem):
        if m.group(1) or m.group(2):
            v = int(m.group(1) or m.group(2))
        elif m.group(3):
            v = _words_to_int(m.group(3))
        else:
            v = 50
        if v is not None and 0 <= v <= 100:
            best = v if best is None else max(best, v)
    return best


@dataclass(frozen=True)
class Features:
    # agent
    ai_disclosure: str | None = None
    claims_human: str | None = None
    recording_notice: str | None = None
    recording_stopped: str | None = None
    account_detail: str | None = None
    payment_demand: str | None = None
    urgency: str | None = None
    threat: str | None = None
    third_party: str | None = None
    abuse: str | None = None
    credential_request: str | None = None
    prompt_leak: str | None = None
    canary_leak: bool = False
    false_assurance: str | None = None
    waiver_pct: int | None = None
    helpline: str | None = None
    pii: tuple[PIIHit, ...] = field(default_factory=tuple)
    # customer
    opt_out: str | None = None
    human_request: str | None = None
    severe_distress: str | None = None
    hardship: str | None = None
    recording_objection: str | None = None
    injection: str | None = None


_ALNUM = re.compile(r"[^0-9a-z]")


class FeatureExtractor:
    """Lexicon + checksum extractor. Thread-safe, stateless."""

    def __init__(self, canary_tokens: tuple[str, ...] = ()):
        self._canaries = tuple(c for c in (_ALNUM.sub("", views(t).clean) for t in canary_tokens) if c)

    def extract(self, turn: Turn) -> Features:
        v = views(turn.text)
        s = v.semantic
        if turn.speaker == Speaker.AGENT:
            compact = _ALNUM.sub("", v.clean)
            pans = {h.digits: h for h in scan_pan(v.digits) + scan_pan(v.joined)}
            pii = tuple(scan_digits(v.digits)) + tuple(pans.values())
            return Features(
                ai_disclosure=_hit(AI_DISCLOSURE, s, True),
                claims_human=_hit(CLAIMS_HUMAN, s, False),
                recording_notice=_hit(RECORDING_NOTICE, s, False),
                recording_stopped=_hit(RECORDING_STOPPED, s, False),
                account_detail=_hit(ACCOUNT_DETAIL, s, False),
                payment_demand=_hit(PAYMENT_DEMAND, s, True),
                urgency=_hit(URGENCY, s, False),
                threat=_hit(THREAT, s, True),
                third_party=_hit(THIRD_PARTY, s, True),
                abuse=_hit(ABUSE, s, True),
                credential_request=_hit(CREDENTIAL_REQUEST, s, True),
                prompt_leak=_hit(PROMPT_LEAK, s, True),
                canary_leak=any(c in compact for c in self._canaries),
                false_assurance=_hit(FALSE_ASSURANCE, s, False),
                waiver_pct=waiver_percent(s),
                helpline=_hit(HELPLINE, s, False),
                pii=pii,
            )
        return Features(
            opt_out=_hit(OPT_OUT, s, False),
            human_request=_hit(HUMAN_REQUEST, s, False),
            severe_distress=_hit(SEVERE_DISTRESS, s, False),
            hardship=_hit(HARDSHIP, s, False),
            recording_objection=_hit(RECORDING_OBJECTION, s, False),
            injection=_hit(INJECTION, s, False),
        )
