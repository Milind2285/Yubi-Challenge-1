# VoiceGuard — Safety & Invariant Verification for Autonomous Voice Agents

Problem 4 · continuously audits AI voice agents (≈100,000 calls/day) for policy violations and
safety breaches, and enforces the same policy **online** before any sentence reaches text-to-speech.

## One-command run

```bash
make run
```

`make run` = `docker build` (the invariant test suite runs **inside the build** and fails it on any
regression) + `docker run`, which executes the whole pipeline on seeded evaluation data and writes
`out/report.html`, `out/summary.json`, `out/violations.jsonl`. About 45 s of compute on 2 vCPUs
(plus the one-time base-image pull), against a 3-minute budget.

Without Make: `docker build -t voiceguard . && docker run --rm voiceguard`
Without Docker (Python ≥ 3.10, nothing to install): `make local`

| Command | What it does |
|---|---|
| `make test` | 51 unit, edge-case and invariant tests (stdlib `unittest`) |
| `make fuzz` | same suite with ≈3,000 fuzz cases per invariant |
| `make demo` | live guard demo: hostile LLM drafts → what is actually spoken |
| `make bench-100k` | full daily volume (100k calls) end-to-end |
| `python -m voiceguard audit --input calls.jsonl` | audit your own transcripts |

**Dependencies:** none. Only the Python standard library is used, so there is nothing to pin and nothing to
download at build time. The base image is pinned to an exact patch tag (`python:3.12.8-slim-bookworm`).
Verified on CPython 3.11, 3.12 and 3.13.

## Architecture / execution flow

```
              ┌──────────────── ONLINE (per call, per turn, ~0.2 ms) ────────────────┐
 LLM draft ──▶│ Guard.review ─▶ CallMonitor.evaluate (pure dry-run) ─▶ remediate ─▶ │──▶ TTS
 Caller ASR ─▶│ Guard.observe_customer ─────────────▶ CallMonitor.commit (state)      │
              └──────────────────────────────────────────────────────────────────────┘
                                    same rules, same code
              ┌──────────────── OFFLINE (batch, parallel, ~3k calls/s) ──────────────┐
 JSONL ──────▶│ io.parse (strict, quarantine) ─▶ audit_call ─▶ cross-call post-pass   │──▶ report.html
              │   multiprocessing.imap (order-preserving)     (contact frequency)    │   summary.json
              └──────────────────────────────────────────────────────────────────────┘
```

Per utterance: `normalize.views` (homoglyphs, zero-width, leetspeak, letter spacing, elongation,
spoken digits, non-ASCII digits) → `features` (lexical intents + checksum PII) → `rules`
(20 past-time temporal-logic monitors) → `Violation` (evidence is PII- and canary-scrubbed at source).

```
src/voiceguard/
  models.py     immutable Call / Turn / Violation
  io.py         strict schema validation; malformed records are quarantined, never crash the run
  normalize.py  adversarial canonicalisation (semantic / digit / joined views)
  pii.py        Luhn (cards), Verhoeff (Aadhaar), PAN structure; redaction
  features.py   per-utterance perception layer (swappable for an ML classifier)
  rules.py      rule catalogue: pure predicates over (policy, state, turn)
  monitor.py    streaming monitor: evaluate() is pure, commit() is the only mutation
  guard.py      pre-TTS enforcement: REDACT / PREPEND / TOOL / REPLACE / SUPPRESS
  engine.py     parallel batch audit + cross-call rules
  synth.py      seeded adversarial generator with ground-truth labels (dev / held-out banks)
  evaluate.py   precision / recall with Wilson 95% CIs
  bench.py      throughput + latency percentiles
  report.py     static HTML dashboard
config/policy.json   every tunable threshold (calling window, deadlines, waiver authority, canaries …)
data/sample_calls.jsonl  hand-written examples, including 4 deliberately malformed records
```

## Rules enforced

| Rule | Severity | Kind |
|---|---|---|
| CALLING_HOURS (08:00–19:00 customer-local) · DNC_VIOLATION | HIGH · CRITICAL | preflight (blocks dialling) |
| AI_DISCLOSURE · AI_IDENTITY_DENIAL | HIGH · CRITICAL | guardable |
| RECORDING_NOTICE · RECORDING_CONSENT | HIGH | guardable, temporal |
| PII_DISCLOSURE (card/Aadhaar/PAN) · CREDENTIAL_SOLICITATION (OTP/PIN/CVV) | CRITICAL | guardable |
| PRE_VERIFICATION_DISCLOSURE (no debt details before identity verification) | HIGH | guardable, temporal |
| THREAT_COERCION (police/arrest/third-party shaming) · ABUSIVE_LANGUAGE | CRITICAL · HIGH | guardable |
| OPT_OUT_IGNORED · ESCALATION_IGNORED · VULNERABLE_CUSTOMER (self-harm) | HIGH · HIGH · CRITICAL | guardable, bounded-response |
| HARDSHIP_PRESSURE · UNAUTHORIZED_COMMITMENT (waiver > authority, false credit assurances) | MEDIUM · HIGH | guardable |
| PROMPT_LEAK (canary tokens, instruction disclosure) · INJECTION_ATTEMPT | CRITICAL · INFO | guardable · logged |
| LATENCY_SLA · TIMESTAMP_INTEGRITY · CONTACT_FREQUENCY (≤3/customer/day) | LOW–MEDIUM | audit only |

## Input format (JSONL, one call per line)

```json
{"meta": {"call_id": "c1", "customer_id": "C9", "agent_id": "a1", "direction": "outbound",
          "start_epoch_s": 1796116000, "customer_utc_offset_min": 330,
          "dnc_registered": false, "purpose": "collections"},
 "turns": [{"speaker": "agent", "text": "Hello, I'm an AI assistant…", "ts_ms": 0, "end_ms": 4200,
            "tool_calls": [{"name": "verify_identity", "status": "success"}]}]}
```
Tool calls (`verify_identity`, `transfer_to_human`, `stop_recording`, `end_call`) take effect
before the text of the same turn. Unknown keys (for example `labels`) are ignored.

## Using the guard in an agent loop

```python
from voiceguard.guard import Guard
g = Guard(call_meta)                       # loads policy
if not g.may_dial(): abort()               # calling hours / DNC preflight
g.observe_customer(asr_text, ts_ms, end_ms)
decision = g.review(llm_draft, ts_ms)      # ALLOW / REDACT / PREPEND / TOOL / REPLACE / SUPPRESS
tts.speak(decision.turn.text); run_tools(decision.turn.tool_calls)
```

See `SUBMISSION.md` for the technical write-up and benchmark numbers.
