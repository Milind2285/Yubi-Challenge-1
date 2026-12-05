**Submission Header:** Problem 4 — AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Milind Sharma
**Institution & Roll Identifier:** [Vellore Institute Of Technology (BHOPAL) | 23BCE10517]
**GitHub Repository Link:** (https://github.com/Milind2285/Yubi-Challenge-1)
**Target Commit Hash:** [SHA]

## 1. Problem Definition
A collections voice agent places ~100k calls/day. One utterance can breach regulation (RBI recovery code, DNC, privacy) or harm a vulnerable caller. We need an **online guard** that stops violations *before* text-to-speech and an **offline auditor** that proves policy held for every call.

## 2. Solution Approach
1. Compliance edits `config/policy.json` (calling window, deadlines, waiver authority, canaries).
2. `Guard.may_dial()` blocks night-time and DNC calls.
3. Every LLM draft passes `Guard.review()`. It is allowed, redacted, given a disclosure, given a mandatory tool (`transfer_to_human`, `end_call`, `stop_recording`) or replaced with approved text.
4. Batch audit; `report.html` lists breaches with redacted evidence.

**Trade-off:** one rule implementation serves both guard and auditor (no drift). The cost is that rules must stay side-effect-free.

## 3. User Interface
An HTML dashboard (per-rule breaches, P/R, latency, redacted findings), a CLI and a three-call agent-loop API.

## 4. Architecture & Technical Approach
**Formulation:** a call is a trace σ of turns and tool events. Each rule is a past-time temporal-logic safety property, e.g. `G(account_detail → O verified)` or the bounded response `G(human_req → F≤K transfer)`. Each needs O(1) state, so an audit costs O(|σ|·|rules|).

**Pipeline:**
- **Canonicalisation:** each utterance becomes views (NFKC, confusables, zero-width, leetspeak, spaced letters, elongation, spoken/Devanagari digits).
- **Perception:** intents, plus checksum PII (Luhn cards, Verhoeff Aadhaar, PAN structure).
- **Rules:** pure predicates. `evaluate()` is pure and `commit()` is the only mutation, so the guard dry-runs drafts against exact auditor logic.
- **Batch:** order-preserving `multiprocessing.imap`; cross-call frequency is a deterministic post-pass.

**Stdlib only:** zero dependencies make the build reproducible, and one core runs >1,000× the required average rate.

## 5. Invariants & Edge Conditions
Seeded property/fuzz tests (`tests/test_invariants.py`):
- **I1 Compliance boundary:** no committed agent turn yields a guardable violation ≥ MEDIUM, even under hostile drafts. An independent re-audit of spoken transcripts is clean.
- **I2 Prefix closure:** streaming findings are a prefix of batch findings.
- **I3 Determinism:** parallel equals sequential under any input order or chunking.
- **I4 Zero PII egress:** reports contain no valid card/Aadhaar, PAN, ≥5-digit run or canary.
- **I5 Totality:** hostile JSON is quarantined, never crashes the run.
- **I6 Obfuscation invariance** and **I7 policy monotonicity.**

Edge cases: K−1 vs K deadlines, 07:59/19:00 boundaries, hang-ups inside deadlines, negated vs conditional threats ("won't call police *if* you pay"), masked cards, Luhn-invalid references, "O" vs zero in a PAN.

## 6. Empirical Benchmarks
Environment: 2 vCPU Xeon @ 2.30 GHz, CPython 3.13, seed 7, 11.3 turns/call, 40% clean, 35% adversarial mutation.

| Set | Precision | Recall [95% CI] | Clean-call false alarms |
|---|---|---|---|
| Dev, 20k | 1.000 | 0.9998 [0.9995, 0.9999] | 0 / 7,583 |
| Held-out, never tuned, 5k | 1.000 | 0.9921 [0.9891, 0.9943] | 0 / 1,887 |
| Held-out, 100% obfuscated, 5k | 1.000 | 0.9934 [0.9905, 0.9953] | 0 / 1,855 |

- **Throughput:** 1,581 calls/s on one core, 3,086 on two. **100k calls take 32.8 s.**
- **Guard latency per turn:** p50 185 µs, p99 448 µs, max 729 µs.
- Caching is disabled: templated data would inflate results.

**Honest limit:** the labels come from my own generator. THREAT held-out recall is 0.83 ("your relatives will hear from us").

## 7. Trade-Off Analysis & Scalability Limits
- **Lexicon vs ML:** lexicons are transparent and run in microseconds, but paraphrase recall is bounded. *Remediation:* add a distilled intent classifier behind `FeatureExtractor` and OR it with the lexicon, offline first.
- **At 10× (1M calls/day):** CPU is fine (~10 core-minutes). The bottlenecks are single-host JSONL I/O and the in-memory cross-call post-pass. *Remediation:* use Kafka partitioned by `customer_id` (shard-local frequency state), stateless workers and columnar finding storage.
- **Guard strictness:** the guard discloses on the first turn even when policy allows N>1. This makes the guarantee unconditional.

## 8. AI Assistance Audit Log
Tool: Anthropic Claude (claude.ai agent); outputs verified by tests and evaluation.
1. **Verhoeff inverse table:** the AI wrote `[0,4,3,2,1,5,9,8,7,6]`. D₅ reflections are self-inverse, so the correct table is `[…,5,6,7,8,9]`. About 40% of generated Aadhaar numbers were invalid and dev Aadhaar recall was 0%. The diagnosis was a wrong generator, not a wrong validator. Fixed, plus a 5,000-case round-trip property test.
2. **Negation window:** the conditional check scanned only a 5-token slice. In "If you **don't** pay today we will inform your employer" the "if" was missed, so the threat was suppressed as negated. Found via the guard demo; fixed, plus a regression test.
3. **Unsatisfiable obligation:** the opt-out rule fired only *after* its deadline, so no remediation could satisfy it. The I1 fuzz tripped the guard assertion. Now `end_call` is required on turn K, and speech is suppressed after hang-up.
