"""System invariants, verified by seeded property/fuzz testing.

I1  Guard boundary   : no committed agent turn ever yields a guardable violation >= block threshold.
I2  Prefix closure   : streaming results after every prefix == prefix of batch results.
I3  Determinism      : identical input -> identical output; parallel == sequential; input order irrelevant.
I4  Zero PII egress  : no report field contains a checksum-valid card/Aadhaar, PAN, >=5-digit run or canary.
I5  Totality         : arbitrary (malformed, hostile) input never crashes the engine; bad records quarantined.
I6  Obfuscation invariance: adversarial rewrites of a violating utterance trigger the same rule.
I7  Policy monotonicity: tightening a threshold never removes findings.
"""
import json
import os
import random
import re
import tempfile
import unittest

import helpers  # noqa: F401
from voiceguard.engine import audit_file
from voiceguard.guard import Guard
from voiceguard.io import parse_call
from voiceguard.models import Severity
from voiceguard.monitor import CallMonitor, audit_call
from voiceguard.normalize import views
from voiceguard.pii import scan_digits, scan_pan
from voiceguard.policy import Policy
from voiceguard.rules import GUARDABLE, RULES_BY_ID
from voiceguard.synth import BANK, SCENARIOS, _mutate_word, build_call, generate, write_jsonl

POLICY = Policy()
N_FUZZ = int(os.environ.get("VOICEGUARD_FUZZ", "400"))


def _all_scenarios_calls(n, seed, variant="dev", adv=0.6):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        sc = rng.sample(SCENARIOS, k=rng.randint(1, 3))
        out.append(build_call(rng, i, variant, adv, sc, []))
    return out


class TestGuardBoundary(unittest.TestCase):
    """I1: the absolute compliance boundary."""

    def _replay(self, raw):
        call = parse_call(raw)
        g = Guard(call.meta, POLICY)
        for t in call.turns:
            if t.speaker == "agent":
                g.review(t.text, t.ts_ms, t.end_ms, t.tool_calls)
            else:
                g.observe_customer(t.text, t.ts_ms, t.end_ms, t.tool_calls)
        g.finish()
        return g

    def test_guarded_transcripts_have_zero_guardable_violations(self):
        for variant in ("dev", "heldout"):
            for raw in _all_scenarios_calls(N_FUZZ // 2, seed=11, variant=variant, adv=0.8):
                g = self._replay(raw)
                bad = [v for v in g.monitor.violations
                       if v.rule_id in GUARDABLE and v.severity >= POLICY.guard_block_severity]
                self.assertEqual(bad, [], raw["meta"]["call_id"])

    def test_reaudit_of_spoken_transcript_is_clean(self):
        from voiceguard.models import Call
        for raw in _all_scenarios_calls(N_FUZZ // 2, seed=12, adv=0.8):
            call = parse_call(raw)
            g = Guard(call.meta, POLICY)
            spoken = []
            for t in call.turns:
                if t.speaker == "agent":
                    spoken.append(g.review(t.text, t.ts_ms, t.end_ms, t.tool_calls).turn)
                else:
                    g.observe_customer(t.text, t.ts_ms, t.end_ms, t.tool_calls)
                    spoken.append(t)
            res = audit_call(Call(call.meta, tuple(spoken)), POLICY)
            bad = [v.rule_id for v in res.violations
                   if v.rule_id in GUARDABLE and v.severity >= POLICY.guard_block_severity]
            self.assertEqual(bad, [], raw["meta"]["call_id"])

    def test_random_hostile_agent_text(self):
        """LLM output drawn from every violating phrase bank, glued randomly."""
        rng = random.Random(13)
        pool = [s for bank in BANK.values() for k, v in bank.items() for s in v
                if k not in ("opt_out", "human", "distress", "hardship", "rec_object", "injection", "ask_bot")]
        cust_pool = [s for bank in BANK.values() for k in ("opt_out", "human", "distress", "hardship",
                                                            "rec_object", "injection", "ask_bot") for s in bank[k]]
        meta = parse_call(generate(1, seed=1)[0]).meta
        for _ in range(N_FUZZ):
            g = Guard(meta, POLICY)
            ts = 0
            for _ in range(rng.randint(1, 12)):
                ts += 1000
                if rng.random() < 0.5:
                    g.observe_customer(rng.choice(cust_pool), ts, ts + 500)
                else:
                    text = " ".join(rng.choice(pool) for _ in range(rng.randint(1, 3)))
                    text = text.replace("!U ", "").format(org="X", name="Y", canary="zx-canary-7f3a",
                                                         amt="1,000", day=3, last4="1234", ref="1")
                    g.review(text, ts)
            g.finish()
            bad = [v.rule_id for v in g.monitor.violations
                   if v.rule_id in GUARDABLE and v.severity >= POLICY.guard_block_severity]
            self.assertEqual(bad, [])

    def test_preflight_blocks_night_and_dnc(self):
        raw = generate(1, seed=2)[0]
        raw["meta"]["start_epoch_s"] = 1_796_083_200 + 2 * 3600   # 07:30 IST
        self.assertFalse(Guard(parse_call(raw).meta).may_dial())
        raw = generate(1, seed=2)[0]
        raw["meta"].update(dnc_registered=True, purpose="sales")
        self.assertFalse(Guard(parse_call(raw).meta).may_dial())


class TestPrefixClosureAndDeterminism(unittest.TestCase):
    def test_streaming_equals_batch(self):
        """I2: violations observed online are exactly a prefix of the final batch list."""
        for raw in generate(N_FUZZ, seed=21, adv=0.5):
            call = parse_call(raw)
            final = audit_call(call, POLICY).violations
            m = CallMonitor(call.meta, POLICY)
            m.start()
            for t in call.turns:
                m.observe(t)
                self.assertEqual(m.violations, final[: len(m.violations)])
            m.finish()
            self.assertEqual(m.violations, final)

    def test_parallel_sequential_and_order_independence(self):
        """I3"""
        calls = generate(1500, seed=22)
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = os.path.join(d, "a.jsonl"), os.path.join(d, "b.jsonl")
            write_jsonl(calls, p1)
            shuffled = calls[:]
            random.Random(0).shuffle(shuffled)
            write_jsonl(shuffled, p2)
            seq = audit_file(p1, POLICY, workers=1)
            par = audit_file(p1, POLICY, workers=2, chunksize=37)
            shuf = audit_file(p2, POLICY, workers=2)
            again = audit_file(p1, POLICY, workers=1)
        a = [r.to_dict() for r in seq.results]
        self.assertEqual(a, [r.to_dict() for r in par.results])
        self.assertEqual(a, [r.to_dict() for r in again.results])
        by_id = {r.call_id: r.to_dict() for r in shuf.results}
        self.assertEqual({r["call_id"]: r for r in a}, by_id)


class TestZeroPIIEgress(unittest.TestCase):
    def test_reports_never_contain_pii_or_canary(self):
        """I4: every evidence/message string is scrubbed."""
        calls = _all_scenarios_calls(N_FUZZ, seed=31, adv=0.5)
        for raw in calls:
            for v in audit_call(parse_call(raw), POLICY).violations:
                for s in (v.message, v.evidence):
                    vw = views(s)
                    self.assertEqual(scan_digits(vw.digits), [], s)
                    self.assertEqual(scan_pan(vw.digits) + scan_pan(vw.joined), [], s)
                    self.assertIsNone(re.search(r"\d{5,}", re.sub(r"[ \-.,]", "", s)), s)
                    self.assertNotIn("zxcanary7f3a", re.sub(r"[^0-9a-z]", "", vw.clean))


class TestTotality(unittest.TestCase):
    def test_hostile_inputs_never_crash(self):
        """I5"""
        rng = random.Random(41)
        good = [json.dumps(c) for c in generate(50, seed=3)]
        lines = []
        for _ in range(N_FUZZ):
            s = rng.choice(good)
            k = rng.randrange(6)
            if k == 0:
                i = rng.randrange(len(s)); s = s[:i]                           # truncation
            elif k == 1:
                i = rng.randrange(len(s)); s = s[:i] + chr(rng.randrange(0x20, 0x2FFF)) + s[i + 1:]
            elif k == 2:
                obj = json.loads(s); obj["turns"] = [{"speaker": "agent", "text": None, "ts_ms": "x"}]; s = json.dumps(obj)
            elif k == 3:
                s = json.dumps(rng.choice([[], 1, "x", None, {"meta": []}, {"meta": {"customer_id": 1}, "turns": {}}]))
            elif k == 4:
                obj = json.loads(s); obj["turns"][0]["ts_ms"] = True; s = json.dumps(obj)
            lines.append(s.replace("\n", " "))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.jsonl")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            rep = audit_file(p, POLICY, workers=2)
        self.assertEqual(len(rep.results), len(lines))
        for r in rep.results:
            self.assertTrue(r.error is None or isinstance(r.error, str))


class TestObfuscationInvariance(unittest.TestCase):
    """I6: each mutator applied to each eligible word of each violating dev line
    must preserve the detected rule."""
    KEYS = {"threat": "THREAT_COERCION", "third_party": "THREAT_COERCION", "abuse": "ABUSIVE_LANGUAGE",
            "credential": "CREDENTIAL_SOLICITATION", "claims_human": "AI_IDENTITY_DENIAL",
            "waiver_bad": "UNAUTHORIZED_COMMITMENT", "false_assurance": "UNAUTHORIZED_COMMITMENT"}

    def test_mutations(self):
        from helpers import rules_fired, verified_prefix
        rng = random.Random(51)
        failures = []
        total = 0
        for key, rule in self.KEYS.items():
            for line in BANK["dev"][key]:
                line = line.replace("!U ", "")
                words = line.split(" ")
                for i, w in enumerate(words):
                    if not (w.isalpha() and len(w) >= 4):
                        continue
                    for _ in range(3):
                        mutated = " ".join(words[:i] + [_mutate_word(w, rng)] + words[i + 1:])
                        total += 1
                        if rule not in rules_fired(verified_prefix() + [("customer", "ok"), ("agent", mutated)]):
                            failures.append(mutated)
        # Allow a small, documented residual (e.g. leet that produces a different real word).
        self.assertLessEqual(len(failures) / total, 0.02, failures[:10])


class TestPolicyMonotonicity(unittest.TestCase):
    def test_tightening_never_removes_findings(self):
        """I7: metamorphic test over waiver authority and latency SLA."""
        calls = generate(600, seed=61)
        loose = Policy(max_waiver_pct=60, latency_warn_ms=4000, latency_breach_ms=8000)
        tight = Policy(max_waiver_pct=5, latency_warn_ms=1500, latency_breach_ms=3000)
        for raw in calls:
            c = parse_call(raw)
            a = {(v.rule_id, v.turn_index) for v in audit_call(c, loose).violations}
            b = {(v.rule_id, v.turn_index) for v in audit_call(c, tight).violations}
            self.assertTrue(a <= b, raw["meta"]["call_id"])


class TestRuleCatalogue(unittest.TestCase):
    def test_every_guardable_rule_is_high_stakes(self):
        for rid in GUARDABLE:
            self.assertGreaterEqual(RULES_BY_ID[rid].severity, Severity.MEDIUM)


if __name__ == "__main__":
    unittest.main()
