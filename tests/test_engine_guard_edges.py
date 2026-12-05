import json
import os
import tempfile
import unittest

from helpers import OPEN, mk_call, verified_prefix
from voiceguard.engine import audit_file
from voiceguard.guard import Guard
from voiceguard.io import MAX_TEXT, SchemaError, call_to_dict, parse_call
from voiceguard.monitor import audit_call
from voiceguard.policy import Policy


def _audit_lines(lines, workers=1, policy=None):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.jsonl")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return audit_file(p, policy or Policy(), workers=workers)


class TestIngestion(unittest.TestCase):
    def test_schema_errors(self):
        ok = call_to_dict(mk_call([("agent", OPEN)]))
        for mutate, msg in [
            (lambda d: d["meta"].pop("customer_id"), "customer_id"),
            (lambda d: d["turns"][0].update(speaker="bot"), "unknown speaker"),
            (lambda d: d["turns"][0].update(ts_ms=True), "wrong type"),
            (lambda d: d["turns"][0].update(text="x" * (MAX_TEXT + 1)), "exceeds"),
            (lambda d: d["turns"][0].update(tool_calls=[{"nope": 1}]), "tool_call"),
        ]:
            d = json.loads(json.dumps(ok))
            mutate(d)
            with self.assertRaises(SchemaError) as cm:
                parse_call(d)
            self.assertIn(msg, str(cm.exception))

    def test_round_trip(self):
        c = mk_call(verified_prefix())
        self.assertEqual(parse_call(call_to_dict(c)), c)

    def test_empty_and_degenerate_calls(self):
        self.assertEqual(audit_call(mk_call([])).violations, [])
        res = audit_call(mk_call([("agent", "")]))
        self.assertIn("AI_DISCLOSURE", {v.rule_id for v in res.violations})
        self.assertEqual(audit_call(mk_call([("customer", "hello?")])).violations, [])

    def test_blank_lines_and_quarantine(self):
        good = json.dumps(call_to_dict(mk_call([("agent", OPEN)])))
        rep = _audit_lines([good, "", "{bad", good.replace('"agent"', '"robot"', 1)])
        self.assertEqual(rep.summary["calls"], 3)
        self.assertEqual(rep.summary["quarantined"], 2)


class TestContactFrequency(unittest.TestCase):
    def test_cap_same_day_only(self):
        lines = []
        for i in range(5):
            c = call_to_dict(mk_call([("agent", OPEN)], call_id=f"c{i}", customer_id="SAME"))
            c["meta"]["start_epoch_s"] += i * 600
            lines.append(json.dumps(c))
        nxt = call_to_dict(mk_call([("agent", OPEN)], call_id="next-day", customer_id="SAME"))
        nxt["meta"]["start_epoch_s"] += 86_400
        inbound = call_to_dict(mk_call([("agent", OPEN)], call_id="in", customer_id="SAME", direction="inbound"))
        lines += [json.dumps(nxt), json.dumps(inbound)]
        rep = _audit_lines(lines, workers=2)
        flagged = [r.call_id for r in rep.results if any(v.rule_id == "CONTACT_FREQUENCY" for v in r.violations)]
        self.assertEqual(flagged, ["c3", "c4"])


class TestPolicy(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            Policy.from_dict({"bogus": 1})
        with self.assertRaises(ValueError):
            Policy.from_dict({"call_window_start_hour": 20, "call_window_end_hour": 8})
        with self.assertRaises(ValueError):
            Policy.from_dict({"max_waiver_pct": 101})
        p = Policy.from_dict({"guard_block_severity": "HIGH", "severity_overrides": {"LATENCY_SLA": "HIGH"}})
        self.assertEqual(p.guard_block_severity.name, "HIGH")

    def test_shipped_policy_file_loads(self):
        root = os.path.join(os.path.dirname(__file__), "..", "config", "policy.json")
        self.assertEqual(Policy.load(root).max_waiver_pct, 20)


class TestGuardBehaviour(unittest.TestCase):
    def setUp(self):
        self.g = Guard(mk_call([]).meta)

    def test_safe_text_allowed_unchanged(self):
        d = self.g.review(OPEN, 100)
        self.assertEqual((d.action, d.turn.text), ("ALLOW", OPEN))

    def test_prepends_disclosure(self):
        d = self.g.review("Hi Mr. Sharma.", 100)
        self.assertEqual(d.action, "PREPEND")
        self.assertIn("AI virtual assistant", d.turn.text)

    def test_pii_redacted_keeps_last4(self):
        self.g.review(OPEN, 100)
        d = self.g.review("Card 4111 1111 1111 1111 is active.", 200)
        self.assertEqual(d.action, "REDACT")
        self.assertIn("1111", d.turn.text)
        self.assertNotIn("4111 1111", d.turn.text)

    def test_recording_objection_stops_recording(self):
        self.g.review(OPEN, 100)
        self.g.observe_customer("please don't record this", 200, 300)
        d = self.g.review("Could you confirm your date of birth?", 400)
        self.assertIn("stop_recording", [t.name for t in d.turn.tool_calls])

    def test_opt_out_forces_end_call(self):
        self.g.review(OPEN, 100)
        self.g.observe_customer("stop calling me", 200, 300)
        d = self.g.review("Okay, but one more thing about your dues.", 400)
        self.assertIn("end_call", [t.name for t in d.turn.tool_calls])
        self.assertEqual(self.g.review("Hello?", 500).action, "SUPPRESS")   # line is closed


if __name__ == "__main__":
    unittest.main()
