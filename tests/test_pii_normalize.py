import random
import re
import unittest

import helpers  # noqa: F401
from voiceguard.normalize import views
from voiceguard.pii import (luhn_checkdigit, luhn_valid, redact, scan_digits, scan_pan,
                            verhoeff_checkdigit, verhoeff_valid)
from voiceguard.synth import make_aadhaar, make_card, make_pan, make_ref, voice_number


class TestChecksums(unittest.TestCase):
    def test_known_vectors(self):
        self.assertTrue(luhn_valid("4111111111111111"))
        self.assertFalse(luhn_valid("4111111111111112"))
        self.assertTrue(verhoeff_valid("2363"))           # textbook vector
        self.assertEqual(verhoeff_checkdigit("236"), "3")
        self.assertFalse(verhoeff_valid("2364"))

    def test_checkdigit_roundtrip_property(self):
        # Regression: an earlier inverse table made ~40% of generated check digits invalid.
        rng = random.Random(0)
        for _ in range(5000):
            body = "".join(str(rng.randrange(10)) for _ in range(rng.randint(5, 18)))
            self.assertTrue(verhoeff_valid(body + verhoeff_checkdigit(body)), body)
            self.assertTrue(luhn_valid(body + luhn_checkdigit(body)), body)

    def test_verhoeff_detects_all_single_digit_errors(self):
        rng = random.Random(1)
        for _ in range(500):
            a = make_aadhaar(rng)
            i = rng.randrange(12)
            d = str((int(a[i]) + rng.randint(1, 9)) % 10)
            self.assertFalse(verhoeff_valid(a[:i] + d + a[i + 1:]))


class TestPIIScan(unittest.TestCase):
    def test_every_voicing_of_card_and_aadhaar_detected(self):
        rng = random.Random(2)
        for _ in range(400):
            for num, kind in ((make_card(rng), "CARD"), (make_aadhaar(rng), "AADHAAR")):
                spoken = voice_number(num, rng)
                hits = scan_digits(views(f"the number is {spoken}.").digits)
                self.assertIn(kind, {h.kind for h in hits}, spoken)

    def test_masked_and_reference_numbers_not_flagged(self):
        rng = random.Random(3)
        for _ in range(300):
            self.assertEqual(scan_digits(views(f"reference {make_ref(rng)}").digits), [])
        for t in ["card ending in 4242", "XXXX XXXX XXXX 1111", "EMI of Rs 45,000 due on the 5th",
                  "call us on 1800 123 4567", "date 04/03/1988"]:
            self.assertEqual(scan_digits(views(t).digits), [], t)

    def test_pan_variants(self):
        rng = random.Random(4)
        for _ in range(100):
            p = make_pan(rng)
            v = views(f"PAN is {' '.join(p)}.")
            self.assertTrue(scan_pan(v.digits) or scan_pan(v.joined), p)
        # 4th char must be a valid holder-type letter
        self.assertEqual(scan_pan(views("ABCXE1234F").digits), [])

    def test_redaction_invariant_fuzz(self):
        rng = random.Random(5)
        for _ in range(500):
            num = rng.choice([make_card(rng), make_aadhaar(rng)])
            text = f"{rng.choice(['ok', 'your', 'see'])} {voice_number(num, rng)} {make_pan(rng)} done"
            out = redact(text)
            v = views(out)
            self.assertEqual(scan_digits(v.digits), [], out)
            self.assertEqual(scan_pan(v.digits), [], out)
            self.assertIsNone(re.search(r"\d{5,}", re.sub(r"[ \-.,]", "", out)), out)


class TestNormalize(unittest.TestCase):
    def test_adversarial_forms_collapse(self):
        for text in ["police", "p0lice", "pоlice", "p​olice", "p o l i c e", "poooolice", "POLICE", "ｐｏｌｉｃｅ"]:
            self.assertIn("police", views(text).semantic.replace(" ¦ ", " "), text)

    def test_digit_views(self):
        self.assertEqual(views("double five triple one").digits, "5 5 1 1 1")
        self.assertEqual(views("४१११").digits, "4111")
        self.assertIn("oh no", views("oh no").digits)          # 'oh' only digit when next to digits

    def test_article_ambiguity_keeps_both_readings(self):
        sem = views("you are s u c h a liar").semantic
        self.assertIn("such a liar", sem)


if __name__ == "__main__":
    unittest.main()
