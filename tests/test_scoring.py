"""Per-language word-error scoring: spelling-only differences between script and transcript are not errors."""
import unittest

from tts_retake.language import silent, speakable
from tts_retake.scoring import check_tokens, text_rates


class ScoringTest(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(text_rates("I have a headache.", "I have a headache", "en"), (0.0, 0.0))

    def test_real_errors_count(self):
        miss, add = text_rates("I have had a headache since Monday.", "I have a headache.", "en")
        self.assertGreater(miss, 0.2)
        self.assertEqual(add, 0.0)

    def test_numbers(self):
        self.assertEqual(text_rates("Take 20 milligrams twice a day.", "Take twenty mg twice a day.", "en"), (0.0, 0.0))
        self.assertEqual(text_rates("Ich nehme zwanzig Tropfen.", "Ich nehme 20 Tropfen.", "de"), (0.0, 0.0))
        self.assertEqual(text_rates("Tengo treinta y dos años.", "Tengo 32 años.", "es"), (0.0, 0.0))

    def test_fillers_and_clitics(self):
        self.assertEqual(text_rates("Um, I think so.", "I think so.", "en"), (0.0, 0.0))
        self.assertEqual(text_rates("Das hab ich nicht.", "Das habe ich nicht.", "de"), (0.0, 0.0))
        self.assertEqual(text_rates("Gibt's noch mal Fragen?", "Gibt es nochmal Fragen?", "de"), (0.0, 0.0))

    def test_brand_names_spelt_by_ear(self):
        self.assertEqual(text_rates("On m'a donné de la Vibramycin.", "On m'a donné de la vibramicine.", "fr"), (0.0, 0.0))

    def test_syllable_chain(self):
        self.assertEqual(text_rates("Es retroperitoneal, re-tro-pe-ri-to-ne-al.", "Es retroperitoneal, retroperitoneal.", "es"), (0.0, 0.0))

    def test_spelled_letters_are_written_to_be_spelled(self):
        self.assertEqual(speakable("Montélukast. M-O-N-T-É-L-U-K-A-S-T."), "Montélukast. M. O. N. T. É. L. U. K. A. S. T.")
        self.assertEqual(speakable("Call A. B. Smith about the U.S. trip."), "Call A. B. Smith about the U.S. trip.")
        self.assertTrue(silent("……") and silent("...") and not silent("Hm."))

    def test_korean_by_syllable(self):
        self.assertEqual(check_tokens("괜찮아요 감사합니다", "ko"), list("괜찮아요감사합니다"))
        self.assertEqual(text_rates("괜찮아요 감사합니다", "괜찮 아요 감사 합니다", "ko"), (0.0, 0.0))

    def test_japanese_on_kana(self):
        self.assertEqual(text_rates("頭が痛いです。", "あたまがいたいです。", "ja"), (0.0, 0.0))

    def test_chinese_homophones(self):
        self.assertEqual(text_rates("她今天头疼。", "他今天头疼。", "zh"), (0.0, 0.0))
        self.assertEqual(text_rates("我吃了二十片。", "我吃了20片。", "zh"), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
