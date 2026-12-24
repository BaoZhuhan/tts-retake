"""Turn repair helpers: which turns to redo, where to cut, how a draw is spliced in."""
import unittest

import numpy as np

from tts_retake import turnfix

RP = {"turn_max": 3}
SR = 16000


def bursts(spans, seconds):
    y = np.zeros(int(seconds * SR), dtype=np.float32)
    for a, b in spans:
        t = np.arange(int(a * SR), int(b * SR))
        y[t] = 0.3 * np.sin(2 * np.pi * 220 * t / SR)
    return y


class TurnfixTest(unittest.TestCase):
    def test_targets_need_every_reason_tied_to_turns(self):
        c = {"fail": ["unaligned turn 4"], "suspect": ["possible drift turns 7"], "turns_by_reason": {"unaligned turn 4": [4], "possible drift turns 7": [7]}}
        self.assertEqual(turnfix.targets(c, RP), [4, 7])
        self.assertEqual(turnfix.targets({**c, "fail": c["fail"] + ["added words 20%"]}, RP), [])
        self.assertEqual(turnfix.targets({**c, "turns_by_reason": {"unaligned turn 4": [1, 2, 3, 4], "possible drift turns 7": [7]}}, RP), [])

    def test_context_and_trim(self):
        turns = [{"text": "Okay."}, {"text": "First sentence here. Second one is a bit longer than that."}, {"text": "Target."}, {"text": "After."}]
        self.assertEqual(turnfix.context(turns, 2), (1, 4))
        self.assertEqual(turnfix.context(turns, 1), (0, 3))
        self.assertEqual(turnfix.trim(turns[1]["text"], True, limit=5), "Second one is a bit longer than that.")

    def test_context_starts_at_the_target_after_a_silent_turn_or_for_voice(self):
        turns = [{"text": "Tell me more about it, please."}, {"text": "..."}, {"text": "Is it worse at night?"}, {"text": "Yes."}]
        self.assertEqual(turnfix.context(turns, 2), (2, 4))
        self.assertEqual(turnfix.context(turns, 3), (3, 4))
        self.assertEqual(turnfix.context(turns[:1] + turns[2:], 1, voice=True), (1, 3))

    def test_japanese_redo_text_is_kana(self):
        self.assertEqual(turnfix.kana_text("子宮が痛い"), "しきゅうがいたい")

    def test_arabic_numbers_are_respelled_for_synthesis(self):
        self.assertEqual(turnfix.ar_respell("مائة وثلاثمائة ومائتان"), "مئة وثلاثمئة ومئتان")
        self.assertEqual(turnfix.ar_respell("الأربعين"), "الأَرْبَعين")
        self.assertEqual(turnfix.ar_respell("مائل يوم الأربعاء"), "مائل يوم الأربعاء")

    def test_turn_cut_finds_the_pause_between_butted_word_times(self):
        sr = 16000
        tone = 0.3 * np.sin(np.arange(sr) * 0.3).astype(np.float32)
        y = np.concatenate([tone, np.zeros(sr // 5, dtype=np.float32), tone])
        t, quiet = turnfix.turn_cut(y, sr, 1.25, 1.25)
        self.assertTrue(quiet)
        self.assertTrue(1.0 < t < 1.2)
        self.assertFalse(turnfix.turn_cut(np.concatenate([tone, tone]), sr, 1.0, 1.0)[1])

    def test_cut_is_in_the_pause(self):
        y = bursts([(0.0, 1.0), (1.6, 3.0)], 3.0)
        t, quiet = turnfix.cut_between(y, SR, 0.8, 1.8)
        self.assertTrue(quiet)
        self.assertTrue(1.0 < t < 1.6)

    def test_splice_replaces_only_the_span(self):
        y = bursts([(0.0, 1.0), (1.5, 2.5), (3.0, 4.0)], 4.0)
        piece = np.concatenate([np.zeros(800, np.float32), bursts([(0.0, 0.5)], 0.5), np.zeros(800, np.float32)])
        out, n = turnfix.splice(y, SR, [(1.25, 2.75, piece)])
        self.assertEqual(n, 1)
        self.assertAlmostEqual(len(out) / SR, 4.0 - 1.5 + 0.5, places=2)
        np.testing.assert_array_equal(out[:int(1.2 * SR)], y[:int(1.2 * SR)])
        np.testing.assert_array_equal(out[-int(1.2 * SR):], y[-int(1.2 * SR):])

    def test_overlapping_splices_keep_the_later_one(self):
        y = bursts([(0.0, 4.0)], 4.0)
        piece = bursts([(0.0, 0.3)], 0.3)
        self.assertEqual(turnfix.splice(y, SR, [(1.0, 2.0, piece), (1.5, 3.0, piece)])[1], 1)


if __name__ == "__main__":
    unittest.main()
