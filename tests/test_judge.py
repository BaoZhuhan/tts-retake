"""Chunk decisions from transcript metrics and speaker embeddings."""
import unittest

import numpy as np

from tts_retake.check import judge
from tts_retake.config import DEFAULTS

PLAN = {"order": ["a", "b"], "chunks": [[0, 20]]}
METRICS = {"missing": 0.02, "added": 0.02, "opening_dropped": False, "ending_dropped": False, "leak": [], "wpm": 160,
           "tone_runs": [], "longest_silence_s": 1.0}
A, B = np.eye(4)[0], np.eye(4)[1]


def turns(swapped=()):
    rows = [{"turn": i, "speaker": "ab"[i % 2], "words": 8, "found": 1.0, "s": 2.0 * i, "e": 2.0 * i + 2, "ei": i, "f0": 120.0} for i in range(20)]
    emb = np.array([(B if r["speaker"] == "a" else A) if r["turn"] in swapped else (A if r["speaker"] == "a" else B) for r in rows])
    return rows, emb


class JudgeTest(unittest.TestCase):
    def decide(self, metrics=METRICS, swapped=(), found=None):
        rows, emb = turns(swapped)
        for i, v in (found or {}).items():
            rows[i]["found"] = v
        return judge(PLAN, [{"metrics": metrics, "turns": rows}], [emb], {"a": (A, 120.0), "b": (B, 125.0)}, DEFAULTS["check"])["chunks"][0]

    def test_clean_chunk_passes(self):
        self.assertEqual(self.decide()["status"], "pass")

    def test_word_errors(self):
        self.assertEqual(self.decide({**METRICS, "missing": 0.3})["status"], "fail")
        self.assertEqual(self.decide({**METRICS, "added": 0.09})["status"], "suspect")

    def test_voice_swap_runs_and_single_turns(self):
        c = self.decide(swapped=range(5, 10))
        self.assertEqual(c["status"], "fail")
        self.assertEqual(c["turns_by_reason"], {"voice swap turns 5-9": [5, 7, 9], "voice swap turn 6,8": [6, 8]})
        c = self.decide(swapped=[7])
        self.assertEqual((c["status"], c["fail"]), ("fail", ["voice swap turn 7"]))

    def test_problem_turns_are_named(self):
        c = self.decide({**METRICS, "missing": 0.12}, found={4: 0.25})
        self.assertEqual(c["turns_by_reason"], {"missing words 12%": [4]})
        c = self.decide(found={6: 0.0})
        self.assertEqual((c["fail"], c["turns_by_reason"]), (["unaligned turn 6"], {"unaligned turn 6": [6]}))

    def test_speaking_rate_needs_enough_words(self):
        self.assertEqual(self.decide({**METRICS, "wpm": 300, "words": 25})["status"], "fail")
        self.assertEqual(self.decide({**METRICS, "wpm": 300, "words": 8})["status"], "pass")

    def test_one_voice_for_both_speakers(self):
        self.assertEqual(self.decide(swapped=[11, 13, 15])["status"], "fail")

    def test_third_voice_in_one_chunk(self):
        rows, emb = turns()
        emb[[8, 10, 12]] = np.eye(4)[2]
        plan = {"order": ["a", "b"], "chunks": [[0, 7], [7, 14], [14, 20]]}
        checks = [{"metrics": METRICS, "turns": [r for r in rows if lo <= r["turn"] < hi]} for lo, hi in plan["chunks"]]
        out = judge(plan, checks, [emb] * 3, {"a": (A, 120.0), "b": (B, 125.0)}, DEFAULTS["check"])["chunks"]
        self.assertEqual([c["status"] for c in out], ["pass", "fail", "pass"])
        self.assertIn("voice change", out[1]["fail"][0])

if __name__ == "__main__":
    unittest.main()
