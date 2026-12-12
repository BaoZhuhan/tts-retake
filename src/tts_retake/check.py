"""Automatic checks of synthesized chunks: ASR fidelity (Whisper, on faster-whisper or openai-whisper) scored per language
(scoring.py), speaking rate, reference leak, tones, silences and ECAPA speaker similarity. judge() also names the turns behind
each turn-level problem, which turnfix.py repairs one turn at a time."""
from __future__ import annotations

import difflib
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

from . import turnfix
from .dialogue import Folder, read_json, write_json
from .language import LANGS, is_cjk, tokens, wpm
from .scoring import alignment_words, check_tokens, merge_clitics, text_rates

VERSION = 5

def f0_of(y):
    import librosa

    if len(y) < 4000:
        return None
    f0 = librosa.yin(y, fmin=65, fmax=420, sr=16000, frame_length=1024, hop_length=320)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=320)[0][:len(f0)]
    f0 = f0[:len(rms)]
    voiced = f0[(rms >= np.percentile(rms, 50)) & (f0 > 66) & (f0 < 415)]
    return round(float(np.median(voiced)), 1) if len(voiced) >= 10 else None


def centroid(vectors, fallback):
    if len(vectors) < 3:
        return fallback
    v = np.array(vectors)
    c = v.mean(0)
    for _ in range(2):
        c = v[(v @ c) >= np.percentile(v @ c, 20)].mean(0)
    return c / np.linalg.norm(c)


def longest_run(flags):
    best = []
    for s in {f["speaker"] for f in flags}:
        run = []
        for f in [f for f in flags if f["speaker"] == s] + [None]:
            if f is not None and f["swap"]:
                run.append(f)
            else:
                best, run = max(best, run, key=len), []
    return best


def voice_change(flags, others, th):
    out = []
    for s in {f["speaker"] for f in flags}:
        here = [f for f in flags if f["speaker"] == s and f["seconds"] >= th["change_min_s"] and not f["swap"]]
        there = [f["own_ref"] for f in others if f["speaker"] == s and f["seconds"] >= th["change_min_s"]]
        if len(here) >= 2 and len(there) >= 3:
            m = float(np.median([f["own_ref"] for f in here]))
            if m < th["drift_reference"] and float(np.median(there)) - m >= th["change_drop"]:
                out += [f for f in here if f["own_ref"] < th["drift_reference"]]
    return out


def judge(plan, checks, embeddings, refs, th) -> dict:
    a, b = plan["order"]
    other = {a: b, b: a}
    f0 = {s: refs[s][1] for s in (a, b)}
    cross = bool(f0[a] and f0[b] and abs(np.log2(f0[a] / f0[b])) > 0.5)
    gender = {s: ("male" if f0[s] < 165 else "female") if f0[s] else None for s in (a, b)}
    cen = {s: centroid([embeddings[k][t["ei"]] for k, q in enumerate(checks) for t in q["turns"] if "ei" in t and t["speaker"] == s], refs[s][0])
           for s in (a, b)}
    chunks, allflags = [], []
    for k, q in enumerate(checks):
        m, fail, suspect, where = q["metrics"], [], [], {}
        rows = q["turns"]
        low = [r["turn"] for r in rows if r["words"] >= 2 and r["found"] < 0.7]
        for name, value in (("missing", m["missing"]), ("added", m["added"])):
            reason = f"{name} words {value:.0%}"
            if value > th[f"{name}_fail"]:
                fail.append(reason)
            elif value > th[f"{name}_suspect"]:
                suspect.append(reason)
            if name == "missing" and value > th["missing_suspect"] and low:
                where[reason] = low
        fail += [x for x, bad in (("opening dropped", m["opening_dropped"]), ("ending dropped", m["ending_dropped"])) if bad]
        for before, row, after in zip(rows, rows[1:], rows[2:]):
            if row["words"] >= 6 and row["found"] == 0 and min(before["found"], after["found"]) >= 0.8:
                reason = f"unaligned turn {row['turn']}"
                fail.append(reason)
                where[reason] = [row["turn"]]
        if len(m["leak"]) >= (4 if plan.get("language") in ("ja", "zh") else 2):
            fail.append("reference text spoken: " + " ".join(m["leak"][:5]))
        if m.get("lead_speech_s", 0) > th["lead_speech_fail"]:
            fail.append(f"unmatched speech before the script: {m['lead_speech_s']:.0f} s")
        timed = m.get("words", th["wpm_min_words"]) >= th["wpm_min_words"]
        if timed and not th["wpm_fail"][0] <= m["wpm"] <= th["wpm_fail"][1]:
            fail.append(f"speaking rate {m['wpm']:.0f} wpm")
        elif timed and not th["wpm_suspect"][0] <= m["wpm"] <= th["wpm_suspect"][1]:
            suspect.append(f"speaking rate {m['wpm']:.0f} wpm")
        if m["tone_runs"]:
            fail.append(f"sustained tone at {m['tone_runs'][0][0]} s")
        if m["longest_silence_s"] > th["silence_suspect"]:
            suspect.append(f"silence {m['longest_silence_s']:.0f} s")
        flags = []
        for t in q["turns"]:
            if "ei" not in t:
                continue
            e, own, rival = embeddings[k][t["ei"]], t["speaker"], other[t["speaker"]]
            oc, xc, orf, xrf = (float(e @ cen[own]), float(e @ cen[rival]), float(e @ refs[own][0]), float(e @ refs[rival][0]))
            g, p = gender[own], t.get("f0")
            wrong_pitch = p is not None and g is not None and (p < th["female_f0_min"] if g == "female" else p > th["male_f0_max"])
            swap = xc > oc + th["swap_margin"] and xrf > orf
            flags.append({"turn": t["turn"], "speaker": own, "seconds": round(t["e"] - t["s"], 1), "own": round(oc, 3), "other": round(xc, 3),
                          "own_ref": round(orf, 3), "other_ref": round(xrf, 3), "f0": p, "swap": swap, "wrong_pitch": wrong_pitch,
                          "drift": oc < th["drift_own"] and orf < th["drift_reference"] and not swap})
        allflags.append(flags)
        run = longest_run(flags)
        sure = len(run) >= 2 and np.median([f["other_ref"] - f["own_ref"] for f in run]) >= th["swap_ref_margin"]
        if sure or len(run) >= (th["swap_run_cross_gender"] if cross else th["swap_run_same_gender"]):
            agree = sum(f["wrong_pitch"] for f in run) >= len(run) / 2
            reason = f"voice swap turns {run[0]['turn']}-{run[-1]['turn']}"
            (fail if agree or sure or not cross else suspect).append(reason)
            where[reason] = [f["turn"] for f in run]
        elif len(run) >= 2:
            reason = f"swap-like turns {run[0]['turn']}-{run[-1]['turn']}"
            suspect.append(reason)
            where[reason] = [f["turn"] for f in run]
        covered = {t for ts in where.values() for t in ts}
        single = [f["turn"] for f in flags if f["turn"] not in covered and f["seconds"] >= th["swap_single_min_s"]
                  and f["other"] - f["own"] >= th["swap_single_margin"] and f["other_ref"] - f["own_ref"] >= th["swap_single_ref_margin"]]
        if single:
            reason = "voice swap turn " + ",".join(map(str, single[:6]))
            fail.append(reason)
            where[reason] = single
        drift = [f for f in flags if f["drift"]]
        hard = [f for f in drift if f["seconds"] >= 2 and (f["own"] < th["drift_hard"] or f["wrong_pitch"])]
        if drift:
            reason = ("voice drift turns " if hard else "possible drift turns ") + ",".join(str(f["turn"]) for f in (hard or drift)[:6])
            (fail if hard else suspect).append(reason)
            where[reason] = [f["turn"] for f in (hard or drift)]
        chunks.append({"k": k, "turns": plan["chunks"][k], "fail": fail, "suspect": suspect, "wpm": m["wpm"], "speaker": flags,
                       "turns_by_reason": where})
    for k, c in enumerate(chunks):
        changed = voice_change(allflags[k], [f for j, fl in enumerate(allflags) if j != k for f in fl], th)
        if changed:
            reason = "voice change turns " + ",".join(str(f["turn"]) for f in changed[:6])
            c["fail"].append(reason)
            c["turns_by_reason"][reason] = [f["turn"] for f in changed]
        c["status"] = "fail" if c["fail"] else "suspect" if c["suspect"] else "pass"
    return {"cross_gender": cross, "chunks": chunks}


def quiet_runs(db):
    """Lengths (20 ms frames) of the quiet runs of an RMS envelope in dB."""
    runs, current = [0], 0
    for quiet in db < max(-50, np.percentile(db, 95) - 45):
        if not quiet and current:
            runs.append(current)
        current = current + 1 if quiet else 0
    return runs + [current]


def rate_seconds(seconds, runs, turns):
    """Seconds for the speaking rate: a chunk with a scripted silent turn ('...' alone) does not count pauses beyond 1 s."""
    if all(tokens(t["text"]) for t in turns):
        return seconds
    return seconds - sum(max(0.0, r * 320 / 16000 - 1.0) for r in runs)


class Whisper:
    def __init__(self, name, device):
        import whisper

        self.model, self.fp16 = whisper.load_model(name, device=device), device == "cuda"

    def words(self, y16, lang):
        r = self.model.transcribe(y16, language=lang, fp16=self.fp16, condition_on_previous_text=False, word_timestamps=True)
        return [[w["word"], round(w["start"], 2), round(w["end"], 2)] for s in r["segments"] for w in s.get("words", [])]


class FasterWhisper:
    def __init__(self, name, device, beam=1):
        from faster_whisper import WhisperModel

        self.beam = beam
        self.model = WhisperModel(name, device=device, compute_type="float16" if device == "cuda" else "int8",
                                  cpu_threads=int(os.environ.get("OMP_NUM_THREADS", "4")))

    def words(self, y16, lang):
        segs, _ = self.model.transcribe(np.ascontiguousarray(y16, dtype=np.float32), language=lang, beam_size=self.beam,
                                        condition_on_previous_text=False, word_timestamps=True)
        return [[w.word, round(w.start, 2), round(w.end, 2)] for s in segs for w in (s.words or [])]


def asr_model(name, device):
    """ASR backend by model name: "fw:<whisper model>" is Whisper on CTranslate2 (faster-whisper, greedy), "fw5:<model>" the same
    with beam 5, anything else is openai-whisper (GPU only in practice: slower than real time on CPU)."""
    prefix, _, rest = name.partition(":")
    if rest and prefix in ("fw", "fw5"):
        return FasterWhisper(rest, device, 5 if prefix == "fw5" else 1)
    return Whisper(name, device)


class Checker:
    def __init__(self, cfg):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        self.cfg, self.torch = cfg["check"], torch
        self.device = os.environ.get("TTS_RETAKE_DEVICE", "cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        self.cache = Path(cfg["job"]["output"]) / ".cache"
        self.asrs = {}
        src = self.cfg["speaker_model"]
        local = os.path.isdir(src)
        save = tempfile.mkdtemp(prefix="ecapa-") if local else str(self.cache / "speaker_model")
        self.encoder = EncoderClassifier.from_hparams(source=src, savedir=save, run_opts={"device": self.device},
                                                      overrides={"pretrained_path": src} if local else {})

    def embed(self, y):
        with self.torch.no_grad():
            x = self.torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))[None].to(self.device)
            e = self.encoder.encode_batch(x).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    def load16k(self, path):
        import librosa
        import soundfile as sf

        y, sr = sf.read(str(path), dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        return y, sr, librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y

    def reference(self, voice):
        st = os.stat(voice)
        name = hashlib.sha1(f"{voice}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
        path = self.cache / "references" / f"{name}.npz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            y = self.load16k(voice)[2]
            np.savez(path, emb=self.embed(y), f0=np.array(f0_of(y) or 0.0))
        z = np.load(path)
        return z["emb"], float(z["f0"]) or None

    def asr_name(self, lang):
        multi = self.cfg["asr_multilingual"]
        return self.cfg["asr"] if lang == "en" else multi if isinstance(multi, str) else multi.get(lang, "fw:large-v3")

    def asr_for(self, lang):
        name = self.asr_name(lang)
        if name not in self.asrs:
            self.asrs[name] = asr_model(name, self.device)
        return self.asrs[name]

    def centroids(self, f, plan):
        """Per speaker: voice centroid over the dialogue's checked turns, and (reference embedding, f0)."""
        refs = {s: self.reference(plan["speakers"][s]["voice"]) for s in plan["order"]}
        have = [k for k in range(len(plan["chunks"])) if f.chunk(k, "check.json").exists() and f.chunk(k, "emb.npy").exists()]
        rows = [(np.load(f.chunk(k, "emb.npy")), read_json(f.chunk(k, "check.json"))["turns"]) for k in have]
        cen = {s: centroid([e[t["ei"]] for e, turns in rows for t in turns if "ei" in t and t["speaker"] == s], refs[s][0]) for s in plan["order"]}
        return cen, refs

    def transcribe(self, f, k, y16, lang):
        name = self.asr_name(lang)
        cached = read_json(f.chunk(k, "words.json"))
        if cached and cached.get("sig") == f.sig(k) and cached.get("asr") == name:
            return cached["words"]
        words = self.asr_for(lang).words(y16, lang)
        write_json(f.chunk(k, "words.json"), {"sig": f.sig(k), "asr": name, "words": words})
        return words

    def check_chunk(self, f, plan, k, trimmed=0.0):
        import librosa
        import soundfile as sf

        from .sustained import runs, sustained_windows

        lo, hi = plan["chunks"][k]
        turns, lang = plan["turns"], plan.get("language", "en")
        y, sr, y16 = self.load16k(f.chunk(k))
        words = merge_clitics(self.transcribe(f, k, y16, lang))
        hyp, times = alignment_words(words, lang)
        ref, owner = [], []
        for i in range(lo, hi):
            line = alignment_words([(turns[i]["text"], None, None)], lang)[0]
            ref += line
            owner += [i] * len(line)
        sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
        found, matched = [None] * len(ref), set()
        for a, b, n in sm.get_matching_blocks():
            for j in range(n):
                found[a + j] = times[b + j]
                matched.add(b + j)
        vocab = {t for turn in turns for t in check_tokens(turn["text"], lang)}
        leak_words = {t for s in plan["order"] for t in check_tokens(plan["speakers"][s]["text"], lang)
                      if len(t) >= 5 or is_cjk(t) or lang == "ko"} - vocab
        leaked = [j for j in range(len(hyp)) if j not in matched and hyp[j] in leak_words]
        blocks = [(a, b) for a, b, n in sm.get_matching_blocks() if n >= 4]
        if leaked and not trimmed and blocks and blocks[0][0] <= 3 and max(leaked) < blocks[0][1]:
            cut = max(0.0, times[blocks[0][1]][0] - 0.25)
            if cut >= 1.0:
                tmp = f.path(f".chunk_{k:03d}.trim.wav")
                sf.write(str(tmp), y[int(cut * sr):], sr)
                os.replace(tmp, f.chunk(k))
                return self.check_chunk(f, plan, k, trimmed=round(cut, 2))
        per = {}
        for i, t in zip(owner, found):
            d = per.setdefault(i, {"n": 0, "found": 0, "s": None, "e": None})
            d["n"] += 1
            if t is not None:
                d["found"] += 1
                d["s"] = t[0] if d["s"] is None else min(d["s"], t[0])
                d["e"] = t[1] if d["e"] is None else max(d["e"], t[1])
        rows, embeddings = [], []
        for i in range(lo, hi):
            d = per.get(i, {"n": 0, "found": 0, "s": None, "e": None})
            row = {"turn": i, "speaker": turns[i]["speaker"], "words": d["n"], "found": round(d["found"] / max(1, d["n"]), 2)}
            if d["s"] is not None:
                row.update(s=round(d["s"], 2), e=round(d["e"], 2))
                segment = y16[int(d["s"] * 16000):int(min(d["e"], d["s"] + 10) * 16000)]
                if d["e"] - d["s"] >= 1.5 and row["found"] >= 0.5 and len(segment) >= 16000:
                    row.update(ei=len(embeddings), f0=f0_of(segment))
                    embeddings.append(self.embed(segment))
            rows.append(row)
        seconds = len(y16) / 16000
        rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=320)[0]
        db = 20 * np.log10(rms + 1e-9)
        start = max(0.0, times[blocks[0][1]][0] - 0.25) if blocks else 0.0
        expected = blocks[0][0] * LANGS[lang][1] * 0.4 if blocks else 0.0
        lead = max(0.0, float((db[:int(start * 50)] > np.percentile(db, 95) - 30).sum() * 0.02) - expected)
        quiet = quiet_runs(db)
        rate_s = rate_seconds(seconds, quiet, turns[lo:hi])
        spoken = [r for r in rows if r["words"] >= 3]
        missing, added = text_rates(" ".join(t["text"] for t in turns[lo:hi]), " ".join(w[0] for w in words), lang)
        metrics = {"seconds": round(seconds, 2), "rate_s": round(rate_s, 2), "words": len(ref), "missing": missing, "added": added,
                   "wpm": round(wpm(sum(len(tokens(t["text"])) for t in turns[lo:hi]), rate_s, lang), 1),
                   "leak": sorted({hyp[j] for j in leaked}), "trimmed_s": trimmed,
                   "tone_runs": [[round(a, 1), round(b, 1)] for a, b in (runs(sustained_windows(y, sr)) if len(y) > 3 * sr else [])],
                   "longest_silence_s": round(max(quiet) * 320 / 16000, 2),
                   "lead_speech_s": round(lead, 2),
                   "opening_dropped": bool(spoken) and all(r["found"] < 0.3 for r in spoken[:2]),
                   "ending_dropped": bool(spoken) and all(r["found"] < 0.3 for r in spoken[-2:])}
        np.save(f.chunk(k, "emb.npy"), np.array(embeddings) if embeddings else np.zeros((0, 192), dtype=np.float32))
        write_json(f.chunk(k, "check.json"), {"sig": f.sig(k), "version": VERSION, "turns_range": [lo, hi], "metrics": metrics, "turns": rows})

    def run(self, folder) -> dict:
        f = Folder(folder)
        turnfix.apply(self, folder, self.centroids)
        plan = f.plan
        n = len(plan["chunks"])
        refs = {s: self.reference(plan["speakers"][s]["voice"]) for s in plan["order"]}
        checked = 0
        for k in range(n):
            q = read_json(f.chunk(k, "check.json"))
            if not (q and q["sig"] == f.sig(k) and q.get("version") == VERSION and q["turns_range"] == plan["chunks"][k]):
                self.check_chunk(f, plan, k)
                checked += 1
        checks = [read_json(f.chunk(k, "check.json")) for k in range(n)]
        verdict = judge(plan, checks, [np.load(f.chunk(k, "emb.npy")) for k in range(n)], refs, self.cfg)
        verdict["sig"] = [f.sig(k) for k in range(n)]
        if self.cfg["assemble"]:
            verdict["audio"] = f.assemble()
        write_json(f.path("verdict.json"), verdict)
        return {"checked": checked, "status": [c["status"] for c in verdict["chunks"]]}
