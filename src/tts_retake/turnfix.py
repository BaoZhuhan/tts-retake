"""Turn repair: when a chunk's problems sit in a few turns, only those turns are synthesized again, each with its neighbours as
context and in several draws. Every draw is transcribed and embedded, gated (words found, extra words, voice, speaking rate,
pauses, quiet cut points) and the best one is spliced into the chunk between quiet points, level-matched. The old chunk is
held, so the spliced chunk is checked like any retake and kept only if it is better (scheduler.better)."""
from __future__ import annotations

import difflib
import functools
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from .dialogue import Folder, key, read_json, write_json
from .language import silent, tokens

HOP = 0.02
SENT = re.compile(r"(?<=[.!?。！？…])\s*")
VOICE = ("voice", "swap", "drift")


def targets(c, rp) -> list[int]:
    """Turns behind every fail/suspect reason of a verdict chunk; [] when a reason is not tied to turns or there are too many."""
    where = c.get("turns_by_reason", {})
    reasons = c["fail"] + c["suspect"]
    if not reasons or any(r not in where for r in reasons):
        return []
    turns = sorted({t for r in reasons for t in where[r]})
    return turns if len(turns) <= rp["turn_max"] else []


def trim(text, keep_end, limit=20):
    """Context turn text: whole sentences from the end (turn before) or the start (turn after), up to about limit tokens."""
    parts = [x for x in SENT.split(text) if x.strip()]
    out = []
    for x in (reversed(parts) if keep_end else parts):
        if out and sum(len(tokens(y)) for y in out) + len(tokens(x)) > limit:
            break
        out.append(x)
    return " ".join(reversed(out) if keep_end else out)


def context(turns, t, voice=False):
    """[a, b): one turn before the target (two if that one is short) and one after. A voice problem, or a silent turn among
    the two before, starts the context at the target: after a silent turn ('...') MOSS-TTSD keeps the silent speaker's voice
    for the next turn (24% of single-turn voice swaps in a seven-language run; usable draws rose from 0-1 to 7-18 of 20)."""
    if voice or any(silent(x["text"]) for x in turns[max(0, t - 2):t]):
        return t, min(len(turns), t + 2)
    a = max(0, t - 1)
    if a > 0 and len(tokens(turns[a]["text"])) < 4:
        a -= 1
    return a, min(len(turns), t + 2)


def kana_text(text):
    """Japanese synthesis text with every kanji word as its hiragana reading (MOSS-TTSD misreads medical kanji: 子宮 as
    こみや); needs fugashi with unidic-lite, else the text is kept."""
    try:
        import fugashi
    except ImportError:
        return text
    out = []
    for w in fugashi.Tagger()(text):
        k = w.feature.kana
        if re.search(r"[一-鿿々]", w.surface) and k and k != "*":
            out.append("".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in k))
        else:
            out.append(w.surface)
    return "".join(out)


AR_LATIN = dict(zip("abcdefghijklmnopqrstuvwxyz", "إيه بي سي دي إي إف جي إتش آي جيه كيه إل إم إن أو بي كيو آر إس تي يو في دبليو إكس واي زد".split()))


def ar_respell(text):
    """Number words MOSS-TTSD misreads in their usual spelling: the silent alif of مائة (hundred) is read aloud, and
    أربع (four, forty) comes out right only with its vowels written."""
    text = re.sub(r"مائ(?=[ةت])", "مئ", text)
    return re.sub(r"أربع(?!ا)", "أَرْبَع", text)  # not الأربعاء, Wednesday


def ar_speech(text):
    """Arabic synthesis variant: no diacritics or tatweel, numbers and Latin abbreviations written out (MOSS-TTSD garbles
    digits such as 433); needs num2words, else numbers are kept."""
    text = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", text)
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789."))
    text = re.sub(r"(?i)\ba1c\b", "إيه ون سي", text)
    text = re.sub(r"(?<!\d)911(?!\d)", " تسعة واحد واحد ", text)
    try:
        from num2words import num2words

        def say(m):
            whole, _, frac = m.group(0).partition(".")
            rest = frac.lstrip("0")  # zeros after the point are said one by one: 1.02 is not 1.2
            tail = ["صفر"] * (len(frac) - len(rest)) + ([num2words(int(rest), lang="ar")] if rest else [])
            return f" {num2words(int(whole), lang='ar')}" + (f" فاصلة {' '.join(tail)}" if frac else "") + " "
        text = re.sub(r"\d+(?:\.\d+)?", say, text).replace(" و ", " و")
        text = re.sub(r"(?<!\S)(و?ال)\s+(?=\S)", r"\1", text)  # the article left before a number joins its first word
    except ImportError:
        pass
    return ar_respell(re.sub(r"[A-Za-z]{2,5}(?![A-Za-z])", lambda m: " ".join(AR_LATIN[c] for c in m.group(0).lower()), text))


def jobs_dir(f, name=None) -> Path:
    return f.path("turnfix") / name if name else f.path("turnfix")


def start(f, plan, c, state, rp) -> bool:
    """Write the draw folders for a chunk's problem turns, once per chunk up to repair.turn_rounds."""
    name = key(plan["chunks"][c["k"]])
    done = state.setdefault("turnfix", {})
    turns = targets(c, rp)
    if not turns or not rp["turn_draws"] or done.get(name, 0) >= rp["turn_rounds"] or jobs_dir(f, name).exists():
        return False
    done[name] = done.get(name, 0) + 1
    voice = any(w in r for r in c["fail"] + c["suspect"] for w in VOICE)
    for t in turns:
        a, b = context(plan["turns"], t, voice)
        target = dict(plan["turns"][t], text=kana_text(plan["turns"][t]["text"]) if plan["language"] == "ja" else plan["turns"][t]["text"])
        ctx = [dict(x, text=trim(x["text"], i < t - a)) if i != t - a else target for i, x in enumerate(plan["turns"][a:b])]
        sub = {k: plan[k] for k in ("id", "language", "speakers", "order") if k in plan}
        sub.update(turns=ctx, pauses=plan["pauses"][a:b], chunks=[[0, b - a]])
        alt = sub
        if plan["language"] == "ar":
            sub, alt = (dict(sub, turns=[dict(x, text=say(x["text"])) for x in ctx]) for say in (ar_respell, ar_speech))
        for j in range(rp["turn_draws"]):
            d = jobs_dir(f, name) / f"t{t}" / f"d{j}"
            d.mkdir(parents=True, exist_ok=True)
            write_json(d / "plan.json", alt if j % 2 else sub)
        write_json(jobs_dir(f, name) / f"t{t}" / "job.json", {"turn": t, "ctx": [a, b], "voice": voice})
    return True


def draws(folder) -> list[Path]:
    return sorted(Path(folder).glob("turnfix/*/t*/d*"))


def pending(folder) -> list[str]:
    """Draw folders still to synthesize."""
    return [str(d) for d in draws(folder) if not (d / "chunk_000.wav").exists()]


def ready(folder) -> list[Path]:
    """Turn-fix jobs whose draws are all synthesized and not yet spliced."""
    root = Path(folder) / "turnfix"
    return [j for j in sorted(root.iterdir()) if not (j / "result.json").exists()
            and all((d / "chunk_000.wav").exists() for d in j.glob("t*/d*"))] if root.exists() else []


def settled(f, name) -> bool:
    return (jobs_dir(f, name) / "result.json").exists()


def clear(f, names=None) -> None:
    root = jobs_dir(f)
    for j in (root.iterdir() if root.exists() else []):
        if names is None or j.name in names:
            shutil.rmtree(j, ignore_errors=True)


def frames_db(y, sr):
    """dB of 40 ms windows every 20 ms."""
    h = int(sr * HOP)
    n = len(y) // h
    p = (y[:n * h].reshape(n, h) ** 2).mean(1)
    p = (p + np.concatenate([p[1:], p[-1:]])) / 2 if n else p
    return 10 * np.log10(p + 1e-12)


def quiet_spans(q, min_s):
    out, s = [], None
    for i, v in enumerate(np.append(q, False)):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if (i - s) * HOP >= min_s:
                out.append((s * HOP, i * HOP))
            s = None
    return out


def cut_between(y, sr, a, b):
    """(cut time, quiet) in [a, b]: middle of the longest quiet run, else the quietest frame. Whisper's word edges are off by
    0.2-0.5 s, so cuts follow the signal, never the transcript times alone."""
    if b <= a:
        return (a + b) / 2, False
    db = frames_db(y, sr)
    floor = max(-50, np.percentile(db, 95) - 45)
    seg = db[int(a / HOP):max(int(a / HOP) + 1, int(b / HOP))]
    if not len(seg):
        return (a + b) / 2, False
    runs = quiet_spans(seg < floor, 0.06)
    if runs:
        s, e = max(runs, key=lambda r: r[1] - r[0])
        return a + (s + e) / 2, True
    return a + int(np.argmin(seg)) * HOP + HOP / 2, bool(seg.min() < np.percentile(db, 95) - 30)


def turn_cut(y, sr, a, b):
    """cut_between for the edge of a turn, a and b being word times. Whisper often butts one word against the next, leaving
    no room: the pause is then searched 0.3 s either side, and only a real one (0.1 s of quiet) counts."""
    t, quiet = cut_between(y, sr, a, b)
    if quiet or b - a >= 0.4:
        return t, quiet
    db = frames_db(y, sr)
    lo = max(0.0, (a + b) / 2 - 0.3)
    seg = db[int(lo / HOP):int(((a + b) / 2 + 0.3) / HOP)]
    runs = quiet_spans(seg < max(-50, np.percentile(db, 95) - 45), 0.1)
    if not runs:
        return t, False
    s, e = max(runs, key=lambda r: r[1] - r[0])
    return lo + (s + e) / 2, True


def level(y, sr):
    return float(np.percentile(frames_db(y, sr), 75))


def speaker_stats(f, plan, verdict, spk):
    """Median seconds per scoring unit and 75th-percentile level of this speaker's well-aligned turns over the whole dialogue,
    leaving out every turn behind a problem (a chunk's own level is off when its turns carry the wrong voice)."""
    import soundfile as sf

    from .scoring import check_tokens

    flagged = {t for c in verdict.get("chunks", []) for ts in c.get("turns_by_reason", {}).values() for t in ts}
    spu, lev = [], []
    for k in range(len(plan["chunks"])):
        q = read_json(f.chunk(k, "check.json"))
        rows = [r for r in (q or {}).get("turns", []) if r["speaker"] == spk and "s" in r and r["found"] >= 0.8 and r["words"] >= 5
                and r["turn"] not in flagged]
        if not rows or not f.chunk(k).exists():
            continue
        y, sr = sf.read(str(f.chunk(k)), dtype="float32")
        for r in rows:
            spu.append((r["e"] - r["s"]) / max(1, len(check_tokens(plan["turns"][r["turn"]]["text"], plan["language"]))))
            lev.append(level(y[int(r["s"] * sr):int(r["e"] * sr)], sr))
    return (float(np.median(spu)) if spu else None), (float(np.median(lev)) if lev else None)


def locate(words, dplan, rel, lang):
    """Span of the target turn in a draw: between the last word of the context turn before it and the first word of the one
    after it (aligned on the whole draw; 0.4 s beyond the target's own words when that neighbour is not heard), scored on the
    words inside -> (s, e, found, added, lo, hi) or None."""
    from .scoring import alignment_words, text_rates

    hyp, times = alignment_words(words, lang)
    ref, owner = [], []
    for i, x in enumerate(dplan["turns"]):
        line = alignment_words([(x["text"], None, None)], lang)[0]
        ref += line
        owner += [i] * len(line)
    hits = {}
    for a, b, n in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks():
        for j in range(n):
            hits.setdefault(owner[a + j], []).append(times[b + j])
    own = hits.get(rel, [])
    lo = max(e for _, e in hits[rel - 1]) if hits.get(rel - 1) else min(s for s, _ in own) - 0.4 if rel > 0 and own else 0.0
    last = rel + 1 >= len(dplan["turns"])
    hi = min(s for s, _ in hits[rel + 1]) if hits.get(rel + 1) else max(e for _, e in own) + 0.4 if not last and own else None
    lo = max(0.0, lo)
    span = [(w, s, e) for w, s, e in words if s >= lo - 0.05 and (hi is None or e <= hi + 0.05)]
    if not span:
        return None
    miss, add = text_rates(dplan["turns"][rel]["text"], " ".join(w for w, _, _ in span), lang)
    return span[0][1], span[-1][2], round(1 - miss, 2), add, lo, hi


def score(checker, f, plan, k, t, job, cen, refs, stats):
    """Best gated draw for turn t -> (draw report list, best or None); best = (piece audio, sr, info)."""
    import soundfile as sf

    from .scoring import check_tokens, merge_clitics, text_rates

    lang, spk = plan["language"], plan["turns"][t]["speaker"]
    rival = next(s for s in plan["order"] if s != spk)
    a, _ = job["ctx"]
    rel = t - a
    units = max(1, len(check_tokens(plan["turns"][t]["text"], lang)))
    sro = sf.info(str(f.chunk(k))).samplerate
    spu, lev = stats(spk)
    strict = job["voice"]
    report, best = [], None
    for d in sorted(jobs_dir(f, key(plan["chunks"][k])).glob(f"{job.get('dir', f't{t}')}/d*")):
        dplan = read_json(d / "plan.json")
        y, sr, y16 = checker.load16k(d / "chunk_000.wav")
        words = merge_clitics(checker.asr_for(lang).words(y16, lang))
        hit = locate(words, dplan, rel, lang)
        if hit is None:
            report.append({"d": d.name, "ok": False, "why": ["target not found"]})
            continue
        s, e, found, add, lo, hi = hit
        span = " ".join(w for w, a2, b2 in words if a2 >= lo - 0.05 and (hi is None or b2 <= hi + 0.05))
        heard = [span]
        short = Counter(job.get("must", [])) - Counter(checker.numbers(span)) if job.get("must") else None
        second = getattr(checker, "second", None)  # optional second recogniser, asked only when the first one objects
        if second and (short or found < 0.85 or add * units > max(2, 0.15 * units)):
            heard.append(second(y16[int(lo * 16000):int((hi if hi is not None else len(y16) / 16000) * 16000)], lang))
            miss2, add2 = text_rates(plan["turns"][t]["text"], heard[1], lang)
            found, add = max(found, round(1 - miss2, 2)), min(add, add2)
        bad = []
        if found < (0.9 if lang == "ja" else 0.85):
            bad.append(f"found {found}")
        if add * units > max(2, 0.15 * units):
            bad.append(f"extra {add}")
        seg = y16[int(s * 16000):int(min(e, s + 10) * 16000)]
        own = other = None
        if len(seg) >= 8000:
            emb = checker.embed(seg)
            own, other = round(float(emb @ cen[spk]), 3), round(float(emb @ cen[rival]), 3)
            if own < (0.55 if strict else 0.45) or other > own - (0.1 if strict else 0.05):
                bad.append(f"voice own {own} other {other}")
        elif strict:
            bad.append("too short to check the voice")
        said = max(units, len(re.findall(r"\w+", ar_speech(plan["turns"][t]["text"])))) if lang == "ar" else units  # digits are several words
        rr = (e - s) / (said * spu) if spu else 1.0
        lo_r, hi_r = (0.6, 1.7) if units >= 6 else (0.4, 2.5)
        if not lo_r <= rr <= hi_r:
            bad.append(f"rate {rr:.2f}")
        # every number has to be heard by at least one of the recognisers (checker.numbers)
        said_by = [Counter(checker.numbers(x)) for x in heard] if job.get("must") else []
        if job.get("must") and Counter(job["must"]) - functools.reduce(Counter.__or__, said_by):
            bad.append("numbers")
        floor = max(-50, np.percentile(frames_db(y, sr), 95) - 45)
        gap = max([b2 - a2 for a2, b2 in quiet_spans(frames_db(y[int(s * sr):int(e * sr)], sr) < floor, 0.0)] + [0.0])
        if gap > 1.2:
            bad.append(f"silence {gap:.1f} s")
        n_in, q1 = turn_cut(y, sr, lo, s) if rel > 0 and s > 0.05 else (0.0, True)  # nothing before a turn that opens the clip
        n_out, q2 = turn_cut(y, sr, e, hi if hi is not None else len(y) / sr)
        if not q2 and hi is None and len(y) / sr - e < 1.0:
            n_out, q2 = len(y) / sr, True  # the last turn of a draw may end where the clip ends
        if not (q1 and q2):
            bad.append("no quiet point to cut at")
        report.append({"d": d.name, "ok": not bad, "why": bad, "found": found, "own": own, "other": other, "rate": round(rr, 2)})
        rank = (-found, -(own or 0), abs(np.log(max(rr, 1e-3))))
        if not bad and (best is None or rank < best[0]):
            piece = y[int(n_in * sr):int(n_out * sr)]
            if sr != sro:
                import librosa
                piece = librosa.resample(piece, orig_sr=sr, target_sr=sro)
            gain = float(np.clip(10 ** ((lev - level(y[int(s * sr):int(e * sr)], sr)) / 20), 0.1, 4.0)) if lev is not None else 1.0
            best = (rank, piece * gain, {"draw": d.name, "gain_db": round(20 * np.log10(gain), 1)})
    return report, best


def old_span(f, plan, k, t, y, sr):
    """(cut in, cut out) around turn t in the chunk, between its aligned neighbours; an unaligned turn takes the words heard
    between them."""
    lo, hi = plan["chunks"][k]
    rows = {r["turn"]: r for r in read_json(f.chunk(k, "check.json"))["turns"]}
    end = len(y) / sr
    pe = max((r["e"] for r in rows.values() if r["turn"] < t and "e" in r), default=0.0)
    ns = min((r["s"] for r in rows.values() if r["turn"] > t and "s" in r), default=end)
    s, e = rows[t].get("s"), rows[t].get("e")
    heard = [w for w in read_json(f.chunk(k, "words.json"), {}).get("words", []) if w[1] >= pe - 0.02 and w[2] <= ns + 0.02]
    if s is None:
        s, e = (heard[0][1], heard[-1][2]) if heard else ((pe + ns) / 2, (pe + ns) / 2)
    elif heard and all(rows[u]["found"] >= (0.6 if rows[t]["found"] < 0.8 else 0.8) for u in (t - 1, t + 1) if u in rows):
        # neighbours aligned (partly is enough when this turn itself is poorly aligned): all speech between them is this
        # turn, also words the alignment missed, which would otherwise stay behind and be heard twice
        s, e = min(s, heard[0][1]), max(e, heard[-1][2])
    o_in = cut_between(y, sr, pe, s)[0] if t > lo else 0.0
    o_out = cut_between(y, sr, e, ns)[0] if t + 1 < hi else end
    return o_in, o_out


def splice(y, sr, items):
    """Replace [(cut in, cut out, piece)] in y, last first so earlier times stay valid; 20 ms fades, digital silence trimmed."""
    fade = int(0.02 * sr)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    done, last = [], None
    for o_in, o_out, piece in sorted(items, key=lambda x: -x[0]):
        if last is not None and o_out > last:
            continue
        nz = np.flatnonzero(np.abs(piece) > 1e-6)
        piece = piece[nz[0]:nz[-1] + 1].astype(np.float32) if len(nz) else piece.astype(np.float32)
        if len(piece) > 2 * fade:
            piece[:fade] *= ramp
            piece[-fade:] *= ramp[::-1]
        y = np.concatenate([y[:int(o_in * sr)], piece, y[int(o_out * sr):]])
        done.append(o_in)
        last = o_in
    return y, len(done)


def apply(checker, folder, cen_of) -> None:
    """Score the draws of every ready job, splice the best gated draw of each turn into its chunk and hold the old chunk in
    previous/<chunk> for scheduler.better; a job with no usable draw only gets its result.json."""
    import soundfile as sf

    f = Folder(folder)
    plan = f.plan
    names = [key(c) for c in plan["chunks"]]
    verdict = read_json(f.path("verdict.json"), {})
    for jdir in ready(folder):
        if jdir.name not in names:
            shutil.rmtree(jdir, ignore_errors=True)
            continue
        k = names.index(jdir.name)
        cen, refs = cen_of(f, plan)
        stats = functools.lru_cache(None)(lambda spk: speaker_stats(f, plan, verdict, spk))
        y, sr = sf.read(str(f.chunk(k)), dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        items, result = [], {"turns": {}}
        for tdir in sorted(jdir.glob("t*")):
            job = dict(read_json(tdir / "job.json"), dir=tdir.name)
            report, best = score(checker, f, plan, k, job["turn"], job, cen, refs, stats)
            result["turns"][job["turn"]] = {"draws": report, **(best[2] if best else {})}
            if best:
                items.append((*old_span(f, plan, k, job["turn"], y, sr), best[1]))
        y2, n = splice(y, sr, items)
        result["spliced"] = n
        if n:
            held = f.path("previous") / jdir.name
            old = next((c for c in verdict.get("chunks", []) if c["turns"] == plan["chunks"][k]), None)
            f.drop(k, keep=held)
            if old:
                write_json(held / "verdict_chunk.json", old)
            tmp = f.path(f".chunk_{k:03d}.fix.wav")
            sf.write(str(tmp), y2, sr)
            tmp.replace(f.chunk(k))
        write_json(jdir / "result.json", result)
        print(f"turnfix {f.dir.name} chunk {k}: {n} of {len(result['turns'])} turns spliced "
              + json.dumps({t: r.get("draw") for t, r in result["turns"].items()}), flush=True)
