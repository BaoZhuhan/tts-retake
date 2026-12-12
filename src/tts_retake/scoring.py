"""Per-language scoring units and normalisation for word-error checks, so spelling-only differences between the script and
Whisper's transcript are not counted as errors: Korean by syllable, Japanese on kana readings, Chinese on toneless pinyin,
spoken numbers as digits, fillers dropped, Latin-script brand names matched by spelling similarity."""
from __future__ import annotations

import difflib
import re
import unicodedata

from text_to_num import Token, find_numbers

from .language import TOKEN, is_cjk, tokens

EN_TOKEN = re.compile(r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)|" + TOKEN.pattern)
UNITS = {"milligram": "mg", "milligrams": "mg", "microgram": "mcg", "micrograms": "mcg",
         "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml"}
HANGUL = re.compile(r"[가-힣]|[^가-힣]+")
FILLER = re.compile(r"m+h*m*|h+m+|a+h+|h+a+|ä+h*m*|u+h+m*|u+m+|e+u*h+|o+h+|aj[aá]|嗯|呃|唔")
FILLER_LANG = {"es": re.compile(r"j[aá]+|uf+")}
LETTER_KO = dict(zip("abcdefghijklmnopqrstuvwxyz", "에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 제트".split()))
SYLLABLE_CHAIN = re.compile(r"(?<![\w-])[^\W\d_]{2,4}(?:-[^\W\d_]{1,4}){2,}(?![\w-])")
LATIN = ("en", "fr", "es", "de")


class Word(str, Token):
    def text(self):
        return str(self)


def check_tokens(text, lang):
    """Scoring units: Korean by syllable (its spacing is free, so word scoring counts spacing variants as errors; Bang et al.
    2020, KsponSpeech), other languages by tokens()."""
    return [p for t in tokens(text) for p in HANGUL.findall(t)] if lang == "ko" else tokens(text)


def alignment_words(words, lang):
    """(tokens, (start, end) per token) of [(word, start, end)]: English spoken numbers become one digit token spanning their
    words; Korean Latin letters become their Hangul names; Japanese katakana becomes hiragana without long-vowel marks."""
    out, times = [], []
    for word, start, end in words:
        if lang == "ko":
            word = re.sub(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])", lambda m: LETTER_KO[m.group(0).lower()], word)
        if lang == "ja":
            word = "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in word).replace("ー", "")
        parts = EN_TOKEN.findall(word.casefold().replace("’", "'")) if lang == "en" else check_tokens(word, lang)
        for part in parts:
            if lang == "en":
                part = UNITS.get(part, part).replace(",", "")
                part = "0" + part if part.startswith(".") else part
            out.append(Word(part))
            times.append((start, end))
    if lang == "en":
        for number in reversed(find_numbers(out, "en", threshold=0)):
            a, b = number.start, number.end
            out[a:b] = [number.text]
            times[a:b] = [(times[a][0], times[b - 1][1])]
        out = [w.rstrip("0").rstrip(".") if re.fullmatch(r"[+-]?\d+\.\d+", w) else w for w in out]
    return [str(w) for w in out], times


def is_filler(t, lang):
    return bool(FILLER.fullmatch(t) or (lang in FILLER_LANG and FILLER_LANG[lang].fullmatch(t)))


def normalize(text, lang):
    """Rate tokens of one text: syllable-split words ('Re-tro-pe-ri') joined, fillers dropped, spoken numbers as digits,
    German -e apocope and 's clitics unified, Whisper's split "c 'est" rejoined, Korean 봬/봐, Chinese as toneless pinyin."""
    text = SYLLABLE_CHAIN.sub(lambda m: m.group(0).replace("-", ""), text)
    text = re.sub(r"(\d) \.(\d)", r"\1.\2", text)
    if lang in LATIN:
        text = re.sub(r"(\w) ['’](\w)", r"\1'\2", text)
    text = re.sub(r"(?i)\b(?:okey|okay|o\.k\.)", "ok", text)
    if lang in ("de", "es", "fr"):
        from text_to_num import alpha2digit
        text = alpha2digit(text, lang)
    if lang == "ko":
        text = text.replace("봬", "봐")
    if lang == "zh":
        import cn2an
        text = cn2an.transform(text, "an2cn")
    out = []
    for w in alignment_words([(text, None, None)], lang)[0]:
        for t in ([w[:-2], "es"] if lang == "de" and w.endswith("'s") else [w]):
            if not is_filler(t, lang):
                out.append(t[:-1] if lang == "de" and len(t) > 3 and t.endswith("e") else t)
    if lang == "zh":
        from pypinyin import lazy_pinyin
        out = [lazy_pinyin(t)[0] if is_cjk(t) else t for t in out]
    return out


def join_compounds(words, other):
    """Join adjacent tokens whose concatenation is one token of the other side ('noch mal' / 'nochmal')."""
    out = []
    for w in words:
        if out and out[-1] + w in other and not (out[-1] in other and w in other):
            out[-1] = out[-1] + w
        else:
            out.append(w)
    return out


def kana(text):
    import pykakasi

    return "".join(x["hira"] for x in pykakasi.kakasi().convert("".join(tokens(text)))).replace("ー", "")


def kana_rates(ref_text, hyp_text):
    """Japanese missing/added rates on hiragana readings, so kanji/kana spellings of the same words are not errors (Karita,
    Sproat & Ishikawa 2023)."""
    ref, hyp = kana(ref_text), kana(hyp_text)
    found = sum(n for _, _, n in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks())
    return round(1 - found / max(1, len(ref)), 3), round(1 - found / max(1, len(hyp)), 3)


def text_rates(ref_text, hyp_text, lang):
    """(missing, added) rates of script vs transcript. In en/fr/es/de a replaced run of <= 3 tokens spelt >= 80% alike
    (accents folded, >= 6 letters) counts as matched: Whisper spells brand and drug names phonetically."""
    if lang == "ja":
        return kana_rates(ref_text, hyp_text)
    ref, hyp = normalize(ref_text, lang), normalize(hyp_text, lang)
    if lang in LATIN:
        ref, hyp = join_compounds(ref, set(hyp)), join_compounds(hyp, set(ref))
    found = found_hyp = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if op == "equal":
            found, found_hyp = found + i2 - i1, found_hyp + i2 - i1
        elif op == "replace" and lang in LATIN and i2 - i1 <= 3 and j2 - j1 <= 3:
            a, b = (fold("".join(x)) for x in (ref[i1:i2], hyp[j1:j2]))
            if len(a) >= 6 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8:
                found, found_hyp = found + i2 - i1, found_hyp + j2 - j1
    return round(1 - found / max(1, len(ref)), 3), round(1 - found_hyp / max(1, len(hyp)), 3)


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def merge_clitics(words):
    """Whisper words that start with an apostrophe or hyphen belong to the previous word."""
    out = []
    for w, s, e in words:
        if out and w.lstrip()[:1] in "'’-":
            out[-1] = [out[-1][0] + w, out[-1][1], e]
        else:
            out.append([w, s, e])
    return out
