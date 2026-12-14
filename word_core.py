#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
word_core.py — whole-word, phone-by-phone pronunciation scoring with a
pretrained CTC phoneme recogniser (wav2vec2-XLSR-53, espeak phonemes).

For every position k in the canonical phone sequence U, build hypotheses that
replace u_k by each competitor c in a confusion set C(u_k), or delete it, and
compute the CTC log-likelihood over all alignments:

    LL_k(c) = log P_CTC(U with u_k -> c | X),     LL_0 = log P_CTC(U | X)
    P_k     = exp(LL_0) / (exp(LL_0) + sum_c exp(LL_k(c)))

P_k is the model's confidence that phone k was produced as intended (all other
phones held at their canonical values). The best competitor tells you what you
said instead. Raw P_k is not comparable across phones (the model is much less
sure about /ʏ/ than /iː/ even for natives), so scores are normalised by the
distribution of P_k on native recordings (see calibrate_phones.py).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ============================ PARAMETERS ===================================
MODEL_ID = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
SAMPLE_RATE = 16_000
DELETE = "∅"                       # label of the deletion hypothesis
MAX_BATCH = 192                    # hypotheses per CTC call

# Includes the short TENSE vowels i e o u y ø: the Spanish/Catalan vowel that
# typically replaces German lax ɪ ɛ ɔ ʊ ʏ (heard e.g. as /v i l/ for "will").
VOWEL_COMPETITORS = ["a", "aː", "ɛ", "eː", "e", "ɪ", "iː", "i", "ɔ", "oː", "o",
                     "ʊ", "uː", "u", "œ", "øː", "ø", "ʏ", "yː", "y", "ə", "ɐ", "ɛː",
                     "aɪ", "aʊ", "ɔʏ"]

# Consonant confusions typical for Spanish/Catalan speakers (plus voicing).
CONSONANT_COMPETITORS = {
    "z": ["s", "ts", "ʃ"],          "s": ["z", "ʃ", "ts"],
    "ʃ": ["s", "ç", "tʃ"],          "ç": ["ʃ", "x", "k", "h"],
    "x": ["h", "k", "ç"],           "h": ["x"],
    "v": ["f", "b", "w"],           "f": ["v", "pf"],
    "b": ["p", "v"],                "p": ["b", "pf"],
    "d": ["t"],                     "t": ["d"],
    "ɡ": ["k", "x"],                "g": ["k", "x"],               "k": ["ɡ", "x"],
    "ʁ": ["r", "ɾ", "l"],           "r": ["ʁ", "ɾ", "l"],          "l": ["ʁ", "n"],
    "ts": ["s", "z", "t"],          "pf": ["f", "p"],              "tʃ": ["ʃ", "ts"],
    "ŋ": ["n", "ŋk", "ŋɡ"],         "n": ["ŋ", "m"],               "m": ["n"],
    "j": ["dʒ", "ʝ"],
}

PAIR = {"ɛ": "eː", "eː": "ɛ", "ɪ": "iː", "iː": "ɪ", "ɔ": "oː", "oː": "ɔ",
        "ʊ": "uː", "uː": "ʊ", "œ": "øː", "øː": "œ", "ʏ": "yː", "yː": "ʏ"}

ALIASES = {
    "ʁ": ["ʁ", "r", "ɾ", "ʀ"], "r": ["r", "ʁ", "ɾ"], "ʀ": ["ʀ", "ʁ", "r"],
    "ɡ": ["ɡ", "g"], "g": ["g", "ɡ"], "ɐ": ["ɐ", "ə"],
    "ɔʏ": ["oɪ", "ɔø", "ɔʏ", "ɔɪ", "ɔy"], "ɔɪ": ["oɪ", "ɔø", "ɔɪ", "ɔʏ", "ɔy"],
    "aɪ": ["aɪ", "ai"], "aʊ": ["aʊ", "au"], "ɛː": ["ɛː", "eː"],
    "x": ["x", "ç"], "χ": ["χ", "x"], "ʝ": ["ʝ", "j"],
}

# Spellings / realisations that count as the SAME target sound. The diagnostic on
# native recordings showed the model writes German R as "r", vocalises R after
# vowels (heard as a / nothing), and largely ignores vowel length.
R_CLASS = {"ʁ", "r", "ɾ", "ʀ"}
EQUIV = [R_CLASS, {"ɔʏ", "ɔɪ", "ɔø", "oɪ"}, {"ɛː", "eː"}, {"x", "χ"},
         {"a", "aː"}, {"e", "eː"}, {"i", "iː"}, {"o", "oː"}, {"u", "uː"},
         {"y", "yː"}, {"ø", "øː"}]
# Front rounded vowels (ö/ü): the model cannot reliably tell them apart, even for
# natives, but should tell "front rounded" from unrounded/back vowels. They are
# judged as a family; the split within the family is shown for information only.
FRONT_ROUNDED = {"øː", "ø", "œ", "yː", "y", "ʏ"}

# Spelling used for the target sequence itself (the model's own convention).
CANON_PREF = {"ʁ": "r", "ʀ": "r", "ɾ": "r", "ɔʏ": "oɪ", "ɔɪ": "oɪ", "χ": "x", "ɛː": "eː"}
POSTVOCALIC_R = "R after vowel"          # norms key for vocalised R


def accepted(units: list[str], k: int) -> tuple[set[str], str]:
    """Variants counted as correct at position k, and the key used for norms."""
    u = units[k]
    acc = {u}
    for cls in EQUIV:
        if u in cls:
            acc |= cls
    prev_v = k > 0 and is_vowel(units[k - 1])
    next_v = k + 1 < len(units) and is_vowel(units[k + 1])
    key = u
    if u in FRONT_ROUNDED:
        acc |= FRONT_ROUNDED
    if u in R_CLASS and prev_v and not next_v:
        acc |= {"ɐ", "a", DELETE}
        key = POSTVOCALIC_R
    elif u == "ɐ":
        acc |= {"a"}
        if prev_v:
            acc |= R_CLASS | {DELETE}
            key = POSTVOCALIC_R
    return acc, key


# Vowels the model vocabulary may lack: score the word with the nearest symbol,
# but never judge that phone (it is marked "unreliable").
APPROX = {"ʏ": ["y", "ɪ"], "yː": ["y"], "œ": ["ø", "ɛ"], "øː": ["ø"], "ʊ": ["u"],
          "ɪ": ["i"], "ɔ": ["o"], "ɛ": ["e"], "ɐ": ["ə", "a"]}

# Norm-based rating thresholds (relative score r = P / native median, capped at 1)
MIN_NATIVE_MEDIAN = 0.40   # below this the model can't judge the phone → "unreliable"
MIN_NATIVE_N = 5
GOOD_R, WEAK_R = 0.80, 0.50
# ===========================================================================

_VOWEL_CHARS = set("aeiouyæøœɐɑɒɔəɘɛɜɞɤɨɪʉʊʌʏɯɵɶ")
_REDUCED = {"ə", "ɐ"}
_SKIP = set("ˌ.‿ -|")
_OFFGLIDE_BASES = set("ɪʊʏiuyeoøɛ")
_DIPHTHONGS_UNMARKED = {("a", "ɪ"), ("a", "ʊ"), ("ɔ", "ʏ"), ("ɔ", "ɪ")}
_SPECIAL = {"<pad>", "<s>", "</s>", "<unk>", "|", "[PAD]", "[UNK]"}


def is_vowel(unit: str) -> bool:
    return bool(unit) and unit[0] in _VOWEL_CHARS


# --------------------------------------------------------------------------
# IPA parsing
# --------------------------------------------------------------------------
@dataclass
class _Tok:
    s: str
    primary: bool = False
    long: bool = False
    nonsyl: bool = False
    syllabic: bool = False


def parse_ipa(ipa: str) -> tuple[list[str], int | None]:
    """Wiktionary IPA -> (phone units, index of primary-stressed vowel or None)."""
    s = ipa.strip()
    m = re.search(r"[/\[]([^/\[\]]+)[/\]]", s)       # first transcription if several
    if m:
        s = m.group(1)
    s = unicodedata.normalize("NFC", s).strip("/[]")
    if not s or s.startswith("-") or s.endswith("-") or "…" in s:
        raise ValueError(f"partial IPA transcription: {ipa}")
    s = s.replace(":", "ː").replace("ʔ", "")
    for opt in re.findall(r"\(([^)]*)\)", s):
        if "ː" in opt or any(c in _VOWEL_CHARS and c not in _REDUCED for c in opt):
            raise ValueError(f"optional vowel/length in IPA: {ipa}")
    s = re.sub(r"\([^)]*\)", "", s)

    toks: list[_Tok] = []
    primary_next = tie = False
    for ch in s:
        if ch == "ˈ":
            primary_next = True
        elif ch in _SKIP or ch in "ˑʰ":
            continue
        elif ch == "ː":
            if toks:
                toks[-1].long = True
        elif ch in ("͡", "͜"):
            tie = True
        elif ch == "̯":
            if toks:
                toks[-1].nonsyl = True
        elif ch in ("̩", "̍"):
            if toks:
                toks[-1].syllabic = True
        elif unicodedata.combining(ch):
            continue
        elif tie and toks:
            toks[-1].s += ch
            tie = False
        else:
            toks.append(_Tok(ch, primary=primary_next))
            primary_next = False

    merged: list[_Tok] = []
    for t in toks:
        prev = merged[-1] if merged else None
        if (prev is not None and is_vowel(prev.s) and is_vowel(t.s) and not prev.long
                and ((t.nonsyl and t.s in _OFFGLIDE_BASES)
                     or (prev.s, t.s) in _DIPHTHONGS_UNMARKED)):
            prev.s += t.s
            continue
        merged.append(t)

    units, full, prim = [], [], None
    for t in merged:
        if t.syllabic and not is_vowel(t.s):
            units.append("ə"); full.append(False)
        if t.primary and prim is None:
            prim = len(units)
        units.append(t.s + ("ː" if t.long else ""))
        full.append(is_vowel(t.s) and t.s not in _REDUCED and not t.nonsyl)
    if not any(is_vowel(u) for u in units):
        raise ValueError(f"no vowel in {ipa}")
    fidx = [k for k, f in enumerate(full) if f]
    stressed = None
    if prim is not None:
        after = [k for k in fidx if k >= prim]
        stressed = after[0] if after else None
    elif len(fidx) == 1:
        stressed = fidx[0]
    return units, stressed


# --------------------------------------------------------------------------
# Vocabulary mapping
# --------------------------------------------------------------------------
class PhoneMapper:
    def __init__(self, vocab: dict[str, int]):
        self.vocab = {k: v for k, v in vocab.items() if k not in _SPECIAL}
        self._keys = sorted(self.vocab, key=len, reverse=True)
        self.approx: set[str] = set()        # units only expressible approximately

    def _greedy(self, s: str):
        out, i = [], 0
        while i < len(s):
            for k in self._keys:
                if s.startswith(k, i):
                    out.append(k); i += len(k); break
            else:
                return None
        return out

    def unit_tokens(self, unit: str) -> list[str] | None:
        cands = [unit] + ALIASES.get(unit, [])
        if unit.endswith("ː") and not is_vowel(unit):        # long consonant
            cands.append(unit[:-1])
        for c in cands:
            if c in self.vocab:
                return [c]
        for c in cands:
            g = self._greedy(c)
            if g is not None:
                return g
        return None

    def canonical_tokens(self, unit: str) -> list[str] | None:
        """Tokens for a phone of the target word; falls back to APPROX and
        records the unit as approximated."""
        pref = CANON_PREF.get(unit)
        if pref is not None:
            t = self.unit_tokens(pref)
            if t is not None:
                return t
        t = self.unit_tokens(unit)
        if t is not None:
            return t
        for c in APPROX.get(unit, []):
            t = self.unit_tokens(c)
            if t is not None:
                self.approx.add(unit)
                return t
        return None

    def ids(self, toks: list[str]) -> list[int]:
        return [self.vocab[t] for t in toks]


def competitors(unit: str) -> list[str]:
    if is_vowel(unit):
        first = [PAIR[unit]] if unit in PAIR else []
        return first + [v for v in VOWEL_COMPETITORS if v != unit and v not in first]
    return list(CONSONANT_COMPETITORS.get(unit, []))


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def ctc_loglik(log_probs, seqs: list[list[int]], blank: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    T = log_probs.shape[0]
    out = []
    for a in range(0, len(seqs), MAX_BATCH):
        chunk = seqs[a:a + MAX_BATCH]
        n = len(chunk)
        lp = log_probs.unsqueeze(1).expand(T, n, -1)
        tg = torch.tensor([t for s in chunk for t in s], dtype=torch.long)
        tl = torch.tensor([len(s) for s in chunk], dtype=torch.long)
        il = torch.full((n,), T, dtype=torch.long)
        nll = F.ctc_loss(lp, tg, il, tl, blank=blank, reduction="none", zero_infinity=False)
        out.append((-nll).double().numpy())
    return np.concatenate(out)


@dataclass
class PhoneScore:
    pos: int
    phone: str
    p: float                                 # P(intended phone)
    alts: list[tuple[str, float]]            # competitors, best first
    r: float | None = None                   # normalised score (filled by rate())
    status: str = ""                         # good / weak / error / unreliable
    approx: bool = False                     # phone missing from model vocabulary
    key: str = ""                            # norms key (phone, or context class)
    detail: list = field(default_factory=list)   # split among accepted variants (info only)

    def __post_init__(self):
        if not self.key:
            self.key = self.phone

    @property
    def best_alt(self):
        return self.alts[0] if self.alts else (None, 0.0)


@dataclass
class WordScore:
    word: str
    units: list[str]
    phones: list[PhoneScore]
    decoded: str
    score: float | None = None               # 0..100, from rate()
    extra: dict = field(default_factory=dict)


class Scorer:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device).eval()
        vocab = json.loads(Path(hf_hub_download(model_id, "vocab.json")).read_text(encoding="utf-8"))
        if vocab and isinstance(next(iter(vocab.values())), dict):
            flat = {}
            for d in vocab.values():
                flat.update(d)
            vocab = flat
        self.id2tok = {v: k for k, v in vocab.items()}
        self.mapper = PhoneMapper(vocab)
        self.blank = self.model.config.pad_token_id

    def log_probs(self, audio: np.ndarray):
        torch = self.torch
        x = self.fe(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
        with torch.inference_mode():
            logits = self.model(x.to(self.device)).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).cpu()

    def decode(self, log_probs) -> str:
        out, prev = [], None
        for i in log_probs.argmax(-1).tolist():
            if i != prev and i != self.blank:
                tok = self.id2tok.get(i, "?")
                if tok not in _SPECIAL:
                    out.append(tok)
            prev = i
        return " ".join(out)

    def score_word(self, audio, word: str, units: list[str], log_probs=None) -> WordScore:
        lp = self.log_probs(audio) if log_probs is None else log_probs
        canon = []
        for u in units:
            t = self.mapper.canonical_tokens(u)
            if t is None:
                raise KeyError(f"phone '{u}' not expressible in the model vocabulary")
            canon.append(t)

        def flat(parts):
            return [tok for p in parts for tok in p]

        hyps = [self.mapper.ids(flat(canon))]
        owners = [None]
        acc_keys = [accepted(units, k) for k in range(len(units))]
        for k, u in enumerate(units):
            acc, _ = acc_keys[k]
            seen = {tuple(canon[k])}
            cands = list(dict.fromkeys(competitors(u) + sorted(acc - {u, DELETE})
                                       + [DELETE]))
            for c in cands:
                toks = [] if c == DELETE else self.mapper.unit_tokens(c)
                if toks is None or tuple(toks) in seen:
                    continue
                seen.add(tuple(toks))
                seq = flat(canon[:k]) + toks + flat(canon[k + 1:])
                if not seq:
                    continue
                hyps.append(self.mapper.ids(seq))
                owners.append((k, c))
        ll = ctc_loglik(lp, hyps, self.blank)
        ll = np.where(np.isfinite(ll), ll, -1e9)

        phones = []
        for k, u in enumerate(units):
            acc, key = acc_keys[k]
            idx = [j for j, o in enumerate(owners) if o is not None and o[0] == k]
            vals = np.array([ll[0]] + [ll[j] for j in idx])
            post = np.exp(vals - vals.max()); post /= post.sum()
            p_ok = float(post[0]) + sum(float(post[m + 1]) for m, j in enumerate(idx)
                                        if owners[j][1] in acc)
            alts = sorted(((owners[j][1], float(post[m + 1])) for m, j in enumerate(idx)
                           if owners[j][1] not in acc), key=lambda a: -a[1])
            detail = []
            if u in FRONT_ROUNDED:
                detail = sorted([(u, float(post[0]))] +
                                [(owners[j][1], float(post[m + 1])) for m, j in enumerate(idx)
                                 if owners[j][1] in acc and owners[j][1] != DELETE],
                                key=lambda a: -a[1])
            approx = u in self.mapper.approx and u not in FRONT_ROUNDED
            phones.append(PhoneScore(k, u, p_ok, alts, approx=approx, key=key,
                                     detail=detail))
        return WordScore(word, list(units), phones, self.decode(lp))


# --------------------------------------------------------------------------
# Normalisation by native recordings
# --------------------------------------------------------------------------
def load_norms(path: str | Path) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rate(ws: WordScore, norms: dict | None) -> WordScore:
    """Fill r/status per phone and the 0..100 word score."""
    rs = []
    for ph in ws.phones:
        nm = (norms or {}).get(ph.key)
        if ph.approx or (nm or {}).get("approx"):
            ph.r, ph.status = None, "unreliable"
            continue
        if norms is not None and (nm is None or nm["n"] < MIN_NATIVE_N
                                  or nm["median"] < MIN_NATIVE_MEDIAN):
            ph.r, ph.status = None, "unreliable"
            continue
        med = nm["median"] if nm else 1.0
        ph.r = min(1.0, ph.p / max(med, 1e-6))
        ph.status = "good" if ph.r >= GOOD_R else ("weak" if ph.r >= WEAK_R else "error")
        rs.append(ph.r)
    ws.score = 100 * float(np.mean(rs)) if rs else None
    return ws


# --------------------------------------------------------------------------
# Audio helpers
# --------------------------------------------------------------------------
def load_audio(path: str | Path) -> np.ndarray:
    from scipy.signal import resample_poly
    try:
        import soundfile as sf
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:
        from pydub import AudioSegment                    # mp3 fallback (needs ffmpeg)
        seg = AudioSegment.from_file(str(path)).set_channels(1)
        sr = seg.frame_rate
        x = np.array(seg.get_array_of_samples(), dtype=np.float32) / (1 << (8 * seg.sample_width - 1))
    if sr != SAMPLE_RATE:
        g = math.gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return x


def trim_silence(x: np.ndarray, frame_ms=20, rel_db=-35, pad_ms=120) -> np.ndarray:
    n = int(SAMPLE_RATE * frame_ms / 1000)
    if len(x) < 2 * n:
        return x
    fr = x[: len(x) // n * n].reshape(-1, n)
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    on = np.where(20 * np.log10(rms / rms.max()) > rel_db)[0]
    if on.size == 0:
        return x
    pad = int(pad_ms / frame_ms)
    return x[max(on[0] - pad, 0) * n: min(on[-1] + pad + 1, len(fr)) * n]
