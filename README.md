# 🗣️ German Word Pronunciation — phone-by-phone feedback

Say frequent German words and get a word score plus feedback on each sound:
which sounds were native-like, which were weak, and what the model heard
instead (e.g. *ç → ʃ*, *z → s*, *final t dropped*).

It uses a pretrained phoneme recogniser (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`),
scores **every** phone of the word, and judges each phone against how native
speakers score on that phone.

---

![Example: first take of "lässt" heard with a tense /eː/, corrected on the retry](docs/example_lasst.png)

*First take: the model heard my /ɛ/ in "lässt" partly as /eː/ (the typical Spanish in-between /e/).
Retry with a more open vowel: 100/100, same as the native speakers.*

## Quick start (cloned repo)

Needs Python 3.10+ and a microphone. Everything runs locally on CPU; the phoneme
model (~1.3 GB) downloads automatically on the first run.

```bash
git clone https://github.com/Cadhor/german-pronunciation-scorer.git
cd german-pronunciation-scorer
python -m venv .venv
# Windows:  .venv\Scripts\Activate.ps1      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python score_words.py --n 10 --top 150 --user yourname
```

Optional: `python harvest_common.py --from-pool` downloads the native recordings
(for the **n** key and native playback) from Wikimedia Commons, ~30 min at a polite rate.
Scoring works without them.

Troubleshooting: *"PyTorch >= 2.6 is required"* → the venv is not active or torch is old
(`pip install -U torch`). *"Very quiet take"* → pick your microphone with
`--list-devices` and `--input-device N`. On Linux, `sounddevice` needs PortAudio
(`sudo apt install libportaudio2`).

Attribution: IPA from Wiktionary via [kaikki.org](https://kaikki.org/) and native recordings from
Wikimedia Commons (CC BY-SA; per-file credits on each file's Commons page, linked in
`data/pool_common.json`). Model: `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (Apache 2.0).

## Setup from scratch (rebuild the word list)

Only needed to change the word list. Requires the kaikki.org German dump
(https://kaikki.org/dictionary/German/, ~1 GB `.jsonl`).

```bash
pip install -r requirements.txt
python harvest_common.py --source path/to/kaikki.org-dictionary-German.jsonl   # top-500 words + native audio (~15–25 min, resumable)
python calibrate_phones.py      # scores all native recordings (~10–20 min on CPU)
```

By default `harvest_common.py` looks for the dump in `../PronunciationGame/data/00_FullDictionary/`.
It downloads up to 3 recordings (speakers) per word from Wikimedia Commons, with
a 1.5 s pause between downloads. If it is interrupted, run it again: files
already downloaded are skipped.

## Practice

```powershell
python score_words.py --n 15 --user yourname               # random words from the pool
python score_words.py --n 15 --top 150 --user yourname     # only the 150 most frequent
python score_words.py --words Mädchen sprechen vielleicht --user yourname
python score_words.py --review --n 15 --user yourname      # weighted towards your weakest sounds
python score_words.py --report --user yourname             # long-term per-sound summary
python score_words.py --n 15 --keep-recordings --user yourname   # also save each take as WAV (off by default)
```

Keys in each round: **Enter** record (2.5 s, `--seconds`), **n** native
recording (a random speaker), **r** retry, **p** replay your last take,
**1, 2, 3…** replay a specific take of this word, **Enter** next, **s** skip.

### Reading the output

```
Word score: 72/100   (natives on this word: 88)
ʃ p ʁ ɛ ç ə n            ← each sound coloured
 Phone  You   Natives  Model heard instead
 ʃ      0.21  0.85     s (0.74)
 ç      0.40  0.78     ʃ (0.52)
```

- **Colours**: green = native-like (≥ 80 % of the native median), yellow = weak,
  red = the model preferred another sound, grey = not judged (see below).
- **You / Natives**: the model's probability for the intended sound in your
  take, and the median over all native recordings of that sound.
- **Model heard instead**: the competitor that took most of the
  probability. `(dropped)` means the model thinks you left the sound out.
- **Word score** = mean over judged sounds of min(1, your P / native median) × 100.
  "natives on this word" is the same score for the native recordings of that word.

## How it works

For each position *k* in the word's phone sequence *U* (from Wiktionary IPA),
the scorer builds hypotheses replacing *u_k* by each sound in a confusion set
(or deleting it). It then compares their CTC likelihoods, summed over all alignments:

$$
P_k = \frac{e^{\mathrm{LL}(U)}}{e^{\mathrm{LL}(U)} + \sum_{c \in C(u_k)\cup\{\varnothing\}} e^{\mathrm{LL}(U_{k\to c})}}
$$

Vowels compete with all German vowels and diphthongs. Consonants compete with
the substitutions typical for Spanish/Catalan speakers (z/s, v/f/b, ʁ/r/ɾ, ç/ʃ/x, x/h,
ts/s, pf/f, ŋ/n, voicing pairs). Edit the lists in `word_core.py`
(`CONSONANT_COMPETITORS`) to add your own.

`calibrate_phones.py` stores the distribution of *P_k* on native recordings per
phone (`data/phone_norms.json`). A phone whose native median is below 0.40
is marked **unreliable** and never counted against you. For this model that
probably covers several of ü/ö/ʊ.

## Files

| File | Content |
|---|---|
| `data/pool_common.json` | words, IPA, frequency rank, native audio files |
| `data/phone_norms.json`, `data/native_scores.json` | native calibration |
| `data/calibration_phones.csv` | every native phone score, for your own analysis |
| `data/takes.csv`, `data/phones.csv` | your takes and per-sound results |
| `data/recordings/` | your takes, only with `--keep-recordings` |

## Limits

- **Sound swaps, not accent.** A Spanish-flavoured but recognisably uvular ʁ
  can pass. Word stress and rhythm are not scored.
- Each sound is scored with the rest of the word held fixed, so with several
  errors in one word the individual scores get less reliable.
- One take is noisy. Use `--report` over sessions to find patterns.
