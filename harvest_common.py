#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
harvest_common.py — build a pool of frequent German words with IPA and native
recordings (Wiktionary / Wikimedia Commons).

1. Ranks candidate words with `wordfreq` (German frequency list).
2. Streams the local kaikki.org German dump once, keeping entries that have
   both IPA and audio for a candidate word (case-insensitive: "haus" -> "Haus").
3. Takes the first N words in frequency order whose IPA parses cleanly and is
   unambiguous (homographs with different IPA, e.g. Weg/weg, are skipped).
4. Downloads up to --max-audio recordings per word (several speakers when
   available) and writes data/pool_common.json. Re-running resumes: cached
   files are not downloaded again.

    python harvest_common.py                      # top 500, words >= 3 letters
    python harvest_common.py --n 1000 --max-audio 2
    python harvest_common.py --no-download        # just build/inspect the pool
    python harvest_common.py --add früh Dirndl Gröstl   # add specific words to the pool
    python harvest_common.py --add "Gröstl=/ˈɡrøːstl̩/"  # word not in the dictionary: give the IPA
    python harvest_common.py --from-pool          # only fetch the audio listed in an
                                                  # existing pool_common.json (no dump needed)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from word_core import parse_ipa

console = Console()

# ============================ PARAMETERS ===================================
HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE.parent / "PronunciationGame" / "data" / "00_FullDictionary" / \
    "kaikki.org-dictionary-German.jsonl"
OUT_DIR = HERE / "data"
N_WORDS = 500
SCAN_TOP = 5000            # how deep into the frequency list to look for candidates
MIN_LEN = 3
MAX_AUDIO = 3              # recordings (speakers) per word
DELAY_S = 1.5              # politeness between Commons downloads
USER_AGENT = ("PronTrainer-de-words/1.0 (personal language-learning project; "
              "https://github.com/Cadhor/german-pronunciation-scorer)")
# ===========================================================================


def frequency_targets(scan_top: int, min_len: int) -> dict[str, tuple[int, float]]:
    from wordfreq import top_n_list, zipf_frequency
    out = {}
    for w in top_n_list("de", scan_top):
        if len(w) >= min_len and w.isalpha():
            out[w] = (len(out) + 1, zipf_frequency(w, "de"))
    return out


def scan_dump(source: Path, targets) -> dict[str, list[dict]]:
    """lowercase word -> list of {word, pos, ipas, audio} entries that have audio."""
    found: dict[str, list[dict]] = {}
    n = 0
    console.print(f"[cyan]Scanning[/cyan] {source.name} …")
    with open(source, "rb") as fh:
        for line in fh:
            n += 1
            if n % 200_000 == 0:
                console.print(f"  [dim]{n:,} lines, {len(found)} target words with audio[/dim]")
            if b"ogg_url" not in line and b"mp3_url" not in line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            w = (d.get("word") or "").strip()
            if w.lower() not in targets or d.get("lang_code", "de") != "de":
                continue
            sounds = d.get("sounds") or []
            ipas = [s["ipa"] for s in sounds if s.get("ipa")]
            audio = [{"url": s.get("ogg_url") or s.get("mp3_url"),
                      "tags": s.get("tags", [])}
                     for s in sounds if s.get("ogg_url") or s.get("mp3_url")]
            if ipas and audio:
                found.setdefault(w.lower(), []).append(
                    {"word": w, "pos": d.get("pos", ""), "ipas": ipas, "audio": audio})
    console.print(f"  scanned {n:,} lines; {len(found)} of {len(targets)} candidates have IPA+audio")
    return found


def pron_key(units) -> str:
    """Normalise transcription conventions so equivalent IPA compares equal."""
    k = "".join(units)
    k = k.replace("ər", "ɐ")
    for a, b in (("ʁ", "r"), ("ɾ", "r"), ("ʀ", "r"), ("ɐ", "r"), ("χ", "x"),
                 ("ɔɪ", "ɔʏ"), ("ɡ", "g")):
        k = k.replace(a, b)
    return k


def choose(entries: list[dict], max_audio: int):
    """Majority pronunciation across entries; audio only from matching entries.
    Ties between genuinely different pronunciations (fast /fast/ vs /faːst/) are skipped."""
    parsed = []
    for e in entries:
        for ipa in e["ipas"]:
            try:
                units, _ = parse_ipa(ipa)
            except ValueError:
                continue
            parsed.append((e, ipa, pron_key(units)))
            break
    if not parsed:
        return None, "no clean IPA"
    votes = Counter(p[2] for p in parsed)
    (best, nb), *rest = votes.most_common()
    if rest and rest[0][1] == nb:
        return None, "ambiguous homographs: " + ", ".join(
            f"{p[0]['word']} {p[1]}" for p in parsed)
    keep = [p for p in parsed if p[2] == best]
    e0, ipa, _ = keep[0]
    audio, seen = [], set()
    for e, _, _ in keep:
        for a in e["audio"]:
            if a["url"] not in seen:
                seen.add(a["url"]); audio.append(a)
    return {"word": e0["word"], "pos": e0["pos"], "ipa": ipa,
            "audio": audio[:max_audio]}, ""


def download(url: str, dest: Path, session) -> bool:
    try:
        r = session.get(url, timeout=(15, 45))
        if r.status_code != 200:
            console.print(f"  [red]HTTP {r.status_code}[/red] {url}")
            return False
        dest.write_bytes(r.content)
        return True
    except Exception as e:                                       # network hiccup
        console.print(f"  [red]download error[/red] {dest.name}: {e}")
        return False


def fetch_from_pool() -> None:
    """Download the recordings named in an existing pool (e.g. after cloning the repo)."""
    import requests
    pool_path = OUT_DIR / "pool_common.json"
    if not pool_path.exists():
        raise SystemExit(f"{pool_path} not found")
    words = json.loads(pool_path.read_text(encoding="utf-8"))["words"]
    audio_dir = OUT_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    todo = [a for it in words for a in it["audio"]
            if a.get("url") and a.get("file") and not (audio_dir / a["file"]).exists()]
    console.print(f"Fetching {len(todo)} recordings from Wikimedia Commons "
                  f"(~{len(todo) * DELAY_S / 60:.0f} min with the politeness delay)…")
    for k, a in enumerate(todo, 1):
        if download(a["url"], audio_dir / a["file"], sess):
            time.sleep(DELAY_S)
        if k % 50 == 0:
            console.print(f"  [dim]{k}/{len(todo)}[/dim]")
    console.print("[green]Done.[/green]")


CUSTOM_RANK = 99999        # rank shown as "custom" for words outside the frequency list


def add_words(source: Path, words: list[str], max_audio: int, download_audio: bool) -> None:
    """Look up specific words in the dump (IPA required, audio optional) and
    append them to data/pool_common.json."""
    pool_path = OUT_DIR / "pool_common.json"
    pool = (json.loads(pool_path.read_text(encoding="utf-8")) if pool_path.exists()
            else {"meta": {}, "words": []})
    have = {it["word"].lower() for it in pool["words"]}
    manual = {}                                        # "Word=/IPA/" -> no dictionary lookup
    for w in list(words):
        if "=" in w:
            word, ipa = (x.strip() for x in w.split("=", 1))
            manual[word] = ipa
            words.remove(w)
    for word, ipa in manual.items():
        if word.lower() in have:
            console.print(f"  [dim]{escape(word)}: already in the pool[/dim]")
            continue
        try:
            parse_ipa(ipa)
        except ValueError as e:
            console.print(f"  [red]✗ {escape(word)}[/red]: {escape(str(e))}")
            continue
        pool["words"].append({"word": word, "pos": "", "ipa": ipa, "rank": CUSTOM_RANK,
                              "zipf": 0.0, "audio": []})
        have.add(word.lower())
        console.print(f"  [green]✓ {escape(word)}[/green] {escape(ipa)}  (your IPA, no native recording)")
    wanted = {w.lower(): w for w in words}
    for w in list(wanted):
        if w in have:
            console.print(f"  [dim]{escape(wanted[w])}: already in the pool[/dim]")
            del wanted[w]
    if not wanted:
        pool_path.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
        return

    # byte patterns for a cheap pre-filter: raw UTF-8 and JSON-escaped, both cases
    pats = set()
    for w in wanted:
        for v in {w, w.capitalize()}:
            pats.add(v.encode("utf-8"))
            pats.add(json.dumps(v)[1:-1].encode("ascii"))
    found: dict[str, list[dict]] = {}
    console.print(f"[cyan]Scanning[/cyan] {source.name} for {len(wanted)} word(s) …")
    with open(source, "rb") as fh:
        for line in fh:
            if not any(p in line for p in pats):
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            w = (d.get("word") or "").strip()
            if w.lower() not in wanted or d.get("lang_code", "de") != "de":
                continue
            sounds = d.get("sounds") or []
            ipas = [x["ipa"] for x in sounds if x.get("ipa")]
            audio = [{"url": x.get("ogg_url") or x.get("mp3_url"), "tags": x.get("tags", [])}
                     for x in sounds if x.get("ogg_url") or x.get("mp3_url")]
            if ipas:
                found.setdefault(w.lower(), []).append(
                    {"word": w, "pos": d.get("pos", ""), "ipas": ipas, "audio": audio})

    try:
        from wordfreq import top_n_list, zipf_frequency
        ranks = {x: i + 1 for i, x in enumerate(top_n_list("de", 50_000))}
    except ImportError:
        ranks, zipf_frequency = {}, (lambda *_: 0.0)

    import requests
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    audio_dir = OUT_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    added = 0
    for w, orig in wanted.items():
        if w not in found:
            console.print(f"  [red]✗ {escape(orig)}[/red]: not in the dictionary dump (or no IPA)")
            continue
        item, why = choose(found[w], max_audio)
        if item is None:
            console.print(f"  [red]✗ {escape(orig)}[/red]: {escape(why)}")
            continue
        item["rank"] = ranks.get(w, CUSTOM_RANK)
        item["zipf"] = round(zipf_frequency(w, "de"), 2)
        files = []
        for j, a in enumerate(item["audio"]):
            ext = ".ogg" if a["url"].lower().endswith(".ogg") else ".mp3"
            dest = audio_dir / f"{item['rank']:05d}_{item['word']}_{j}{ext}"
            if download_audio and not dest.exists():
                if not download(a["url"], dest, sess):
                    continue
                time.sleep(DELAY_S)
            files.append({"file": dest.name if dest.exists() else None,
                          "tags": a["tags"], "url": a["url"]})
        item["audio"] = files
        pool["words"].append(item)
        added += 1
        n_rec = sum(1 for f in files if f["file"])
        console.print(f"  [green]✓ {escape(item['word'])}[/green] {escape(item['ipa'])}  "
                      f"{n_rec} native recording(s)"
                      + ("" if n_rec else "  [dim](scored without native reference)[/dim]"))
    pool_path.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    if added:
        console.print("Next: [bold]python calibrate_phones.py --only-new[/bold]")


def main():
    ap = argparse.ArgumentParser(description="Harvest frequent German words + native audio.")
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--n", type=int, default=N_WORDS)
    ap.add_argument("--scan-top", type=int, default=SCAN_TOP)
    ap.add_argument("--min-len", type=int, default=MIN_LEN)
    ap.add_argument("--max-audio", type=int, default=MAX_AUDIO)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--from-pool", action="store_true",
                    help="Download the native audio listed in data/pool_common.json; no dump needed")
    ap.add_argument("--add", nargs="+", metavar="WORD",
                    help="Add specific words to the existing pool")
    args = ap.parse_args()

    if args.add:
        src = Path(args.source)
        if not src.exists():
            raise SystemExit(f"Dictionary dump not found: {src}")
        add_words(src, args.add, args.max_audio, download_audio=not args.no_download)
        return

    if args.from_pool:
        fetch_from_pool()
        return

    src = Path(args.source)
    if not src.exists():
        raise SystemExit(f"Dictionary dump not found: {src}")
    audio_dir = OUT_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    targets = frequency_targets(args.scan_top, args.min_len)
    found = scan_dump(src, targets)

    pool, skipped = [], []
    for w, (rank, zipf) in targets.items():           # frequency order
        if len(pool) >= args.n:
            break
        if w not in found:
            continue
        item, why = choose(found[w], args.max_audio)
        if item is None:
            skipped.append((w, why))
            continue
        item.update({"rank": rank, "zipf": round(zipf, 2)})
        pool.append(item)
    console.print(f"[bold]{len(pool)} words selected[/bold] "
                  f"(down to frequency rank {pool[-1]['rank'] if pool else '-'}); "
                  f"{len(skipped)} skipped for IPA problems")
    for w, why in skipped[:15]:
        console.print(f"  [dim]skip {escape(w)}: {escape(why)}[/dim]")

    pool_path = OUT_DIR / "pool_common.json"

    def save(items):
        meta = {"source": src.name, "n": args.n, "min_len": args.min_len,
                "max_audio": args.max_audio, "created": time.strftime("%Y-%m-%d %H:%M")}
        pool_path.write_text(json.dumps({"meta": meta, "words": items},
                                        ensure_ascii=False, indent=1), encoding="utf-8")

    if args.no_download:
        for it in pool:
            it["audio"] = [{"file": None, **a} for a in it["audio"]]
        save(pool)
        console.print(f"[green]Wrote[/green] {pool_path} (no audio downloaded)")
        return

    import requests
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    done = []
    for i, it in enumerate(pool, 1):
        files = []
        for j, a in enumerate(it["audio"]):
            ext = ".ogg" if a["url"].lower().endswith(".ogg") else ".mp3"
            dest = audio_dir / f"{it['rank']:05d}_{it['word']}_{j}{ext}"   # case-safe on Windows
            if not dest.exists():
                if not download(a["url"], dest, sess):
                    continue
                time.sleep(DELAY_S)
            files.append({"file": dest.name, "tags": a["tags"], "url": a["url"]})
        if files:
            it["audio"] = files
            done.append(it)
            console.print(f"  [green]✓[/green] {i:4d}/{len(pool)} {escape(it['word']):<16} "
                          f"{escape(it['ipa']):<22} {len(files)} rec.", highlight=False)
        if i % 25 == 0:
            save(done)
    save(done)
    console.print(f"\n[green]Wrote[/green] {pool_path}: {len(done)} words with audio")
    console.print("Next: [bold]python calibrate_phones.py[/bold]")


if __name__ == "__main__":
    main()
