#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
score_words.py — say frequent German words and get phone-by-phone feedback.

    python score_words.py --n 15 --user yourname              # random from the pool
    python score_words.py --n 15 --top 200 --user yourname    # only the 200 most frequent
    python score_words.py --words Mädchen sprechen vielleicht --user yourname
    python score_words.py --review --n 15 --user yourname     # words with your weakest phones
    python score_words.py --report --user yourname            # your weakest phones so far
    python score_words.py --list-devices
    python score_words.py --words früh Österreich Gröstl Frau Farbe Dirndl Junge über Film --user yourname

Each phone is coloured by how you compare with native speakers on that phone
(green = native-like, yellow = weak, red = the model heard something else,
grey = the model can't judge this phone reliably).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from word_core import (DELETE, SAMPLE_RATE, Scorer, WordScore, PhoneScore,
                       load_audio, load_norms, parse_ipa, rate, trim_silence)

console = Console()

# ============================ PARAMETERS ===================================
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
POOL_PATH = DATA / "pool_common.json"
NORMS_PATH = DATA / "phone_norms.json"
NATIVE_PATH = DATA / "native_scores.json"
RECORDINGS_DIR = DATA / "recordings"
TAKES_LOG = DATA / "takes.csv"
PHONES_LOG = DATA / "phones.csv"
RECORD_SECONDS = 2.5
STATUS_STYLE = {"good": "bold green", "weak": "bold yellow", "error": "bold red",
                "unreliable": "dim", "": "bold"}
# ===========================================================================

TAKE_FIELDS = ["timestamp", "user", "word", "score", "decoded", "recording"]
PHONE_FIELDS = ["timestamp", "user", "word", "pos", "phone", "p", "r", "status",
                "best_alt", "best_alt_p"]


# --------------------------------------------------------------------------
def load_pool():
    if not POOL_PATH.exists():
        sys.exit("No pool yet — run: python harvest_common.py")
    words = json.loads(POOL_PATH.read_text(encoding="utf-8"))["words"]
    out = []
    for it in words:
        try:
            it["units"], it["stressed"] = parse_ipa(it["ipa"])
        except ValueError:
            continue
        it["audio"] = [a for a in it["audio"] if a.get("file")
                       and (DATA / "audio" / a["file"]).exists()]
        out.append(it)
    return out


def record(seconds: float, device=None) -> np.ndarray:
    import sounddevice as sd
    console.print(f"  [bold red]● REC[/bold red] {seconds:.1f} s …", end="")
    x = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1,
               dtype="float32", device=device)
    sd.wait()
    console.print(" done")
    x = x[:, 0]
    peak = float(np.abs(x).max())
    if peak < 0.02:
        console.print("  [yellow]Very quiet take — check the input device (--list-devices).[/yellow]")
    elif peak > 0.99:
        console.print("  [yellow]Clipping — move back from the microphone.[/yellow]")
    return trim_silence(x)


def play(x: np.ndarray) -> None:
    import sounddevice as sd
    sd.play(x, SAMPLE_RATE)
    sd.wait()


def append_csv(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
def native_reference(word, units, native, norms) -> float | None:
    """Mean word score of the native recordings, rated with the same norms."""
    ref = native.get(word)
    if not ref or ref["units"] != units:
        return None
    scores = []
    for rec in ref["recordings"]:
        keys = rec.get("keys") or units
        ws = WordScore(word, units, [PhoneScore(k, u, p, [], key=kk) for k, (u, p, kk)
                                     in enumerate(zip(units, rec["p"], keys))], rec["decoded"])
        rate(ws, norms)
        if ws.score is not None:
            scores.append(ws.score)
    return float(np.mean(scores)) if scores else None


def show(ws: WordScore, native_score: float | None, norms) -> None:
    sc = ws.score
    if sc is None:
        console.print("  [dim]No reliably scorable phones in this word.[/dim]")
    else:
        col = "green" if sc >= 80 else ("yellow" if sc >= 60 else "red")
        ref = f"   [dim](natives on this word: {native_score:.0f})[/dim]" if native_score is not None else ""
        console.print(f"  Word score: [{col}]{sc:.0f}/100[/{col}]{ref}")

    line = Text("  ")
    for ph in ws.phones:
        line.append(ph.phone, style=STATUS_STYLE[ph.status])
        line.append(" ")
    console.print(line)

    bad = [ph for ph in ws.phones if ph.status in ("weak", "error")]
    if bad:
        t = Table(box=box.SIMPLE, show_header=True, padding=(0, 1))
        for c in ("Phone", "You", "Natives", "Most likely instead"):
            t.add_column(c)
        for ph in bad:
            nm = (norms or {}).get(ph.key, {})
            alt_txt = ", ".join(f"{'(dropped)' if a == DELETE else a} {pa:.2f}"
                                for a, pa in ph.alts[:2])
            alt, alt_p = ph.best_alt
            label = ph.phone if ph.key == ph.phone else f"{ph.phone} ({ph.key})"
            t.add_row(f"[{STATUS_STYLE[ph.status]}]{escape(label)}[/]",
                      f"{ph.p:.2f}", f"{nm.get('median', float('nan')):.2f}",
                      escape(alt_txt))
        console.print(t)
    elif sc is not None:
        console.print("  [green]All judgeable phones native-like.[/green]")
    for ph in ws.phones:
        if ph.detail:
            split = ", ".join(f"{v} {p / max(ph.p, 1e-9):.2f}" for v, p in ph.detail[:3])
            console.print(f"  [dim]{escape(ph.phone)} judged as ö/ü family (rounding); "
                          f"split within family, info only: {escape(split)}[/dim]")
    unrel = [ph.phone for ph in ws.phones if ph.status == "unreliable"]
    if unrel:
        console.print(f"  [dim]Not judged (model unreliable): {escape(' '.join(unrel))}[/dim]")
    console.print(f"  Model heard: [dim]/{escape(ws.decoded)}/[/dim]")


# --------------------------------------------------------------------------
def practice(scorer, items, norms, native, user, seconds, device,
             keep_recordings=False) -> None:
    session = []
    try:
        for k, it in enumerate(items, 1):
            console.rule(f"[bold]{k}/{len(items)}[/bold]")
            console.print(f"Say: [bold cyan]{escape(it['word'])}[/bold cyan]   "
                          f"[dim]{escape(it['ipa'])}   "
                          + (f"frequency rank #{it['rank']}" if it["rank"] < 99999 else "custom word")
                          + "[/dim]")
            nat_score = native_reference(it["word"], it["units"], native, norms)
            take = None
            takes: list[tuple[np.ndarray, float | None]] = []   # this word's takes (memory only)
            while True:
                if take is None:
                    prompt = "[Enter] record  [n] native  [s] skip"
                else:
                    nums = "[1]" if len(takes) == 1 else f"[1-{len(takes)}]"
                    prompt = (f"[r] retry  [p] play last  {nums} play take  "
                              f"[n] native  [Enter] next")
                ans = input(f"  {prompt}: ").strip().lower()
                if ans.isdigit() and takes:
                    i = int(ans)
                    if 1 <= i <= len(takes):
                        sc_i = takes[i - 1][1]
                        console.print(f"  [dim]▶ take {i}"
                                      + (f" ({sc_i:.0f}/100)" if sc_i is not None else "")
                                      + "[/dim]")
                        play(takes[i - 1][0])
                    continue
                if ans == "n":
                    if it["audio"]:
                        a = random.choice(it["audio"])
                        play(load_audio(DATA / "audio" / a["file"]))
                    else:
                        console.print("  [dim]no native audio[/dim]")
                    continue
                if ans == "p" and take is not None:
                    play(take); continue
                if ans == "s" and take is None:
                    break
                if ans == "" and take is not None:
                    break
                if ans not in ("", "r"):
                    continue
                take = record(seconds, device)
                console.print(f"  [bold]Take {len(takes) + 1}[/bold]")
                try:
                    ws = scorer.score_word(take, it["word"], it["units"])
                except KeyError as e:
                    console.print(f"  [red]Cannot score this word:[/red] {escape(str(e))}")
                    break
                rate(ws, norms)
                takes.append((take, ws.score))
                show(ws, nat_score, norms)
                ts = datetime.now()
                rec_name = ""
                if keep_recordings:
                    import soundfile as sf
                    rec = RECORDINGS_DIR / f"{ts:%Y%m%d_%H%M%S}_{user}_{it['rank']:05d}_{it['word']}.wav"
                    rec.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(rec), take, SAMPLE_RATE)
                    rec_name = rec.name
                stamp = ts.isoformat(timespec="seconds")
                append_csv(TAKES_LOG, TAKE_FIELDS, [{
                    "timestamp": stamp, "user": user, "word": it["word"],
                    "score": "" if ws.score is None else f"{ws.score:.1f}",
                    "decoded": ws.decoded, "recording": rec_name}])
                append_csv(PHONES_LOG, PHONE_FIELDS, [{
                    "timestamp": stamp, "user": user, "word": it["word"], "pos": ph.pos,
                    "phone": ph.key, "p": f"{ph.p:.4f}",
                    "r": "" if ph.r is None else f"{ph.r:.4f}", "status": ph.status,
                    "best_alt": ph.best_alt[0] or "", "best_alt_p": f"{ph.best_alt[1]:.4f}"}
                    for ph in ws.phones])
                session.append(ws)
    except (KeyboardInterrupt, EOFError):
        console.print("\n[yellow]Stopped.[/yellow]")

    last = {ws.word: ws for ws in session}
    scored = [ws.score for ws in last.values() if ws.score is not None]
    if scored:
        console.rule("Session")
        console.print(f"Words: {len(last)}   Mean word score: {np.mean(scored):.0f}/100")
        errs = Counter(ph.phone for ws in last.values() for ph in ws.phones
                       if ph.status in ("weak", "error"))
        if errs:
            console.print("Phones to work on this session: " +
                          ", ".join(f"{escape(p)} ×{n}" for p, n in errs.most_common(6)))
        console.print(f"[dim]Logs: {TAKES_LOG.name}, {PHONES_LOG.name}.  "
                      f"Long-term view: --report[/dim]")


# --------------------------------------------------------------------------
def phone_stats(user):
    """Per phone over all your takes: n, mean r, error rate, typical substitution."""
    if not PHONES_LOG.exists():
        return {}
    st = defaultdict(lambda: {"r": [], "bad": 0, "alts": Counter(), "words": Counter()})
    with PHONES_LOG.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if user and row["user"] != user or row["r"] == "":
                continue
            s = st[row["phone"]]
            s["r"].append(float(row["r"]))
            if row["status"] in ("weak", "error"):
                s["bad"] += 1
                s["alts"][row["best_alt"]] += 1
                s["words"][row["word"]] += 1
    return st


def report(user) -> None:
    st = phone_stats(user)
    if not st:
        console.print("[yellow]No logged takes yet.[/yellow]")
        return
    t = Table(title=f"Your phones (user={user}), weakest first", box=box.SIMPLE)
    for c in ("Phone", "Takes", "Mean score", "Flagged", "Usually heard as", "Example words"):
        t.add_column(c)
    for ph, s in sorted(st.items(), key=lambda kv: np.mean(kv[1]["r"])):
        if len(s["r"]) < 3:
            continue
        alt = ", ".join("(dropped)" if a == DELETE else a for a, _ in s["alts"].most_common(2))
        words = ", ".join(w for w, _ in s["words"].most_common(3))
        m = np.mean(s["r"])
        col = "green" if m >= 0.8 else ("yellow" if m >= 0.6 else "red")
        t.add_row(escape(ph), str(len(s["r"])), f"[{col}]{100*m:.0f}[/{col}]",
                  f"{100*s['bad']/len(s['r']):.0f}%", escape(alt), escape(words))
    console.print(t)
    if TAKES_LOG.exists():
        with TAKES_LOG.open(encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["user"] == user and r["score"]]
        by_day = defaultdict(list)
        for r in rows:
            by_day[r["timestamp"][:10]].append(float(r["score"]))
        console.print("Mean word score per day: " + "   ".join(
            f"{d}: {np.mean(v):.0f} (n={len(v)})" for d, v in sorted(by_day.items())))


def pick_review(pool, user, n):
    """Sample words weighted by how weak you are on the phones they contain."""
    st = phone_stats(user)
    weak = {ph: 1 - np.mean(s["r"]) for ph, s in st.items() if len(s["r"]) >= 3}
    if not weak:
        console.print("[yellow]Not enough history for --review yet; picking at random.[/yellow]")
        return random.sample(pool, min(n, len(pool)))
    w = np.array([0.02 + sum(weak.get(u, 0) for u in it["units"]) for it in pool])
    idx = np.random.choice(len(pool), size=min(n, len(pool)), replace=False, p=w / w.sum())
    worst = sorted(weak.items(), key=lambda kv: -kv[1])[:5]
    console.print("Review focus: " + ", ".join(f"{escape(p)} ({100*(1-v):.0f})" for p, v in worst))
    return [pool[i] for i in idx]


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Phone-level feedback on frequent German words.")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--top", type=int, default=0, help="Only words with frequency rank ≤ TOP")
    ap.add_argument("--words", nargs="+")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--user", default="default")
    ap.add_argument("--seconds", type=float, default=RECORD_SECONDS)
    ap.add_argument("--input-device", default=None)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--keep-recordings", action="store_true",
                    help="Save each take as a WAV in data/recordings (off by default)")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        console.print(sd.query_devices()); return
    if args.report:
        report(args.user); return
    if args.seed is not None:
        random.seed(args.seed); np.random.seed(args.seed)

    pool = load_pool()
    if args.top:
        pool = [it for it in pool if it["rank"] <= args.top]
    if args.words:
        idx = {it["word"].lower(): it for it in pool}
        items = []
        for w in args.words:
            if w.lower() in idx:
                items.append(idx[w.lower()])
            else:
                console.print(f"[yellow]'{escape(w)}' not in the pool[/yellow]")
    elif args.review:
        items = pick_review(pool, args.user, args.n)
    else:
        items = random.sample(pool, min(args.n, len(pool)))
    if not items:
        console.print("[red]No words to practise.[/red]"); return

    norms = load_norms(NORMS_PATH)
    if norms is None:
        console.print("[yellow]No phone_norms.json — run calibrate_phones.py first. "
                      "Showing raw model probabilities instead.[/yellow]")
    native = json.loads(NATIVE_PATH.read_text(encoding="utf-8")) if NATIVE_PATH.exists() else {}

    dev = args.input_device
    if dev is not None and dev.isdigit():
        dev = int(dev)
    console.print("[dim]Loading phoneme model…[/dim]")
    scorer = Scorer()
    practice(scorer, items, norms, native, args.user, args.seconds, dev,
             keep_recordings=args.keep_recordings)


if __name__ == "__main__":
    main()
