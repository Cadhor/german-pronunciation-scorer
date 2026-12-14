#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibrate_phones.py — score every native recording in pool_common.json phone by
phone, and store how the model rates native speakers for each phone.

Outputs (in data/):
  phone_norms.json          per phone: n, mean, median, p10, p25 of P(intended)
  native_scores.json        per word: per-recording phone scores (practice-time reference)
  calibration_phones.csv    one row per (recording, phone) for your own analysis

A phone whose native median is below MIN_NATIVE_MEDIAN (word_core.py) is marked
"unreliable": the model can't tell it apart even for native speakers, so your
score on it is not reported.

    python calibrate_phones.py
    python calibrate_phones.py --limit 50          # quick check
    python calibrate_phones.py --only-new          # only words not calibrated yet (fast)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from word_core import (MIN_NATIVE_MEDIAN, MIN_NATIVE_N, Scorer, load_audio,
                       parse_ipa, trim_silence)

console = Console()

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
POOL_PATH = DATA / "pool_common.json"
NORMS_PATH = DATA / "phone_norms.json"
NATIVE_PATH = DATA / "native_scores.json"
CSV_PATH = DATA / "calibration_phones.csv"


def main():
    ap = argparse.ArgumentParser(description="Native per-phone calibration.")
    ap.add_argument("--limit", type=int, default=0, help="Only the first N words (0 = all)")
    ap.add_argument("--only-new", action="store_true",
                    help="Score only words missing from native_scores.json, then rebuild norms")
    args = ap.parse_args()

    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))["words"]
    if args.limit:
        pool = pool[: args.limit]
    console.print("[dim]Loading model…[/dim]")
    scorer = Scorer()

    per_phone = defaultdict(list)
    approx_keys = set()
    native = {}
    rows = []
    if args.only_new and NATIVE_PATH.exists():
        native = json.loads(NATIVE_PATH.read_text(encoding="utf-8"))
        old_norms = json.loads(NORMS_PATH.read_text(encoding="utf-8")) if NORMS_PATH.exists() else {}
        approx_keys = {k for k, v in old_norms.items() if v.get("approx")}
        for d in native.values():                     # existing native scores feed the norms
            for rec in d["recordings"]:
                for kk, p in zip(rec.get("keys") or d["units"], rec["p"]):
                    per_phone[kk].append(p)
        pool = [it for it in pool if it["word"] not in native]
        console.print(f"[dim]{len(native)} words already calibrated; scoring {len(pool)} new[/dim]")
    skipped = 0
    for i, it in enumerate(pool, 1):
        try:
            units, _ = parse_ipa(it["ipa"])
        except ValueError:
            skipped += 1
            continue
        recs = []
        for a in it["audio"]:
            path = DATA / "audio" / a["file"]
            if not path.exists():
                continue
            try:
                ws = scorer.score_word(trim_silence(load_audio(path)), it["word"], units)
            except Exception as e:                       # unmappable phone, bad file …
                console.print(f"  [yellow]skip {escape(a['file'])}: {escape(str(e))}[/yellow]")
                continue
            recs.append({"file": a["file"], "p": [ph.p for ph in ws.phones],
                         "keys": [ph.key for ph in ws.phones], "decoded": ws.decoded})
            for ph in ws.phones:
                per_phone[ph.key].append(ph.p)
                if ph.approx:
                    approx_keys.add(ph.key)
                alt, alt_p = ph.best_alt
                rows.append({"word": it["word"], "file": a["file"], "pos": ph.pos,
                             "phone": ph.key, "p": round(ph.p, 4),
                             "best_alt": alt or "", "best_alt_p": round(alt_p, 4)})
        if recs:
            native[it["word"]] = {"units": units, "recordings": recs}
        if i % 25 == 0:
            console.print(f"  [dim]{i}/{len(pool)} words[/dim]")

    norms = {}
    for ph, ps in per_phone.items():
        a = np.array(ps)
        norms[ph] = {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
                     "p10": float(np.quantile(a, 0.10)), "p25": float(np.quantile(a, 0.25)),
                     "approx": ph in approx_keys}
    DATA.mkdir(exist_ok=True)
    NORMS_PATH.write_text(json.dumps(norms, ensure_ascii=False, indent=1), encoding="utf-8")
    NATIVE_PATH.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    if rows:
        append = args.only_new and CSV_PATH.exists()
        with CSV_PATH.open("a" if append else "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if not append:
                w.writeheader()
            w.writerows(rows)

    t = Table(title="Native phone calibration (sorted by median P)", box=box.SIMPLE)
    for c in ("Phone", "n", "median", "p10", "p25", "status"):
        t.add_column(c)
    for ph, s in sorted(norms.items(), key=lambda kv: kv[1]["median"]):
        ok = s["n"] >= MIN_NATIVE_N and s["median"] >= MIN_NATIVE_MEDIAN and not s["approx"]
        status = ("[red]not in model[/red]" if s["approx"] else
                  "[green]ok[/green]" if ok else "[red]unreliable[/red]")
        t.add_row(escape(ph), str(s["n"]), f"{s['median']:.2f}", f"{s['p10']:.2f}",
                  f"{s['p25']:.2f}", status)
    console.print(t)
    console.print(f"Words calibrated: {len(native)}  (skipped {skipped} with unusable IPA)\n"
                  f"Saved {NORMS_PATH.name}, {NATIVE_PATH.name}, {CSV_PATH.name}")


if __name__ == "__main__":
    main()
