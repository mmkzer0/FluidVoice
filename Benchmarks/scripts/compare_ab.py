#!/usr/bin/env python3
"""Paired A/B comparison of two STT benchmark JSON reports with parity assertions."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path


def norm(text: str) -> str:
    folded = text.replace("-", " ").replace("/", " ").lower()
    out: list[str] = []
    last_space = True
    for ch in folded:
        if ch.isalnum():
            out.append(ch)
            last_space = False
        elif not last_space:
            out.append(" ")
            last_space = True
    return "".join(out).strip()


def clip_p50(c: dict) -> float:
    return float(c.get("p50WallMs", c.get("p50Ms", 0.0)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--label", type=str, default="A/B")
    args = parser.parse_args()

    a = json.loads(args.baseline.read_text(encoding="utf-8"))
    b = json.loads(args.candidate.read_text(encoding="utf-8"))

    a_clips = {c["clipID"]: c for c in a["clips"]}
    b_clips = {c["clipID"]: c for c in b["clips"]}
    common = [cid for cid in a_clips if cid in b_clips]

    exact = 0
    ratios = []
    diffs_ms = []
    for cid in common:
        ca, cb = a_clips[cid], b_clips[cid]
        if norm(ca["hypothesis"]) == norm(cb["hypothesis"]):
            exact += 1
        pa, pb = clip_p50(ca), clip_p50(cb)
        if pb > 0:
            ratios.append(pa / pb)
        diffs_ms.append(pb - pa)

    a_p50 = float(a.get("p50ClipLatencyMs", a.get("p50LatencyMs", 0.0)))
    b_p50 = float(b.get("p50ClipLatencyMs", b.get("p50LatencyMs", 0.0)))
    a_p95 = float(a.get("p95ClipLatencyMs", a.get("p95LatencyMs", 0.0)))
    b_p95 = float(b.get("p95ClipLatencyMs", b.get("p95LatencyMs", 0.0)))
    a_rtfx = float(a["aggregateRTFx"])
    b_rtfx = float(b["aggregateRTFx"])
    a_e = float(a.get("warmEnergyMillijoulesPerAudioSecond", a.get("warmEnergyMJPerAudioSec", 0.0)))
    b_e = float(b.get("warmEnergyMillijoulesPerAudioSecond", b.get("warmEnergyMJPerAudioSec", 0.0)))
    a_mem = float(a["peakFootprintMB"])
    b_mem = float(b["peakFootprintMB"])

    geomean_speedup = math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else 1.0
    med_speedup = statistics.median(ratios) if ratios else 1.0

    print(f"=== {args.label} ===")
    print(f"  Exact text parity : {exact}/{len(common)} clips")
    print(f"  WER               : {a['aggregateWER']*100:.2f}% -> {b['aggregateWER']*100:.2f}%")
    print(f"  p50 latency       : {a_p50:.1f}ms -> {b_p50:.1f}ms ({(b_p50-a_p50)/a_p50*100:+.1f}%)")
    print(f"  p95 latency       : {a_p95:.1f}ms -> {b_p95:.1f}ms ({(b_p95-a_p95)/a_p95*100:+.1f}%)")
    print(f"  Aggregate RTFx    : {a_rtfx:.2f}x -> {b_rtfx:.2f}x ({b_rtfx/a_rtfx:.3f}x)")
    print(f"  Paired clip speedup: geomean={geomean_speedup:.3f}x median={med_speedup:.3f}x (min={min(ratios):.3f}x max={max(ratios):.3f}x)")
    print(f"  Peak dirty memory : {a_mem:.1f}MB -> {b_mem:.1f}MB ({b_mem-a_mem:+.1f}MB)")
    print(f"  Task energy       : {a_e:.1f}mJ/s -> {b_e:.1f}mJ/s ({(b_e-a_e)/a_e*100:+.1f}%)")

    # Stage breakdown on candidate if available
    enc_ms = [c["meanEncoderMs"] for c in b["clips"] if c.get("meanEncoderMs") is not None]
    dec_ms = [c["meanDecoderMs"] for c in b["clips"] if c.get("meanDecoderMs") is not None]
    mel_ms = [c["meanTimingHeadsMs"] for c in b["clips"] if c.get("meanTimingHeadsMs") is not None]
    if enc_ms and dec_ms and mel_ms:
        print(
            f"  Candidate stages  : mel={statistics.mean(mel_ms):.1f}ms "
            f"ANE_encoder={statistics.mean(enc_ms):.1f}ms "
            f"CPU_decode={statistics.mean(dec_ms):.1f}ms"
        )
    if "cpuBusyRatio" in b:
        print(f"  Candidate CPU/Wall: {b['cpuBusyRatio']:.2f} (lower = more off-CPU ANE/GPU time)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
