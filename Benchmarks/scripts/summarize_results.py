#!/usr/bin/env python3
"""Summarize all benchmark JSON artifacts in Benchmarks/results/."""

from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def load_json(name: str) -> dict | list | None:
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    print("=== ALL BACKENDS SUMMARY ===")
    for p in sorted(RES.glob("*.json")):
        if p.name.startswith(("parity-", "fp32-", "placement")):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        cat = d.get("categoryWER", {})
        cats = " ".join(f"{k}={v * 100:.1f}%" for k, v in sorted(cat.items()))
        p50 = d.get("p50ClipLatencyMs", d.get("p50LatencyMs", 0.0))
        p95 = d.get("p95ClipLatencyMs", d.get("p95LatencyMs", 0.0))
        after = d.get("footprintAfterLoadMB", 0.0)
        peak = d.get("peakFootprintMB", 0.0)
        rss = d.get("maxRSSMB", 0.0)
        energy = d.get("warmEnergyMillijoulesPerAudioSecond", d.get("warmEnergyMJPerAudioSec", 0.0))
        print(
            f"{p.stem:36s} cold={d['coldLoadMs']:7.0f}ms after={after:6.0f}MB "
            f"peak={peak:6.0f}MB rss={rss:6.0f}MB p50={p50:6.1f}ms p95={p95:6.1f}ms "
            f"RTFx={d['aggregateRTFx']:5.1f}x WER={d['aggregateWER'] * 100:5.2f}% "
            f"CER={d['aggregateCER'] * 100:5.2f}% terms={d['termRecall'] * 100:5.1f}% "
            f"E={energy:5.1f}mJ/s"
        )
        print(f"    cats: {cats}")
        # Print stage timings & streaming stats if present
        clips = d.get("clips", [])
        enc_vals = [c["meanEncoderMs"] for c in clips if c.get("meanEncoderMs") is not None]
        dec_vals = [c["meanDecoderMs"] for c in clips if c.get("meanDecoderMs") is not None]
        hd_vals = [c["meanTimingHeadsMs"] for c in clips if c.get("meanTimingHeadsMs") is not None]
        if enc_vals:
            dec_str = f"{sum(dec_vals)/len(dec_vals):.1f}ms" if dec_vals else "n/a"
            hd_str = f"{sum(hd_vals)/len(hd_vals):.1f}ms" if hd_vals else "n/a"
            print(
                f"    stages(mean): enc={sum(enc_vals)/len(enc_vals):.1f}ms "
                f"dec={dec_str} heads={hd_str}"
            )
        stream_fps = []
        stream_fins = []
        for c in clips:
            st = c.get("streaming")
            if isinstance(st, dict):
                if st.get("firstPartialLatencyMs") is not None:
                    stream_fps.append(st["firstPartialLatencyMs"])
                if st.get("finalizationLatencyMs") is not None:
                    stream_fins.append(st["finalizationLatencyMs"])
            else:
                if c.get("firstPartialLatencyMs") is not None:
                    stream_fps.append(c["firstPartialLatencyMs"])
                if c.get("finalizationLatencyMs") is not None:
                    stream_fins.append(c["finalizationLatencyMs"])
        if stream_fins:
            fp_str = f"{sum(stream_fps)/len(stream_fps):.1f}ms" if stream_fps else "n/a"
            print(f"    streaming(mean): firstPartial={fp_str} finalization={sum(stream_fins)/len(stream_fins):.1f}ms")

    print("\n=== NEMOTRON 3.5 TRANSCRIPTS (cliplang) ===")
    n35 = load_json("nemotron-3.5-streaming320-cliplang.json")
    if isinstance(n35, dict):
        for c in n35["clips"]:
            print(f"  {c['clipID']} ({c['language']}): WER={c['wer'] * 100:.1f}% | {c['hypothesis']!r}")

    print("\n=== NEMOTRON UNIFIED 560ms (auto vs de) ===")
    for fn in ("nemotron-unified-560ms-auto.json", "nemotron-unified-560ms-de.json"):
        nu = load_json(fn)
        if isinstance(nu, dict):
            print(f"-- {fn} --")
            for c in nu["clips"]:
                print(
                    f"  {c['clipID']}: WER={c['wer'] * 100:.1f}% "
                    f"fp={c.get('firstPartialLatencyMs')}ms fin={c.get('finalizationLatencyMs', 0):.1f}ms | "
                    f"{c['hypothesis']!r}"
                )

    print("\n=== COHERE CLEAN VS VERBATIM ON FILLERS ===")
    for b in ("cohere-2b-metal-q4b16", "cohere-2b-metal-q8", "cohere-nano-coreml", "cohere-nano-metal-q8"):
        vb = load_json(f"{b}-verbatim.json")
        cl = load_json(f"{b}-clean.json")
        if isinstance(vb, dict) and isinstance(cl, dict):
            print(f"-- {b} --")
            for cid in ("filler_en_01", "filler_de_01"):
                vc = next(c for c in vb["clips"] if c["clipID"] == cid)
                cc = next(c for c in cl["clips"] if c["clipID"] == cid)
                print(f"  {cid} verbatim ({vc['wer']*100:.1f}%): {vc['hypothesis']!r}")
                print(f"  {cid} clean    ({cc['wer']*100:.1f}%): {cc['hypothesis']!r}")


if __name__ == "__main__":
    main()
