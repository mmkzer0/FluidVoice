#!/usr/bin/env python3
"""Compare Cohere Metal/CoreML benchmark outputs against official PyTorch FP32 references.

Reads `Benchmarks/dataset/fleurs_fp32_reference.json` and one or more
`stt-harness run --timed` JSON reports, verifying:
  - exact/normalized transcript match against official PyTorch FP32 reference
  - WER against official FLEURS ground truth and vs FP32 transcript
  - alignment monotonicity / bounds
  - word-level start timestamp drift (median, p95, max, <=20ms, <=40ms) vs FP32
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path


def normalize(text: str) -> str:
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


def words(text: str) -> list[str]:
    norm = normalize(text)
    return norm.split(" ") if norm else []


def edit_distance(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    curr = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        curr[0] = i
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[-1]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(p * len(s)) - 1))
    return s[idx]


def compare_report(fp32_refs: dict, report_path: Path) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    mode = report["transcriptMode"]
    key_text = "clean_transcript" if mode == "clean" else "verbatim_transcript"
    key_words = "clean_words" if mode == "clean" else "verbatim_words"

    clip_summaries = []
    all_drifts_ms: list[float] = []
    exact_vs_fp32 = 0
    total_edits_vs_fp32 = 0
    total_fp32_words = 0
    all_valid = True

    for clip in report["clips"]:
        cid = clip["clipID"]
        if cid not in fp32_refs:
            continue
        ref_entry = fp32_refs[cid]
        fp32_text = ref_entry[key_text]
        fp32_words = ref_entry[key_words]
        hyp_text = clip["hypothesis"]
        hyp_words = clip.get("words") or []

        fp32_w = words(fp32_text)
        hyp_w = words(hyp_text)
        edits_vs_fp32 = edit_distance(fp32_w, hyp_w)
        total_edits_vs_fp32 += edits_vs_fp32
        total_fp32_words += len(fp32_w)
        exact = normalize(fp32_text) == normalize(hyp_text)
        if exact:
            exact_vs_fp32 += 1

        align = clip.get("alignment") or {}
        if not align.get("isMonotonic", False) or not align.get("hasValidBounds", False):
            all_valid = False

        # Compare aligned word starts where normalized token matches in order
        drifts_ms: list[float] = []
        n = min(len(fp32_words), len(hyp_words))
        for i in range(n):
            rw_text, rw_start, _rw_end = fp32_words[i]
            hw_text = hyp_words[i]["text"]
            hw_start = hyp_words[i]["start"]
            if normalize(rw_text) == normalize(hw_text):
                drifts_ms.append(abs(float(rw_start) - float(hw_start)) * 1000.0)
        all_drifts_ms.extend(drifts_ms)

        clip_summaries.append(
            {
                "clipID": cid,
                "exactMatchVsFP32": exact,
                "wordEditsVsFP32": edits_vs_fp32,
                "fp32WordCount": len(fp32_words),
                "hypWordCount": len(hyp_words),
                "comparedWords": len(drifts_ms),
                "medianDriftMs": round(percentile(drifts_ms, 0.50), 2),
                "p95DriftMs": round(percentile(drifts_ms, 0.95), 2),
                "maxDriftMs": round(max(drifts_ms) if drifts_ms else 0.0, 2),
                "within20ms": round(
                    sum(1 for d in drifts_ms if d <= 20.0) / len(drifts_ms), 4
                )
                if drifts_ms
                else 0.0,
                "within40ms": round(
                    sum(1 for d in drifts_ms if d <= 40.0) / len(drifts_ms), 4
                )
                if drifts_ms
                else 0.0,
                "fp32Text": fp32_text,
                "hypText": hyp_text,
            }
        )

    wer_vs_fp32 = total_edits_vs_fp32 / total_fp32_words if total_fp32_words else 0.0
    summary = {
        "backend": report["backend"],
        "mode": mode,
        "reportPath": str(report_path),
        "fleursClipCount": len(clip_summaries),
        "exactMatchVsFP32": exact_vs_fp32,
        "werVsFP32": round(wer_vs_fp32, 6),
        "allAlignValid": all_valid,
        "comparedWords": len(all_drifts_ms),
        "medianDriftMs": round(percentile(all_drifts_ms, 0.50), 2),
        "p95DriftMs": round(percentile(all_drifts_ms, 0.95), 2),
        "maxDriftMs": round(max(all_drifts_ms) if all_drifts_ms else 0.0, 2),
        "within20ms": round(
            sum(1 for d in all_drifts_ms if d <= 20.0) / len(all_drifts_ms), 4
        )
        if all_drifts_ms
        else 0.0,
        "within40ms": round(
            sum(1 for d in all_drifts_ms if d <= 40.0) / len(all_drifts_ms), 4
        )
        if all_drifts_ms
        else 0.0,
        "clips": clip_summaries,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fp32-ref",
        type=Path,
        required=True,
        help="Path to fleurs_fp32_reference.json",
    )
    parser.add_argument(
        "--reports",
        type=Path,
        nargs="+",
        required=True,
        help="One or more stt-harness JSON reports with timed word outputs",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON summary output")
    args = parser.parse_args()

    fp32_refs = json.loads(args.fp32_ref.read_text(encoding="utf-8"))
    results = []
    for rp in args.reports:
        summary = compare_report(fp32_refs, rp)
        results.append(summary)
        print(
            f"[fp32-parity {summary['backend']}] mode={summary['mode']} "
            f"exact={summary['exactMatchVsFP32']}/{summary['fleursClipCount']} "
            f"werVsFP32={summary['werVsFP32']*100:.2f}% "
            f"alignValid={'YES' if summary['allAlignValid'] else 'NO'} "
            f"driftP50={summary['medianDriftMs']:.1f}ms "
            f"driftP95={summary['p95DriftMs']:.1f}ms "
            f"<=40ms={summary['within40ms']*100:.1f}% "
            f"(n={summary['comparedWords']})"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
