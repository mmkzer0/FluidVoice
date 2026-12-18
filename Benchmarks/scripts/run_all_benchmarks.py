#!/usr/bin/env python3
"""Run the full local STT parity gate and uncontended serial benchmark sweep.

Executes strictly one process at a time to eliminate GPU/ANE/memory contention.
Outputs deterministic JSON reports under `Benchmarks/results/`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "Benchmarks"
MANIFEST = BENCH / "dataset" / "manifest.json"
FP32_REF = BENCH / "dataset" / "fleurs_fp32_reference.json"
PRO_PREPROC = ROOT / "Sources" / "Fluid" / "Resources" / "FluidSpeechProPreprocessor.mlpackage"
STT_HARNESS = BENCH / "STTHarness" / ".build" / "release" / "stt-harness"
NEMO_UNIFIED = BENCH / "NemotronUnifiedBench" / ".build" / "release" / "nemotron-unified-bench"
VERIFY_FP32 = BENCH / "scripts" / "verify_fp32_parity.py"
RESULTS = BENCH / "results"


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n=== {label} ===", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, check=False)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"[FAILED] {label} exited with code {proc.returncode} ({dt:.1f}s)", file=sys.stderr)
        sys.exit(proc.returncode)
    print(f"[DONE] {label} ({dt:.1f}s)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3, help="Warm repeats per clip (default: 3)")
    parser.add_argument("--skip-parity", action="store_true", help="Skip parity subcommands")
    parser.add_argument("--only-parity", action="store_true", help="Run only parity subcommands")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    for binary in (STT_HARNESS, NEMO_UNIFIED):
        if not binary.exists():
            print(f"Missing release binary: {binary}", file=sys.stderr)
            return 2

    if not args.skip_parity:
        for mode in ("verbatim", "clean"):
            run_step(
                f"Parity gate: cohere-2b-metal-q4b16 vs cohere-2b-metal-q8 ({mode})",
                [
                    str(STT_HARNESS),
                    "parity",
                    "--manifest",
                    str(MANIFEST),
                    "--baseline",
                    "cohere-2b-metal-q4b16",
                    "--candidate",
                    "cohere-2b-metal-q8",
                    "--mode",
                    mode,
                    "--output",
                    str(RESULTS / f"parity-q4b16-vs-q8-{mode}.json"),
                ],
            )
    if args.only_parity:
        return 0

    repeats = str(args.repeats)

    # 1. Cohere V2 models (timed + streaming + verbatim/clean)
    cohere_backends = [
        "cohere-2b-metal-q4b16",
        "cohere-2b-metal-q8",
        "cohere-nano-coreml",
        "cohere-nano-metal-q8",
    ]
    cohere_reports: list[Path] = []
    for backend in cohere_backends:
        for mode in ("verbatim", "clean"):
            out = RESULTS / f"{backend}-{mode}.json"
            cohere_reports.append(out)
            run_step(
                f"{backend} ({mode}, timed+streaming)",
                [
                    str(STT_HARNESS),
                    "run",
                    "--backend",
                    backend,
                    "--manifest",
                    str(MANIFEST),
                    "--mode",
                    mode,
                    "--repeats",
                    repeats,
                    "--timed",
                    "--streaming",
                    "--output",
                    str(out),
                ],
            )

    # 2. Official PyTorch FP32 reference alignment & transcript parity
    run_step(
        "Verify Cohere outputs against official PyTorch FP32 reference",
        [
            sys.executable,
            str(VERIFY_FP32),
            "--fp32-ref",
            str(FP32_REF),
            "--reports",
            *[str(p) for p in cohere_reports],
            "--output",
            str(RESULTS / "fp32-reference-parity.json"),
        ],
    )

    # 3. Fluid Speech Pro (CoreML/ANE)
    run_step(
        "fluid-speech-pro (CoreML/ANE)",
        [
            str(STT_HARNESS),
            "run",
            "--backend",
            "fluid-speech-pro",
            "--manifest",
            str(MANIFEST),
            "--repeats",
            repeats,
            "--pro-preprocessor",
            str(PRO_PREPROC),
            "--output",
            str(RESULTS / "fluid-speech-pro.json"),
        ],
    )

    # 4. Nemotron 3.5 Streaming 320ms (auto and clip-language)
    run_step(
        "nemotron-3.5-streaming320 (auto)",
        [
            str(STT_HARNESS),
            "run",
            "--backend",
            "nemotron-3.5-streaming320",
            "--manifest",
            str(MANIFEST),
            "--language",
            "auto",
            "--repeats",
            repeats,
            "--streaming",
            "--output",
            str(RESULTS / "nemotron-3.5-streaming320-auto.json"),
        ],
    )
    run_step(
        "nemotron-3.5-streaming320 (clip language)",
        [
            str(STT_HARNESS),
            "run",
            "--backend",
            "nemotron-3.5-streaming320",
            "--manifest",
            str(MANIFEST),
            "--repeats",
            repeats,
            "--streaming",
            "--output",
            str(RESULTS / "nemotron-3.5-streaming320-cliplang.json"),
        ],
    )

    # 5. Nemotron Labs Unified 0.6B (560ms & 1120ms, auto vs explicit de/en)
    for tier, lang in (("560", "auto"), ("560", "de"), ("560", "en"), ("1120", "auto"), ("1120", "de")):
        run_step(
            f"nemotron-unified-0.6b (tier={tier}ms, lang={lang})",
            [
                str(NEMO_UNIFIED),
                "--manifest",
                str(MANIFEST),
                "--tier",
                tier,
                "--language",
                lang,
                "--repeats",
                repeats,
                "--output",
                str(RESULTS / f"nemotron-unified-{tier}ms-{lang}.json"),
            ],
        )

    print("\nAll serial benchmarks completed cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
