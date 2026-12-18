#!/usr/bin/env python3
"""Run strictly serial A/B ANE & Metal performance verification (--repeats 5)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "Benchmarks"
MANIFEST = BENCH / "dataset" / "manifest.json"
PRO_PREPROC = ROOT / "Sources" / "Fluid" / "Resources" / "FluidSpeechProPreprocessor.mlpackage"
STT_HARNESS = BENCH / "STTHarness" / ".build" / "release" / "stt-harness"
NEMO_UNIFIED = BENCH / "NemotronUnifiedBench" / ".build" / "release" / "nemotron-unified-bench"
COMPARE_AB = BENCH / "scripts" / "compare_ab.py"
RESULTS = BENCH / "results" / "ab_pass"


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
    RESULTS.mkdir(parents=True, exist_ok=True)
    repeats = "5"

    # Paired A/B: Nemotron Unified 560ms (upstream vs vDSP + preallocated buffers)
    run_step(
        "A (Baseline): Nemotron Unified 560ms auto (repeats=5)",
        [
            str(NEMO_UNIFIED),
            "--manifest", str(MANIFEST),
            "--tier", "560",
            "--language", "auto",
            "--repeats", repeats,
            "--output", str(RESULTS / "baseline-unified-560ms-auto.json"),
        ],
    )
    run_step(
        "B (Optimized): Nemotron Unified 560ms auto (repeats=5)",
        [
            str(STT_HARNESS), "run",
            "--backend", "nemotron-unified-560ms-opt",
            "--manifest", str(MANIFEST),
            "--language", "auto",
            "--repeats", repeats,
            "--output", str(RESULTS / "opt-unified-560ms-auto.json"),
        ],
    )

    # Paired A/B: Nemotron Unified 1120ms (upstream vs vDSP + preallocated buffers)
    run_step(
        "A (Baseline): Nemotron Unified 1120ms de (repeats=5)",
        [
            str(NEMO_UNIFIED),
            "--manifest", str(MANIFEST),
            "--tier", "1120",
            "--language", "de",
            "--repeats", repeats,
            "--output", str(RESULTS / "baseline-unified-1120ms-de.json"),
        ],
    )
    run_step(
        "B (Optimized): Nemotron Unified 1120ms de (repeats=5)",
        [
            str(STT_HARNESS), "run",
            "--backend", "nemotron-unified-1120ms-opt",
            "--manifest", str(MANIFEST),
            "--language", "de",
            "--repeats", repeats,
            "--output", str(RESULTS / "opt-unified-1120ms-de.json"),
        ],
    )

    # Runtime CPU/Wall & dirty/mmap telemetry on our other locked profiles (repeats=5)
    for backend, extra in (
        ("cohere-2b-metal-q8", ["--mode", "clean", "--timed"]),
        ("cohere-nano-coreml", ["--mode", "clean", "--timed"]),
        ("cohere-nano-metal-q8", ["--mode", "clean", "--timed"]),
        ("fluid-speech-pro", ["--pro-preprocessor", str(PRO_PREPROC)]),
    ):
        run_step(
            f"Telemetry pass (repeats=5): {backend}",
            [
                str(STT_HARNESS), "run",
                "--backend", backend,
                "--manifest", str(MANIFEST),
                "--repeats", repeats,
                *extra,
                "--output", str(RESULTS / f"telemetry-{backend}.json"),
            ],
        )

    # Paired A/B summary
    run_step(
        "Compare A/B: Nemotron Unified 560ms",
        [
            sys.executable, str(COMPARE_AB),
            "--baseline", str(RESULTS / "baseline-unified-560ms-auto.json"),
            "--candidate", str(RESULTS / "opt-unified-560ms-auto.json"),
            "--label", "Nemotron Unified 560ms (auto, 11 clips x 5 repeats = 55 trials)",
        ],
    )
    run_step(
        "Compare A/B: Nemotron Unified 1120ms",
        [
            sys.executable, str(COMPARE_AB),
            "--baseline", str(RESULTS / "baseline-unified-1120ms-de.json"),
            "--candidate", str(RESULTS / "opt-unified-1120ms-de.json"),
            "--label", "Nemotron Unified 1120ms (de, 11 clips x 5 repeats = 55 trials)",
        ],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
