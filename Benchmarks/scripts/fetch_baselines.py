#!/usr/bin/env python3
"""Fetch and verify pinned upstream baseline STT models for M4 Pro benchmarking.

Downloads FluidVoice's pinned archives (verifying SHA-256 before extraction) into
~/Library/Application Support/FluidAudio/Models and downloads the two Nemotron
CoreML repos into ~/Library/Caches, recording exact resolved revisions to
Benchmarks/models.lock.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PinnedArchive:
    model_id: str
    folder_name: str
    url: str
    sha256: str
    expected_bytes: int
    write_parakeet_marker: bool = False


PINNED_ARCHIVES: tuple[PinnedArchive, ...] = (
    PinnedArchive(
        model_id="cohere-v2-metal-q4b16",
        folder_name="cohere-asr-v2-2b-metal-q4b16",
        url="https://models.fluidvoice.com/cohere/v2/cohere-asr-v2-2b-metal-q4b16.tar",
        sha256="88de6eb5c6004f30535e8c1b4d3e5c5f58e3b90d15d8a68c55a05f2e628580a6",
        expected_bytes=1_385_134_080,
    ),
    PinnedArchive(
        model_id="cohere-v2-nano-coreml",
        folder_name="cohere-asr-v2-nano-coreml",
        url="https://models.fluidvoice.com/cohere/v2/cohere-asr-v2-nano-coreml.tar",
        sha256="035235ff44cb9bf84428615c3f1a836b62dd7458eff810bb499cce273963b8e3",
        expected_bytes=402_995_200,
    ),
    PinnedArchive(
        model_id="cohere-v2-nano-metal-q8",
        folder_name="cohere-asr-v2-nano-metal-q8",
        url="https://models.fluidvoice.com/cohere/v2/cohere-asr-v2-nano-metal-q8.tar",
        sha256="d1b5fa8941f964546e6600b53602c99cb72303552d14227cf9652d1ca0a25200",
        expected_bytes=515_668_992,
    ),
    PinnedArchive(
        model_id="fluid-speech-pro-coreml",
        folder_name="fluid-parakeet-pro-coreml",
        url="https://models.fluidvoice.com/parakeet/fluid-pro/1.0.0/fluid-parakeet-pro-coreml.tar",
        sha256="f7af24d8352757b088dd18d150dfbbd2adf37f1d5013ebb036674f507a794333",
        expected_bytes=652_482_560,
        write_parakeet_marker=True,
    ),
)

NEMOTRON_35_REPO = "BarathwajAnandan/nemotron-3.5-asr-streaming320-int8-CoreML"
NEMOTRON_UNIFIED_REPO = "FluidInference/nemotron-labs-unified-asr-0.6b-coreml"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_with_progress(url: str, dest: Path, expected_bytes: int) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "FluidVoice-STTHarness/1.0"})
    downloaded = 0
    last_pct = -1
    with urllib.request.urlopen(req, timeout=120) as response, dest.open("wb") as out:
        while True:
            chunk = response.read(2 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if expected_bytes > 0:
                pct = int(downloaded * 100 / expected_bytes)
                if pct >= last_pct + 10:
                    print(f"  ... {pct}% ({downloaded // (1024 * 1024)} MiB)", flush=True)
                    last_pct = pct


def safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    resolved_dest = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tar:
        members = tar.getmembers()
        for member in members:
            target = (resolved_dest / member.name).resolve()
            if not str(target).startswith(str(resolved_dest)):
                raise RuntimeError(f"Unsafe tar member path: {member.name}")
        tar.extractall(path=resolved_dest, members=members)


def fetch_pinned_archive(item: PinnedArchive, models_root: Path) -> dict[str, object]:
    target_dir = models_root / item.folder_name
    marker_path = target_dir / ".fluidvoice-archive-sha256"
    if target_dir.is_dir() and any(target_dir.iterdir()):
        if item.write_parakeet_marker and not marker_path.exists():
            marker_path.write_text(item.sha256, encoding="utf-8")
        print(f"[skip] {item.model_id} already installed at {target_dir}", flush=True)
        return {
            "id": item.model_id,
            "path": str(target_dir),
            "url": item.url,
            "sha256": item.sha256,
            "expected_bytes": item.expected_bytes,
            "status": "present",
        }

    print(f"[fetch] {item.model_id} -> {target_dir}", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"fv-{item.folder_name}-") as tmp:
        tmp_path = Path(tmp)
        tar_path = tmp_path / f"{item.folder_name}.tar"
        download_with_progress(item.url, tar_path, item.expected_bytes)

        actual_size = tar_path.stat().st_size
        if actual_size != item.expected_bytes:
            raise RuntimeError(
                f"{item.model_id}: size mismatch (got {actual_size}, expected {item.expected_bytes})"
            )

        actual_sha = sha256_file(tar_path)
        if actual_sha != item.sha256:
            raise RuntimeError(
                f"{item.model_id}: SHA-256 mismatch (got {actual_sha}, expected {item.sha256})"
            )

        extract_root = tmp_path / "extracted"
        extract_root.mkdir(parents=True, exist_ok=True)
        safe_extract_tar(tar_path, extract_root)

        candidate = extract_root / item.folder_name
        if not candidate.is_dir():
            top_dirs = [p for p in extract_root.iterdir() if p.is_dir()]
            if len(top_dirs) == 1:
                candidate = top_dirs[0]
            else:
                candidate = extract_root

        models_root.mkdir(parents=True, exist_ok=True)
        shutil.move(str(candidate), str(target_dir))
        if item.write_parakeet_marker:
            marker_path.write_text(item.sha256, encoding="utf-8")

    print(f"[ok] {item.model_id} verified ({item.sha256[:12]})", flush=True)
    return {
        "id": item.model_id,
        "path": str(target_dir),
        "url": item.url,
        "sha256": item.sha256,
        "expected_bytes": item.expected_bytes,
        "status": "downloaded",
    }


def fetch_hf_nemotron(caches_root: Path) -> list[dict[str, object]]:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    results: list[dict[str, object]] = []

    # 1. Nemotron 3.5 streaming 320ms (FluidVoice built-in)
    n35_info = api.model_info(NEMOTRON_35_REPO)
    n35_dir = caches_root / "nemotron-3.5-asr-streaming320-int8-CoreML"
    print(f"[fetch] {NEMOTRON_35_REPO}@{n35_info.sha[:12]} -> {n35_dir}", flush=True)
    snapshot_download(
        repo_id=NEMOTRON_35_REPO,
        revision=n35_info.sha,
        local_dir=str(n35_dir),
    )
    results.append(
        {
            "id": "nemotron-3.5-streaming320-int8",
            "repo": NEMOTRON_35_REPO,
            "revision": n35_info.sha,
            "path": str(n35_dir),
            "status": "downloaded",
        }
    )

    # 2. Nemotron Labs Unified 0.6B CoreML (streaming 560ms + 1120ms int8/fp16 + offline)
    nu_info = api.model_info(NEMOTRON_UNIFIED_REPO)
    nu_dir = caches_root / "nemotron-labs-unified-asr-0.6b-coreml"
    print(f"[fetch] {NEMOTRON_UNIFIED_REPO}@{nu_info.sha[:12]} -> {nu_dir}", flush=True)
    snapshot_download(
        repo_id=NEMOTRON_UNIFIED_REPO,
        revision=nu_info.sha,
        local_dir=str(nu_dir),
        allow_patterns=[
            "config.json",
            "README.md",
            "coreml/metadata.json",
            "coreml/vocab.json",
            "coreml/nemotron_unified_decoder.mlmodelc/**",
            "coreml/nemotron_unified_joint_decision_single_step.mlmodelc/**",
            "coreml/nemotron_unified_encoder_streaming_70_2_5_int8.mlmodelc/**",
            "coreml/nemotron_unified_encoder_streaming_70_7_7_int8.mlmodelc/**",
            "coreml/nemotron_unified_encoder_int8.mlmodelc/**",
        ],
    )
    results.append(
        {
            "id": "nemotron-unified-0.6b-coreml",
            "repo": NEMOTRON_UNIFIED_REPO,
            "revision": nu_info.sha,
            "path": str(nu_dir),
            "status": "downloaded",
        }
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path.home() / "Library/Application Support/FluidAudio/Models",
    )
    parser.add_argument(
        "--caches-root",
        type=Path,
        default=Path.home() / "Library/Caches",
    )
    parser.add_argument(
        "--lock-out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models.lock.json",
    )
    parser.add_argument("--skip-nemotron", action="store_true")
    args = parser.parse_args()

    entries: list[dict[str, object]] = []
    for item in PINNED_ARCHIVES:
        entries.append(fetch_pinned_archive(item, args.models_root))

    if not args.skip_nemotron:
        entries.extend(fetch_hf_nemotron(args.caches_root))

    args.lock_out.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, object] = {}
    if args.lock_out.exists():
        existing = json.loads(args.lock_out.read_text(encoding="utf-8"))
    existing["models"] = {entry["id"]: entry for entry in entries}
    args.lock_out.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {args.lock_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
