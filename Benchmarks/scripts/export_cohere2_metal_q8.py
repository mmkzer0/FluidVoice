#!/usr/bin/env python3
"""Offline Q8/Q8 Metal 4 export for Cohere Transcribe 2 (2B) with alignment heads.

Uses pinned upstream commits:
- CohereLabs/cohere-transcribe-2.0 @ e317dfd3fbb332e2478a9d8f6672a5a73731ce6b
- BradleyFarquharson/cohere-metal @ 03ee5b8c0597c8bd414875944ddacbac96985d58

Outputs a self-contained FluidAudio Metal bundle at
~/Library/Application Support/FluidAudio/Models/cohere-asr-v2-2b-metal-q8
by copying shared host files from cohere-asr-v2-2b-metal-q4b16 and writing
a validated manifest with metal.encoder_weights = "q8".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

COHERE_REPO = "CohereLabs/cohere-transcribe-2.0"
COHERE_REVISION = "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b"
COHERE_METAL_COMMIT = "03ee5b8c0597c8bd414875944ddacbac96985d58"
EXPORT_PY_URL = (
    f"https://raw.githubusercontent.com/BradleyFarquharson/cohere-metal/"
    f"{COHERE_METAL_COMMIT}/tools/export.py"
)

SHARED_HOST_FILES = (
    "ctc_vocab.json",
    "mel_filters.bin",
    "tokenizer.json",
    "tokenizer_config.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def patch_export_for_2b_q8_alignment(source: str) -> str:
    old = '    has_align = (bundle == "nano" and not args.skip_alignment'
    new = '    has_align = ((bundle == "nano" or args.encoder_quant == "q8") and not args.skip_alignment'
    if old not in source:
        raise RuntimeError("Could not locate has_align guard in pinned export.py")
    return source.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path.home() / "Library/Application Support/FluidAudio/Models",
    )
    parser.add_argument(
        "--lock-out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models.lock.json",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    q4_dir = args.models_root / "cohere-asr-v2-2b-metal-q4b16"
    q8_dir = args.models_root / "cohere-asr-v2-2b-metal-q8"

    if not (q4_dir / "cohere_v2.json").is_file():
        raise RuntimeError(
            f"Missing baseline Q4B16 host folder at {q4_dir}. Run fetch_baselines.py first."
        )

    if q8_dir.exists() and not args.force:
        print(f"[skip] {q8_dir} already exists (pass --force to re-export)", flush=True)
        return 0

    from huggingface_hub import snapshot_download

    print(f"[snapshot] {COHERE_REPO}@{COHERE_REVISION[:12]}", flush=True)
    snapshot_dir = Path(
        snapshot_download(repo_id=COHERE_REPO, revision=COHERE_REVISION)
    )

    with tempfile.TemporaryDirectory(prefix="fv-cohere2-q8-") as tmp:
        tmp_path = Path(tmp)
        export_script = tmp_path / "export.py"
        with urllib.request.urlopen(EXPORT_PY_URL, timeout=60) as resp:
            raw_source = resp.read().decode("utf-8")
        export_script.write_text(patch_export_for_2b_q8_alignment(raw_source), encoding="utf-8")

        raw_out = tmp_path / "exported"
        print("[export] running export.py --encoder-quant q8 --decoder-quant q8", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(export_script),
                "--model-dir",
                str(snapshot_dir),
                "--out",
                str(raw_out),
                "--encoder-quant",
                "q8",
                "--decoder-quant",
                "q8",
            ],
            check=True,
        )

        index_path = raw_out / "index.json"
        weights_path = raw_out / "weights.bin"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        cfg = index["config"]

        # Verify quantization counts and alignment head presence
        enc_i8_count = sum(
            1
            for name, entry in index["tensors"].items()
            if name.startswith("enc.") and entry["dtype"] == "i8"
        )
        dec_i8_count = sum(
            1
            for name, entry in index["tensors"].items()
            if name.startswith("dec.") and entry["dtype"] == "i8"
        )
        if enc_i8_count != 48 * 8:
            raise RuntimeError(f"Expected 384 i8 encoder matrices (48x8), got {enc_i8_count}")
        if dec_i8_count < 8 * 6:
            raise RuntimeError(f"Expected >= 48 i8 decoder matrices, got {dec_i8_count}")
        if "align" not in cfg or not cfg["align"]:
            raise RuntimeError("Alignment heads missing from exported Q8/Q8 config")

        manifest = json.loads((q4_dir / "cohere_v2.json").read_text(encoding="utf-8"))
        for source_key, target_key in (
            ("ctc_layer", "timestamp_layer"),
            ("boundary_layer", "boundary_layer"),
            ("classes", "ctc_classes"),
            ("blank", "blank"),
        ):
            if cfg["align"][source_key] != manifest["timing"][target_key]:
                raise RuntimeError(
                    f"Alignment mismatch for {source_key}: {cfg['align'][source_key]} vs {manifest['timing'][target_key]}"
                )

        manifest["engine"] = "metal"
        manifest["metal"] = {
            "weights": "weights.bin",
            "index": "index.json",
            "encoder_weights": "q8",
            "decoder_weights": "q8",
            "source": f"{COHERE_REPO} {COHERE_REVISION} exported with cohere-metal {COHERE_METAL_COMMIT} (q8/q8 + word timing heads)",
        }

        stage = tmp_path / "bundle"
        stage.mkdir(parents=True, exist_ok=True)
        for name in SHARED_HOST_FILES:
            shutil.copy2(q4_dir / name, stage / name)
        shutil.copy2(index_path, stage / "index.json")
        shutil.move(str(weights_path), str(stage / "weights.bin"))
        (stage / "cohere_v2.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        weights_bytes = (stage / "weights.bin").stat().st_size
        weights_sha = sha256_file(stage / "weights.bin")

        if q8_dir.exists():
            backup = q8_dir.with_name(f"{q8_dir.name}.old")
            shutil.move(str(q8_dir), str(backup))
        shutil.move(str(stage), str(q8_dir))

    print(
        f"[ok] exported Q8/Q8 bundle to {q8_dir} "
        f"(weights.bin={weights_bytes / (1024**3):.2f} GiB, enc_i8={enc_i8_count}, dec_i8={dec_i8_count})",
        flush=True,
    )

    if args.lock_out.parent.exists():
        lock_data: dict[str, object] = {}
        if args.lock_out.exists():
            lock_data = json.loads(args.lock_out.read_text(encoding="utf-8"))
        models = lock_data.setdefault("models", {})
        assert isinstance(models, dict)
        models["cohere-v2-metal-q8"] = {
            "id": "cohere-v2-metal-q8",
            "repo": COHERE_REPO,
            "revision": COHERE_REVISION,
            "exporter_commit": COHERE_METAL_COMMIT,
            "encoder_quant": "q8",
            "decoder_quant": "q8",
            "alignment_heads": True,
            "weights_bytes": weights_bytes,
            "weights_sha256": weights_sha,
            "path": str(q8_dir),
            "status": "exported",
        }
        args.lock_out.write_text(json.dumps(lock_data, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
