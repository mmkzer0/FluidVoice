#!/usr/bin/env python3
"""Build a pinned, SHA-256-verified STT benchmark dataset (human FLEURS + DE/EN Denglisch).

Combines:
1. Real human FLEURS EN/DE clips from CohereLabs/cohere-transcribe-2.0@e317dfd3fbb332
   (including official PyTorch FP32 verbatim/clean outputs and word timestamps).
2. FluidVoice's bundled real-speech verification recording (speech-model-check.pcm).
3. Controlled DE, EN, Denglisch technical-jargon, and filler/repetition clips rendered
   deterministically via macOS `say` + `ffmpeg` (explicitly tagged `*_tts` so synthetic
   clips are never conflated with human speech WER).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path

COHERE_REV = "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b"
COHERE_BASE_URL = f"https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/{COHERE_REV}/tests"
SAMPLES_JSON_URL = f"https://huggingface.co/CohereLabs/cohere-transcribe-2.0/raw/{COHERE_REV}/tests/samples.json"

TTS_CLIPS = [
    {
        "id": "denglisch_harness_01",
        "voice": "Anna",
        "rate": 185,
        "category": "denglisch_tts",
        "language": "auto",
        "spoken": (
            "Wir testen jetzt unseren lokalen Speech to Text Stack auf dem M4 Pro mit CoreML und Metal. "
            "Der Encoder nutzt Quantization und der KV Cache bleibt für schnellen Prefill im Speicher."
        ),
        "reference_verbatim": (
            "Wir testen jetzt unseren lokalen Speech to Text Stack auf dem M4 Pro mit CoreML und Metal. "
            "Der Encoder nutzt Quantization und der KV Cache bleibt für schnellen Prefill im Speicher."
        ),
        "reference_clean": (
            "Wir testen jetzt unseren lokalen Speech to Text Stack auf dem M4 Pro mit CoreML und Metal. "
            "Der Encoder nutzt Quantization und der KV Cache bleibt für schnellen Prefill im Speicher."
        ),
        "terms": ["Speech to Text", "M4 Pro", "CoreML", "Metal", "Encoder", "Quantization", "KV Cache", "Prefill"],
    },
    {
        "id": "denglisch_systems_02",
        "voice": "Anna",
        "rate": 185,
        "category": "denglisch_tts",
        "language": "auto",
        "spoken": (
            "Beim Benchmarking messen wir die Latenz, den Durchsatz und den Peak Memory Footprint. "
            "Die Shader Pipeline lädt die Gewichte per mmap ohne Python Worker und ohne IPC Overhead."
        ),
        "reference_verbatim": (
            "Beim Benchmarking messen wir die Latenz, den Durchsatz und den Peak Memory Footprint. "
            "Die Shader Pipeline lädt die Gewichte per mmap ohne Python Worker und ohne IPC Overhead."
        ),
        "reference_clean": (
            "Beim Benchmarking messen wir die Latenz, den Durchsatz und den Peak Memory Footprint. "
            "Die Shader Pipeline lädt die Gewichte per mmap ohne Python Worker und ohne IPC Overhead."
        ),
        "terms": ["Benchmarking", "Peak Memory Footprint", "Shader Pipeline", "mmap", "Python Worker", "IPC Overhead"],
    },
    {
        "id": "denglisch_code_switch_03",
        "voice": "Anna",
        "rate": 185,
        "category": "denglisch_tts",
        "language": "auto",
        "spoken": (
            "Bitte prüfe das ABI Layout, die Tokenizer Offsets und ob die Neural Engine wirklich aktiv ist, "
            "damit das lokale LLM parallel auf der GPU laufen kann."
        ),
        "reference_verbatim": (
            "Bitte prüfe das ABI Layout, die Tokenizer Offsets und ob die Neural Engine wirklich aktiv ist, "
            "damit das lokale LLM parallel auf der GPU laufen kann."
        ),
        "reference_clean": (
            "Bitte prüfe das ABI Layout, die Tokenizer Offsets und ob die Neural Engine wirklich aktiv ist, "
            "damit das lokale LLM parallel auf der GPU laufen kann."
        ),
        "terms": ["ABI", "Tokenizer", "Offsets", "Neural Engine", "LLM", "GPU"],
    },
    {
        "id": "en_tech_01",
        "voice": "Samantha",
        "rate": 185,
        "category": "en_tech_tts",
        "language": "en",
        "spoken": (
            "We benchmarked Cohere Transcribe two and Fluid Speech Pro on Apple Silicon. "
            "The FastConformer encoder runs with zero Python dependencies and reports word timestamps."
        ),
        "reference_verbatim": (
            "We benchmarked Cohere Transcribe two and Fluid Speech Pro on Apple Silicon. "
            "The FastConformer encoder runs with zero Python dependencies and reports word timestamps."
        ),
        "reference_clean": (
            "We benchmarked Cohere Transcribe two and Fluid Speech Pro on Apple Silicon. "
            "The FastConformer encoder runs with zero Python dependencies and reports word timestamps."
        ),
        "terms": ["Cohere Transcribe", "Fluid Speech Pro", "Apple Silicon", "FastConformer", "Python", "timestamps"],
    },
    {
        "id": "filler_en_01",
        "voice": "Daniel",
        "rate": 180,
        "category": "filler_en_tts",
        "language": "en",
        "spoken": (
            "Um, so, I think we should, uh, benchmark the, the quantization mode before we, um, optimize the kernel."
        ),
        "reference_verbatim": (
            "Um, so, I think we should, uh, benchmark the, the quantization mode before we, um, optimize the kernel."
        ),
        "reference_clean": (
            "I think we should benchmark the quantization mode before we optimize the kernel."
        ),
        "terms": ["benchmark", "quantization", "kernel"],
    },
    {
        "id": "filler_de_01",
        "voice": "Anna",
        "rate": 180,
        "category": "filler_de_tts",
        "language": "de",
        "spoken": (
            "Ähm, also wir sollten, äh, zuerst die, die Latenz messen, bevor wir, ähm, den Decoder umbauen."
        ),
        "reference_verbatim": (
            "Ähm, also wir sollten, äh, zuerst die, die Latenz messen, bevor wir, ähm, den Decoder umbauen."
        ),
        "reference_clean": (
            "Also wir sollten zuerst die Latenz messen, bevor wir den Decoder umbauen."
        ),
        "terms": ["Latenz", "Decoder"],
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_tts_wav(voice: str, rate: int, text: str, dest_wav: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="fv-tts-") as tmp:
        aiff = Path(tmp) / "speech.aiff"
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(aiff), text], check=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(aiff),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(dest_wav),
            ],
            check=True,
        )


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent.parent
    dataset_root = repo_root / "Benchmarks" / "dataset"
    clips_dir = dataset_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    manifest_clips: list[dict[str, object]] = []
    fp32_refs: dict[str, object] = {}

    # 1. Fetch real human FLEURS EN & DE clips + FP32 PyTorch references
    print("[dataset] fetching Cohere FP32 FLEURS samples.json", flush=True)
    with urllib.request.urlopen(SAMPLES_JSON_URL, timeout=60) as resp:
        samples_doc = json.loads(resp.read().decode("utf-8"))

    for sample in samples_doc["samples"]:
        if sample["language"] not in ("en", "de"):
            continue
        rel_audio = sample["audio"]  # e.g. audio/de_de-1756__row_000453.wav
        filename = f"fleurs_{sample['sample_id']}.wav"
        dest = clips_dir / filename
        if not dest.exists() or sha256_file(dest) != sample["audio_sha256"]:
            url = f"{COHERE_BASE_URL}/{rel_audio}"
            print(f"[dataset] downloading {filename}", flush=True)
            with urllib.request.urlopen(url, timeout=60) as r:
                dest.write_bytes(r.read())
        actual_sha = sha256_file(dest)
        if actual_sha != sample["audio_sha256"]:
            raise RuntimeError(f"Checksum mismatch for {filename}: {actual_sha} != {sample['audio_sha256']}")

        clip_id = f"fleurs_{sample['sample_id']}"
        manifest_clips.append(
            {
                "id": clip_id,
                "path": f"clips/{filename}",
                "sha256": actual_sha,
                "category": f"human_fleurs_{sample['language']}",
                "language": sample["language"],
                "reference_verbatim": sample["reference"],
                "reference_clean": sample["reference"],
                "terms": [],
            }
        )
        fp32_refs[clip_id] = {
            "language": sample["language"],
            "reference": sample["reference"],
            "verbatim_transcript": sample["outputs"]["verbatim"]["transcript"],
            "clean_transcript": sample["outputs"]["clean"]["transcript"],
            "verbatim_words": sample["outputs"]["verbatim"]["words"],
            "clean_words": sample["outputs"]["clean"]["words"],
        }

    # 2. FluidVoice bundled real-speech check PCM -> WAV
    pcm_path = repo_root / "Sources" / "Fluid" / "Resources" / "speech-model-check.pcm"
    if pcm_path.is_file():
        wav_path = clips_dir / "human_fluidvoice_check.wav"
        pcm_bytes = pcm_path.read_bytes()
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_bytes)
        manifest_clips.append(
            {
                "id": "human_fluidvoice_check",
                "path": "clips/human_fluidvoice_check.wav",
                "sha256": sha256_file(wav_path),
                "category": "human_en_short",
                "language": "en",
                "reference_verbatim": "The quick brown fox jumps over the lazy dog near the quiet river bank.",
                "reference_clean": "The quick brown fox jumps over the lazy dog near the quiet river bank.",
                "terms": ["quick", "brown", "fox", "lazy", "dog", "quiet"],
            }
        )

    # 3. Deterministic TTS clips for Denglisch, tech terms, and Clean/Verbatim filler tests
    for item in TTS_CLIPS:
        filename = f"{item['id']}.wav"
        dest = clips_dir / filename
        render_tts_wav(str(item["voice"]), int(item["rate"]), str(item["spoken"]), dest)
        manifest_clips.append(
            {
                "id": item["id"],
                "path": f"clips/{filename}",
                "sha256": sha256_file(dest),
                "category": item["category"],
                "language": item["language"],
                "reference_verbatim": item["reference_verbatim"],
                "reference_clean": item["reference_clean"],
                "terms": item["terms"],
            }
        )

    manifest = {
        "version": 1,
        "description": (
            "Pinned STT benchmark suite: 4 real human FLEURS EN/DE clips (CohereLabs/cohere-transcribe-2.0@"
            f"{COHERE_REV[:12]}), 1 FluidVoice real-speech clip, and 6 deterministic macOS TTS clips for "
            "DE/EN Denglisch technical jargon and Clean vs Verbatim filler removal."
        ),
        "clips": manifest_clips,
    }
    (dataset_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (dataset_root / "fleurs_fp32_reference.json").write_text(
        json.dumps(fp32_refs, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[done] wrote {len(manifest_clips)} clips to {dataset_root / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
