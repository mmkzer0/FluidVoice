# Local STT Baseline Results (Apple M4 Pro, 48 GB RAM)

Recorded on **2026-12-18** against `feat/stt-harness` (based on upstream `altic-dev/FluidVoice` `bfd81e21` / `v1.6.15`, `altic-dev/FluidAudio` `36b301ce`, and `FluidInference/FluidAudio` `7c22cc61` for Nemotron Unified).

All timing benchmarks were executed **strictly serially (one process at a time)** via `Benchmarks/scripts/run_all_benchmarks.py --repeats 3` on macOS 27.0 (Xcode 27.2, Swift 6.4.2), with one unmeasured warmup pass per model before timed collection.

---

## 1. Pinned Corpus & Model Revisions

- **Dataset** (`Benchmarks/dataset/manifest.json`, 11 clips, 16 kHz mono PCM, SHA-256 verified):
  - **4 real human FLEURS EN/DE clips** from `CohereLabs/cohere-transcribe-2.0@e317dfd3` (`human_fleurs_en`, `human_fleurs_de`) paired with official PyTorch FP32 transcripts and word timestamps (`Benchmarks/dataset/fleurs_fp32_reference.json`).
  - **1 real human short English clip** (`human_fluidvoice_check`, from `Sources/Fluid/Resources/speech-model-check.pcm`).
  - **6 deterministic synthetic macOS `say` clips** covering German-English technical code-switching (`denglisch_tts`, 3 clips), English technical vocabulary (`en_tech_tts`, 1 clip), and disfluency/filler removal (`filler_en_tts`, `filler_de_tts`, 2 clips) with separate `reference_verbatim`, `reference_clean`, and `terms` lists.
- **Model pins**: Recorded with exact GitHub/Hugging Face commits and SHA-256 checksums in `Benchmarks/models.lock.json`.
- **Cohere 2B Metal Q8/Q8 export**: Exported locally via `Benchmarks/scripts/export_cohere2_metal_q8.py` from `CohereLabs/cohere-transcribe-2.0@e317dfd3` using `BradleyFarquharson/cohere-metal@03ee5b8c` (`--encoder-quant q8 --decoder-quant q8`, 1,700 tensors, `weights.bin` 2.09 GiB, 384 encoder `i8` + 49 decoder `i8` + FP32 alignment heads).

---

## 2. Q8/Q8 Correctness & Alignment-Head Parity Gate

### 2.1 Cohere 2B Metal `Q4B16/Q8` vs `Q8/Q8` (`stt-harness parity`, all 11 clips)

| Mode | Exact Text Matches | Q4B16 Aggregate WER | Q8/Q8 Aggregate WER | Monotonic & Valid Alignment | Median Start Drift | P95 Start Drift |
|---|---:|---:|---:|---|---:|---:|
| `verbatim` | 10 / 11 | 7.49% | 7.49% | YES (0 capped, 0 untimed) | 0.0 ms | 0.0 ms |
| `clean` | 10 / 11 | 7.75% | 7.75% | YES (0 capped, 0 untimed) | 0.0 ms | 0.0 ms |

The single normalized text difference across all 11 clips is on the volcano name in `fleurs_de_de-1919__row_000298`: `q4b16` predicted `"Ngiriragongo"`, whereas `q8` matched official PyTorch FP32 (`"Nyaragongo"`).

### 2.2 Parity vs Official PyTorch FP32 Reference (`verify_fp32_parity.py`, 4 human FLEURS EN/DE clips)

| Backend | Mode | Exact Match vs FP32 | WER vs FP32 | Align Valid | Aligned Words | Median Drift | P95 Drift | Within 20 ms | Within 40 ms |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `cohere-2b-metal-q8` | verbatim / clean | **3 / 4** | **0.90%** | YES | 106 | **0.0 ms** | **0.0 ms** | **99.1%** | **99.1%** |
| `cohere-2b-metal-q4b16` | verbatim / clean | 2 / 4 | 1.80% | YES | 105 | 0.0 ms | 0.0 ms | 98.1% | 99.1% |
| `cohere-nano-metal-q8` | verbatim / clean | 2 / 4 | 5.41% | YES | 104 | 0.0 ms | 40.0 ms | 85.6% | 93.3% |
| `cohere-nano-coreml` | verbatim / clean | 2 / 4 | 5.41% | YES | 104 | 0.0 ms | 60.0 ms | 84.6% | 91.3% |

On two FLEURS clips (`fleurs_de_de-1756__row_000453` and `fleurs_en_us-1671__row_000110`), `cohere-2b-metal-q8` achieved character-identical transcripts and **0.0 ms max start drift** across every word vs PyTorch FP32.

---

## 3. Uncontended Serial Benchmark Results (All Backends)

### 3.1 Throughput, Latency, Accuracy, Memory & Task Energy

| Backend | Mode / Lang | Cold Load (ms) | Warm p50 (ms) | Warm p95 (ms) | RTFx | Agg WER | Agg CER | Tech Term Recall | Peak Dirty Footprint (MB) | Max RSS (MB) | Task Energy (mJ/s audio) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cohere-2b-metal-q8` | verbatim | 139 | 166.4 | 477.4 | **61.4x** | 7.49% | 2.31% | **83.8%** | **319** | 111 | 2.4 |
| `cohere-2b-metal-q8` | clean | 96 | 161.4 | 453.4 | **62.2x** | 7.75% | 2.29% | **83.8%** | **313** | 105 | 2.7 |
| `cohere-2b-metal-q4b16` | verbatim | 330 | 181.1 | 455.4 | 59.1x | 7.49% | 2.43% | 83.8% | 2,189 | 107 | 3.4 |
| `cohere-2b-metal-q4b16` | clean | 278 | 168.8 | 468.6 | 59.2x | 7.75% | 2.42% | 83.8% | 2,191 | 109 | 2.0 |
| `cohere-nano-metal-q8` | verbatim | 910 / 78* | **54.5** | 118.7 | **206.7x** | **7.12%** | **2.19%** | 78.4% | 279 | 88 | 3.7 |
| `cohere-nano-metal-q8` | clean | 78 | **53.6** | 119.7 | **208.8x** | 7.75% | 2.42% | 78.4% | 276 | 85 | 3.1 |
| `cohere-nano-coreml` | verbatim | 58,152 / 190* | 193.8 | 412.0 | 56.8x | **7.12%** | **2.19%** | 78.4% | 199 | 294 | 31.7 |
| `cohere-nano-coreml` | clean | 190 | 189.6 | 372.6 | 60.1x | 7.75% | 2.42% | 78.4% | 206 | 275 | 36.3 |
| `fluid-speech-pro` | verbatim | 8,311* | 56.8 | **103.4** | **196.3x** | 8.99% | 2.98% | 78.4% | **89** | 652 | 15.0 |
| `nemotron-unified-560ms` | de | 75 | 923.3 | 2,421.2 | 10.8x | **9.74%** | **3.83%** | **75.7%** | **54** | 77 | 56.5 |
| `nemotron-unified-560ms` | en | 71 | 943.6 | 2,405.1 | 10.8x | **9.74%** | **3.83%** | 73.0% | **51** | 76 | 52.7 |
| `nemotron-unified-560ms` | auto | 7,114 / 75* | 931.2 | 2,598.5 | 10.4x | 10.11% | 3.89% | 73.0% | 65 | 644 | 52.2 |
| `nemotron-unified-1120ms` | de | 72 | 300.2 | 714.7 | **34.1x** | 10.11% | 3.89% | 73.0% | **53** | 75 | **21.8** |
| `nemotron-unified-1120ms` | auto | 7,244 / 72* | 283.3 | 713.5 | **34.4x** | 12.36% | 5.05% | 70.3% | 68 | 647 | **22.8** |
| `nemotron-3.5-streaming320` | clip-lang | 164 | 444.4 | 1,053.0 | 24.0x | 36.33% | 13.56% | 43.2% | 80 | 129 | 159.7 |
| `nemotron-3.5-streaming320` | auto | 13,883 / 164* | 441.1 | 1,094.0 | 21.0x | 41.95% | 21.16% | 43.2% | 107 | 682 | 156.7 |

Notes on measurements:
- `*` First-ever CoreML/ANE or Metal shader cache compilation occurs once per model on a cold machine (e.g., 58.1 s for `cohere-nano-coreml`, ~7-14 s for Fluid Speech Pro / Nemotron); subsequent cold process starts load from cache in 71-190 ms.
- `Peak Dirty Footprint (MB)` is `task_vm_info.ledger_phys_footprint_peak`. File-backed `mmap` read-only weights (2.09 GiB for `cohere-2b-metal-q8`, 516 MB for `cohere-nano-metal-q8`) live in clean purgeable page cache and do not inflate dirty `phys_footprint`.
- `Task Energy (mJ/s audio)` is derived from `task_power_info_v2.task_energy` over the warm pass. It captures per-task CPU/ANE accounting accurately but under-reports discrete GPU rail power on Metal workloads compared to system-wide `powermetrics`; treat Metal vs CoreML energy numbers as task-level rather than wall-socket comparisons.

### 3.2 Per-Category WER Breakdown

| Backend | Mode | FLEURS DE | FLEURS EN | Short EN | Denglisch TTS | EN Tech TTS | Filler EN | Filler DE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cohere-2b-metal-q8` | verbatim | 10.6% | 7.9% | 0.0% | **7.1%** | **12.5%** | 0.0% | 6.2% |
| `cohere-2b-metal-q8` | clean | 10.6% | 7.9% | 0.0% | **7.1%** | **12.5%** | 7.7% | **0.0%** |
| `cohere-2b-metal-q4b16` | verbatim | 10.6% | 7.9% | 0.0% | **7.1%** | **12.5%** | 0.0% | 6.2% |
| `cohere-nano-metal-q8` | verbatim | **4.3%** | 7.9% | 0.0% | 9.4% | 12.5% | 0.0% | 6.2% |
| `cohere-nano-coreml` | verbatim | **4.3%** | 7.9% | 0.0% | 9.4% | 12.5% | 0.0% | 6.2% |
| `fluid-speech-pro` | verbatim | **2.1%** | 9.5% | 0.0% | 10.6% | 16.7% | 0.0% | 25.0% |
| `nemotron-unified-560ms` | de | **2.1%** | 9.5% | 0.0% | 11.8% | 16.7% | 5.6% | 25.0% |
| `nemotron-unified-560ms` | auto | **2.1%** | 9.5% | 0.0% | 14.1% | 12.5% | 5.6% | 25.0% |
| `nemotron-unified-1120ms` | de | 4.3% | 7.9% | 0.0% | 12.9% | 16.7% | 5.6% | 25.0% |
| `nemotron-3.5-streaming320` | clip-lang | 25.5% | 31.7% | 21.4% | 52.9% | 25.0% | 22.2% | 43.8% |

### 3.3 Stage Breakdown & Streaming Dictation Latency

| Backend | Mean Encoder (ms) | Mean Decoder (ms) | Mean Timing Heads (ms) | Streaming First Partial Compute (ms) | Streaming Finalization (ms) |
|---|---:|---:|---:|---:|---:|
| `cohere-2b-metal-q8` (clean) | 130.5 | 41.5 | 2.7 | 39.7 | 107.0 |
| `cohere-2b-metal-q4b16` (clean) | 133.6 | 45.9 | 4.1 | 42.6 | 114.4 |
| `cohere-nano-metal-q8` (clean) | 26.3 | 22.8 | 2.0 | **10.0** | **28.9** |
| `cohere-nano-coreml` (clean) | 41.2 | 135.3 | 8.9 | 38.4 | 47.9 |
| `nemotron-unified-560ms` (de) | n/a | n/a | n/a | 14.7 | **15.1** |
| `nemotron-unified-1120ms` (de) | n/a | n/a | n/a | 16.4 | 17.5 |
| `nemotron-3.5-streaming320` (clip-lang) | 321.7 | 146.5 | n/a | 13.7 | 14.6 |

---

## 4. Verified Accelerator Placement (`stt-harness placement`, `MLComputePlan`)

Apple's native `MLComputePlan` API confirms exact per-operation compute placement for every CoreML component under its production `MLComputeUnits` configuration:

| Backend | Component | Requested Units | Ops (ANE / GPU / CPU) | Estimated Cost Share (ANE / GPU / CPU) |
|---|---|---|---:|---:|
| `cohere-nano-coreml` | `CohereSubsampler.mlmodelc` | `cpuAndNeuralEngine` | 43 / 0 / 74 | **100.0% / 0.0% / 0.0%** |
| `cohere-nano-coreml` | `CohereEncoder1..4.mlmodelc` | `cpuAndNeuralEngine` | 3,436 / 0 / 3,336 | **100.0% / 0.0% / 0.0%** |
| `cohere-nano-coreml` | `CohereCrossKV.mlmodelc` | `cpuAndNeuralEngine` | 67 / 0 / 68 | **100.0% / 0.0% / 0.0%** |
| `cohere-nano-coreml` | `CohereDecoderVerify.mlmodelc` | `cpuAndNeuralEngine` | 526 / 0 / 609 | **76.8% / 0.0% / 23.2%** |
| `cohere-nano-coreml` | `CohereTimingHeads.mlmodelc` | `cpuAndNeuralEngine` | 0 / 0 / 227 | 0.0% / 0.0% / 100.0% |
| `fluid-speech-pro` | `Encoder.mlmodelc` | `cpuAndNeuralEngine` | 1,440 / 0 / 1,854 | **100.0% / 0.0% / 0.0%** |
| `fluid-speech-pro` | `Decoder` + `JointDecision` + `ProPreprocessor` | `cpuOnly` | 0 / 0 / 216 | 0.0% / 0.0% / 100.0% |
| `nemotron-3.5-streaming320` | `encoder.mlpackage` | `cpuAndNeuralEngine` | 1,979 / 0 / 3,166 | **99.6% / 0.0% / 0.4%** |
| `nemotron-unified-0.6b` | `encoder_streaming_70_2_5_int8.mlmodelc` | `cpuAndNeuralEngine` | 1,401 / 0 / 2,114 | **99.8% / 0.0% / 0.2%** |
| `nemotron-unified-0.6b` | `encoder_streaming_70_7_7_int8.mlmodelc` | `cpuAndNeuralEngine` | 1,401 / 0 / 2,114 | **99.6% / 0.0% / 0.4%** |
| `nemotron-unified-0.6b` | `encoder_int8.mlmodelc` (offline) | `cpuAndNeuralEngine` | 1,404 / 0 / 2,110 | **100.0% / 0.0% / 0.0%** |
| `nemotron-unified-0.6b` | `decoder` + `joint_decision_single_step` | `cpuOnly` | 0 / 0 / 118 | 0.0% / 0.0% / 100.0% |

Key takeaway: **Every CoreML encoder runs 99.6% to 100.0% on the Apple Neural Engine with 0.0% GPU usage**, leaving the M4 Pro GPU completely free for concurrent local LLM workloads. All `CohereV2Metal` backends run on Metal 4 GPU (verified via non-zero `MTLCommandBuffer` GPU encoder/decoder timings).

---

## 5. Key Findings & Architectural Decisions

1. **Cohere 2B Metal `Q8/Q8` strictly dominates `Q4B16/Q8` on 48 GB M4 Pro**:
   - In `CohereV2Metal/Engine.swift`, Macs with `>= 32 GiB` GPU working set automatically pre-expand `q4b16` encoder weights into a ~1.95 GB anonymous private `int8` GPU buffer at load time (`afterLoad = 2,009 MB`, `peak = 2,191 MB`, `+180 ms` cold load).
   - Native `Q8/Q8` runs the exact same Metal 4 `int8` GEMM kernels directly against zero-copy `mmap` weights (`peak = 313-319 MB` dirty footprint, 6.9x lower), loads 2.5x faster (`96-139 ms`), runs slightly faster (`61.4-62.2x` vs `59.1-59.2x RTFx`), and cuts FP32 divergence in half (`0.90%` vs `1.80%` WER vs FP32; `3/4` vs `2/4` bit-exact FLEURS matches).
   - **Recommendation**: Keep `q4b16` as the upstream-compatible default for new installations, and select `Q8/Q8` (`cohere-asr-v2-2b-metal-q8`) as the personal Quality profile on M4 Pro.

2. **Cohere Clean mode works without a post-processing LLM**:
   - On `filler_en_01` and `filler_de_01`, Cohere 2B Clean mode stripped all disfluencies (`"Um"`, `"uh"`, `"äh"`, `"ähm"`) and stutters (`"the, the"`, `"die die"`), driving `filler_de_01` WER to `0.0%` (`filler_en_01` kept leading `"So"`, giving 7.7% vs our strict reference without `"So"`). Cohere Nano kept one duplicate `"die"` on `filler_de_01` (8.3% clean WER) while stripping all `"äh"`/`"ähm"`.

3. **Cohere Nano: CoreML/ANE vs Metal Q8 trade-off**:
   - Identical accuracy (`7.12%` verbatim WER, `78.4%` tech-term recall).
   - `cohere-nano-metal-q8` is **3.5x faster** (`208.8x RTFx`, `53.6 ms` p50, `10.0 ms` first partial, `28.9 ms` finalization) because `cohere-nano-coreml` spends `135-143 ms` in its CoreML decoder loop vs `23 ms` on Metal 4.
   - `cohere-nano-coreml` uses **0.0% GPU** (`100% ANE` encoder + `76.8% ANE` decoder) at `60x RTFx` -- ideal when a local LLM is saturating the GPU.

4. **Fluid Speech Pro is the fastest zero-GPU ANE batch model**:
   - **196.3x RTFx**, `56.8 ms` p50, `103.4 ms` p95, `89 MB` peak dirty footprint, **100.0% ANE encoder / 0.0% GPU**, `2.1%` FLEURS DE WER, `78.4%` tech-term recall (`8.99%` aggregate WER, slightly behind Cohere 2B on Denglisch 10.6% vs 7.1%).

5. **Live Streaming Winner: Nemotron Labs Unified 0.6B decisively beats Nemotron 3.5 Streaming 320ms**:
   - Upstream `nemotron-3.5-streaming320` suffered severe onset word drops and Denglisch garbling (`36.3%` clip-lang / `41.95%` auto WER, `43.2%` tech-term recall, `157-160 mJ/s` task energy).
   - `nemotron-unified-0.6b` delivered **9.74-10.11% WER** (`560ms` `de`/`auto`), `73.0-75.7%` tech-term recall, `14.7 ms` first-partial compute, `15.1 ms` finalization, `51-65 MB` peak dirty footprint, and **99.8% ANE / 0.0% GPU**.
   - Even better, `nemotron-unified-560ms` with `lang=auto` (`10.11%` WER) came within 0.37 pp of explicit `lang=de` (`9.74%`), handling EN/DE/Denglisch cleanly without manual language switching. `1120ms` (`de`) cuts compute energy by 2.6x (`21.8 mJ/s`, `34.1x RTFx`) at `10.11%` WER.
   - **Next integration decision**: Adopt **Nemotron Labs Unified 0.6B (560 ms / 1120 ms INT8 CoreML/ANE)** as the Live streaming default (or hybrid Live Nemotron Unified + post-utterance Cohere 2B Q8/Q8 refinement) rather than upstream Nemotron 3.5 Streaming 320ms.

---

## 6. Phase 2 A/B ANE Optimization & Runtime Telemetry (`repeats=5`)

Run serially on the same M4 Pro (48 GB, macOS 27.0) with 11 clips x 5 warm repeats (55 warm trials per backend) via `Benchmarks/scripts/run_ab_perf_pass.py`, separating private dirty footprint (`phys_footprint`) from file-backed `mmap` weights and recording runtime `CPU / Wall` ratio (lower indicates more off-CPU ANE/GPU execution).

### 6.1 Paired A/B: Nemotron Unified 0.6B (Preallocated `MLMultiArray` + `outputBackings` + `vDSP`)

Baseline (`nemotron-unified-bench`, per-chunk allocation) vs optimized (`NemotronUnifiedOptRunner` / `NemotronUnifiedEngine` pattern: preallocated reusable `MLMultiArray` inputs, preallocated `outputBackings` for encoder/decoder/joint, `vDSP` vectorized transpose and standardization, reusable rolling window scratch buffer):

| Tier / Language | Exact Text Parity | WER | p50 (ms) | p95 (ms) | Aggregate RTFx | Paired Clip Speedup (geomean / min..max) | Peak Dirty (MB) | Task Energy (mJ/s) | Candidate Stage Split (`mel` / `ANE enc` / `CPU dec`) | Runtime `CPU/Wall` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `560ms` (`auto`) | **11/11** | `10.11% -> 10.11%` | `896.0 -> 885.5` (`-1.2%`) | `2333.8 -> 2264.4` (`-3.0%`) | `10.95x -> 11.11x` | **1.037x** (`1.020x..1.067x`) | `53.4 -> 65.0` (`+11.6`) | `62.1 -> 50.7` (**-18.3%**) | `79.9 ms` (7.4%) / `947.8 ms` (88.0%) / `49.4 ms` (4.6%) | **0.20** |
| `1120ms` (`de`) | **11/11** | `10.11% -> 10.11%` | `284.8 -> 277.9` (`-2.4%`) | `727.0 -> 700.5` (`-3.6%`) | `33.64x -> 34.56x` | **1.035x** (`1.014x..1.072x`) | `56.2 -> 66.3` (`+10.1`) | `22.6 -> 20.0` (**-11.8%**) | `24.6 ms` (7.1%) / `289.0 ms` (83.5%) / `32.6 ms` (9.4%) | **0.24** |

Key takeaways:
- Every single clip (11/11 on both tiers) ran faster with **exact character-for-character transcript parity**.
- Task energy dropped **18.3%** (`560ms`) and **11.8%** (`1120ms`) by removing per-chunk heap/`MLMultiArray` churn and scalar mel loops, at a flat `+10-12 MB` preallocated buffer cost.
- Stage profiling proves **83.5-88.0%** of total wall time is spent inside the ANE encoder (`mel` is only `7.1-7.4%`, CPU RNNT decode is `4.6-9.4%`). Therefore, further CPU-side micro-tuning has bounded returns (~7% ceiling on mel); the architectural lever for Live streaming latency/energy is tier choice (`560ms` vs `1120ms`) and Hybrid Live+Cohere2 refinement.
- Cold load on `NemotronUnifiedOptRunner` (`8.0-8.5 s`) reflects initial CoreML/ANE plan specialization for explicit `.cpuAndNeuralEngine` vs the `.all` cache warmed by `nemotron-unified-bench` (`167-177 ms`); subsequent warm process loads reuse the compiled ANE cache.

### 6.2 Locked Profiles: Dirty Footprint vs Mmap Weights & Runtime Off-CPU Ratio (`repeats=5`)

| Profile / Backend | Mode | p50 (ms) | p95 (ms) | RTFx | Dirty Footprint (MB) | File-Backed Mmap Weights (MB) | Runtime `CPU / Wall` | Task Energy (mJ/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Quality (`cohere-2b-metal-q8`) | `clean` | 172.1 | 480.5 | 59.7x | **312** | **2,139** | **0.03** (97% off-CPU Metal GPU) | 1.5 |
| Turbo GPU (`cohere-nano-metal-q8`) | `clean` | 55.6 | 125.9 | 200.5x | **281** | **490** | **0.08** (92% off-CPU Metal GPU) | 1.4 |
| Balanced (`cohere-nano-coreml`) | `clean` | 197.7 | 376.7 | 60.3x | **207** | 0 (ANE/CoreML service) | **0.27** (73% off-CPU ANE) | 14.2 |
| Turbo (`fluid-speech-pro`) | `verbatim` | 55.3 | 105.1 | 194.1x | **85** | 0 (ANE/CoreML service) | 0.94 (fast 55 ms ANE + multi-threaded preproc) | 14.2 |
| Live 560ms (`nemotron-unified-560ms-opt`) | `verbatim` | 885.5 | 2264.4 | 11.1x | **65** | 0 (ANE/CoreML service) | **0.20** (80% off-CPU ANE) | 50.7 |
| Live 1120ms (`nemotron-unified-1120ms-opt`) | `verbatim` | 277.9 | 700.5 | 34.6x | **66** | 0 (ANE/CoreML service) | **0.24** (76% off-CPU ANE) | 20.0 |

Note on `mmap`: Metal backends directly `mmap` their `.safetensors` weights into the app process (file-backed clean pages counted separately from private dirty `phys_footprint`). CoreML ANE backends delegate weight residency to `aned`/CoreML system services, so process-local `mmap` is `0 MB` while on-disk `.mlmodelc` footprints are `508 MB` (Cohere Nano), `652 MB` (Fluid Speech Pro), and `~600 MB` (Nemotron Unified 0.6B).
