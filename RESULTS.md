# RESULTS — clef-flash FP8 single-copy + lm_head, dynamic scale

Scorer: `src/eval_score.py`, two-way `Yes`/`No` likelihood, BenchVul `benchvul_eval.jsonl`
**n = 2,099**. Single card (R9700, gfx1201), single seed (42) unless stated.

## 1. Full TitanVul split (65,802 pairs) — the headline

Recipe (identical to the published gemma-4-12B adapter, except where noted):
LoRA **r = 16, α = 32**, lr 5e-5, warmup 3 %, clip 1.0, grad-accum 8, bs 1, seq 1024,
max-code 900, 1 epoch, seed 42.

| metric | **clef-flash fp8 single + dynamic** | **gemma-4-12B bf16** | Δ |
|---|---:|---:|---:|
| MCC | 0.6360 | **0.7065** | −0.0705 |
| Accuracy | 0.8152 | **0.8514** | −0.0362 |
| F1 | 0.8018 | **0.8586** | −0.0568 |
| ROC-AUC | 0.8862 | **0.9229** | −0.0367 |
| PR-AUC | 0.8848 | **0.9322** | −0.0474 |
| ECE | 0.1594 | 0.1517 | +0.0077 |
| real-world MCC (n=379) | 0.5844 | **0.7587** | −0.1743 |
| synthetic MCC (n=1,720) | 0.6584 | **0.7126** | −0.0542 |

Both rows re-scored with the **same HF scorer** on the same 2,099 prompts.

Cost:

| | clef-flash | gemma-4-12B |
|---|---:|---:|
| wall clock | 708.9 min, **1 card** | 685.0 min, **2 cards (DDP)** |
| throughput | **793 tok/s/card** | 435 tok/s/card |
| peak VRAM | **12.5 GB** | 25.0 GB/card |
| base weights | **7.39 GiB fp8** (6.44 trunk + 0.95 head) | 22.3 GiB bf16 |
| trainable | 18.11 M (0.192 %) | 21.33 M (0.178 %) |
| tokens / steps / updates | 33.72 M / 65,802 / 8,225 | 35.78 M / 32,901×2 / 4,112 |
| skipped batches | 0 | 0 |
| final loss | 0.3247 | 0.324 |

Published gemma card value on Radiance is MCC 0.7181; the same adapter re-scored by this
scorer gives 0.7065 (Δ0.0116), i.e. the known engine offset. Applying the same offset to the
comparison does not change the ordering.

## 2. Data-scale trajectory (same scorer, n = 2,099)

| model | zero-shot | 2,000 pairs | full 65,802 |
|---|---:|---:|---:|
| clef-flash | 0.3687 | 0.4042 | **0.6360** |
| gemma-4-12B | 0.6128¹ | 0.6709² | **0.7065** |

¹ gemma zero-shot measured on Radiance; ² gemma fp8 single+dynamic, 2,000 pairs, HF scorer.

Δ from SFT at full scale: clef-flash **+0.267 MCC**, gemma +0.094.

clef-flash at 2,000 pairs is 0.4042 → the full split is worth **+0.232 MCC** to it, so the
model is data-limited, not broken. It still lands below gemma trained on 2,000 samples and
only 0.023 above gemma's zero-shot.

## 3. clef-flash 2,000-pair run (fp8 single + dynamic), for reference

| metric | value |
|---|---:|
| MCC | 0.4042 |
| Accuracy | 0.7018 |
| F1 | 0.6928 |
| ROC-AUC | 0.7658 |
| PR-AUC | 0.7754 |
| ECE | 0.0717 |
| wall / tok/s / peak | 24.97 min / 681 / 12.3 GB |

## 4. Precision / configuration comparisons on gemma-4-12B (2,000 pairs, n = 2,099)

Carried over from the gemma port (`../pytorch-gemma4-fp8/`), same scorer family:

| config | peak | 2000 steps | vs bf16 | MCC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| bf16 wheel | 26.39 GiB | 31.64 min | 1.000× | 0.6593 | 0.8996 |
| fp8 dual copy | 27.08 GiB | 29.29 min | 1.080× | 0.6618 | 0.9069 |
| fp8 single + lm_head, frozen scale | 18.71 GiB | 30.27 min | 1.045× | 0.6295 | 0.8909 |
| fp8 single + lm_head, dynamic scale | 18.77 GiB | 31.71 min | 0.998× | 0.6767 | 0.9079 |

On the patched fork with the kernel-less fallback the dynamic single-copy config runs at
~566 tok/s; on the fixed clef-flash code path it reaches 717 tok/s (80-step steady state).

## 5. Throughput measurements that drove the fixes

| variant | tok/s | note |
|---|---:|---|
| clef-flash fp8, original code (128 linears, Python fallback) | 238 | 40-step steady state |
| clef-flash fp8, fixed code (248 linears), `--use-kernels off` | 525 | 80 steps |
| clef-flash fp8, fixed code, fused FLA kernel | **717** | 80 steps |
| clef-flash bf16, fork without distributed (fallback) | 128 | 40 steps |
| clef-flash bf16, wheel (fused kernel) | 528 | 40 steps, still warming |
| gemma-4-12B fp8 single dynamic (reference) | 566–596 | 2000 steps |

GPU[0] utilisation (1 Hz, `rocm-smi --showuse`): median **12 %** before the distributed
rebuild, **75 %** after.
