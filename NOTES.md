# NOTES — engineering record

Everything here is measured on the machine described in README.md. Order is chronological
within each section.

## 1. Getting clef-flash to load at all

`AutoProcessor` needs torchvision (image + video processors; no ROCm 7.2 cp313 wheel), so the
text path uses `AutoTokenizer` only. `AutoModelForImageTextToText` loads the checkpoint
(`Qwen3_5ForConditionalGeneration`, 760 tensors, 9.41 B params). The vision tower (0.456 B
params) comes along and is *not* quantised (skipped by name).

The tokenizer's chat template renders and ends at `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
`Yes` → 9175, `No` → 2665, both single tokens. So the project's three-token prompt / two-way
likelihood scorer works unmodified.

## 2. Bug list (all fixed in `src/`)

### 2.1 FP8 coverage — 128 of 248 linears

`enable_fp8_linears` defaulted `plain_patterns=("mlp.gate_proj", "mlp.up_proj",
"mlp.down_proj")`. That is the complete trunk for gemma (q/k/v/o via LoRA base layers + MLP).
For Qwen3.5 it left the **24 linear-attention layers** in bf16:

```
linear_attn.in_proj_qkv   8192 x 4096   x24
linear_attn.in_proj_z     4096 x 4096   x24
linear_attn.out_proj      4096 x 4096   x24
linear_attn.in_proj_a       32 x 4096   x24
linear_attn.in_proj_b       32 x 4096   x24
```

≈1.6 B params of the largest GEMMs after the MLP. Fixed by defaulting to "every frozen trunk
`nn.Linear` minus an explicit skip list" and recording all names in `fp8_stats.json`.

### 2.2 The fix quantised the LoRA adapters (caught immediately)

`peft`'s `lora_A` / `lora_B` are `nn.Linear`, so the new "all linears" rule quantised them:
`trainable 0`, and `cos_min 0.000` (a zero-initialised `lora_B` quantises to all zeros).
Excluded via `requires_grad` and a `"lora_"` name check. `lora_*` must stay bf16.

### 2.3 `quantize_lm_head` never freed the bf16 head

It installed `head._wq` but left `head.weight` in place, so the head cost 2.9 GiB instead of
0.95. Invisible on gemma (tied to `embed_tokens`, which stays bf16 anyway); on clef-flash
`lm_head` and `embed_tokens` are separate 248,320 × 4096 tensors, so the fix frees **1.89 GiB**
(`[fp8] lm_head quantised 248320x4096 -> 0.95 GiB fp8, freed 1.89 GiB bf16`). Tying is detected
at runtime (`model.get_input_embeddings().weight is head.weight`) so gemma stays correct.

### 2.4 Two full fp32 copies during quantisation

`wf = w.to(float32)` plus `wf.t().contiguous()` is 8 bytes/param resident — for the biggest
matrix that is a ~1 GB transient, and it is what set the "after quantise" reservation
(13.6 → 19.4 GiB reserved). `quantize_weight` and `quant_error` are now block-wise
(`CHUNK = 32 M` elements, ~128 MB temporary).

### 2.5 Memory reporting

`enable_fp8_linears` computed `gib = params * 2 / 2**30` regardless of single-copy, which
reported 9.88 GiB when 1-byte weights were 4.94 GiB and hid that only 5.3 B of 9.4 B params
were covered. Now `bytes_per_param = 1 if single_copy else 2`.

### 2.6 Invalid scale pairs were configurable

`_scaled_mm` accepts exactly TensorWise (both scales singleton) or RowWise
(`scale_a (M,1)` **and** `scale_b (1,N)`). `--fp8-w-scale channel` with the default tensor
activation scale produced
`RuntimeError: Invalid scaling configuration ... scale_b.size()=[1, 15360]`. `set_options`
now derives the scheme from `single_copy` / `w_scale` instead of allowing an invalid pair.

### 2.7 selftest assumed two copies

`selftest()` did `wq_kn.t()` unconditionally and crashed in single-copy mode. It now picks
`wq` or `wq_kn.t()` and prints the mode. Measured after the rewrite:

```
[selftest:tensor:1copy:tensor] fwd rel 0.0378 cos 0.996094 | dgrad rel 0.0378
[selftest:tensor:2copy:tensor] fwd rel 0.0378 cos 0.996094 | dgrad rel 0.0378
[selftest:row:2copy:channel]   fwd rel 0.0376 cos 0.996094 | dgrad rel 0.0376
```

### 2.8 `_q` pinned the activation graph

The identity cache held a strong reference to `x`, keeping the activation and its autograd
graph alive for the rest of the step. Now a `weakref.ref(x)`.

### 2.9 `--save-every` counts updates, not steps

A 65,802-step job launched with `--save-every 1000` would not have checkpointed until 1.5 h.
Relaunched with `--save-every 250` (16 checkpoints, first at ~22 min). Verified: `ckpt-250/`
contains `adapter_model.safetensors` (72.5 MB), `optimizer.pt` (145 MB), `sched.pt` and
`state.json` = `{"step": 2000, "upd": 250, "tokens_seen": 1028968}`.

### 2.10 A wrong measurement of mine

I reported "GPU idle 50 % of the time, median 0 %". That averaged `GPU use (%)` over **all
three** entries `rocm-smi` prints (GPU[0] real, GPU[1]/GPU[2] idle iGPU). On GPU[0] only the
figure is median 12 %, p90 97 % — bimodal, not zero. Always filter `GPU\[0\]`.

## 3. The distributed / FLA kernel problem

Symptom: clef-flash trained at 128 tok/s bf16 on the fork versus 1236 tok/s for plain
Qwen3.5-9B earlier, and GPU[0] utilisation swung between 3 % and 100 % (median 12 %).

Cause: the fork was built `USE_DISTRIBUTED=0`
(`torch.distributed.is_available() == False`), so the Hub kernel `kernels-community/fla`
(variant `torch-rocm`, `chunk_gated_delta_rule`) cannot import. Attempts to stub the missing
symbols exposed a chain of real dependencies —
`torch._C._distributed_c10d`, `DeviceMesh`, `Backend`, `fsdp._flat_param`,
`ReduceOp.RedOpType` — i.e. the kernel genuinely needs distributed.
Transformers then silently uses `torch_chunk_gated_delta_rule`, which contains Python loops
(`for i in range(sequence_length)` = 1024 iterations) over 24 layers per microbatch.

Proof by isolation (same recipe): fork+fallback 128 tok/s vs wheel+kernel 528 tok/s.

Fix: rebuild the fork with `USE_DISTRIBUTED=1 USE_GLOO=1`:

```
cd ~/torch-fp8/pytorch
USE_DISTRIBUTED=1 USE_GLOO=1 MAX_JOBS=24 PYTORCH_ROCM_ARCH=gfx1201 .venv/bin/python setup.py develop
# 2845 ninja targets, ~45 min, CPU only
```

`USE_DISTRIBUTED:STRING=1`, `USE_GLOO:BOOL=1` in `build/CMakeCache.txt`. Patch 0001 survives
(row-major mat2 rel-err 0.0381 after the rebuild).

Result: `fla` v3 loads, fp8 single-copy clef-flash **717 tok/s** at 80 steps, GPU[0] median
utilisation **75 %**.

### 3.1 Benchmark trap: lazy autotune

A 40-step run with the kernel enabled reports **172 tok/s** with throughput *rising*
(53 → 93 → 140 tok/s across 10-step intervals). That is Triton/hip autotune compiling on
first shapes, not a slow kernel. At 80 steps it is 717 tok/s. Do not benchmark this model
below ~80 steps.

### 3.2 Escape hatch

`--use-kernels off` passes `use_kernels=False` to `from_pretrained` so a distributed-less
torch build can load Qwen3.5 at all. That is how the pre-rebuild runs were produced.

## 4. Results of the fixes, in order

| stage | linears | allocated after quantise | tok/s | GPU util |
|---|---:|---:|---:|---:|
| original code, fork pre-rebuild | 128 | 13.62 GiB | 238 | median 12 % |
| + coverage/head/chunking fixes | 248 | 10.22 GiB | 525 | median 12 % |
| + `USE_DISTRIBUTED=1` rebuild | 248 | 10.28 GiB | **717** | median **75 %** |

## 5. Full-split run record

`runs/clef_flash_fp8_single_dyn_full` (65,802 pairs, 1 epoch):

```
fp8 single-copy weights: True (patched build)
[fp8] 248 linears | weight rel-err mean 0.0265 max 0.0268 | cos min 0.999640
[fp8] resident fp8 weights 6.44 GiB (1 copy; bf16 would be 12.88 GiB)
[fp8] lm_head quantised 248320x4096 -> 0.95 GiB fp8, freed 1.89 GiB bf16
post-quantise vram 10.28 GiB allocated, 19.41 GiB reserved
trainable 18,112,512 / 9,427,926,754 (0.192 %)
DONE {"steps": 65802, "updates": 8225, "minutes": 708.89, "tokens": 33715546,
      "skipped_batches": 0, "grad_norm_mean": 1.169}
```

loss 2.348 (step 1000) → 0.363 (step 2000) → 0.3247 (step 65,000); peak 12.5 GB;
793 tok/s steady.

## 6. Caveats to carry into any write-up

* **clef-flash is a decision model.** Its card says "no free-form text generation and no
  output parsing"; the intended API is `joint_schema_model` / `systemone` with the
  JointSchemaHead. The LM `Yes`/`No` path here is off-label. Its first-batch LM loss is 5–10
  (plain Qwen3.5-9B sits at 0.34), consistent with a post-trained head that no longer behaves
  like a next-token model. A fair rematch is scoring the joint head over
  `{"vulnerable": ["true", "false"]}` (see `src/train_clef.py`, `src/clef_loader.py` in the
  parent project; that path reached MCC 0.5983 on the 244 probe with 5 % of the data).
* **One seed.** No confidence intervals. A 0.02 MCC difference is not claimable; 0.07 is.
* **Threshold is fitted on the eval set** by `eval_score.py` (it reports `thr`), so Acc/F1 are
  optimistic by construction; MCC and ROC-AUC are threshold-free.
* `max-len 1024` truncates 27 % of samples (p95 = 976 tokens).
* The published gemma card number (0.7181) is Radiance-scored; this scorer gives 0.7065 for
  the same adapter, a ΔMCC of 0.012 that applies to both models.
* Evaluation was run with the **wheel** torch (kernel available) for both models, so the
  evaluator is neutral between them; only training used the fork.
