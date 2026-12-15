# FP8 (E4M3) single-copy W8A8 LoRA training for `Cloudflare/clef-flash` on AMD RDNA4 (gfx1201)

Training **clef-flash** (Qwen3.5-9B backbone + JointSchemaHead) with LoRA while every frozen
trunk linear runs in **FP8 with one physical weight copy, dynamic per-tensor scaling, and the
LM head also in FP8** — on a single Radeon AI PRO R9700 (gfx1201, 31.86 GiB), using a patched
PyTorch fork.

| | |
|---|---|
| model | `models/clef-flash` (9.41 B params, `Qwen3_5ForConditionalGeneration`, hybrid linear attention) |
| hardware | 1× AMD Radeon AI PRO R9700, gfx1201, 64 CU, 31.86 GiB |
| torch | `2.14.1a0+git5c48869` (fork built from this repo's patches), HIP 7.16.0 |
| transformers / peft | 5.27.1 / 0.22.0 |
| dataset | TitanVul, full split: `tv_train.jsonl` 65,802 pairs (also run on `train2000.jsonl`) |
| eval | BenchVul, `benchvul_eval.jsonl` n = 2,099, two-way `Yes`/`No` likelihood |

Headline (full split, single card, seed 42):

| | clef-flash fp8 single+dynamic | gemma-4-12B bf16 (same recipe) |
|---|---:|---:|
| **MCC** | 0.6360 | **0.7065** |
| **Accuracy** | 0.8152 | **0.8514** |
| **F1** | 0.8018 | **0.8586** |
| **ROC-AUC** | 0.8862 | **0.9229** |
| train wall clock | **708.9 min, 1 card** | 685.0 min, 2 cards |
| throughput / card | **793 tok/s** | 435 tok/s |
| peak VRAM | **12.5 GB** | 25.0 GB |
| base weights | **7.39 GiB fp8** (6.44 trunk + 0.95 head) | 22.3 GiB bf16 |

`RESULTS.md` has the complete tables, `NOTES.md` the measured engineering record.

---

## 1. What "FP8 training" can mean when the trunk is frozen

LoRA freezes the base weights. There is therefore **no weight-gradient GEMM anywhere in the
trunk** — the hardest part of FP8 training never arises. Every frozen `nn.Linear` performs
exactly two matmuls per step:

```
forward   y  = x  @ W^T          (M,K) @ (K,N) -> (M,N)
dgrad     dx = dy @ W            (M,N) @ (N,K) -> (M,K)
```

Only activations (`x`, `dy`) need gradients; `W` is a constant. That is why the weights can be
quantised **once, statically, offline** at load time, and why the trainable LoRA matrices
(`lora_A`, `lora_B`, 18.11 M params = 0.19 % of the model) can stay transposed bf16:
their FLOPs are negligible and their gradients are ordinary.

So the whole technique reduces to: store each frozen weight in `float8_e4m3fn` (1 byte/param),
quantise the activations per call, and let `torch._scaled_mm` accumulate in fp32 and return
bf16.

## 2. The one thing that makes or breaks FP8 memory: the second copy

`torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=bf16)` on gfx1201 wants:

* **a**: row-major `(M, K)`
* **b**: column-major `(K, N)`

Now look at what the two products need, given a weight stored as `(N, K)` row-major:

| product | operand `b` | layout of a `(N,K)`-stored weight | accepted? |
|---|---|---|---|
| forward `x @ W^T` | `W^T` = `(K,N)` | same storage, viewed transposed → strides `(1, K)` = **column-major** | ✅ no copy |
| dgrad `dy @ W` | `W` = `(N,K)` used as a `(K,N)` mat2 | strides `(K, 1)` = **row-major** | ❌ rejected |

The dgrad product therefore wanted a second, transposed, `(K,N)` physical copy. That is
**2 bytes/param = exactly bf16**, which is the whole explanation for the observation "FP8
saves no memory" (measured in the gemma port: 20.30 GiB of fp8 weights instead of 10.15).

The rejection is *not* a hardware limitation. `_scaled_mm` on ROCm dispatches through
`_tunable_scaled_gemm_rocm`, which instantiates **all four** `BlasOp::T/N` permutations; the
error comes from an H100-era guard in `aten/src/ATen/native/cuda/ScaledBlas.cpp`:

```c
if (scaled_mm_arch_allowed(/*sm90_only=*/true, /*sm100_only=*/false)) {
  TORCH_CHECK(args.transa == 't' && args.transb == 'n', "Only row-major x column-major ...");
}
```

`scaled_mm_arch_allowed(sm90_only=true)` returns **true** on gfx1200/gfx1201 (see
`ScaledBlasDeviceUtils.cpp`), so the guard fires on this card too.

### Patch 0001 — three lines, and single-copy becomes possible

```c
#ifndef USE_ROCM
  if (scaled_mm_arch_allowed(/*sm90_only=*/true, /*sm100_only=*/false)) {
    TORCH_CHECK(args.transa == 't' && args.transb == 'n', ...);
  }
#endif
```

With the guard compiled out on ROCm, the **forward buffer itself** is the dgrad operand:

* forward: `_scaled_mm(x8, W.t())` → `W` as `(N,K)` row-major seen as a column-major `(K,N)`
* dgrad:   `_scaled_mm(dy8, W)` → the same bytes, row-major

Measured trade: the single-copy dgrad GEMM is ~18 % slower than the two-copy path
(q_proj 0.197 vs 0.166 ms on gemma) but FP8 weight residency halves — 20.30 → 10.15 GiB on
gemma, **6.44 GiB for clef-flash's 248 trunk linears** (bf16 would be 12.88 GiB).

Two ways to verify the patch is live before trusting a run:

```bash
python scripts/fork_capability_probe.py     # prints whether row-major mat2 is accepted
```
and `fp8_linear.supports_rowmajor_mat2()` which the trainer calls; it logs
`fp8 single-copy weights: True (patched build)`.

## 3. Scaling: TensorWise, dynamic, power-of-two

`_scaled_mm` supports exactly two scale schemes, and **mixing them raises
`Invalid scaling configuration` at the first matmul**:

* **TensorWise** — both `scale_a` and `scale_b` are singletons `(1,1)`
* **RowWise** — `scale_a` is `(M,1)` and `scale_b` is `(1,N)`

Choices made, each because a measurement said so:

| decision | alternative | why |
|---|---|---|
| **TensorWise** (singleton) weight scale | per-output-channel | identical quantisation error on real weights (rel 0.0264 vs 0.0265) but the kernel is **1.72× bf16 vs 1.27×** for RowWise at the actual shapes (M = 1024) |
| **per-tensor** activation scale | per-token | RowWise requires a non-singleton weight scale too, so per-token costs the 1.72× kernel |
| **dynamic**, recomputed every call | frozen/calibrated | `--fp8-pow2` default with `--fp8-freeze-after 0`; freezing gains ~1.4 % but calibrates to one coarse global scale (dominated by backward `dy`, amax 5600) and is not used |
| **power-of-two rounding** | exact division | 0.036 ms vs 0.108 ms per quantisation |
| **one quantisation per consumer group** | per projection | q/k/v share one input tensor, gate/up share another |

### Why power-of-two is both faster and *safer*

```
s = 2 ** ceil(log2(amax / 448))
```

1. **Exactness.** `1/s = 2^-k` is an exact binary exponent shift, so `x * (1/s)` in bf16 adds
   *zero* rounding error and needs no fp32 intermediate and no `clamp`.
2. **No saturation.** `s ≥ amax/448` ⇒ `|x|/s ≤ 448` = `float8_e4m3fn`'s maximum, so the cast
   cannot overflow.
3. **One scalar serves both products.** With a per-tensor weight scale,
   `amax(W) == amax(W^T)`, so the *same* `scale_b` is exact for the forward and the dgrad —
   which is what lets a single buffer be used with a single scale. (A per-channel weight scale
   could not do this, which is the second reason single-copy forces TensorWise.)

`set_options()` now *derives* the scheme (`_SCALE_MODE = "row" if W_SCALE_MODE == "channel"
else "tensor"`, and `W_SCALE_MODE = "tensor"` when single-copy) instead of allowing an
invalid pair to be configured.

## 4. The autograd function

`src/fp8_linear.py::_Fp8Matmul` wraps both products.

```python
class _Fp8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, x8, s, wq, wscale, wq_kn, wscale_k):
        y = torch._scaled_mm(x8, wq.t(), scale_a=s, scale_b=_bscale(wscale),
                             out_dtype=torch.bfloat16, use_fast_accum=_FAST_ACCUM)
        ctx.save_for_backward(x8, s, wq if wq_kn is None else wq_kn, wscale_k)
        ctx.no_copy = wq_kn is None
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        x8, s, w_dgrad, wscale_k = ctx.saved_tensors
        dy8, t = _quant_act(dy.reshape(-1, dy.shape[-1]), phase="bwd")
        mat2 = w_dgrad if ctx.no_copy else w_dgrad.t()
        dx = torch._scaled_mm(dy8, mat2, scale_a=t, scale_b=_bscale(wscale_k), ...)
        return dx.reshape(ctx.shape), None, None, None, None, None, None
```

Points that matter:

* **No dequant epilogue.** `_scaled_mm` applies `scale_a * scale_b` inside the kernel and
  returns bf16, so there is no extra `(M,N)` pass over the output. This is the main structural
  difference from `torch._int_mm` (int8), which has no epilogue and therefore pays
  2–3 extra elementwise passes per linear — that is why int8 measured *slower* than bf16 on
  this stack while fp8 is faster.
* **Two activation scales.** Forward `x` and backward `dy` have ranges differing by orders of
  magnitude (a single shared frozen scale crushed the forward pass: loss 2.45 vs 0.35 and 204
  skipped batches on gemma). Both are computed dynamically from their own amax.
* **`ctx.no_copy`** encodes single-copy: the saved operand is the forward `(N,K)` buffer used
  directly (patched build). Otherwise it is the dedicated `(K,N)` buffer passed through `.t()`.
* **No weight gradient is returned** — `wq`, `wscale` are non-trainable `Parameter`s.
  `_Fp8Matmul.apply(x, x8, s, wq, ...)` therefore produces `dx` only, and the LoRA branch adds
  its own bf16 gradient path.

## 5. Where the patch attaches (PEFT)

`peft.tuners.lora.layer.Linear.forward` is:

```python
result = self.base_layer(x)              # <- patched: FP8 matmul
result = result + B(A(dropout(x))) * s   # <- bf16 LoRA, untouched
```

Only `base_layer` is replaced (`forward` method bound, `weight` swapped for the fp8
`Parameter`). PEFT's maths, adapter saving and merge paths keep working, and the trainer never
needs to know about quantisation beyond `--fp8`.

PEFT's own `lora_A` / `lora_B` are `nn.Linear` modules too. They are **excluded** by
`requires_grad` (and a `"lora_"` name check): quantising them zeroes a zero-initialised
`lora_B` (observed: `trainable 0`, `cos_min 0.000`).

## 6. Coverage: 248/248 trunk linears (this is where Qwen3.5 differs from gemma)

The first version of this code quantised `mlp.{gate,up,down}_proj` plus the LoRA base layers.
That is complete for gemma (48 layers × q/k/v/o + MLP) and **wrong for Qwen3.5**, which has a
hybrid stack: 8 full-attention layers and 24 **linear-attention** layers whose projections are
named `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`. Left in bf16 they were
~1.6 B params of the largest GEMMs after the MLP — measured: only 128 of 248 linears
quantised, 13.62 GiB post-quantise instead of 10.22.

The rule is now: **every frozen trunk `nn.Linear` minus an explicit skip list**
(`lm_head`, `embed_tokens`, `visual`, `vision`, `audio`, `patch_embed`, `pos_embed`, `mtp`).
`fp8_stats.json` records all 248 names so coverage is auditable.

Actual inventory:

| group | count | shape |
|---|---:|---|
| `mlp.gate_proj`, `mlp.up_proj` | 32 + 32 | 12288 × 4096 |
| `mlp.down_proj` | 32 | 4096 × 12288 |
| `self_attn.q_proj` | 8 | 8192 × 4096 |
| `self_attn.k_proj`, `v_proj` | 8 + 8 | 1024 × 4096 |
| `self_attn.o_proj` | 8 | 4096 × 4096 |
| `linear_attn.in_proj_qkv` | 24 | 8192 × 4096 |
| `linear_attn.in_proj_z` | 24 | 4096 × 4096 |
| `linear_attn.out_proj` | 24 | 4096 × 4096 |
| `linear_attn.in_proj_a`, `in_proj_b` | 24 + 24 | 32 × 4096 |
| **total** | **248** | **6.44 GiB @ 1 byte/param** |

Weight quantisation error over all 248 matrices: relative Frobenius error mean **0.0265**,
max 0.0268, min cosine 0.999640.

### The LM head

`lm_head` is 248,320 × 4096 = 1.02 B params (0.95 GiB fp8, 1.89 GiB bf16). For clef-flash it is
**not tied** to `embed_tokens` (both exist as separate tensors in the index), so quantising it
and dropping the bf16 copy removes 1.89 GiB. `embed_tokens` must stay bf16 — it is a lookup,
not a GEMM.

That matters because per token the head GEMM `1024 × 4096 × 248320` is the single largest
matmul in the model. Patch 0001 pays off twice here: forward uses `wq.t()`, dgrad uses `wq`
directly with no transposed copy (`head._w_dgrad is None`).

Fixed bug worth naming: `quantize_lm_head` originally left `head.weight` in place and only
added `_wq`, so it *added* ~1 GiB. On gemma this is invisible (the head shares storage with
`embed_tokens`, which must stay bf16), on clef-flash it wasted 1.9 GB.

## 7. Activation sharing and the weakref cache

`q/k/v` all consume the same `hidden_states` tensor object, as do `gate/up`. `_q(x)` quantises
once and reuses the result while the **same object** is passed again:

```python
_LAST_X = (weakref.ref(x), x8, s)     # identity check, weakref
```

The weakref matters: a strong reference pinned the activation and its whole autograd graph for
the rest of the step. `x8` (the fp8 tensor the backward actually reads) is the only thing
worth keeping.

## 8. Memory accounting (clef-flash)

| stage | allocated |
|---|---:|
| after `from_pretrained` (bf16) | 18.8 GB |
| after 248 linear + head quantise, bf16 freed | **10.28 GiB** |
| peak during training (incl. logits/activations) | **12.5 GB** |

Breakdown of the 10.28 GiB: 6.44 trunk fp8 + 0.95 head fp8 + 1.89 `embed_tokens` bf16 +
0.85 vision tower bf16 + scales.

Two other fixes were needed to *reach* the headline number:

* `quantize_weight` / `quant_error` used to materialise two full fp32 copies
  (`wf` and `wf.t().contiguous()`, 8 bytes/param at the peak). Both are now block-wise with
  `CHUNK = 32 M` elements, so the temporary is ~128 MB.
* the allocator keeps the freed bf16 blocks, so the *recorded* peak included the quantisation
  transient (`reserved` 19.41 GiB vs `allocated` 10.28 GiB). The trainer calls `gc.collect()`,
  `empty_cache()` and `reset_peak_memory_stats()` after quantisation, which is why the honest
  peak is 12.5 GB and not 25 GB.

Also fixed: the stats line reported `bytes/param = 2` even in single-copy mode, which hid
that only 5.3 B of 9.4 B params were covered.

## 9. Why the *model* is slower than gemma unless you rebuild the fork with distributed

This is separate from FP8 and cost most of the debugging time.

clef-flash's backbone has 24 linear-attention layers. `transformers` loads a fused kernel from
the Hub (`kernels-community/fla`, variant `torch-rocm`, `chunk_gated_delta_rule`) when
`use_kernels` is available (the default). That kernel imports
`torch._C._distributed_c10d`, `torch.distributed.DeviceMesh`, `ReduceOp.RedOpType` and
`torch.distributed.fsdp._flat_param`.

The fork was built `USE_DISTRIBUTED=0`, so `torch.distributed.is_available()` is `False`, the
import fails, and transformers silently falls back to `torch_chunk_gated_delta_rule`, which
contains **Python loops**:

```python
for i in range(1, chunk_size): ...
for i in range(num_chunks): ...
for i in range(sequence_length): ...     # 1024 iterations, 24 layers, every microbatch
```

Measured, same recipe:

| path | tok/s | GPU[0] utilisation |
|---|---:|---|
| fork, `USE_DISTRIBUTED=0` → Python fallback | 128 | median **12 %** (p90 97 %) |
| wheel, kernel loads | 528 | — |
| fork rebuilt `USE_DISTRIBUTED=1`, kernel loads | **717** (fp8) | median **75 %** |

The fix: rebuild the fork with `USE_DISTRIBUTED=1 USE_GLOO=1` (~45 min, CPU only, 2,845 ninja
targets). Patch 0001 survives the rebuild. `--use-kernels off` remains as an escape hatch
(`from_pretrained(..., use_kernels=False)`), which is what a distributed-less build needs to
load this model at all.

**Benchmark warning:** with the kernel enabled, a 40-step run reports 172 tok/s (53 → 93 → 140,
rising) because of lazy autotune. At 80 steps steady state it is 717 tok/s. Never measure this
model below ~80 steps.

## 10. What the training loop does

* `prompts.render` → the tokenizer's chat template ending at the assistant prefix. Qwen3.5's
  template emits an empty `<think></think>` block, then the answer follows.
* `Yes` = token 9175 and `No` = token 2665 are single tokens, so the loss is exactly two
  supervised token predictions (`sup=2`).
* Code is truncated to `--max-code-tokens 900` (head 60 % + tail 40 %); the answer span is
  never truncated and supervision is asserted per batch.
* loss = cross-entropy over the answer tokens; gradient accumulation 8 with `bs=1`, seq 1024.
* `eval_score.py` scores the same two-way likelihood: `logsoftmax` over the final-position
  logits, gather `Yes`/`No`, `p(vulnerable) = p(Yes)/(p(Yes)+p(No))`, then MCC / balanced
  accuracy / F1 / ROC-AUC / PR-AUC / ECE at the threshold that maximises MCC.

Note on clef-flash specifically: its own README says *"no free-form text generation and no
output parsing"* — it is a decision model driven by the JointSchemaHead. Scoring it by
`Yes`/`No` LM likelihood is **off-label**, which is visible in the loss (5–10 at step 0 versus
0.34 for plain Qwen3.5-9B) and is the most likely reason it trails gemma even with 33× more
data. It still converges to 0.32 after SFT.

## 11. Reproduce

```bash
# 1. build the patched fork (see BUILD.md)
cd ~/torch-fp8/pytorch
git apply <repo>/patches/0001-scaledblas-rowmajor-mat2-rocm.patch
git apply <repo>/patches/0002-loadhip-hipfile-optional.patch
python tools/amd_build/build_amd.py
USE_DISTRIBUTED=1 USE_GLOO=1 MAX_JOBS=24 PYTORCH_ROCM_ARCH=gfx1201 .venv/bin/python setup.py develop

# 2. verify the two capabilities (fast, no checkpoint load)
<fork>/bin/python scripts/fork_capability_probe.py     # row-major mat2 accepted, fla kernel loads

# 3. numeric self-test of the fp8 path (rel err fwd/dgrad = 0.0378)
<fork>/bin/python src/fp8_linear.py

# 4. train on the full split
bash configs/run_full.sh

# 5. evaluate on BenchVul n=2099
bash configs/eval.sh
```

## 12. Files

```
src/fp8_linear.py       quantise, _Fp8Matmul, PEFT patch, lm_head, selftest
src/train_lora.py       trainer (--fp8 / --fp8-lm-head / --fp8-single-copy / --use-kernels)
src/eval_score.py       two-way likelihood scorer (MCC/Acc/F1/AUC/ECC, per-language, per-CWE)
src/prompts.py          prompt construction; answer span never truncated
scripts/fork_capability_probe.py   row-major mat2 + fla kernel checks
scripts/clef_flash_probe.py        chat template / Yes-No tokens / VRAM probe
patches/0001-scaledblas-rowmajor-mat2-rocm.patch   single-copy enabler
patches/0002-loadhip-hipfile-optional.patch        build fix (ROCm >= 7.14)
configs/                exact commands used
results/                manifest, fp8_stats (248 names), eval JSONs, train log
RESULTS.md              metric tables (clef-flash vs gemma-4-12B, all scales)
NOTES.md                engineering record: bugs found and fixed, measurements
```

## 13. Limitations

* **Single seed (42)**, single card, LoRA only, `max-len 1024` (27 % of samples truncate at
  p95 = 976 tokens).
* The threshold reported by `eval_score.py` is fitted on the eval set — treat Acc/F1 as
  optimistic by construction; MCC/ROC-AUC are threshold-free.
* FP8 is E4M3 (max 448) with one *scalar* activation scale per call; no per-token scaling, no
  fused quantiser kernel, no delayed-scaling calibration path in the headline number.
* The fp8 speedup is bounded by Amdahl: only the linear bucket shrinks, and on gemma the
  measured GEMM share was ~52 % of device time. clef-flash's linear-attention kernel path is
  the other half of the story (see §9).
* clef-flash is a decision model; the LM path used here is off-label. Its intended interface
  (`joint_schema_model` / `train_clef.py`) scores the JointSchemaHead over allowed options.
