# BUILD — the patched PyTorch fork

Two patches against **PyTorch v2.14.1**, plus two build flags that matter.

```bash
cd ~/torch-fp8/pytorch                     # or any clean v2.14.1 checkout
git checkout v2.14.1
git submodule update --init --recursive --depth 1

git apply /path/to/pytorch_clef_flash_fp8/patches/0001-scaledblas-rowmajor-mat2-rocm.patch
git apply /path/to/pytorch_clef_flash_fp8/patches/0002-loadhip-hipfile-optional.patch

# required: hipify generates aten/src/ATen/hip/HIPConfig.h.in
python tools/amd_build/build_amd.py

# CPU-only, ~45 min at MAX_JOBS=24
USE_DISTRIBUTED=1 USE_GLOO=1 MAX_JOBS=24 PYTORCH_ROCM_ARCH=gfx1201 \
  .venv/bin/python setup.py develop
```

## 0001 — allow a row-major `mat2` in `_scaled_mm` on ROCm (the single-copy enabler)

File: `aten/src/ATen/native/cuda/ScaledBlas.cpp`, +7/−1.

Stock torch rejects a row-major `mat2` with

```
RuntimeError: Only multiplication of row-major and column-major matrices is supported by cuBLASLt
```

The guard is an H100 restriction, applied whenever
`scaled_mm_arch_allowed(sm90_only=true, sm100_only=false)` — which returns **true** on
gfx1200/gfx1201 (`ScaledBlasDeviceUtils.cpp`). But the ROCm path
(`_tunable_scaled_gemm_rocm`) already instantiates all four `BlasOp::T/N` permutations.

Consequence of not patching: every frozen weight must exist twice, `(N,K)` and `(K,N)`, i.e.
**2 bytes/param = bf16**, so FP8 saves no memory at all.

The fix compiles the guard out on ROCm:

```c
#ifndef USE_ROCM
  if (scaled_mm_arch_allowed(/*sm90_only=*/true, /*sm100_only=*/false)) {
    TORCH_CHECK(args.transa == 't' && args.transb == 'n', ...);
  }
#endif
```

Cost: the single-copy dgrad GEMM is ~18 % slower (q_proj 0.197 vs 0.166 ms), about 5 % on a
step. Payoff: FP8 weight residency halved (20.30 → 10.15 GiB on gemma; 6.44 GiB trunk on
clef-flash).

## 0002 — make `hipfile` optional (build fix only)

File: `cmake/public/LoadHIP.cmake`, +2/−1. ROCm ≥ 7.14 marks `hipfile` REQUIRED; it is
GPUDirect Storage only and not installed here.

## Why `USE_DISTRIBUTED=1` is required for clef-flash (and not for gemma)

clef-flash is a hybrid-attention model: 24 of its 32 layers are **linear attention**.
`transformers` loads a fused Hub kernel (`kernels-community/fla`, variant `torch-rocm`,
`chunk_gated_delta_rule`) when `use_kernels` is enabled. That kernel imports distributed
internals (`torch._C._distributed_c10d`, `DeviceMesh`, `ReduceOp.RedOpType`,
`fsdp._flat_param`). With `USE_DISTRIBUTED=0`:

* `torch.distributed.is_available()` is `False`
* the kernel import fails
* transformers falls back to `torch_chunk_gated_delta_rule`, which contains Python loops over
  the sequence length → **128 tok/s** and GPU utilisation median 12 % on this card

With `USE_DISTRIBUTED=1 USE_GLOO=1` and a rebuild (do **not** set `USE_NCCL`/`USE_RCCL`; the
kernel needs the Python bindings and `DeviceMesh`, not a collective backend):

| | fp8 tok/s | GPU[0] util |
|---|---:|---:|
| `USE_DISTRIBUTED=0` (fallback) | 525 | median 12 % |
| `USE_DISTRIBUTED=1` (kernel) | **717** | median **75 %** |

## Verifying the build

```bash
# 1. patch 0001 live? (row-major mat2 accepted, rel-err ~0.038)
python scripts/fork_capability_probe.py

# 2. fused kernel loads?
python - <<'PY'
import torch, torch.distributed as d
print(d.is_available(), hasattr(d, "DeviceMesh"))
from kernels import get_kernel
print(type(get_kernel("kernels-community/fla", version=3)).__name__)
PY

# 3. numerics of the fp8 path (fwd/dgrad rel 0.0378)
python src/fp8_linear.py
```

## Requirements

`transformers 5.27.x`, `peft 0.22.0`, `accelerate`, `datasets`, `safetensors`, `einops`
(needed by the FLA kernel), `kernels` (installed with transformers ≥ 5.x).

## Known environment traps

* `expandable_segments:True` returns uninitialised memory on this build — kept off.
* ROCm SDK is 10.1.0 while `torch.version.hip` reports the runtime (7.2 wheel / 7.16 fork);
  both are real, they are not the same number.
* A from-source build without tuned `librocblas` runs bf16 ~13× slower than AMD's wheel; the
  bf16 baseline therefore lives in the wheel venv, and the fp8 path is what makes the fork
  viable.
