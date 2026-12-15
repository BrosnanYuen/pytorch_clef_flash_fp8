"""FP8 (E4M3) W8A8 linears for a *frozen* backbone, on ROCm/gfx1201.

Design constraints, all measured or verified in ../RESEARCH.md and runs/SPEEDLOG.md:

  * torch._scaled_mm on gfx1201 needs A row-major (M,K) and B **column-major** (K,N);
    the "cuBLASLt" wording in the error is a layout complaint, not a missing kernel.
  * the weight needs *two* quantisations: per-output-channel (dim N) for the forward,
    and per-input-channel (dim K) for dgrad. Passing a (1,N) scale to the dgrad product
    raises "Invalid scaling configuration" -- measured.
  * LoRA freezes the trunk => no weight-gradient GEMM. Only activations get gradients.
  * per-call activation scaling was measured at 3 passes over x, which turned a 1.34x
    GEMM win into a 0.81x overall loss. Hence: static per-tensor scales by default, and
    one quantisation shared by q/k/v and by gate/up.

Integration point: PEFT's `base_layer` (a plain nn.Linear). `peft.tuners.lora.layer.
Linear.forward` calls `self.base_layer(x)` then adds the bf16 LoRA delta, so patching
the base layer leaves the LoRA maths untouched.

    import fp8_linear as FL
    FL.set_options(scale_mode="tensor", group_cache=True)
    stats = FL.enable_fp8_linears(model)      # after get_peft_model()
    ...
    FL.freeze_ascales(model)                  # after N steps: stop recomputing scales
"""
from __future__ import annotations

import types
import weakref

import torch
import torch.nn.functional as F

E4M3_MAX = 448.0

_FAST_ACCUM = False
_EXACT_CAST = True
_SCALE_MODE = "tensor"       # "tensor" (single scale, TensorWise kernel) | "row"
W_SCALE_MODE = "tensor"      # "tensor" (fast TensorWise) | "channel" (RowWise path)
_SINGLE_COPY = False         # ONE fp8 weight serves forward and dgrad (needs the ROCm
                             # guard patch in aten/src/ATen/native/cuda/ScaledBlas.cpp,
                             # otherwise _scaled_mm rejects a row-major mat2)
_POW2 = True                 # round the activation scale to a power of two: bf16
                             # multiply is then an exact exponent shift, no clamp needed
_GROUP_CACHE = True          # share one quantisation across q/k/v and gate/up

# exact-identity cache: holds one tensor reference so the object cannot be freed and
# its identity cannot be recycled by a new allocation. `is` is then exact.
_LAST_X = None               # (x, x8, s)

# delayed/static activation scale (calibration). While None, every call recomputes a
# per-tensor amax; once freeze_ascales() runs, the scale is a frozen power of two and
# the amax pass disappears (measured 0.123 ms -> ~0.05 ms per quantisation).
# Separate frozen scales for forward activations and backward gradients: their ranges
# differ by orders of magnitude, and one shared scale destroys the smaller one
# (measured: a single global scale gave loss 2.45 vs 0.35 and 204 skipped batches).
_STATIC = {"fwd": None, "bwd": None}
_TRACK = {"fwd": None, "bwd": None}   # in-place CUDA maxima, read once at freeze
_TRACK_AMAX = {"fwd": 0.0, "bwd": 0.0}


def set_options(fast_accum=None, exact_cast=None, scale_mode=None, group_cache=None,
                w_scale_mode=None, pow2=None, reset_static=False, single_copy=None):
    global _FAST_ACCUM, _EXACT_CAST, _SCALE_MODE, _GROUP_CACHE, _LAST_X, W_SCALE_MODE, _POW2
    global _SINGLE_COPY
    if single_copy is not None:
        _SINGLE_COPY = single_copy
    if reset_static:
        _STATIC.update({"fwd": None, "bwd": None})
        _TRACK.update({"fwd": None, "bwd": None})
        _TRACK_AMAX.update({"fwd": 0.0, "bwd": 0.0})
    if w_scale_mode is not None:
        W_SCALE_MODE = w_scale_mode
    if pow2 is not None:
        _POW2 = pow2
    if fast_accum is not None:
        _FAST_ACCUM = fast_accum
    if exact_cast is not None:
        _EXACT_CAST = exact_cast
    if scale_mode is not None:
        if scale_mode not in ("tensor", "row"):
            raise ValueError(scale_mode)
        if scale_mode != _SCALE_MODE:
            _LAST_X = None
        _SCALE_MODE = scale_mode
    if group_cache is not None:
        _GROUP_CACHE = group_cache
    # _scaled_mm accepts exactly two scale schemes: TensorWise (both scales singleton) and
    # RowWise (scale_a (M,1) AND scale_b (1,N)). Mixing raises "Invalid scaling
    # configuration" at the first matmul, and SingleCopy forces TensorWise because a
    # per-input-channel dgrad scale cannot be applied to the forward (N,K) buffer. So the
    # scheme is derived from one place instead of being settable to an invalid pair.
    if _SINGLE_COPY:
        W_SCALE_MODE = "tensor"
    _SCALE_MODE = "row" if W_SCALE_MODE == "channel" else "tensor"


# --------------------------------------------------------------------------- quantise


def supports_rowmajor_mat2(device="cuda:0") -> bool:
    """True if this torch build accepts a row-major mat2 in _scaled_mm.

    Stock torch rejects it with "Only multiplication of row-major and column-major
    matrices is supported by cuBLASLt" (an H100 restriction also applied to gfx1201).
    A patched build (ScaledBlas.cpp guard compiled out on ROCm) accepts it, which is
    what lets ONE fp8 weight serve both the forward and dgrad.
    """
    try:
        a = torch.zeros(16, 16, device=device, dtype=torch.float8_e4m3fn)
        b = torch.zeros(16, 16, device=device, dtype=torch.float8_e4m3fn)
        s = torch.ones(1, 1, device=device, dtype=torch.float32)
        torch._scaled_mm(a, b, scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
        return True
    except Exception:
        return False


CHUNK = 32 * 1024 * 1024          # elements per block: temporaries stay at ~128 MB fp32


def _row_amax(w):
    """(N,) per-row amax, block-wise."""
    n, k = w.shape
    step = max(1, CHUNK // max(k, 1))
    out = torch.empty(n, device=w.device, dtype=torch.float32)
    for i in range(0, n, step):
        out[i:i + step] = w[i:i + step].abs().amax(dim=1).float()
    return out


def _col_amax(w):
    """(K,) per-column amax, block-wise."""
    n, k = w.shape
    step = max(1, CHUNK // max(n, 1))
    out = torch.empty(k, device=w.device, dtype=torch.float32)
    for j in range(0, k, step):
        out[j:j + step] = w[:, j:j + step].abs().amax(dim=0).float()
    return out


def _q_nk(w, s, out):
    """(N,K) bf16 -> (N,K) fp8, scale broadcast over rows (or a singleton)."""
    n, k = w.shape
    step = max(1, CHUNK // max(k, 1))
    sc = s.reshape(-1, 1) if s.numel() > 1 else s
    for i in range(0, n, step):
        blk = w[i:i + step].float()
        bc = sc[i:i + step] if sc.numel() > 1 else sc
        out[i:i + step] = (blk / bc).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return out


def _q_kn(w, s, out):
    """(N,K) bf16 -> (K,N) fp8 (the dgrad layout), block-wise over K."""
    n, k = w.shape
    step = max(1, CHUNK // max(n, 1))
    for j in range(0, k, step):
        blk = w[:, j:j + step].t().contiguous().float()          # (cols, n)
        bc = s[j:j + step].reshape(-1, 1) if s.numel() > 1 else s
        out[j:j + step] = (blk / bc).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return out


@torch.no_grad()
def quantize_weight(w: torch.Tensor):
    """(N,K) bf16 -> (wq (N,K), scale_n, wq_kn (K,N) | None, scale_k).

    forward  y = x @ W^T : B = W^T (K,N); scale over the output dim N
    dgrad   dx = dY @ W : B = W   (N,K); scale must be over the output dim of *that*
            product, which is K. Hence the second quantisation (unless single-copy).

    Block-wise on purpose: `w.float()` plus `w.t().contiguous()` is 2 fp32 copies of the
    matrix, i.e. 8 bytes/param resident at the peak, which is what set the 22-25 GiB
    "after quantise" reservation. Chunking holds one ~128 MB block instead.
    """
    assert w.dim() == 2
    n, k = w.shape
    if _SINGLE_COPY:
        s_one = (_row_amax(w).amax().clamp_min(1e-8) / E4M3_MAX).reshape(1)
        wq = _q_nk(w, s_one, torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w.device))
        return wq, s_one, None, s_one        # dgrad reuses wq; no second buffer
    if W_SCALE_MODE == "tensor":
        # one scale for the whole matrix -> TensorWise kernel (measured 1.72x vs 1.27x
        # for RowWise on gfx1201) and, on gemma's weights, identical quantisation
        # error to per-channel (rel 0.0264 vs 0.0265, four weight matrices measured).
        # amax(W) == amax(W^T), so ONE scale serves both layouts exactly.
        s_n = (_row_amax(w).amax().clamp_min(1e-8) / E4M3_MAX).reshape(1)
        wq = _q_nk(w, s_n, torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w.device))
        wq_kn = _q_kn(w, s_n, torch.empty((k, n), dtype=torch.float8_e4m3fn, device=w.device))
        return wq, s_n, wq_kn, s_n
    scale_n = (_row_amax(w).clamp_min(1e-8) / E4M3_MAX)                             # (N,)
    wq = _q_nk(w, scale_n, torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w.device))
    scale_k = (_col_amax(w).clamp_min(1e-8) / E4M3_MAX)                             # (K,)
    wq_kn = _q_kn(w, scale_k, torch.empty((k, n), dtype=torch.float8_e4m3fn, device=w.device))
    return wq, scale_n, wq_kn, scale_k


def quant_error(w, wq, scale):
    """Relative Frobenius error and cosine, block-wise (no full fp32 copy of w)."""
    n, k = w.shape
    step = max(1, CHUNK // max(k, 1))
    num = torch.zeros((), device=w.device, dtype=torch.float64)
    den = torch.zeros((), device=w.device, dtype=torch.float64)
    dot = torch.zeros((), device=w.device, dtype=torch.float64)
    nn_ = torch.zeros((), device=w.device, dtype=torch.float64)
    for i in range(0, n, step):
        ref = w[i:i + step].float()
        sc = scale.reshape(-1, 1) if scale.numel() > 1 else scale
        deq = wq[i:i + step].float() * sc
        num += ((deq - ref) ** 2).sum(dtype=torch.float64)
        den += (ref ** 2).sum(dtype=torch.float64)
        dot += (deq * ref).sum(dtype=torch.float64)
        nn_ += (deq ** 2).sum(dtype=torch.float64)
    rel = float((num / den.clamp_min(1e-20)).sqrt())
    cos = float(dot / (den.clamp_min(1e-20) * nn_.clamp_min(1e-20)).sqrt())
    return rel, cos


def _quant_act(x2, ascale=None, phase="fwd"):
    """bf16 (M,K) -> (fp8, scale). Tensor mode returns a contiguous (1,1) scale."""
    if _SCALE_MODE == "tensor":
        static = _STATIC[phase]
        if ascale is None and static is not None:
            s0 = static
            if s0.device != x2.device:         # one-time move, no per-call sync
                s0 = s0.to(x2.device)
            s = s0.reshape(1, 1).contiguous()
            x8 = (x2 * (1.0 / s).to(x2.dtype)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
            return x8, s
        if ascale is None:
            amax = x2.abs().amax().float().clamp_min(1e-8)
            # accumulate on-device: float(amax) would sync the host on every call,
            # and there are ~600 quantisations per training step
            t = _TRACK[phase]
            if t is None or t.device != amax.device:
                _TRACK[phase] = amax.detach().clone().reshape(1)
            else:
                torch.maximum(t, amax.detach().reshape(1), out=t)
            ascale = amax / E4M3_MAX
        s = ascale.reshape(1, 1).contiguous()      # singletons: TensorWise requires it
        if _POW2:
            # 2^ceil(log2(s)) >= s, and 1/2^k is an exact bf16 exponent shift, so the
            # multiply below introduces no rounding and needs no clamp.
            s = torch.pow(2.0, torch.ceil(torch.log2(s)))
            x8 = (x2 * (1.0 / s).to(x2.dtype)).to(torch.float8_e4m3fn)
            return x8, s
    else:
        s = (x2.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / E4M3_MAX)
    if _EXACT_CAST:
        x8 = (x2.float() / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    else:
        x8 = (x2 / s.to(x2.dtype)).to(torch.float8_e4m3fn)
    return x8, s


def _bscale(s_):
    """Weight scale -> the shape _scaled_mm wants for B: (1,) if singleton, else (1,N)."""
    return s_.reshape(1, 1) if s_.numel() == 1 else s_.unsqueeze(0)


# --------------------------------------------------------------------------- autograd


class _Fp8Matmul(torch.autograd.Function):
    """y = (x/s) @ (W/sw)^T * s * sw ; gradient flows to x only."""

    @staticmethod
    def forward(ctx, x, x8, s, wq, wscale, wq_kn, wscale_k):
        y = torch._scaled_mm(x8, wq.t(), scale_a=s, scale_b=_bscale(wscale),
                             out_dtype=torch.bfloat16, use_fast_accum=_FAST_ACCUM)
        # save the *dgrad* operand: (K,N) row-major when a second copy exists, else the
        # forward buffer itself (N,K) row-major, which needs the patched build.
        ctx.save_for_backward(x8, s, wq if wq_kn is None else wq_kn, wscale_k)
        ctx.no_copy = wq_kn is None
        ctx.shape = x.shape
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        x8, s, w_dgrad, wscale_k = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1])
        dy8, t = _quant_act(dy2, phase="bwd")
        # no_copy: w_dgrad is (N,K) row-major and used as-is (patched build);
        # otherwise it is (K,N) row-major and passed through .t() (stock build).
        mat2 = w_dgrad if ctx.no_copy else w_dgrad.t()
        dx = torch._scaled_mm(dy8, mat2, scale_a=t, scale_b=_bscale(wscale_k),
                              out_dtype=torch.bfloat16, use_fast_accum=_FAST_ACCUM)
        # forward took (ctx, x, x8, s, wq, wscale, wq_kn, wscale_k) -> 7 grads
        return dx.reshape(ctx.shape), None, None, None, None, None, None


# --------------------------------------------------------------------------- patching


def _q(x):
    """Quantise x once; reuse while the very same tensor object is passed again.

    The cache key is a weakref on purpose: holding a strong reference pinned the activation
    (and its whole autograd graph) for the rest of the step, which is pure waste -- x8 is
    the only thing the backward pass reads.
    """
    global _LAST_X
    x2 = x.reshape(-1, x.shape[-1])
    if _GROUP_CACHE and _LAST_X is not None:
        prev, x8, s = _LAST_X
        if prev is not None and prev() is x:
            return x8, s
    x8, s = _quant_act(x2)
    if _GROUP_CACHE:
        _LAST_X = (weakref.ref(x), x8, s)
    return x8, s


def _fp8_forward(self, x):
    w = self.weight
    if w.dtype != torch.float8_e4m3fn:          # not quantised (shouldn't happen)
        return F.linear(x, w, self.bias)
    x8, s = _q(x)
    y = _Fp8Matmul.apply(x, x8, s, w, self._wscale, self._w_kn, self._wscale_k)
    if self.bias is not None:
        y = y + self.bias
    return y


@torch.no_grad()
def _install(lin: torch.nn.Linear, free_base: bool) -> dict:
    w = lin.weight
    dev = w.device
    n, k = w.shape
    wq, wscale, wq_kn, wscale_k = quantize_weight(w)
    rel, cos = quant_error(w, wq, wscale)
    lin.weight = torch.nn.Parameter(wq, requires_grad=False)
    lin._wscale = torch.nn.Parameter(wscale.to(dev), requires_grad=False)
    lin._w_kn = None if wq_kn is None else torch.nn.Parameter(wq_kn.to(dev), requires_grad=False)
    lin._wscale_k = torch.nn.Parameter(wscale_k.to(dev), requires_grad=False)
    lin._ascale = None
    lin.forward = types.MethodType(_fp8_forward, lin)
    if free_base:
        del w
    return dict(out=n, in_=k, rel_err=rel, cos=cos)


def quantize_lm_head(model, verbose: bool = True):
    """Quantise the (tied) LM head into its own fp8 copy.

    embed_tokens must stay bf16 -- it is an embedding lookup, not a GEMM -- so the head
    gets a separate fp8 buffer (+1.0 GiB for a 262k vocab) and a patched forward. Worth
    it because lm_head is the single largest GEMM in the model per token: 1024x3840x262144.
    On builds whose rocBLAS has only fallback kernels for the arch, this is the biggest
    single win available.
    """
    head = getattr(model, "lm_head", None)
    if head is None:
        print("[fp8] no lm_head module -- skipped")
        return None
    w = head.weight
    n, k = w.shape
    tied = False
    try:                                  # gemma ties lm_head to embed_tokens
        emb = model.get_input_embeddings()
        tied = emb is not None and emb.weight is w
    except Exception:                     # noqa: BLE001
        pass
    wq, sw_fwd, wq_kn, sw_dgrad = quantize_weight(w)
    dev = w.device
    # forward scale belongs to the (N,K) buffer, dgrad scale to the (K,N) one
    head._wq = torch.nn.Parameter(wq.detach().to(dev), requires_grad=False)
    head._sw = torch.nn.Parameter(sw_fwd.detach().to(dev), requires_grad=False)
    head._w_dgrad = (None if wq_kn is None
                     else torch.nn.Parameter(wq_kn.detach().to(dev), requires_grad=False))
    head._sw_k = torch.nn.Parameter(sw_dgrad.detach().to(dev), requires_grad=False)

    def _head_fwd(self, x):
        x8, sx = _q(x)
        y = _Fp8Matmul.apply(x, x8, sx, self._wq, self._sw, self._w_dgrad, self._sw_k)
        return y
    head.forward = types.MethodType(_head_fwd, head)
    # Drop the bf16 head. Without this the "quantisation" ADDS ~1 GiB instead of removing
    # ~2 GB: the patched forward only reads _wq/_w_dgrad, so the fp Parameter is dead weight.
    # A tied head shares its storage with embed_tokens, which must stay bf16 -- there the
    # fp8 copy genuinely costs extra.
    freed = 0
    if not tied:
        freed = w.numel() * w.element_size()
        head.weight = torch.nn.Parameter(wq.detach(), requires_grad=False)
        head._wq = head.weight          # one storage, one entry in named_parameters()
    if verbose:
        print(f"[fp8] lm_head quantised {n}x{k} -> {wq.numel()/2**30:.2f} GiB fp8, "
              f"freed {freed/2**30:.2f} GiB bf16" + (" (tied: kept)" if tied else ""))
    return dict(out=n, in_=k, freed=freed)


def enable_fp8_linears(model, free_base: bool = True, verbose: bool = True,
                       skip_names: tuple = ("lm_head", "embed_tokens", "visual", "vision",
                                            "audio", "patch_embed", "pos_embed", "mtp"),
                       plain_patterns: tuple | None = None) -> dict:
    """Quantise (a) the PEFT-wrapped LoRA projections and (b) every other trunk linear.

    (b) previously defaulted to `mlp.{gate,up,down}_proj` only, which is correct for gemma
    (q/k/v/o + MLP is the whole trunk) and wrong for any model with extra projections:
    Qwen3.5's linear-attention layers hold in_proj_qkvz / in_proj_ba / out_proj, and with
    them left in bf16 only 128 of 200 linears were quantised and ~1.6 B params of the
    largest GEMMs ran at bf16. Default is now "all remaining linears", with an explicit
    skip list for the vision tower / embeddings / head.
    """
    from peft.tuners.lora.layer import Linear as LoraLinear

    stats, seen = [], set()
    for name, mod in model.named_modules():
        if not isinstance(mod, LoraLinear):
            continue
        base = getattr(mod, "base_layer", None)
        if not isinstance(base, torch.nn.Linear) or id(base) in seen:
            continue
        if any(s in name for s in skip_names):
            continue
        st = _install(base, free_base=free_base)
        st["name"] = name
        stats.append(st)
        seen.add(id(base))

    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear) or id(mod) in seen:
            continue
        if mod.weight is None or mod.weight.dtype == torch.float8_e4m3fn:
            continue
        if any(s in name for s in skip_names):
            continue
        # PEFT adapters are nn.Linear too: lora_A/lora_B are trainable and must stay bf16,
        # and a zero-initialised lora_B quantises to all-zeros (cos 0.0). The trunk is
        # frozen, so requires_grad is the reliable discriminator on any architecture.
        if "lora_" in name or mod.weight.requires_grad:
            continue
        if plain_patterns and not any(p in name for p in plain_patterns):
            continue
        st = _install(mod, free_base=free_base)
        st["name"] = name
        stats.append(st)
        seen.add(id(mod))

    if not stats:
        raise RuntimeError("enable_fp8_linears found no PEFT lora.Linear base_layers")

    rels = [s["rel_err"] for s in stats]
    coss = [s["cos"] for s in stats]
    bpp = 1 if _SINGLE_COPY else 2          # bytes per parameter actually resident
    if verbose:
        worst = sorted(stats, key=lambda s: -s["rel_err"])[:3]
        print(f"[fp8] {len(stats)} linears | weight rel-err mean {sum(rels)/len(rels):.4f} "
              f"max {max(rels):.4f} | cos min {min(coss):.6f}")
        for s_ in worst:
            print(f"[fp8]   worst {s_['name']} {s_['out']}x{s_['in_']} "
                  f"rel {s_['rel_err']:.4f} cos {s_['cos']:.6f}")
        gib = sum(s_["out"] * s_["in_"] for s_ in stats) * bpp / 2**30
        print(f"[fp8] resident fp8 weights {gib:.2f} GiB "
              f"({'1 copy' if bpp == 1 else '2 copies'}; bf16 would be {gib*2:.2f} GiB)")
    return dict(n=len(stats), rel_mean=sum(rels) / len(rels), rel_max=max(rels),
                cos_min=min(coss), single_copy=_SINGLE_COPY,
                gib=sum(s_["out"] * s_["in_"] for s_ in stats) * bpp / 2**30, stats=stats)


@torch.no_grad()
def reset_tracking(verbose: bool = False):
    """Drop calibration maxima seen so far.

    Needed because step 1 of a chat-templated model produces a loss of ~12 and an
    activation spike (measured amax 5600 vs ~30 in steady state). Calibrating a single
    frozen scale against that spike costs ~3 MCC points.
    """
    _TRACK.update({"fwd": None, "bwd": None})
    _TRACK_AMAX.update({"fwd": 0.0, "bwd": 0.0})
    if verbose:
        print("[fp8] calibration maxima reset")


@torch.no_grad()
def freeze_ascales(model=None, verbose: bool = True) -> float:
    """Freeze ONE global activation scale from the calibration maximum seen so far.

    A per-module scale would break the group cache (q/k/v must share one x8), so the
    frozen scale is global. Rounded up to a power of two, which keeps the multiply
    exact and only costs a clamp for the rare value above the calibrated max.
    """
    dev = torch.device("cuda:0")
    try:
        if model is not None:
            dev = next(model.parameters()).device
    except StopIteration:
        pass
    out = {}
    for phase in ("fwd", "bwd"):
        t = _TRACK[phase]
        if t is not None:
            _TRACK_AMAX[phase] = float(t.max())   # one sync per phase, at freeze time
        amax = _TRACK_AMAX[phase]
        if amax <= 0.0:
            out[phase] = None
            continue
        raw = torch.tensor(amax / E4M3_MAX, dtype=torch.float32)
        _STATIC[phase] = torch.pow(2.0, torch.ceil(torch.log2(raw))).reshape(1, 1).contiguous().to(dev)
        out[phase] = float(_STATIC[phase])
    if verbose:
        print(f"[fp8] froze scales  fwd {out['fwd']} (amax {_TRACK_AMAX['fwd']:.3f})  "
              f"bwd {out['bwd']} (amax {_TRACK_AMAX['bwd']:.3f}) -- amax pass removed")
    return out


# --------------------------------------------------------------------------- self-test


def selftest(M=1024, K=3840, N=15360, device="cuda:0", dtype=torch.bfloat16, scale_mode=None):
    if scale_mode:
        set_options(scale_mode=scale_mode)
    torch.manual_seed(0)
    x = torch.randn(M, K, device=device, dtype=dtype) * 0.5
    w = torch.randn(N, K, device=device, dtype=dtype) / K**0.5
    ref = F.linear(x, w)
    wq, wscale, wq_kn, wscale_k = quantize_weight(w)
    x8, s = _quant_act(x, None)
    y = _Fp8Matmul.apply(x, x8, s, wq, wscale, wq_kn, wscale_k)
    rel = float((y - ref).norm() / ref.norm())
    cos = float(F.cosine_similarity(y.flatten(), ref.flatten(), dim=0))
    dy = torch.randn_like(ref)
    dy8, t = _quant_act(dy, None)
    ref_dx = dy @ w
    # single-copy: the (N,K) forward buffer IS the dgrad operand (row-major mat2, needs
    # the patched build); otherwise use the dedicated (K,N) buffer through .t().
    mat2 = wq if wq_kn is None else wq_kn.t()
    dx = torch._scaled_mm(dy8, mat2, scale_a=t, scale_b=wscale_k.unsqueeze(0),
                          out_dtype=dtype, use_fast_accum=_FAST_ACCUM)
    rel_dx = float((dx - ref_dx).norm() / ref_dx.norm())
    print(f"[selftest:{_SCALE_MODE}:{'1copy' if wq_kn is None else '2copy'}:"
          f"{W_SCALE_MODE}] fwd rel {rel:.4f} cos {cos:.6f} | dgrad rel {rel_dx:.4f}")
    return rel, cos, rel_dx


if __name__ == "__main__":
    for _single in (True, False):
        for _wsc in ("tensor", "channel"):
            set_options(single_copy=_single, w_scale_mode=_wsc, scale_mode="tensor", pow2=True)
            selftest()
