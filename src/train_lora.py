#!/usr/bin/env python3
"""LoRA / QLoRA SFT for binary vulnerability classification on TitanVul.

Fixes relative to the earlier pilot that diverged to NaN at step 10:
  1. the answer span is never truncated away (see prompts.build_example)
  2. supervised-token count is asserted > 0 every step
  3. grad-norm is logged and non-finite updates are skipped, not propagated
  4. optional 4-bit base weights (QLoRA) so >=8B models fit in 32 GB
"""
import argparse
import json
import math
import os
import random
import sys
import time

# expandable_segments:True returns UNINITIALISED memory on this torch build (SPEEDLOG A:
# a freed 15360x3840 bf16 block handed back garbage, NaN count 133217445182461302).
# It used to be force-enabled here; it is now opt-in via --expandable-segments.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
                          AutoProcessor, AutoTokenizer, PreTrainedModel)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import build_example, collate, read_jsonl  # noqa: E402


def load_tokenizer(path):
    try:
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception:
        return AutoProcessor.from_pretrained(path, trust_remote_code=True).tokenizer


def load_model(path, dtype, quant, device, use_kernels=None):
    kwargs = dict(dtype=dtype, device_map={"": device}, low_cpu_mem_usage=True)
    if use_kernels is False:
        # Qwen3.5 hybrid linear attention pulls `kernels-community/fla` from the Hub; its rocm
        # build imports torch._C._distributed_c10d, absent from a USE_DISTRIBUTED=0 torch build.
        # Passing use_kernels=False skips kernelize() and uses the pure-torch fallback.
        kwargs["use_kernels"] = False
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        )
        kwargs.pop("dtype")
    elif quant == "8bit":
        # bitsandbytes LLM.int8. Measured on gfx1201 to be a memory-only lever too;
        # kept so the 4/8/16-bit comparison is reproducible from one code path.
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs.pop("dtype")
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    arch = (cfg.architectures or [""])[0]
    if "ImageTextToText" in arch or "ConditionalGeneration" in arch or "Unified" in arch:
        cls = AutoModelForImageTextToText
    else:
        cls = AutoModelForCausalLM
    try:
        model = cls.from_pretrained(path, **kwargs)
    except Exception as e:
        print(f"[load] {cls.__name__} failed ({e}); falling back to AutoModelForCausalLM")
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    return model, arch


def pick_target_modules(model, rank):
    """Linear layers only; exclude the lm_head and any vision tower."""
    names = set()
    for n, m in model.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        if any(k in n for k in ("vision", "visual", "audio", "embed_tokens", "lm_head", "mtp")):
            continue
        names.add(n.split(".")[-1])
    return sorted(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", default="data/processed/tv_train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--max-code-tokens", type=int, default=1280)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="",
                    help="comma list of linear layer names, e.g. q_proj,v_proj (default: all)")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--quant", default="none", choices=["none", "4bit", "8bit"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--resume", default="", help="dir with state.json/optimizer.pt/sched.pt")
    ap.add_argument("--fp8", action="store_true",
                    help="W8A8 E4M3 on the frozen PEFT base_layers (see src/fp8_linear.py)")
    ap.add_argument("--use-kernels", default="auto", choices=["auto", "off"],
                    help="off: skip Hub kernel loading (needed for Qwen3.5 on a torch build "
                         "without distributed; falls back to the pure-torch linear attention)")
    ap.add_argument("--fp8-fast-accum", action="store_true")
    ap.add_argument("--fp8-fast-cast", action="store_true",
                    help="divide in bf16 instead of fp32 before the fp8 cast")
    ap.add_argument("--fp8-w-scale", default="tensor", choices=["tensor", "channel"],
                    help="tensor = TensorWise kernel (fast); channel = RowWise path")
    ap.add_argument("--fp8-no-pow2", dest="fp8_pow2", action="store_false",
                    help="disable power-of-two activation scales")
    ap.add_argument("--profile-steps", type=int, default=0,
                    help="wrap the last N steps in torch.profiler and dump top kernels")
    ap.add_argument("--fp8-lm-head", action="store_true",
                    help="also quantise lm_head into its own fp8 copy (+1 GiB, big win)")
    ap.add_argument("--fp8-single-copy", default="auto", choices=["auto", "on", "off"],
                    help="one fp8 weight for both products (requires the ROCm patched build)")
    ap.add_argument("--fp8-calib-start", type=int, default=0,
                    help="drop calibration maxima before this step (skip the warmup spike)")
    ap.add_argument("--fp8-freeze-after", type=int, default=0,
                    help="freeze a global activation scale after N steps (delayed scaling)")
    ap.add_argument("--fp8-keep-base", action="store_true",
                    help="keep bf16 master weights on CPU (needed to merge the adapter later)")
    ap.add_argument("--int8", action="store_true",
                    help="W8A8 int8 on the frozen trunk linears (see src/int8_linear.py)")
    ap.add_argument("--int8-lm-head", action="store_true",
                    help="also quantise lm_head into its own int8 copy (+0.94 GiB)")
    ap.add_argument("--int8-single-copy", default="off", choices=["auto", "on", "off"],
                    help="one int8 weight for fwd+dgrad: halves weight VRAM but the dgrad "
                         "permutation is 0.5-0.7x bf16 on gfx1201, so default is off")
    ap.add_argument("--int8-a-scale", default="row", choices=["row", "tensor"],
                    help="per-token (row) or per-tensor activation scale")
    ap.add_argument("--int8-mode", default="gemm", choices=["gemm", "weight_only"],
                    help="gemm: int8xint8 via _int_mm (fast fwd, needs 2 copies for a fast "
                         "dgrad); weight_only: int8 weights + bf16 GEMM (one copy, no layout "
                         "penalty, pays a dequant pass)")
    ap.add_argument("--int8-dequant-cache-gib", type=float, default=0.0,
                    help="weight_only mode: keep dequantised bf16 copies of as many weights "
                         "as fit in this many GiB (a frozen weight is otherwise dequantised "
                         "3x per micro-batch: fwd, checkpoint replay, backward)")
    ap.add_argument("--int8-w-scale", default="channel", choices=["channel", "tensor"],
                    help="per-output-channel or per-tensor weight scale (tensor is forced "
                         "in single-copy mode, where a per-channel scale is not applicable)")
    ap.add_argument("--expandable-segments", action="store_true",
                    help="opt back in to PYTORCH_HIP_ALLOC_CONF=expandable_segments:True "
                         "(known to return uninitialised memory on this build)")
    args = ap.parse_args()
    if args.expandable_segments:
        os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    elif "expandable_segments" in os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""):
        print("[warn] PYTORCH_HIP_ALLOC_CONF requests expandable_segments; this build "
              "returns uninitialised memory with it (SPEEDLOG A)", flush=True)

    # ---- DDP (torchrun sets RANK/WORLD_SIZE/LOCAL_RANK) ----
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world > 1
    if ddp:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")   # RCCL on ROCm; measured 21.2 GB/s
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
    rank0 = (rank == 0)

    # model init must match across ranks; data order must not
    random.seed(args.seed); np.random.seed(args.seed + rank); torch.manual_seed(args.seed)
    def peak_gb():
        try:
            return torch.cuda.max_memory_allocated() / 2**30
        except Exception:
            return float('nan')
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    os.makedirs(args.out, exist_ok=True)
    dtype = getattr(torch, args.dtype)
    logf = open(os.path.join(args.out, "train.log"), "a", buffering=1, encoding="utf-8")

    def log(*a):
        if not rank0:
            return
        s = " ".join(str(x) for x in a)
        print(s, flush=True); logf.write(s + "\n")

    manifest = dict(vars(args), torch=torch.__version__,
                    hip=getattr(torch.version, "hip", None),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    world_size=world, ddp_rank=rank, lora_rank=args.rank)
    if rank0:
        json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=2)
    log("manifest", json.dumps(manifest))
    if ddp:
        log(f"DDP world_size={world} rank={rank} local_rank={local_rank} device={args.device}")

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import TrainingArguments  # noqa: F401  (import check)

    tok = load_tokenizer(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    log("tokenizer ok", type(tok).__name__)

    t0 = time.time()
    model, arch = load_model(args.model, dtype, args.quant, args.device,
                             use_kernels=False if args.use_kernels == "off" else None)
    log(f"model loaded {time.time()-t0:.1f}s arch={arch} "
        f"params={sum(p.numel() for p in model.parameters())/1e9:.2f}B")
    model.config.use_cache = False
    if args.quant != "none":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    targets = ([t.strip() for t in args.targets.split(',') if t.strip()]
               if args.targets else pick_target_modules(model, args.rank))
    log("lora target modules:", targets)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=targets,
    ))
    if args.fp8:
        from fp8_linear import enable_fp8_linears, set_options
        from fp8_linear import supports_rowmajor_mat2
        if args.fp8_single_copy == "auto":
            single = supports_rowmajor_mat2(args.device)
        else:
            single = (args.fp8_single_copy == "on")
        log(f"fp8 single-copy weights: {single} "
            f"({'patched build' if supports_rowmajor_mat2(args.device) else 'stock build'})")
        set_options(fast_accum=args.fp8_fast_accum, exact_cast=not args.fp8_fast_cast,
                    w_scale_mode=args.fp8_w_scale, pow2=args.fp8_pow2, single_copy=single,
                    scale_mode="tensor" if args.fp8_pow2 else "row")
        st = enable_fp8_linears(model, free_base=not args.fp8_keep_base)
        if args.fp8_lm_head:
            from fp8_linear import quantize_lm_head
            quantize_lm_head(model)
        log(f"fp8 on: {st['n']} linears | weight rel-err mean {st['rel_mean']:.4f} "
            f"max {st['rel_max']:.4f} cos_min {st['cos_min']:.6f} | "
            f"resident {st['gib']:.2f} GiB")
        if rank0:
            # keep the per-matrix names: coverage is the thing that silently went wrong on
            # Qwen3.5 (linear-attention projections left in bf16), so it must be auditable
            json.dump(dict({k: v for k, v in st.items() if k != "stats"},
                           names=[(s["name"], s["out"], s["in_"]) for s in st["stats"]]),
                      open(os.path.join(args.out, "fp8_stats.json"), "w"), indent=2)
        # the bf16 weights and the fp32 quantisation temporaries are dead now, but the
        # caching allocator still holds their blocks; without this the *recorded* peak
        # (and the on-card reserve) includes the quantisation transient, ~10 GiB too high
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        log(f"post-quantise vram {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated, "
            f"{torch.cuda.memory_reserved()/2**30:.2f} GiB reserved")
    if args.int8:
        from int8_linear import enable_int8_linears, set_options
        single = (args.int8_single_copy == "on")
        w_scale = args.int8_w_scale
        if single and w_scale == "channel":
            # a per-output-channel scale cannot ride on the dgrad product, whose output dim
            # is K; single-copy therefore requires a per-tensor weight scale
            w_scale = "tensor"
            log("int8 single-copy: forcing --int8-w-scale tensor")
        set_options(a_scale=args.int8_a_scale, w_scale=w_scale, single_copy=single,
                    mode=args.int8_mode, dequant_cache_gib=args.int8_dequant_cache_gib)
        st = enable_int8_linears(model, free_base=not args.fp8_keep_base)
        if args.int8_lm_head:
            from int8_linear import quantize_lm_head
            quantize_lm_head(model)
        from int8_linear import compact_weights
        compact_weights()
        log(f"int8 on: {st['n']} linears | weight rel-err mean {st['rel_mean']:.4f} "
            f"max {st['rel_max']:.4f} cos_min {st['cos_min']:.6f} | "
            f"int8 weights {st['gib']:.2f} GiB/copy | single_copy={single} "
            f"a={args.int8_a_scale} w={w_scale} mode={args.int8_mode}")
        if rank0:
            json.dump({k: v for k, v in st.items() if k != "stats"},
                      open(os.path.join(args.out, "int8_stats.json"), "w"), indent=2)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        log(f"post-quantise vram {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated, "
            f"{torch.cuda.memory_reserved()/2**30:.2f} GiB reserved")
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        # find_unused_parameters is belt-and-braces: gemma-4-12B was verified to carry
        # q/k/v/o only in model.language_model (48/48/40/48), no vision-tower copies,
        # so in practice every LoRA param is hit; the flag costs little and prevents a
        # step-1 'finished reduction' crash if a target list is ever widened.
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True,
                    gradient_as_bucket_view=True)
    if args.fp8 and torch.cuda.is_available():
        log(f"post-fp8 vram {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated")
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    log(f"trainable {n_tr:,} / {n_all:,} ({100*n_tr/n_all:.3f}%)")

    rows = read_jsonl(args.train)
    if args.limit:
        rows = rows[: args.limit]
    log("train samples", len(rows))

    ds = [build_example(tok, r, args.max_len, args.max_code_tokens) for r in rows]
    lengths = [len(x["input_ids"]) for x in ds]
    log(f"token lengths min={min(lengths)} med={int(np.median(lengths))} max={max(lengths)}")

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(ds)
        def __getitem__(self, i): return ds[i]

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    if ddp:
        sampler = torch.utils.data.DistributedSampler(
            DS(), num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
        loader = torch.utils.data.DataLoader(
            DS(), batch_size=args.batch_size, sampler=sampler,
            collate_fn=lambda b: collate(b, pad_token_id=pad_id), num_workers=0)
    else:
        sampler = None
        loader = torch.utils.data.DataLoader(
            DS(), batch_size=args.batch_size, shuffle=True,
            collate_fn=lambda b: collate(b, pad_token_id=pad_id), num_workers=0,
        )
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    total = max(1, math.ceil(len(loader) / args.grad_accum * args.epochs))
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    dev = torch.device(args.device)

    def save_ckpt(path):
        if not rank0:
            return
        os.makedirs(path, exist_ok=True)
        (model.module if ddp else model).save_pretrained(path)
        torch.save(opt.state_dict(), os.path.join(path, "optimizer.pt"))
        torch.save(sched.state_dict(), os.path.join(path, "sched.pt"))
        json.dump(dict(step=step, upd=upd, tokens_seen=tok_count),
                  open(os.path.join(path, "state.json"), "w"))

    step = upd = tok_count = 0
    bad = 0
    _frozen = False
    _calib_reset = False
    if args.resume and os.path.exists(os.path.join(args.resume, "state.json")):
        st = json.load(open(os.path.join(args.resume, "state.json")))
        step, upd, tok_count = st["step"], st["upd"], st.get("tokens_seen", 0)
        po = os.path.join(args.resume, "optimizer.pt")
        ps = os.path.join(args.resume, "sched.pt")
        if os.path.exists(po):
            opt.load_state_dict(torch.load(po, map_location="cpu"))
        if os.path.exists(ps):
            sched.load_state_dict(torch.load(ps))
        log(f"resumed from {args.resume}: step={step} upd={upd} tokens={tok_count}")
    start_step = step

    model.train()
    opt.zero_grad(set_to_none=True)
    prof = None
    if args.profile_steps:
        from torch.profiler import profile, ProfilerActivity
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                       record_shapes=False, profile_memory=False)
    running, gnorms = 0.0, []
    t_start = time.time()
    stop = False
    for epoch in range(math.ceil(args.epochs)):
        for batch in loader:
            if step < start_step:          # resume: skip already-consumed batches
                step += 1
                continue
            batch = {k: v.to(dev) for k, v in batch.items()}
            labels = batch["labels"]
            sup = int((labels[:, 1:] != -100).sum())
            if sup == 0:
                raise RuntimeError("batch has zero supervised tokens -- prompt construction bug")
            if prof is not None and step == max(start_step, args.profile_steps):
                prof.__enter__()          # profile the tail of the run
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"], use_cache=False)
            logits = out.logits[:, :-1, :]
            tgt = labels[:, 1:]
            mask = tgt != -100
            loss = F.cross_entropy(logits[mask].float(), tgt[mask])
            if not torch.isfinite(loss):
                bad += 1
                log(f"step {step} NON-FINITE loss, skipping batch")
                opt.zero_grad(set_to_none=True)
                step += 1
                continue
            # DDP must only all-reduce at the grad-accum boundary; without no_sync it
            # syncs 21.3 MB of LoRA grads on every micro-step (measured: 0.945 -> 1.41 s/step).
            if ddp and (step + 1) % args.grad_accum != 0:
                with model.no_sync():
                    (loss / args.grad_accum).backward()
            else:
                (loss / args.grad_accum).backward()
            step += 1
            tok_count += int(batch["attention_mask"].sum())
            running += float(loss)
            del out, logits, loss

            if step % args.grad_accum == 0:
                g = torch.nn.utils.clip_grad_norm_(trainable, args.clip)
                gn = float(g)
                gnorms.append(gn)
                if torch.isfinite(g) and g > 0:
                    opt.step()
                else:
                    bad += 1
                    log(f"update {upd} non-finite grad norm {gn}, skipped")
                sched.step(); opt.zero_grad(set_to_none=True)
                upd += 1
                if upd % 10 == 0:
                    log(f"UPDATE {upd}/{total} lr {sched.get_last_lr()[0]:.2e} "
                        f"gnorm {np.mean(gnorms[-10:]):.3f} elapsed {(time.time()-t_start)/60:.1f}min "
                        f"peakvram {peak_gb():.1f}GB")
                if (args.fp8 and args.fp8_calib_start and not _calib_reset
                        and step >= args.fp8_calib_start):
                    from fp8_linear import reset_tracking
                    reset_tracking(); _calib_reset = True
                if (args.fp8 and args.fp8_freeze_after and not _frozen
                        and step >= args.fp8_freeze_after):
                    from fp8_linear import freeze_ascales
                    freeze_ascales(model)
                    _frozen = True
                if args.save_every and upd % args.save_every == 0:
                    save_ckpt(os.path.join(args.out, f"ckpt-{upd}"))
                if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
                    log("time budget reached"); stop = True; break
                if upd >= total:
                    stop = True; break
            if step % args.log_every == 0:
                log(f"epoch {epoch} step {step}/{len(loader)} loss {running/max(1,min(step,args.log_every)):.4f} "
                    f"sup={sup} tok/s {tok_count/(time.time()-t_start):.0f} "
                    f"vram {peak_gb():.1f}GB")
                running = 0.0
        if stop:
            break

    if prof is not None and rank0:
        prof.__exit__(None, None, None)
        try:
            ka = prof.key_averages()
            def dev_t(r):
                for k in ("self_device_time_total", "self_cuda_time_total"):
                    v = getattr(r, k, None)
                    if v:
                        return v
                return 0
            tot = sum(dev_t(r) for r in ka) or 1
            log("=== top kernels by self device time ===")
            for r in sorted(ka, key=lambda r: -dev_t(r))[:15]:
                d = dev_t(r)
                log(f"  {d/tot*100:6.2f}%  {d/1e3:9.1f} ms  {r.key[:78]}")
        except Exception as e:
            log("profile dump failed", repr(e))

    if rank0:
        (model.module if ddp else model).save_pretrained(args.out)
        tok.save_pretrained(args.out)
        torch.save(opt.state_dict(), os.path.join(args.out, "optimizer.pt"))
        torch.save(sched.state_dict(), os.path.join(args.out, "sched.pt"))
        json.dump(dict(step=step, upd=upd, tokens_seen=tok_count),
                  open(os.path.join(args.out, "state.json"), "w"))
        summary = dict(steps=step, updates=upd, skipped_batches=bad,
                       minutes=round((time.time() - t_start) / 60, 2),
                       tokens=tok_count, world_size=world,
                       grad_norm_mean=float(np.mean(gnorms)) if gnorms else None)
        json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
        log("DONE", json.dumps(summary))
    if ddp:
        import torch.distributed as dist
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
