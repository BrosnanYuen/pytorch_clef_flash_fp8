"""Probe: can Cloudflare/clef-flash be trained/scored with this project's text pipeline?

Answers four questions without training:
  1. does the tokenizer's chat template render (this repo is any-to-any, image_token_id present)?
  2. does AutoModelForImageTextToText load it, and at what peak VRAM?
  3. does one forward produce usable Yes/No log-likelihoods (the eval_score.py contract)?
  4. does this build have the ROCm row-major-mat2 `_scaled_mm` patch (needed for fp8 single-copy)?
  5. which nn.Linear modules exist, so we know what `--targets q_proj,k_proj,v_proj,o_proj`
     and the fp8/lm_head patch will actually cover on a hybrid-attention model.

Run with the patched fork:
  /home/brosnan/torch-fp8/pytorch/.venv/bin/python scripts/clef_flash_probe.py --model models/clef-flash
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def check_scaled_mm_patch():
    """The 0001 patch compiles out the H100-only 'tn' guard on ROCm."""
    try:
        a = torch.randn(64, 128, device="cuda:0", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        b = torch.randn(128, 64, device="cuda:0", dtype=torch.bfloat16).t()  # (128,64) col-major
        w = torch.randn(64, 128, device="cuda:0", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        b_rowmajor = w.t()                                                   # (128,64) row-major
        sa = torch.tensor(1.0, device="cuda:0")
        sb = torch.tensor(1.0, device="cuda:0")
        torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch._scaled_mm(a, b_rowmajor, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        return True, "row-major mat2 accepted -> patch 0001 active (single-copy fp8 available)"
    except Exception as exc:                                                 # noqa: BLE001
        return False, f"row-major mat2 rejected -> {str(exc)[:180]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/clef-flash")
    ap.add_argument("--prompts", default="data/processed/benchvul_eval_prompts.jsonl")
    args = ap.parse_args()

    from transformers import AutoTokenizer, AutoModelForImageTextToText
    import prompts as P

    ok, msg = check_scaled_mm_patch()
    print(f"[patch] {msg}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"[tok] {type(tok).__name__} vocab={len(tok)} eos={tok.eos_token_id} "
          f"pad={tok.pad_token_id} chat_template={'yes' if tok.chat_template else 'NO'}")

    rec = json.loads(open(args.prompts).readline())
    code = rec.get("code") or rec.get("func") or rec.get("text") or ""
    lang = rec.get("lang", "C")
    text = P.render(tok, code[:2000], lang)
    print(f"[prompt] {len(text)} chars, tail={text[-120:]!r}")

    for ans in (P.ANSWER_POS, P.ANSWER_NEG):
        ids = tok(ans, add_special_tokens=False).input_ids
        print(f"[answer] {ans!r} -> {ids} ({tok.convert_ids_to_tokens(ids)})")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, low_cpu_mem_usage=True,
        trust_remote_code=True)
    n = sum(p.numel() for p in model.parameters())
    print(f"[model] {type(model).__name__} params={n/1e9:.2f}B "
          f"peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")

    kinds = collections.Counter()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            kinds[name.split(".")[-1]] += 1
    print(f"[linear] {sum(kinds.values())} nn.Linear; by suffix: {dict(kinds)}")

    # Yes/No two-way likelihood, exactly as eval_score.py does it
    model.eval()
    with torch.no_grad():
        enc = tok(text, return_tensors="pt").to("cuda:0")
        out = model(**enc)
        lg = out.logits[0, -1].float()
        lsm = torch.log_softmax(lg, dim=-1)
        yes = tok("Yes", add_special_tokens=False).input_ids[0]
        no = tok("No", add_special_tokens=False).input_ids[0]
        e = torch.tensor([lsm[yes], lsm[no]])
        pv = (e[0] / e.sum()).exp().item()
    print(f"[score] logit(Yes)={lg[yes].item():+.3f} logit(No)={lg[no].item():+.3f} "
          f"p(vulnerable)={pv:.4f} label={rec.get('label')}")
    print(f"[vram] peak after forward {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
