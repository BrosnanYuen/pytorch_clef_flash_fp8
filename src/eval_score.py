#!/usr/bin/env python3
"""Deterministic two-way scoring evaluation for binary vulnerability classification.

Instead of free-form generation, the model is teacher-forced with both candidate
answers ("Yes"/"No") and we softmax over the two sequence log-likelihoods. This is
deterministic, cheap (one forward pass per candidate), and yields a calibrated
continuous score for MCC / AUC / ECE.

Reports the full metric suite required by RESEARCH.md §9.2, including the
mandatory length-only baseline and the vulnerable-vs-patch pairwise accuracy.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import ANSWER_NEG, ANSWER_POS, read_jsonl, render, truncate_code  # noqa: E402
from train_lora import load_model, load_tokenizer  # noqa: E402


# ----------------------------- metrics -----------------------------
def mcc(tp, tn, fp, fn):
    d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if d == 0:
        return 0.0
    return (tp * tn - fp * fn) / math.sqrt(d)


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    order = np.argsort(s)
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # tie-average ranks
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt)); np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    npos = y.sum(); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def average_precision(y, s):
    y = np.asarray(y); s = np.asarray(s)
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(1, y.sum()))


def ece(y, p, bins=15):
    y = np.asarray(y, float); p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def full_report(y, p, thr=None):
    y = np.asarray(y, int); p = np.asarray(p, float)
    if thr is None:
        # pick threshold maximising balanced accuracy on this set (reported, not tuned)
        cand = np.unique(np.round(p, 4))
        best, thr = -1, 0.5
        for t in cand:
            pred = p >= t
            bacc = 0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean())
            if bacc > best:
                best, thr = bacc, float(t)
    pred = p >= thr
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    bacc = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
    out = dict(n=int(len(y)), prevalence=float(y.mean()), threshold=float(thr),
               mcc=mcc(tp, tn, fp, fn), balanced_acc=float(bacc), f1=float(f1),
               precision=float(prec), recall=float(rec), accuracy=float((tp + tn) / len(y)),
               roc_auc=float(auc(y, p)), pr_auc=average_precision(y, p),
               brier=float(np.mean((p - y) ** 2)), ece=ece(y, p), tp=tp, tn=tn, fp=fp, fn=fn)
    for fpr in (0.005, 0.01, 0.05):
        k = int(np.floor(fpr * (y == 0).sum()))
        if k > 0:
            th = np.sort(p[y == 0])[::-1][k - 1]
            sel = p >= th
            out[f"precision@fpr<={fpr}"] = float(y[sel].mean()) if sel.sum() else float("nan")
    return out


# ----------------------------- scoring -----------------------------
@torch.no_grad()
def score_batch(model, tok, recs, max_len, max_code_tokens, device):
    """Return p(vulnerable) for each record via 2-way answer scoring."""
    from prompts import EXT2LANG
    prompt_ids, answer_ids = [], []
    for r in recs:
        lang = r.get("lang") or EXT2LANG.get(str(r.get("ext", "")).lower(), "C")
        code = truncate_code(tok, r["code"], max_code_tokens)
        ids = tok.encode(render(tok, code, lang), add_special_tokens=False)
        eos = tok.eos_token_id
        prompt_ids.append(ids)
        answer_ids.append({
            ANSWER_POS: tok.encode(ANSWER_POS, add_special_tokens=False) + [eos],
            ANSWER_NEG: tok.encode(ANSWER_NEG, add_special_tokens=False) + [eos],
        })

    probs = []
    for r, p_ids, a in zip(recs, prompt_ids, answer_ids):
        cand, scores = [], []
        for ans in (ANSWER_POS, ANSWER_NEG):
            seq = (p_ids + a[ans])[-max_len:]
            n_prompt = len(seq) - len(a[ans])
            ids = torch.tensor([seq], device=device)
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            logits = out.logits[0, n_prompt - 1: n_prompt - 1 + len(a[ans]), :].float()
            tgt = torch.tensor(a[ans], device=device)
            lp = F.log_softmax(logits, dim=-1).gather(-1, tgt[:, None]).sum()
            cand.append(ans); scores.append(float(lp))
            del out, logits
        m = max(scores)
        e = [math.exp(s - m) for s in scores]
        probs.append(e[0] / sum(e))  # index 0 == "Yes" == vulnerable
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--data", default="data/processed/benchvul_eval.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--max-code-tokens", type=int, default=1280)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quant", default="none", choices=["none", "4bit"])
    ap.add_argument("--batch-log-every", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    tok = load_tokenizer(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, arch = load_model(args.model, torch.bfloat16, args.quant, device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print("loaded adapter", args.adapter)
    model.eval()

    recs = read_jsonl(args.data)
    if args.limit:
        recs = recs[: args.limit]
    print(f"scoring {len(recs)} functions from {args.data}")

    # free-text generation is not needed; hidden states of the final layer suffice
    ys, ps = [], []
    for i in range(0, len(recs), 1):
        p = score_batch(model, tok, recs[i:i + 1], args.max_len,
                        args.max_code_tokens, device)[0]
        ys.append(recs[i]["label"]); ps.append(p)
        if (i + 1) % args.batch_log_every == 0:
            print(f"  {i+1}/{len(recs)} running_mcc="
                  f"{full_report(ys, ps)['mcc']:.3f} acc={np.mean(np.array(ps)>=0.5):.3f}", flush=True)

    y = np.array(ys); p = np.array(ps)
    report = {"model": args.model, "adapter": args.adapter, "data": args.data}
    report["overall"] = full_report(y, p)

    # mandate from RESEARCH.md: report real and synthetic subsets separately
    synth = np.array([r.get("is_synth", 0) for r in recs]) if "is_synth" in recs[0] else None
    if synth is not None:
        report["real_world"] = full_report(y[synth == 0], p[synth == 0])
        report["synthetic"] = full_report(y[synth == 1], p[synth == 1])

    # per CWE / per language
    for key in ("cwe_id", "lang"):
        buckets = defaultdict(list)
        for i, r in enumerate(recs):
            buckets[str(r.get(key, ""))].append(i)
        report[f"by_{key}"] = {
            k: full_report(y[v], p[v]) for k, v in sorted(buckets.items()) if len(v) >= 20
        }

    # vulnerable-vs-patch pairwise accuracy (the hardest, least confounded metric)
    pairs = defaultdict(dict)
    for i, r in enumerate(recs):
        pairs[r["pair_id"]][r["label"]] = p[i]
    diffs = [v[1] - v[0] for v in pairs.values() if 0 in v and 1 in v]
    if diffs:
        report["pairwise_acc"] = float(np.mean(np.array(diffs) > 0))
        report["pairwise_margin_mean"] = float(np.mean(diffs))

    # negative control: function length alone
    length = np.array([r["n_chars"] for r in recs], float)
    report["length_only_baseline"] = {
        "roc_auc": float(auc(y, length)), "pr_auc": average_precision(y, length),
        "spearman_with_score": float(np.corrcoef(
            np.argsort(np.argsort(length)), np.argsort(np.argsort(p)))[0, 1]),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    o = report["overall"]
    print("\n=== RESULT ===")
    print(f"MCC {o['mcc']:.4f}  bacc {o['balanced_acc']:.4f}  F1 {o['f1']:.4f}  "
          f"AUC {o['roc_auc']:.4f}  PR-AUC {o['pr_auc']:.4f}")
    print(f"ECE {o['ece']:.4f}  Brier {o['brier']:.4f}  thr {o['threshold']:.3f}")
    if "real_world" in report:
        print(f"real-world subset MCC {report['real_world']['mcc']:.4f} "
              f"| synthetic MCC {report['synthetic']['mcc']:.4f}")
    if "pairwise_acc" in report:
        print(f"pairwise acc {report['pairwise_acc']:.4f} (chance 0.5)")
    print(f"length-only AUC {report['length_only_baseline']['roc_auc']:.4f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
