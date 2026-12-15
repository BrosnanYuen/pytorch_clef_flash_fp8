#!/usr/bin/env bash
# clef-flash, fp8 single-copy + lm_head, dynamic scale, full TitanVul (65,802 pairs).
# Uses the patched fork (see BUILD.md). Run from the project root (~/models).
set -euo pipefail
FORK=${FORK:-/home/brosnan/torch-fp8/pytorch/.venv/bin/python}
$FORK src/train_lora.py \
  --model models/clef-flash \
  --train data/processed/tv_train.jsonl \
  --out runs/clef_flash_fp8_single_dyn_full \
  --epochs 1 --max-len 1024 --max-code-tokens 900 \
  --grad-accum 8 --batch-size 1 --rank 16 --alpha 32 \
  --lr 5e-5 --warmup 0.03 --clip 1.0 --seed 42 \
  --targets q_proj,k_proj,v_proj,o_proj,out_proj,in_proj_qkv,in_proj_z,in_proj_a,in_proj_b \
  --fp8 --fp8-fast-accum --fp8-lm-head --fp8-single-copy on --fp8-w-scale tensor \
  --save-every 250 --log-every 1000
