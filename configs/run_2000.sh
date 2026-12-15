#!/usr/bin/env bash
# clef-flash fp8 single+dynamic on the 2,000-pair pilot (apples-to-apples with the gemma
# training-precision comparisons). Same fork.
set -euo pipefail
FORK=${FORK:-/home/brosnan/torch-fp8/pytorch/.venv/bin/python}
$FORK src/train_lora.py \
  --model models/clef-flash \
  --train data/processed/train2000.jsonl \
  --out runs/clef_flash_fp8_single_dyn2000 \
  --epochs 1 --max-len 1024 --max-code-tokens 900 \
  --grad-accum 4 --batch-size 1 --rank 8 --alpha 16 \
  --lr 2e-5 --warmup 0.03 --clip 1.0 --seed 42 \
  --targets q_proj,k_proj,v_proj,o_proj,out_proj,in_proj_qkv,in_proj_z,in_proj_a,in_proj_b \
  --fp8 --fp8-fast-accum --fp8-lm-head --fp8-single-copy on --fp8-w-scale tensor \
  --log-every 100
