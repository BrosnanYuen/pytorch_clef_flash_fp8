#!/usr/bin/env bash
# BenchVul scoring. The wheel venv is sufficient (inference has no fp8); it also has the
# distributed-enabled torch so the fused linear-attention kernel loads.
set -euo pipefail
PY=${PY:-/home/brosnan/models/.venv/bin/python}
ADAPTER=${1:-runs/clef_flash_fp8_single_dyn_full}
$PY src/eval_score.py --model models/clef-flash --adapter "$ADAPTER" \
  --data data/processed/benchvul_eval.jsonl \
  --out "$ADAPTER/eval_hf_full.json"
$PY src/eval_score.py --model models/clef-flash --adapter "$ADAPTER" \
  --data data/processed/benchvul_probe.jsonl \
  --out "$ADAPTER/eval_hf_probe.json"
