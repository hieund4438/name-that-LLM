#!/usr/bin/env bash
# CPU smoke test of the deep pipeline with tiny random models (no internet, no GPU needed).
# Usage: bash scripts/smoke_test.sh   (needs data/raw/train.csv and test.csv)
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
T=${TMPDIR:-/tmp}/ntl_smoke
mkdir -p "$T"
python scripts/make_tiny_models.py data/raw/train.csv "$T/tiny"
for spec in "exp002_deberta_v3_base:tiny-deberta" "exp004_qwen3_4b_lora:tiny-qwen3"; do
  cfg=${spec%%:*}; m=${spec##*:}
  python -m src.train --config configs/$cfg.yaml --out "$T/models" --folds 0,1 --limit 120 \
      --set model_name="$T/tiny/$m" epochs=1 num_workers=0
  python -m src.train --config configs/$cfg.yaml --out "$T/models" --assemble
  python -m src.predict --exp-dir "$T/models/$cfg" --out "$T/preds/$cfg" --base-model "$T/tiny/$m"
  python -m src.predict --exp-dir "$T/models/$cfg" --out "$T/preds/$cfg" --combine
done
echo "smoke test OK -> $T"
