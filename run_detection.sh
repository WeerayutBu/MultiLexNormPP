#!/usr/bin/env bash
set -euo pipefail

# Resolve paths from this script, regardless of the caller's directory.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cd machamp

languages=(en th id ja ko vi)
# languages=(de hr iden nl sl sr)
# da, es, it, tr, trde need dev splits and dataset configs first.

for lang in "${languages[@]}"; do
    .venv/bin/python3 train.py \
        --dataset_configs "../configs/datasets/${lang}.json" \
        --parameters_config ../configs/params-xlmr.json \
        --name weerayut.xlmr \
        --model_dir "../checkpoints/machamp/${lang}" \
        --device 0
done
