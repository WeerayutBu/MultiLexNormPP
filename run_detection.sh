#!/usr/bin/env bash
set -euo pipefail

# Resolve paths from this script, regardless of the caller's directory.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cd machamp

languages=(da de en es hr id iden it ja ko nl sl sr th tr trde vi)
# Missing detection dev splits are created automatically during preprocessing.

for lang in "${languages[@]}"; do
    if [[ -f "../checkpoints/machamp/${lang}/model.pt" && -f "../checkpoints/machamp/${lang}/metrics_epoch_19.json" ]]; then
        echo "Skipping ${lang}: 20-epoch model already trained."
        continue
    fi
    echo "Training ${lang}"
    ../.venv/bin/python3 train.py \
        --dataset_configs "../configs/datasets/${lang}.json" \
        --parameters_config ../configs/params-xlmr.json \
        --name detection.xlmr \
        --model_dir "../checkpoints/machamp/${lang}" \
        --device 0
done
