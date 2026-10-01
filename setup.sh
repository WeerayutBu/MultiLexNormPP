#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

# Project environment and dataset exports.
uv sync --locked
uv run python -m src.preprocess_data "$@"

# MaChAmp environment for detection training.
if [[ ! -f machamp/train.py ]]; then
    git clone https://github.com/machamp-nlp/machamp.git machamp
fi
if [[ ! -x machamp/.venv/bin/python ]]; then
    uv venv --python 3.12 machamp/.venv
fi
uv pip install --python machamp/.venv/bin/python -r machamp/requirements.txt

# Generate configs for languages that have train and dev data.
uv run python - <<'PY'
import json
from pathlib import Path

root = Path.cwd()
for folder in sorted((root / "datasets/detection").iterdir()):
    data = folder / "conll_base"
    if not all((data / f"{split}.conll").exists() for split in ("train", "dev")):
        print(f"Skipping {folder.name}: train/dev split missing")
        continue
    config = {
        f"detection_{folder.name}": {
            "train_data_path": str(Path("..") / data.relative_to(root) / "train.conll"),
            "dev_data_path": str(Path("..") / data.relative_to(root) / "dev.conll"),
            "word_idx": 0,
            "tasks": {"normalization_detection": {"task_type": "seq", "column_idx": 1}},
        }
    }
    output = root / "configs/datasets" / f"{folder.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

echo 'Setup complete. Train new detection models with ./run_detection.sh.'
