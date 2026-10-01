# MultiLexNormPP

MaChAmp detection → entropy-based MFR → eight-shot LLM.

## 1. Data preparation

```bash
uv sync --locked
uv run hf auth login
uv run python -m src.preprocess_data
```

Missing detection dev splits use the first 5% of training sentences. Requires private dataset access. Notebook: [data.ipynb](data.ipynb).

## 2. Prepare detection models

```bash
uv venv --python 3.12 machamp/.venv
uv pip install --python machamp/.venv/bin/python -r machamp/requirements.txt
./run_detection.sh
```

Set languages in [run_detection.sh](run_detection.sh), or reuse `checkpoints/machamp/<lang>/model.pt`.

## 3. Inference

Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. Run [inference.ipynb](inference.ipynb) with `.venv/bin/python`; choose the language and model.

Tune on dev predictions with [find_threshold.ipynb](find_threshold.ipynb). Thresholds: [configs/entropy-thresholds.json](configs/entropy-thresholds.json).
