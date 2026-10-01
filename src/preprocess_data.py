"""Export aligned multilingual tokens to separate detection and normalization datasets.

Existing language/split output files are overwritten. Source splits are preserved;
validation becomes dev. Detection languages without validation use the first 5%
of training sentences as dev; normalization training data remains complete.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from datasets import load_dataset

DEFAULT_DATASET = "weerayut/multilexnorm2026-full-private"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "datasets"


def split_detection_dev(output_dir, fraction=0.05):
    """Hold out the first 5% of detection sentences only when dev is absent.

    Existing nonempty dev files are retained. Normalization files are unchanged.
    """
    splits = {}
    for train in sorted((Path(output_dir) / "detection").glob("*/conll_base/train.conll")):
        dev = train.with_name("dev.conll")
        if dev.exists() and dev.read_text(encoding="utf-8").strip():
            continue
        sentences = train.read_text(encoding="utf-8").strip().split("\n\n")
        if not train.read_text(encoding="utf-8").strip() or len(sentences) < 2:
            raise ValueError(f"{train}: need at least two sentences for a dev split")
        size = max(1, int(len(sentences) * fraction))
        dev.write_text("\n\n".join(sentences[:size]) + "\n\n", encoding="utf-8")
        train.write_text("\n\n".join(sentences[size:]) + "\n\n", encoding="utf-8")
        splits[train.parent.parent.name] = size
    return splits


def preprocess_data(ds, output_dir=DEFAULT_OUTPUT):
    """Validate and export a DatasetDict; return per-language/split counts."""
    output_dir = Path(output_dir)
    split_names = {"train": "train", "validation": "dev", "test": "test"}
    counts = Counter()
    trimmed_fields = 0

    # Validate everything before opening output files. Empty targets mean deletion.
    for source_split in split_names:
        for i, row in enumerate(ds[source_split]):
            raw, norm, lang = row["raw"], row["norm"], row["lang"]
            if not raw or len(raw) != len(norm):
                raise ValueError(f"{source_split}[{i}]: invalid token alignment")
            if not isinstance(lang, str) or not lang or Path(lang).name != lang or lang in {".", ".."}:
                raise ValueError(f"{source_split}[{i}]: invalid language")
            for original, normalized in zip(raw, norm):
                if not isinstance(original, str) or not isinstance(normalized, str):
                    raise ValueError(f"{source_split}[{i}]: tokens must be strings")
                if not original.strip():
                    raise ValueError(f"{source_split}[{i}]: invalid source token {original!r}")
                if any(c in original + normalized for c in "\t\r\n"):
                    raise ValueError(f"{source_split}[{i}]: token contains file delimiters")
                trimmed_fields += (original != original.strip()) + (normalized != normalized.strip())

    # Rerunning the export overwrites the corresponding language/split files.
    with ExitStack() as stack:
        files = {}
        for source_split, output_split in split_names.items():
            for row in ds[source_split]:
                lang = row["lang"]
                key = (lang, output_split)
                if key not in files:
                    detection_dir = output_dir / "detection" / lang / "conll_base"
                    normalization_dir = output_dir / "normalization" / lang
                    detection_dir.mkdir(parents=True, exist_ok=True)
                    normalization_dir.mkdir(parents=True, exist_ok=True)
                    files[key] = (
                        stack.enter_context((detection_dir / f"{output_split}.conll").open("w", encoding="utf-8")),
                        stack.enter_context((normalization_dir / f"{output_split}.norm").open("w", encoding="utf-8")),
                    )
                detection_file, normalization_file = files[key]
                for original, normalized in zip(row["raw"], row["norm"]):
                    # Trim surrounding whitespace consistently in both exports.
                    original, normalized = original.strip(), normalized.strip()
                    label = "B-NORM" if original != normalized else "O"
                    detection_file.write(f"{original}\t{label}\n")
                    normalization_file.write(f"{original}\t{normalized}\n")
                    counts[(lang, output_split, "tokens")] += 1
                    counts[(lang, output_split, "changed")] += original != normalized
                detection_file.write("\n")
                normalization_file.write("\n")
                counts[(lang, output_split, "sentences")] += 1

    held_out = split_detection_dev(output_dir)
    for lang, size in held_out.items():
        print(f"Detection {lang}: held out first {size} training sentences for dev (5%).")

    print(f"Exported to {output_dir.resolve()}")
    print(f"Trimmed surrounding whitespace in {trimmed_fields} fields; ds was not modified.")
    print("Source export counts (before detection holdout):")
    print(f"{'Language':<10} {'Split':<6} {'Sentences':>10} {'Tokens':>10} {'Changed':>10}")
    for lang, split in sorted(files):
        print(f"{lang:<10} {split:<6} {counts[lang, split, 'sentences']:>10,} "
              f"{counts[lang, split, 'tokens']:>10,} {counts[lang, split, 'changed']:>10,}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset ID")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--offline", action="store_true", help="Use cached data without network access")
    args = parser.parse_args()
    if args.offline:
        # Configure both libraries before loading any dataset.
        import datasets.config
        import huggingface_hub.constants
        datasets.config.HF_DATASETS_OFFLINE = True
        huggingface_hub.constants.HF_HUB_OFFLINE = True
    ds = load_dataset(args.dataset)
    preprocess_data(ds, args.output_dir)


if __name__ == "__main__":
    main()
