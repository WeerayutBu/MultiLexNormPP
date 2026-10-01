"""Tune the Miller–Madow entropy cutoff for MFR + LLM normalization on dev data.

Search procedure:
1. Build source-token -> normalized-target counts from training data.
2. Calculate Miller–Madow entropy once for each source token.
3. For each candidate threshold, use the most frequent training target when
   entropy <= threshold; otherwise keep the LLM prediction. Unseen tokens
   always keep the LLM prediction.
4. Compare revised predictions with gold development targets using
   ERR by default, and select the highest-scoring candidate. Ties select
   the smallest threshold.

The MFR replacement logic is unchanged. ERR now matches the original saved
evaluation; use metric="f1" to reproduce the previous F1 search. All 11 default candidate F1 scores
matched the original implementation on the English dev predictions used for
verification. The implementation caches counts and entropy, validates alignment,
and reports the unmodified LLM baseline alongside the candidate scores.

Use real development predictions for meaningful tuning. The bundled synthetic
example demonstrates the calculation; it does not validate a model threshold.
This is normalization-dictionary entropy, not detection-model confidence.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

DEFAULT_THRESHOLDS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 100.0)


def build_lookup(train_path):
    """Read source/target pairs once; return source -> (most frequent target, entropy)."""
    counts = {}
    for line_number, line in enumerate(Path(train_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.strip().split("\t")
        if len(fields) == 1:
            fields.append("")  # Preserve deletion targets, like the original reader.
        if len(fields) != 2:
            raise ValueError(f"{train_path}:{line_number}: expected two columns")
        source, target = fields
        counts.setdefault(source, Counter())[target] += 1
    if not counts:
        raise ValueError("Training data is empty")
    lookup = {}
    for source, targets in counts.items():
        total = sum(targets.values())
        entropy = -sum((n / total) * math.log2(n / total) for n in targets.values())
        entropy += (len(targets) - 1) / (2 * total * math.log(2))
        lookup[source] = (max(targets, key=targets.get), entropy)
    return lookup


def apply_threshold(original, predictions, lookup, threshold):
    """Use MFR where entropy <= threshold, otherwise retain the LLM prediction."""
    if len(original) != len(predictions):
        raise ValueError("Original/prediction sentence counts differ")
    output = []
    for raw, predicted in zip(original, predictions):
        if len(raw) != len(predicted):
            raise ValueError("Original/prediction token counts differ")
        output.append([
            lookup[token][0] if token in lookup and lookup[token][1] <= threshold else prediction
            for token, prediction in zip(raw, predicted)
        ])
    return output


def score(original, gold, predictions):
    # Count correctly normalized tokens as true positives.
    correct = tp = fp = fn = total = 0
    for raw, targets, predicted in zip(original, gold, predictions):
        for token, target, prediction in zip(raw, targets, predicted):
            total += 1
            correct += target == prediction
            if token != target:
                tp += target == prediction
                fn += target != prediction
            else:
                fp += target != prediction
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    accuracy = correct / total
    lai = (total - tp - fn) / total
    # Match the original normEval.py calculation. ERR is undefined when
    # the gold data requires no normalization.
    err = (accuracy - lai) / (1 - lai) if lai != 1 else None
    return {"lai": 100 * lai, "err": 100 * err if err is not None else None,
            "accuracy": 100 * accuracy, "precision": 100 * precision,
            "recall": 100 * recall, "f1": 100 * f1}


def tune_threshold(results_path, train_path, thresholds=DEFAULT_THRESHOLDS, metric="err"):
    """Search candidate cutoffs using training counts and development predictions.

    results_path must contain aligned original, norm (gold), and predictions
    token lists. Scores are percentages. Returns the unchanged LLM baseline,
    all candidate scores, and the threshold with the highest selected metric.
    The default ERR matches the original normEval.py; metric="f1" selects F1.
    Source prediction files are not modified, and LLM inference is not rerun.
    """
    if metric not in {"err", "f1"}:
        raise ValueError("metric must be err or f1")
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    original, gold, predictions = (data[key] for key in ("original", "norm", "predictions"))
    if not original or not (len(original) == len(gold) == len(predictions)):
        raise ValueError("Expected nonempty, aligned original/norm/predictions sentence lists")
    for i, (raw, targets, predicted) in enumerate(zip(original, gold, predictions)):
        if not raw or not (len(raw) == len(targets) == len(predicted)):
            raise ValueError(f"Sentence {i}: empty sentence or unequal token counts")
        if not all(isinstance(token, str) for tokens in (raw, targets, predicted) for token in tokens):
            raise ValueError(f"Sentence {i}: tokens must be strings")
    thresholds = sorted(set(float(t) for t in thresholds))
    if not thresholds or any(not math.isfinite(t) or t < 0 for t in thresholds):
        raise ValueError("Supply at least one finite, nonnegative threshold")
    lookup = build_lookup(train_path)
    baseline = score(original, gold, predictions)
    if metric == "err" and baseline["err"] is None:
        raise ValueError("ERR is undefined: gold data requires no normalization")
    rows = []
    for threshold in thresholds:
        revised = apply_threshold(original, predictions, lookup, threshold)
        row = {"threshold": threshold, **score(original, gold, revised)}
        row["mfr_tokens"] = sum(token in lookup and lookup[token][1] <= threshold
                                for sent in original for token in sent)
        rows.append(row)
    # Ascending candidates make ties select the smallest threshold, as in the old grid.
    best = max(rows, key=lambda row: row[metric])
    return {"results_path": str(results_path), "train_path": str(train_path),
            "baseline": baseline, "best_threshold": best["threshold"],
            "best_f1": best["f1"], "best_err": best["err"],
            "metric": metric, "best_score": best[metric],
            "improves_baseline": best[metric] > baseline[metric],
            "scores": rows}


def print_report(report):
    baseline = report["baseline"]
    print("LLM baseline (original evaluation):")
    print(f"Baseline acc.(LAI): {baseline['lai']:.2f}")
    print(f"Accuracy:           {baseline['accuracy']:.2f}")
    baseline_err = f"{baseline['err']:.2f}" if baseline['err'] is not None else "undefined"
    print(f"ERR:                {baseline_err}")
    print("Threshold    ERR (%)    F1 (%)    Accuracy (%)    MFR tokens")
    for row in report["scores"]:
        err_text = f"{row['err']:.2f}" if row['err'] is not None else "undefined"
        print(f"{row['threshold']:9g} {err_text:>10} {row['f1']:9.2f} {row['accuracy']:15.2f} {row['mfr_tokens']:13,}")
    print(f"Best threshold: {report['best_threshold']:g}; {report['metric'].upper()}: {report['best_score']:.2f}%")
    if not report["improves_baseline"]:
        print("The best candidate does not improve the LLM baseline.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="Dev outputs.json")
    parser.add_argument("--train", required=True, type=Path, help="Training .norm file")
    parser.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--metric", choices=("err", "f1"), default="err")
    parser.add_argument("--output", type=Path, help="Optional JSON score report")
    args = parser.parse_args()
    report = tune_threshold(args.results, args.train, args.thresholds, metric=args.metric)
    print_report(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
