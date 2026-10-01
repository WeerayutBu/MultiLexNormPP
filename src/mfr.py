"""Most frequent replacement baseline using training data only."""
from pathlib import Path

from .tune_entropy import build_lookup


def load_norm(path):
    """Read aligned sentences, preserving empty deletion targets."""
    original, gold = [], []
    raw, targets = [], []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            if raw:
                original.append(raw)
                gold.append(targets)
                raw, targets = [], []
            continue
        fields = line.strip().split("\t")
        if len(fields) == 1:
            fields.append("")
        if len(fields) != 2:
            raise ValueError(f"{path}:{number}: expected two columns")
        raw.append(fields[0])
        targets.append(fields[1])
    if raw:
        original.append(raw)
        gold.append(targets)
    if not original:
        raise ValueError(f"{path}: no sentences")
    return original, gold


class MFR:
    """Replace seen tokens with their most frequent target; retain unseen tokens.

    Ties use the first target encountered in training. No entropy cutoff is used.
    """

    def __init__(self, train_path):
        self.lookup = build_lookup(train_path)

    def normalize(self, sentences):
        return [[self.lookup[token][0] if token in self.lookup else token
                 for token in sentence] for sentence in sentences]
