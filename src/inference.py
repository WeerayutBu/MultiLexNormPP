"""Load saved MaChAmp detection models and predict labels for tokenized text."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]


class Detector:
    """Reusable detection model; defaults to the project's saved checkpoint."""

    def __init__(self, language="en", checkpoint=None, device=None):
        machamp_dir = str(PROJECT_DIR / "machamp")
        if machamp_dir not in sys.path:
            sys.path.insert(0, machamp_dir)
        from machamp.predictor.predict import predict_with_paths

        self._predict = predict_with_paths
        self.language = language
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        device = self.device
        checkpoint = (
            Path(checkpoint) if checkpoint is not None
            else PROJECT_DIR / "checkpoints" / "machamp" / language / "model.pt"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        model = torch.load(checkpoint, map_location=device, weights_only=False)
        model.device = device
        model.eval()
        for decoder in model.decoders.values():
            decoder.topn = 1  # Return plain labels rather than top-n probabilities.
        self.model = model

    def detect_tokens(self, sentences):
        """Return per-token detection labels for a list of tokenized sentences."""
        if not sentences:
            return []
        for tokens in sentences:
            if not isinstance(tokens, (list, tuple)) or not tokens:
                raise ValueError("Each sentence must be a nonempty list of tokens.")
            for token in tokens:
                if not isinstance(token, str) or not token.strip() or token != token.strip():
                    raise ValueError(f"Invalid token: {token!r}")
                if any(c in token for c in "\t\r\n"):
                    raise ValueError("Tokens cannot contain tabs or line breaks.")

        with TemporaryDirectory() as temporary_dir:
            input_path = Path(temporary_dir) / "input.conll"
            output_path = Path(temporary_dir) / "output.conll"
            input_path.write_text(
                "".join("".join(f"{token}\tO\n" for token in tokens) + "\n"
                        for tokens in sentences), encoding="utf-8"
            )
            with torch.inference_mode():
                self._predict(
                    self.model, str(input_path), str(output_path),
                    f"detection_{self.language}", 32, False, self.device,
                )
            results = []
            for sentence in output_path.read_text(encoding="utf-8").strip().split("\n\n"):
                rows = []
                for line in sentence.splitlines():
                    token, label = line.split("\t")
                    rows.append({"token": token, "label": label,
                                 "needs_normalization": label == "B-NORM"})
                results.append(rows)
        if len(results) != len(sentences):
            raise RuntimeError("Prediction sentence count does not match the input.")
        for tokens, rows in zip(sentences, results):
            if list(tokens) != [row["token"] for row in rows]:
                raise RuntimeError("Prediction tokens do not match the input.")
        return results
