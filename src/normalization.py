"""Normalize with MaChAmp detection, entropy-based MFR, then eight-shot LLM."""
import json
import math
import os
import ast
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from .tune_entropy import build_lookup

PROJECT_DIR = Path(__file__).resolve().parents[1]


class OpenRouterNormalizer:
    """Contextual token normalization through OpenRouter, using a local .env key."""

    def __init__(self, model, env_path=None, timeout=120, prompt_dir=None, engine_profile="gpt"):
        self.prompt_dir = Path(prompt_dir) if prompt_dir else PROJECT_DIR / "configs/prompts/8shot"
        if engine_profile not in {"gpt", "deepinfra", "vllm", "llama"}:
            raise ValueError("Unknown original engine profile")
        self.engine_profile = engine_profile
        self.model, self.timeout = model, timeout
        self.api_key = os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            path = Path(env_path) if env_path else PROJECT_DIR / ".env"
            if path.exists():
                for line in path.read_text().splitlines():
                    name, separator, value = line.partition("=")
                    if separator and name.strip() == "OPENROUTER_API_KEY":
                        self.api_key = value.strip().strip("\"'")
        if not self.api_key:
            raise ValueError("Set OPENROUTER_API_KEY in .env or the environment")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Supply an OpenRouter model ID")

    def build_messages(self, tokens, index, language):
        config = json.loads((self.prompt_dir / f"{language}.json").read_text())
        context = tokens[max(0, index - 8):index] + ["<MASK>" + tokens[index] + "</MASK>"] + tokens[index + 1:index + 9]
        prompt = "Input: " + config["join_tokens"].join(context)
        if self.engine_profile in {"deepinfra", "vllm"}:
            return [{"role": "user", "content": config["system_message"] + "\n" + prompt}]
        return [{"role": "system", "content": config["system_message"]},
                {"role": "user", "content": prompt}]

    def __call__(self, tokens, indices, language):
        replacements = {}
        for index in indices:
            messages = self.build_messages(tokens, index, language)
            replacements[str(index)] = tokens[index]
            # Original parser retries twice, then keeps the source token.
            for attempt in range(2):
                payload = {"model": self.model, "messages": messages}
                if self.engine_profile == "gpt":
                    payload["max_tokens"] = 300
                elif self.engine_profile == "deepinfra":
                    payload["max_tokens"] = 100
                elif self.engine_profile == "llama":
                    payload["temperature"] = attempt * 0.4
                request = Request("https://openrouter.ai/api/v1/chat/completions",
                                  data=json.dumps(payload).encode(), method="POST",
                                  headers={"Content-Type": "application/json",
                                           "Authorization": "Bearer " + self.api_key})
                try:
                    with urlopen(request, timeout=self.timeout) as response:
                        body = json.load(response)
                    content = body["choices"][0]["message"]["content"].strip()
                    match = re.search(r"\[.*?\]", content)
                    prediction = ast.literal_eval(match.group()) if match else None
                    if prediction is None or len(prediction) != 1 or not isinstance(prediction[0], str):
                        raise ValueError("Expected a single string in a Python list")
                    replacements[str(index)] = prediction[0]
                    break
                except (HTTPError, URLError, KeyError, IndexError, TypeError, ValueError, SyntaxError):
                    time.sleep(0.01)
        return replacements


class NormalizationPipeline:
    """Apply MFR first, then send unresolved detected tokens to the LLM.

    llm is a callable: llm(tokens, indices, language) -> {index: replacement}.
    Dictionary-resolved tokens do not require an LLM request.
    """

    def __init__(self, detector, llm, threshold, train_path=None):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Threshold must be finite and nonnegative")
        self.detector, self.llm, self.threshold = detector, llm, threshold
        self.language = detector.language
        path = train_path or PROJECT_DIR / "datasets/normalization" / self.language / "train.norm"
        self.lookup = build_lookup(path)

    def normalize(self, sentences):
        detections = self.detector.detect_tokens(sentences)
        if len(detections) != len(sentences):
            raise ValueError("Detection sentence count differs from input")
        results = []
        for tokens, detected in zip(sentences, detections):
            tokens = list(tokens)
            if [row['token'] for row in detected] != tokens:
                raise ValueError("Detection tokens differ from input")
            normalized, routes, pending = tokens.copy(), ["unchanged"] * len(tokens), []
            # 1. Use MFR for low-entropy dictionary entries; queue unresolved B-NORM tokens.
            # Other tokens retain their original text. MFR also applies to O labels.
            for index, (token, row) in enumerate(zip(tokens, detected)):
                if row["label"] not in {"O", "B-NORM"}:
                    raise ValueError(f"Unexpected detection label: {row['label']}")
                entry = self.lookup.get(token)
                if entry is not None and entry[1] <= self.threshold:
                    normalized[index], routes[index] = entry[0], "mfr"
                elif row["label"] == "B-NORM":
                    pending.append(index)
            # 2. Ask the LLM to normalize only the queued token indices.
            if pending:
                if self.llm is None:
                    raise ValueError(f"LLM backend required for token indices {pending}")
                replacements = self.llm(tokens.copy(), pending.copy(), self.language)
                # 3. Require exactly one replacement for each requested index.
                if not isinstance(replacements, dict):
                    raise ValueError("LLM must return an index-to-string dictionary")
                replacements = {str(key): value for key, value in replacements.items()}
                if set(replacements) != {str(index) for index in pending}:
                    raise ValueError("LLM response must contain exactly the requested indices")
                # 4. Validate replacement text and record the LLM route.
                for index in pending:
                    value = replacements[str(index)]
                    if not isinstance(value, str) or any(c in value for c in "\t\r\n"):
                        raise ValueError("LLM replacements must be strings without tabs or line breaks")
                    normalized[index], routes[index] = value, "llm"
            # 5. Collect aligned inputs, outputs, detection labels, and routes.
            results.append({"original": tokens, "predictions": normalized,
                            "labels": [row["label"] for row in detected], "routes": routes})
        return results


def save_results(results, output, gold=None):
    """Save final normalized predictions; optional gold must align with inputs."""
    data = {"original": [r["original"] for r in results],
            "predictions": [r["predictions"] for r in results]}
    if gold is not None:
        if len(gold) != len(results) or any(len(g) != len(r['original']) for g, r in zip(gold, results)):
            raise ValueError("Gold targets must align with input sentences and tokens")
        data["norm"] = gold
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
