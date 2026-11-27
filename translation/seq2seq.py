"""Optional neural gloss-to-text translator (Hugging Face Transformers).

Train it with scripts/train_gloss2text.py on gloss/sentence pairs (e.g. ISLVT). When a trained model
exists in data/models/gloss2text, the API uses it; otherwise it falls back to the rule-based baseline.
"""
from __future__ import annotations

from pathlib import Path

from ml import config

MODEL_DIR = config.MODELS_DIR / "gloss2text"


class Seq2SeqTranslator:
    def __init__(self, model_dir: str | Path = MODEL_DIR):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir).eval()

    @staticmethod
    def available(model_dir: str | Path = MODEL_DIR) -> bool:
        try:
            import transformers  # noqa: F401
        except ImportError:
            return False
        if not (Path(model_dir) / "config.json").exists():
            return False
        # only replace the rule-based translator when the trained model beat it on the hand-written references
        metrics = Path(model_dir) / "metrics.json"
        if metrics.exists():
            import json

            return bool(json.loads(metrics.read_text()).get("prefer_over_rules", True))
        return True

    def translate(self, glosses: list[str], num_beams: int = 4, max_new_tokens: int = 48) -> dict:
        import torch

        src = "translate ISL gloss to English: " + " ".join(g.upper() for g in glosses)
        inputs = self.tokenizer(src, return_tensors="pt")
        with torch.no_grad():
            out = self.model.generate(**inputs, num_beams=num_beams, max_new_tokens=max_new_tokens,
                                      output_scores=True, return_dict_in_generate=True)
        text = self.tokenizer.decode(out.sequences[0], skip_special_tokens=True)
        score = float(out.sequences_scores[0].exp()) if getattr(out, "sequences_scores", None) is not None else None
        return {"glosses": [g.upper() for g in glosses], "target_language": "en", "translation": text,
                "method": f"seq2seq ({self.model_dir.name})", "sequence_confidence": score, "unknown_glosses": []}
