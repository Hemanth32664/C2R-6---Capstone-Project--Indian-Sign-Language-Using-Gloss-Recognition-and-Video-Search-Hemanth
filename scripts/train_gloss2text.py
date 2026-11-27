"""Fine-tune a small seq2seq model (default: t5-small) for gloss sequence -> English sentence.

Input CSV columns: gloss_sequence (space-separated glosses), english_text, split (train/val/test).
Example source: the ISLVT dataset (check its licence first). Evaluate with sacreBLEU (BLEU + chrF).

    python scripts/train_gloss2text.py --csv data/metadata/translations.csv --epochs 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from ml import config  # noqa: E402

PREFIX = "translate ISL gloss to English: "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.METADATA_DIR / "translations.csv"))
    ap.add_argument("--base-model", default="t5-small")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default=str(config.MODELS_DIR / "gloss2text"))
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--refs", default=str(config.METADATA_DIR / "translation_refs.csv"),
                    help="hand-written reference sentences: the model is compared with the rule-based translator "
                         "on these, and the app only switches to it if it is better")
    args = ap.parse_args()

    import numpy as np
    import sacrebleu
    from datasets import Dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments)

    df = pd.read_csv(args.csv).dropna(subset=["gloss_sequence", "english_text"])
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)

    def encode(batch):
        enc = tok([PREFIX + s for s in batch["gloss_sequence"]], max_length=64, truncation=True)
        enc["labels"] = tok(text_target=batch["english_text"], max_length=64, truncation=True)["input_ids"]
        return enc

    splits = {s: Dataset.from_pandas(df[df["split"] == s].reset_index(drop=True)).map(encode, batched=True)
              for s in ("train", "val", "test")}

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds = np.where(preds < 0, tok.pad_token_id, preds)
        labels = np.where(labels < 0, tok.pad_token_id, labels)
        hyp = tok.batch_decode(preds, skip_special_tokens=True)
        ref = tok.batch_decode(labels, skip_special_tokens=True)
        return {"bleu": sacrebleu.corpus_bleu(hyp, [ref]).score, "chrf": sacrebleu.corpus_chrf(hyp, [ref]).score}

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out + "_runs", num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, learning_rate=args.lr, eval_strategy="epoch",
        save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="chrf",
        predict_with_generate=True, generation_max_length=64, seed=config.SEED, report_to=[], save_total_limit=1,
    )
    trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=splits["train"], eval_dataset=splits["val"],
                             data_collator=DataCollatorForSeq2Seq(tok, model=model), compute_metrics=compute_metrics)
    trainer.train()
    test = trainer.evaluate(splits["test"], metric_key_prefix="test")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    # head-to-head with the rule-based translator on the hand-written references
    from translation.gloss_dictionary import GlossDictionary
    from translation.metrics import chrf, exact_match

    refs = pd.read_csv(args.refs)
    glosses = [g.split() for g in refs["glosses"]]
    model.eval()
    hyp_model = []
    for g in glosses:
        ids = tok(PREFIX + " ".join(g), return_tensors="pt").to(model.device)
        out = model.generate(**ids, num_beams=4, max_new_tokens=48)
        hyp_model.append(tok.decode(out[0], skip_special_tokens=True))
    hyp_rules = [GlossDictionary().to_english(g) for g in glosses]
    ref = list(refs["reference"])
    test["refs_n"] = len(ref)
    test["refs_chrF_model"] = round(chrf(hyp_model, ref), 2)
    test["refs_chrF_rules"] = round(chrf(hyp_rules, ref), 2)
    test["refs_exact_model"] = round(exact_match(hyp_model, ref), 4)
    test["refs_exact_rules"] = round(exact_match(hyp_rules, ref), 4)
    test["prefer_over_rules"] = test["refs_chrF_model"] > test["refs_chrF_rules"]
    test["train_pairs"] = int((df["split"] == "train").sum())
    test["source"] = Path(args.csv).name
    pd.DataFrame({"glosses": refs["glosses"], "reference": ref, "model": hyp_model, "rules": hyp_rules}).to_csv(
        Path(args.out, "refs_outputs.csv"), index=False)
    Path(args.out, "metrics.json").write_text(json.dumps(test, indent=2))
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
