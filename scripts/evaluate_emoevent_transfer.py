"""Evaluate frozen XHEL checkpoints on the authors' Spanish EmoEvent test split."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from run_clinical_inference_and_benchmark import (
    SEEDS, load_stage1_model, load_stage2_head, predict_clinical_with_seed,
)
from xhel_core import DEFAULT_SEMEVAL_DIR, SEMEVAL_LABELS, LexProDualBundle, load_pruned_nrc_lexicon
from emoclin.pivot.prepare import clean_text

SHARED = ("anger", "disgust", "fear", "joy", "sadness", "surprise")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_tsv", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    frame = pd.read_csv(args.test_tsv, sep="\t", quoting=csv.QUOTE_NONE)
    original_size = len(frame)
    semeval = {
        clean_text(text).casefold()
        for split in ("train", "dev", "test")
        for text in pd.read_csv(DEFAULT_SEMEVAL_DIR / f"{split}.csv")["text"]
    }
    frame = frame.drop_duplicates("id")
    frame = frame.loc[~frame["tweet"].map(lambda x: clean_text(x).casefold()).isin(semeval)]
    truth = frame["emotion"].replace({"others": "other", "neutral": "other"}).to_numpy()
    classes = np.asarray((*SHARED, "other"))
    if set(truth) != set(classes):
        raise ValueError(f"Unexpected EmoEvent labels: {sorted(set(truth))}")
    primary = np.isin(truth, SHARED)
    print(f"EmoEvent: {original_size} original, {len(frame)} eligible, {primary.sum()} primary", flush=True)
    columns = [SEMEVAL_LABELS.index(label) for label in SHARED]
    dev = torch.device("cuda")
    bundle = LexProDualBundle.load(root / "checkpoints/lexpro_full_train.joblib")
    lexicon, _ = load_pruned_nrc_lexicon()
    rows = []
    for seed in SEEDS:
        stage1, tokenizer = load_stage1_model(seed, root, dev)
        stage2, mean, scale, lexical_mean = load_stage2_head(seed, root)
        pred = predict_clinical_with_seed(
            frame.rename(columns={"tweet": "text"}), bundle, lexicon, stage1, tokenizer,
            stage2, mean, scale, lexical_mean, dev,
        )
        for name, key in (("matched_encoder", "z_text"), ("xhel", "z_final")):
            logits = pred[key][:, columns]
            assert np.isfinite(logits).all()
            best = classes[logits.argmax(axis=1)]
            with_other = np.where(logits.max(axis=1) < 0, "other", best)
            rows.append({
                "seed": seed, "model": name,
                "macro_f1_six": f1_score(truth[primary], best[primary], labels=SHARED, average="macro"),
                "accuracy_six": accuracy_score(truth[primary], best[primary]),
                "macro_f1_seven": f1_score(truth, with_other, labels=classes, average="macro"),
                "accuracy_seven": accuracy_score(truth, with_other),
            })
        del stage1
        torch.cuda.empty_cache()
    results = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(results.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
