"""Repeat one original XHEL run in a fresh path without reusing either final model."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_20seeds_and_xai_bench import SEEDS_20, run_single_seed
from xhel_core import LexProDualBundle, load_pruned_nrc_lexicon, load_semeval_splits

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS_20)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    labels, (train, dev, test), (y_train, y_dev, y_test) = load_semeval_splits()
    lexicon, _ = load_pruned_nrc_lexicon()
    bundle = LexProDualBundle.load(ROOT / "checkpoints/lexpro_full_train.joblib")
    z_oof = np.load(ROOT / "checkpoints/rigo_meancls_oof.npy")
    dev_features = bundle.transform(dev, lexicon)[:3]
    test_features = bundle.transform(test, lexicon)[:3]
    record = run_single_seed(args.seed, args.output, args.output, labels, train, dev, test,
                             y_train, y_dev, y_test, lexicon, bundle, z_oof,
                             *dev_features, *test_features)
    for name in ("stage1_preds.npz", "xhel_preds.npz"):
        with np.load(args.output / f"seed_{args.seed}" / name) as archive:
            for split in ("va_zf", "te_zf"):
                z = archive[split]
                if not np.isfinite(z).all():
                    raise ValueError(f"Non-finite logits: {name}, {split}")
                print(name, split, "positive decisions:", int((z >= 0).sum()),
                      "range:", float(z.min()), float(z.max()), flush=True)
    print(json.dumps({k: v for k, v in record.items() if k in ("seed", "s1_fixM", "xh_fixM",
                                                                "s1_tunM", "xh_tunM")}))


if __name__ == "__main__":
    main()
