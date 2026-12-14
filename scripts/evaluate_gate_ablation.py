"""Replace the frozen XHEL gate while keeping the same lexical residual."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from run_clinical_inference_and_benchmark import load_stage2_head
from xhel_core import (
    LexProDualBundle, extract_psych_nrc, eval_full, extract_gate_cues,
    load_pruned_nrc_lexicon, load_semeval_splits,
)

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    labels, (train, dev, test), (_, y_dev, y_test) = load_semeval_splits()
    lexicon, _ = load_pruned_nrc_lexicon()
    bundle = LexProDualBundle.load(ROOT / "checkpoints/lexpro_full_train.joblib")
    features = [bundle.transform(texts, lexicon, with_audit=False)[:3] for texts in (dev, test)]
    device = torch.device("cuda")
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    grid = torch.linspace(0, .45, 46, device=device)
    y = tensor(y_dev).bool()
    rows = []
    for folder in sorted((ROOT / "benchmarks_20seeds").glob("seed_*")):
        seed = int(folder.name.split("_")[1])
        if seed in (13, 21, 34):
            head, mean, scale, zmean = load_stage2_head(seed, ROOT)
        else:
            from xhel_core import HybridCenteredBoundary
            ckpt = torch.load(folder / "fusion_head.pt", map_location="cpu")
            head = HybridCenteredBoundary(nrc_dim=features[0][2].shape[1], out_dim=len(labels),
                                          sigma=2., max_lam=.45, alpha_convex=.42)
            head.load_state_dict(ckpt["state_dict"])
            zmean = ckpt["zl_mean"]
            r_train = extract_psych_nrc(train, lexicon)
            scaler = StandardScaler().fit(r_train)
            mean, scale = scaler.mean_, scaler.scale_
        head.eval().to(device)
        with np.load(folder / "stage1_preds.npz") as z, np.load(folder / "xhel_preds.npz") as x:
            contextual = [tensor(z[f"{part}_zf"]) for part in ("va", "te")]
            reference = [x[f"{part}_zf"] for part in ("va", "te")]
        residuals = []
        full = []
        for base, (lr, nb, r) in zip(contextual, features):
            _, _, residual, pred = head.forward_decomposed(
                base, tensor(lr), tensor(nb), tensor((r-mean)/scale),
                tensor(extract_gate_cues(r)), zl_mean=tensor(zmean))
            residuals.append(residual)
            full.append(pred)
        for observed, expected in zip(full, reference):
            np.testing.assert_allclose(observed.cpu().numpy(), expected, atol=2e-4, rtol=0)
        for method in ("encoder", "constant", "gaussian", "full"):
            strength = np.nan
            if method == "encoder":
                pred_dev, pred_test = contextual
            elif method == "full":
                pred_dev, pred_test = full
            else:
                envelope = [torch.ones_like(z) if method == "constant"
                            else torch.exp(-z.square()/8) for z in contextual]
                adjustments = [factor * residual for factor, residual in zip(envelope, residuals)]
                candidates = (contextual[0][None] + grid[:, None, None]*adjustments[0]) >= 0
                tp = (candidates & y).sum(dim=1)
                f1 = (2*tp / (candidates.sum(dim=1)+y.sum(dim=0)).clamp_min(1)).mean(dim=1)
                best = grid[f1.argmax()]
                strength = best.item()
                pred_dev, pred_test = [z+best*d for z,d in zip(contextual, adjustments)]
            m = eval_full(y_dev, y_test, pred_dev.cpu().numpy(), pred_test.cpu().numpy(), labels)
            distance = contextual[1].abs()
            flips = (pred_test >= 0) != (contextual[1] >= 0)
            rows.append(dict(seed=seed, gate=method, scale=strength, fixed_macro=m["fixM"],
                             tuned_macro=m["tunM"], ece=m["ece"],
                             flips_le1=int((flips & (distance <= 1)).sum()),
                             flips_1to2=int((flips & (distance > 1) & (distance <= 2)).sum()),
                             flips_gt2=int((flips & (distance > 2)).sum())))
        print(f"Verified and evaluated seed {seed}", flush=True)
    data = pd.DataFrame(rows)
    assert len(data) == 80
    data.to_csv(ROOT / "gate_ablation_metrics.csv", index=False)
    print(data.groupby("gate").mean(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
