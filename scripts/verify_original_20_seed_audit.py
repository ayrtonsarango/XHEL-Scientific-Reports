"""Verify exact XHEL lexical explanations on the full original 20-seed benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from audit_original_xhel_exact_groups import audit_prepared
from emoclin.pivot.prepare import clean_text
from evaluate_pooled_spanish_text import f1, load_emovome
from evaluate_xhel_meacorpus import frozen_original_scores
from run_20seeds_and_xai_bench import SEEDS_20
from run_clinical_inference_and_benchmark import load_stage2_head
from train_grouped_lexical_fusion import GROUPS, group_scores
from train_semeval2025_fusion import masked_bce, tensor
from xhel_core import (
    HybridCenteredBoundary, LexProDualBundle, eval_full, extract_gate_cues, extract_psych_nrc,
    load_pruned_nrc_lexicon, load_semeval_splits,
)

ROOT = Path(__file__).resolve().parent
SPEECH_LABELS = ("anger", "disgust", "fear", "joy", "sadness", "surprise")


def independent_affine(logits, gold, weighted):
    log_scale = torch.nn.Parameter(torch.zeros(gold.shape[1], device="cuda"))
    bias = torch.nn.Parameter(torch.zeros_like(log_scale))
    opt = torch.optim.Adam([log_scale, bias], lr=.025)
    prevalence = gold.mean(0)
    positive = ((1 - prevalence) / prevalence.clamp_min(.01)).sqrt() if weighted else None
    for _ in range(240):
        loss = masked_bce(logits * log_scale.exp() + bias, gold, pos_weight=positive)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return log_scale.detach().exp(), bias.detach()


def trained_head(seed, path, labels, scaler):
    if seed in (13, 21, 34):
        return load_stage2_head(seed, ROOT)
    ckpt = torch.load(path / "fusion_head.pt", map_location="cpu", weights_only=True)
    head = HybridCenteredBoundary(nrc_dim=len(scaler.mean_), out_dim=len(labels),
                                  sigma=2., max_lam=.45, alpha_convex=.42)
    head.load_state_dict(ckpt["state_dict"])
    return head.eval(), scaler.mean_, scaler.scale_, ckpt["zl_mean"]


def evaluate_speech(args, labels, known, calibrations, out):
    voice = load_emovome(args.emovome, known).rename(columns={"participant": "cluster"})
    if hashlib.md5(args.meacorpus.read_bytes()).hexdigest() != "7a31c1259f6601ca21015caf39c2858d":
        raise ValueError("Expected the Spanish-MEACorpus v1 data")
    raw = pd.read_csv(args.meacorpus, keep_default_na=False)
    shared = SPEECH_LABELS[:-1]
    media = raw.loc[(raw.split == "test") & raw.label.isin(shared)].copy()
    media["text"] = media.transcription.map(clean_text)
    key = media.text.str.casefold()
    media = media.loc[~(key.eq("") | key.isin(known) | key.duplicated(keep=False))].rename(
        columns={"youtube_key": "cluster"})
    for label in shared:
        media[label] = media.label.eq(label)
    records = []
    for name, frame, labels_in_task in (("emovome", voice, SPEECH_LABELS), ("meacorpus", media, shared)):
        scores, parts, offsets = frozen_original_scores(frame)
        raw, full = scores.mean(0)
        columns = [labels.index(label) for label in labels_in_task]
        estimators = {"encoder": (raw, full)}
        for kind, (a, b) in calibrations.items():
            scale, bias = a.cpu().numpy(), b.cpu().numpy()
            calibrated = (raw * scale + bias, full * scale + bias)
            np.testing.assert_allclose(calibrated[1], calibrated[0] + (offsets + parts.sum(-1)) * scale,
                                       atol=4e-6, rtol=0)
            estimators[kind] = calibrated
        gold = frame[list(labels_in_task)].to_numpy(dtype=np.float32)
        ids = frame.cluster.astype("category").cat.codes.to_numpy()
        n = np.unique(ids).size
        weights = np.random.default_rng(20261202).multinomial(n, np.full(n, 1. / n), size=5000)
        weights = weights[:, ids].astype(np.float32)
        for kind, (baseline, hybrid) in estimators.items():
            predicted = np.eye(len(labels_in_task))[[baseline[:, columns].argmax(1), hybrid[:, columns].argmax(1)]]
            scores = [f1(gold, p, np.ones(len(gold))) for p in predicted]
            curves = [f1(gold, p, weights) for p in predicted]
            lo, hi = np.quantile(curves[1] - curves[0], [.025, .975])
            records.append(dict(dataset=name, rows=len(frame), clusters=n, control=kind,
                                xhel=scores[1], baseline=scores[0], delta=scores[1]-scores[0], low=lo, high=hi))
    table = pd.DataFrame(records)
    table.to_csv(out / "speech_calibration.csv", index=False)
    print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emovome", type=Path)
    parser.add_argument("--meacorpus", type=Path)
    args = parser.parse_args()
    if bool(args.emovome) != bool(args.meacorpus):
        parser.error("Supply both speech corpora or omit both")
    labels, (train, dev, test), (y_train, y_dev, y_test) = load_semeval_splits()
    lexicon, _ = load_pruned_nrc_lexicon()
    bundle = LexProDualBundle.load(ROOT / "checkpoints/lexpro_full_train.joblib")
    scaler = StandardScaler().fit(extract_psych_nrc(train, lexicon))
    oof = tensor(np.load(ROOT / "checkpoints/rigo_meancls_oof.npy"))
    calibrations = {name: independent_affine(oof, tensor(y_train), weighted)
                    for name, weighted in (("affine_bce", False), ("affine_weighted", True))}
    benchmark = ROOT / "benchmarks_20seeds"
    lexical = tensor(group_scores(bundle, test, lexicon))
    _, _, raw_test, _ = bundle.transform(test, lexicon)
    cues = tensor(extract_gate_cues(raw_test))
    audit = []
    metrics = []
    for seed in SEEDS_20:
        path = benchmark / f"seed_{seed}"
        with np.load(path / "stage1_preds.npz") as archive:
            z = tensor(archive["te_zf"])
            dv = tensor(archive["va_zf"])
        with np.load(path / "xhel_preds.npz") as archive:
            stored = archive["te_zf"]
            xhel_dev = tensor(archive["va_zf"])
        head, mean, scale, lexical_mean = trained_head(seed, path, labels, scaler)
        parts, offset, full = audit_prepared(head.cuda(), z, lexical, tensor((raw_test - mean) / scale),
                                             cues, lexical_mean, stored)
        error = float((full - z - offset - parts.sum(-1)).abs().max())
        shifted_errors = []
        for a, b in calibrations.values():
            shifted = (full * a + b) - (z * a + b)
            reconstructed = (offset + parts.sum(-1)) * a
            torch.testing.assert_close(shifted, reconstructed, atol=3e-6, rtol=0)
            shifted_errors.append(float((shifted - reconstructed).abs().max()))
        audit.append(dict(seed=seed, rows=len(z), labels=len(labels), max_trace_error=error,
                          max_calibrated_trace_error=max(shifted_errors),
                          max_archive_error=float((full - tensor(stored)).abs().max()),
                          mismatches=int(((full >= 0) != (tensor(stored) >= 0)).sum()),
                          **{group:float(parts[..., i].abs().mean()) for i, group in enumerate(GROUPS)}))
        controls = {"encoder": (dv, z), "xhel": (xhel_dev, tensor(stored))}
        controls.update({name: (dv * a + b, z * a + b) for name, (a, b) in calibrations.items()})
        controls.update({f"xhel_{name}": (xhel_dev * a + b, tensor(stored) * a + b)
                         for name, (a, b) in calibrations.items()})
        for name, (development, test_scores) in controls.items():
            summary = eval_full(y_dev, y_test, development.cpu().numpy(), test_scores.cpu().numpy(), labels)
            metrics.append(dict(seed=seed, model=name, **{key: summary[key] for key in
                                ("fixM", "fixMic", "fixSub", "tunM", "tunMic", "tunSub", "ece")}))
        print(f"Verified archived fixed decisions and all lexical groups for seed {seed}", flush=True)
    out = ROOT / "original_full_audit"
    out.mkdir(exist_ok=True)
    coefficients = {name: {"scale": a.tolist(), "bias": b.tolist()} for name, (a, b) in calibrations.items()}
    (out / "calibration.json").write_text(json.dumps({"labels": labels, **coefficients}, indent=2) + "\n",
                                          encoding="utf-8")
    pd.DataFrame(audit).to_csv(out / "reconstruction.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    results = []
    for metric in ("fixM", "fixMic", "fixSub", "tunM", "tunMic", "tunSub", "ece"):
        table = pd.DataFrame(metrics).pivot(index="seed", columns="model", values=metric)
        for cohort, group in (("all", table), ("noncollapsed", table.drop(404))):
            comparisons = [("xhel", control) for control in ("encoder", *calibrations)]
            comparisons.extend((f"xhel_{name}", name) for name in calibrations)
            for candidate, control in comparisons:
                delta = (group[candidate] - group[control]).to_numpy()
                samples = np.random.default_rng(13).choice(delta, size=(10000, len(delta)), replace=True)
                lo, hi = np.quantile(samples.mean(1), [.025, .975])
                wins = (delta < 0).sum() if metric == "ece" else (delta > 0).sum()
                results.append(dict(metric=metric, cohort=cohort, model=candidate, control=control, seeds=len(delta),
                                    wins=int(wins), mean_xhel=group[candidate].mean(),
                                    mean_control=group[control].mean(), delta=delta.mean(), low=lo, high=hi))
    comparison = pd.DataFrame(results)
    comparison.to_csv(out / "paired_comparison.csv", index=False)
    print(comparison.to_string(index=False), flush=True)
    if args.emovome:
        known = {clean_text(text).casefold() for split in (train, dev, test) for text in split}
        evaluate_speech(args, labels, known, calibrations, out)


if __name__ == "__main__":
    main()
