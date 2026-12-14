from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from emoclin.ml.encoders import build_encoder
from emoclin.pivot.runner import PivotEmotionDataset, set_seed, summarize_metrics
from xhel_core import (
    DEFAULT_LEXICON_PATH,
    DEFAULT_SEMEVAL_DIR,
    SEMEVAL_LABELS,
    HybridCenteredBoundary,
    LexProDualBundle,
    MeanCLSEncoder,
    Stage1SemanticModel,
    build_lexpro_oof,
    eval_full,
    extract_gate_cues,
    load_pruned_nrc_lexicon,
    load_semeval_splits,
    sha256_file,
)

SEEDS = (13, 21, 34)


def run_lexpro_stage(out_root: Path, *, overwrite: bool = False) -> tuple[LexProDualBundle, dict[int, dict[str, np.ndarray]]]:
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = ckpt_dir / "lexpro_full_train.joblib"

    labels, (tr_txt, va_txt, te_txt), (y_tr, _, _) = load_semeval_splits(DEFAULT_SEMEVAL_DIR)
    lex_pruned, lex_stats = load_pruned_nrc_lexicon(DEFAULT_LEXICON_PATH)
    print(f"[LexPro] Pruned NRC stats: {lex_stats}", flush=True)

    if bundle_path.exists() and not overwrite:
        bundle = LexProDualBundle.load(bundle_path)
        print(f"[LexPro] Loaded existing bundle: {bundle_path}", flush=True)
    else:
        t0 = time.perf_counter()
        bundle = LexProDualBundle.fit(tr_txt, y_tr, labels, lex_pruned, lex_stats)
        bundle.save(bundle_path)
        print(f"[LexPro] Fitted and saved train-only bundle in {time.perf_counter()-t0:.1f}s: {bundle_path}", flush=True)

    # Verify against existing explore_hybrid_v3 cache_seed13 if present
    lr_va, nb_va, r_va, _ = bundle.transform(va_txt, lex_pruned, with_audit=False)
    lr_te, nb_te, r_te, _ = bundle.transform(te_txt, lex_pruned, with_audit=False)
    ref_cache = Path("emoclin/runs/explore_hybrid_v3/cache_seed13/lexpro_dual_c3.npz")
    if ref_cache.exists():
        ref = np.load(ref_cache)
        diffs = {
            "r_va": float(np.abs(r_va - ref["r_va"]).max()),
            "r_te": float(np.abs(r_te - ref["r_te"]).max()),
            "lr_va": float(np.abs(lr_va - ref["lr_va"]).max()),
            "lr_te": float(np.abs(lr_te - ref["lr_te"]).max()),
            "nb_va": float(np.abs(nb_va - ref["nb_va"]).max()),
            "nb_te": float(np.abs(nb_te - ref["nb_te"]).max()),
        }
        print(f"[LexPro] Verification max_abs_diff vs cache_seed13: {diffs}", flush=True)
        for k, v in diffs.items():
            if v > 1e-4:
                raise RuntimeError(f"LexPro verification mismatch for {k}: {v}")

    oof_by_seed: dict[int, dict[str, np.ndarray]] = {}
    for seed in SEEDS:
        oof_path = ckpt_dir / f"lexpro_oof_seed{seed}.npz"
        if oof_path.exists() and not overwrite:
            d = dict(np.load(oof_path))
        else:
            t0 = time.perf_counter()
            lr_oof, nb_oof, r_tr = build_lexpro_oof(tr_txt, y_tr, labels, lex_pruned, seed)
            np.savez(
                oof_path,
                r_tr=r_tr,
                r_va=r_va,
                r_te=r_te,
                lr_oof=lr_oof,
                lr_va=lr_va,
                lr_te=lr_te,
                nb_oof=nb_oof,
                nb_va=nb_va,
                nb_te=nb_te,
            )
            d = dict(np.load(oof_path))
            print(f"[LexPro OOF seed={seed}] Computed & saved in {time.perf_counter()-t0:.1f}s", flush=True)

        ref_s = Path(f"emoclin/runs/explore_hybrid_v3/cache_seed{seed}/lexpro_dual_c3.npz")
        if ref_s.exists():
            rs = np.load(ref_s)
            d_lr = float(np.abs(d["lr_oof"] - rs["lr_oof"]).max())
            d_nb = float(np.abs(d["nb_oof"] - rs["nb_oof"]).max())
            print(f"[LexPro OOF seed={seed}] max_abs_diff vs cache_seed{seed}: lr_oof={d_lr:.2e}, nb_oof={d_nb:.2e}", flush=True)
        oof_by_seed[seed] = d

    return bundle, oof_by_seed


def run_stage1_oof_if_needed(out_root: Path, *, recompute_oof: bool = False) -> np.ndarray:
    ckpt_oof = out_root / "checkpoints" / "rigo_meancls_oof.npy"
    src_oof = Path("emoclin/runs/explore_hybrid_v3/cache_seed13/rigo_meancls_oof.npy")
    labels, (tr_txt, va_txt, _), (y_tr, y_va, _) = load_semeval_splits(DEFAULT_SEMEVAL_DIR)

    if ckpt_oof.exists() and not recompute_oof:
        oof = np.load(ckpt_oof)
    elif src_oof.exists() and not recompute_oof:
        ckpt_oof.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_oof, ckpt_oof)
        oof = np.load(ckpt_oof)
        print(f"[Stage-1 OOF] Copied verified 5-fold OOF logits to {ckpt_oof} (sha256={sha256_file(ckpt_oof)})", flush=True)
    else:
        print("[Stage-1 OOF] Running 5-fold CV RigoBERTa [CLS; MeanPool] strictly on train.csv...", flush=True)
        kf = KFold(n_splits=5, shuffle=True, random_state=13)
        oof = np.zeros_like(y_tr, dtype=np.float32)
        dummy_tr = np.zeros((len(tr_txt), 1), dtype=np.float32)
        dummy_va = np.zeros((len(va_txt), 1), dtype=np.float32)
        dev = torch.device("cuda")
        bce = nn.BCEWithLogitsLoss()
        for fold, (ti, vi) in enumerate(kf.split(tr_txt), start=1):
            set_seed(13 + fold)
            hf_enc = build_encoder(
                {
                    "encoder": {
                        "encoder_type": "hf",
                        "model_name": "IIC/RigoBERTa-2.0",
                        "freeze_encoder": False,
                        "use_lora": False,
                        "local_files_only": True,
                    }
                }
            )
            enc = MeanCLSEncoder(hf_enc)
            tok = enc.tokenizer
            m = Stage1SemanticModel(enc, out_dim=len(labels)).to(dev)
            tr_dl = DataLoader(
                PivotEmotionDataset(texts=[tr_txt[i] for i in ti], labels=y_tr[ti], lexical=dummy_tr[ti], tokenizer=tok, max_length=128),
                batch_size=16,
                shuffle=True,
                generator=torch.Generator().manual_seed(13 + fold),
            )
            oof_dl = DataLoader(
                PivotEmotionDataset(texts=[tr_txt[i] for i in vi], labels=y_tr[vi], lexical=dummy_tr[vi], tokenizer=tok, max_length=128),
                batch_size=32,
                shuffle=False,
            )
            va_dl = DataLoader(
                PivotEmotionDataset(texts=va_txt, labels=y_va, lexical=dummy_va, tokenizer=tok, max_length=128),
                batch_size=32,
                shuffle=False,
            )
            opt = torch.optim.AdamW(m.parameters(), lr=2.0e-5, weight_decay=0.01)
            epochs = 4
            total_steps = epochs * len(tr_dl)
            warm_steps = int(0.15 * total_steps)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda st: float(st + 1) / max(1, warm_steps)
                if st < warm_steps
                else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warm_steps) / max(1, total_steps - warm_steps))),
            )
            best_va, best_state = -1.0, None
            for _ in range(epochs):
                m.train()
                for b in tr_dl:
                    opt.zero_grad(set_to_none=True)
                    tb = {"input_ids": b["input_ids"].to(dev), "attention_mask": b["attention_mask"].to(dev)}
                    yb = b["labels"].to(dev)
                    loss = bce(m(tb), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                    sched.step()
                m.eval()
                zs = []
                with torch.no_grad():
                    for b in va_dl:
                        tb = {"input_ids": b["input_ids"].to(dev), "attention_mask": b["attention_mask"].to(dev)}
                        zs.append(m(tb).cpu().numpy())
                vm = summarize_metrics(y_va, np.vstack(zs), labels, "multi_label")
                if vm["macro_f1"] > best_va:
                    best_va = vm["macro_f1"]
                    best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(best_state)
            m.eval()
            ozs = []
            with torch.no_grad():
                for b in oof_dl:
                    tb = {"input_ids": b["input_ids"].to(dev), "attention_mask": b["attention_mask"].to(dev)}
                    ozs.append(m(tb).cpu().numpy())
            oof[vi] = np.vstack(ozs)
        ckpt_oof.parent.mkdir(parents=True, exist_ok=True)
        np.save(ckpt_oof, oof)

    m_oof = summarize_metrics(y_tr, oof, labels, "multi_label")
    print(f"[Stage-1 OOF] train OOF shape={oof.shape}, fixM={m_oof['macro_f1']:.4f}, fixMic={m_oof['micro_f1']:.4f}, ECE={m_oof['mean_binary_ece']:.4f}", flush=True)
    return oof


def infer_stage1_from_model(model: Stage1SemanticModel, dl: DataLoader, dev: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for b in dl:
            tb = {"input_ids": b["input_ids"].to(dev), "attention_mask": b["attention_mask"].to(dev)}
            chunks.append(model(tb).cpu().numpy())
    return np.vstack(chunks)


def run_stage1_checkpoints(out_root: Path, oof_by_seed: dict[int, dict[str, np.ndarray]], *, overwrite: bool = False) -> dict[int, dict[str, np.ndarray]]:
    labels, (tr_txt, va_txt, te_txt), (y_tr, y_va, y_te) = load_semeval_splits(DEFAULT_SEMEVAL_DIR)
    dev = torch.device("cuda")
    stage1_preds: dict[int, dict[str, np.ndarray]] = {}

    for seed in SEEDS:
        sdir = out_root / "checkpoints" / f"stage1_ctrl_seed{seed}"
        ckpt_path = sdir / "best_model.pt"
        preds_path = sdir / "preds.npz"
        sdir.mkdir(parents=True, exist_ok=True)

        set_seed(seed)
        hf_enc = build_encoder(
            {
                "encoder": {
                    "encoder_type": "hf",
                    "model_name": "IIC/RigoBERTa-2.0",
                    "freeze_encoder": False,
                    "use_lora": False,
                    "local_files_only": True,
                }
            }
        )
        enc = MeanCLSEncoder(hf_enc)
        tok = enc.tokenizer
        dummy_tr = np.zeros((len(tr_txt), 1), dtype=np.float32)
        dummy_va = np.zeros((len(va_txt), 1), dtype=np.float32)
        dummy_te = np.zeros((len(te_txt), 1), dtype=np.float32)

        tr_dl = DataLoader(
            PivotEmotionDataset(texts=tr_txt, labels=y_tr, lexical=dummy_tr, tokenizer=tok, max_length=128),
            batch_size=16,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        va_dl = DataLoader(
            PivotEmotionDataset(texts=va_txt, labels=y_va, lexical=dummy_va, tokenizer=tok, max_length=128),
            batch_size=32,
            shuffle=False,
        )
        te_dl = DataLoader(
            PivotEmotionDataset(texts=te_txt, labels=y_te, lexical=dummy_te, tokenizer=tok, max_length=128),
            batch_size=32,
            shuffle=False,
        )

        m = Stage1SemanticModel(enc, out_dim=len(labels)).to(dev)

        if ckpt_path.exists() and not overwrite:
            print(f"[Stage-1 seed={seed}] Reloading saved checkpoint: {ckpt_path}", flush=True)
            m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
            m = m.to(dev)
        else:
            t0 = time.perf_counter()
            opt = torch.optim.AdamW(m.parameters(), lr=2.0e-5, weight_decay=0.01)
            epochs = 4
            total_steps = epochs * len(tr_dl)
            warm_steps = int(0.15 * total_steps)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda step: float(step + 1) / max(1, warm_steps)
                if step < warm_steps
                else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps))),
            )
            bce = nn.BCEWithLogitsLoss()
            best_va, best_state = -1.0, None
            for ep in range(epochs):
                m.train()
                for b in tr_dl:
                    opt.zero_grad(set_to_none=True)
                    tb = {"input_ids": b["input_ids"].to(dev), "attention_mask": b["attention_mask"].to(dev)}
                    yb = b["labels"].to(dev)
                    loss = bce(m(tb), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                    sched.step()
                va_z = infer_stage1_from_model(m, va_dl, dev)
                vm = summarize_metrics(y_va, va_z, labels, "multi_label")
                print(f"  [Stage-1 seed={seed} ep {ep+1}] va_macro_f1={vm['macro_f1']:.4f}", flush=True)
                if vm["macro_f1"] > best_va:
                    best_va = vm["macro_f1"]
                    best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

            torch.save(best_state, ckpt_path)
            m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
            m = m.to(dev)
            print(f"[Stage-1 seed={seed}] Saved best_model.pt in {time.perf_counter()-t0:.1f}s (best_va={best_va:.4f})", flush=True)

        # Always evaluate straight from reloaded checkpoint on disk
        va_zf = infer_stage1_from_model(m, va_dl, dev)
        te_zf = infer_stage1_from_model(m, te_dl, dev)
        np.savez(preds_path, va_zf=va_zf, te_zf=te_zf)
        res = eval_full(y_va, y_te, va_zf, te_zf, labels)

        ref_preds = Path(f"emoclin/runs/explore_hybrid_v3/V4_Safe20_Ctrl_MeanCLS_seed{seed}/preds.npz")
        diff_msg = ""
        if ref_preds.exists():
            rp = np.load(ref_preds)
            d_va = float(np.abs(va_zf - rp["va_zf"]).max())
            d_te = float(np.abs(te_zf - rp["te_zf"]).max())
            ref_r = eval_full(y_va, y_te, rp["va_zf"], rp["te_zf"], labels)
            diff_msg = f" | max_diff vs ref: va={d_va:.2e}, te={d_te:.2e} (ref fixM={ref_r['fixM']:.4f}, tunM={ref_r['tunM']:.4f})"

        print(
            f"[Stage-1 seed={seed} VERIFIED] fixM={res['fixM']:.4f} fixMic={res['fixMic']:.4f} fixSub={res['fixSub']:.4f} ECE={res['ece']:.4f} | tunM={res['tunM']:.4f}{diff_msg}",
            flush=True,
        )
        stage1_preds[seed] = {"va_zf": va_zf, "te_zf": te_zf}
        del m, hf_enc, enc
        torch.cuda.empty_cache()

    return stage1_preds


def run_stage2_fusion(
    out_root: Path,
    z_oof: np.ndarray,
    oof_by_seed: dict[int, dict[str, np.ndarray]],
    stage1_preds: dict[int, dict[str, np.ndarray]],
    *,
    overwrite: bool = False,
) -> dict[int, dict[str, np.ndarray]]:
    labels, _, (y_tr, y_va, y_te) = load_semeval_splits(DEFAULT_SEMEVAL_DIR)
    xhel_preds: dict[int, dict[str, np.ndarray]] = {}

    for seed in SEEDS:
        sdir = out_root / "checkpoints" / f"xhel_seed{seed}"
        head_path = sdir / "fusion_head.pt"
        preds_path = sdir / "preds.npz"
        sdir.mkdir(parents=True, exist_ok=True)

        lz = oof_by_seed[seed]
        cd = stage1_preds[seed]
        sc = StandardScaler().fit(lz["r_tr"])
        mk = lambda r: torch.tensor(sc.transform(r), dtype=torch.float32)
        mc = lambda r: torch.tensor(extract_gate_cues(r), dtype=torch.float32)

        zt_tr = torch.tensor(z_oof, dtype=torch.float32)
        lr_tr = torch.tensor(lz["lr_oof"], dtype=torch.float32)
        nb_tr = torch.tensor(lz["nb_oof"], dtype=torch.float32)
        nrc_tr = mk(lz["r_tr"])
        cue_tr = mc(lz["r_tr"])
        ytr_t = torch.tensor(y_tr, dtype=torch.float32)

        zt_va = torch.tensor(cd["va_zf"], dtype=torch.float32)
        lr_va = torch.tensor(lz["lr_va"], dtype=torch.float32)
        nb_va = torch.tensor(lz["nb_va"], dtype=torch.float32)
        nrc_va = mk(lz["r_va"])
        cue_va = mc(lz["r_va"])

        zt_te = torch.tensor(cd["te_zf"], dtype=torch.float32)
        lr_te = torch.tensor(lz["lr_te"], dtype=torch.float32)
        nb_te = torch.tensor(lz["nb_te"], dtype=torch.float32)
        nrc_te = mk(lz["r_te"])
        cue_te = mc(lz["r_te"])

        mod = HybridCenteredBoundary(
            nrc_dim=nrc_tr.shape[1],
            out_dim=len(labels),
            sigma=2.0,
            max_lam=0.45,
            alpha_convex=0.42,
        )

        if head_path.exists() and not overwrite:
            ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
            mod.load_state_dict(ckpt["state_dict"])
            best_mean = ckpt["zl_mean"]
            print(f"[Stage-2 seed={seed}] Reloaded saved fusion_head.pt: {head_path}", flush=True)
        else:
            set_seed(seed)
            mod = HybridCenteredBoundary(
                nrc_dim=nrc_tr.shape[1],
                out_dim=len(labels),
                sigma=2.0,
                max_lam=0.45,
                alpha_convex=0.42,
            )
            opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=0.05)
            bce = nn.BCEWithLogitsLoss()
            yva_t = torch.tensor(y_va, dtype=torch.float32)
            best_score, best_st, best_mean = -1e9, None, None
            for _ in range(150):
                mod.train()
                opt.zero_grad()
                zl_raw = mod.forward_lex(lr_tr, nb_tr, nrc_tr)
                zl_m = zl_raw.mean(dim=0, keepdim=True)
                zl, _, zf = mod(zt_tr, lr_tr, nb_tr, nrc_tr, cue_tr, zl_mean=zl_m)
                loss = (
                    bce(zf, ytr_t)
                    + 0.5 * bce(zl, ytr_t)
                    + 0.25 * ((torch.sigmoid(zf).mean(dim=0) - torch.sigmoid(zt_tr).mean(dim=0)).pow(2).sum())
                )
                loss.backward()
                opt.step()

                mod.eval()
                with torch.no_grad():
                    zl_m_eval = mod.forward_lex(lr_tr, nb_tr, nrc_tr).mean(dim=0, keepdim=True)
                    _, _, vzf = mod(zt_va, lr_va, nb_va, nrc_va, cue_va, zl_mean=zl_m_eval)
                    vloss = float(bce(vzf, yva_t))
                    vfixm = summarize_metrics(y_va, vzf.numpy(), labels, "multi_label")["macro_f1"]
                    score = vfixm - 1.5 * vloss
                if score > best_score:
                    best_score = score
                    best_st = {k: v.clone() for k, v in mod.state_dict().items()}
                    best_mean = zl_m_eval.clone()

            torch.save(
                {
                    "state_dict": best_st,
                    "zl_mean": best_mean,
                    "r_scaler_mean": torch.tensor(sc.mean_, dtype=torch.float32),
                    "r_scaler_scale": torch.tensor(sc.scale_, dtype=torch.float32),
                    "config": {"sigma": 2.0, "max_lam": 0.45, "alpha_convex": 0.42, "prior_reg": 0.25, "seed": seed},
                },
                head_path,
            )
            ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
            mod.load_state_dict(ckpt["state_dict"])
            best_mean = ckpt["zl_mean"]
            print(f"[Stage-2 seed={seed}] Saved fusion_head.pt: {head_path}", flush=True)

        mod.eval()
        with torch.no_grad():
            vzl, vlam, vdelta, vzf = mod.forward_decomposed(zt_va, lr_va, nb_va, nrc_va, cue_va, zl_mean=best_mean)
            tzl, tlam, tdelta, tzf = mod.forward_decomposed(zt_te, lr_te, nb_te, nrc_te, cue_te, zl_mean=best_mean)

        np.savez(
            preds_path,
            va_zt=cd["va_zf"],
            va_zl=vzl.numpy(),
            va_lam=vlam.numpy(),
            va_delta=vdelta.numpy(),
            va_zf=vzf.numpy(),
            te_zt=cd["te_zf"],
            te_zl=tzl.numpy(),
            te_lam=tlam.numpy(),
            te_delta=tdelta.numpy(),
            te_zf=tzf.numpy(),
        )
        xhel_preds[seed] = dict(np.load(preds_path))

        res = eval_full(y_va, y_te, vzf.numpy(), tzf.numpy(), labels)
        ref_x = Path(f"emoclin/runs/explore_hybrid_v3/XHELv4_OOF_HybridMix042_seed{seed}/preds.npz")
        diff_msg = ""
        if ref_x.exists():
            rx = np.load(ref_x)
            diff_msg = f" | max_diff vs HybridMix042: te_zf={float(np.abs(tzf.numpy() - rx['te_zf']).max()):.2e}"
        print(
            f"[Stage-2 XHEL seed={seed} VERIFIED] fixM={res['fixM']:.4f} fixMic={res['fixMic']:.4f} fixSub={res['fixSub']:.4f} ECE={res['ece']:.4f} | tunM={res['tunM']:.4f} tunMic={res['tunMic']:.4f} tunSub={res['tunSub']:.4f}{diff_msg}",
            flush=True,
        )

    return xhel_preds


def load_pivot_baseline_logits(model: str, seed: int, labels: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    candidates = [
        Path(f"emoclin/runs/pivot/baselines/semeval2018_es__{model}__seed{seed}"),
        Path(f"emoclin/runs/pivot/hybrid_seed13_control/baselines/semeval2018_es__{model}__seed{seed}"),
        Path(f"emoclin/runs/pivot/residual_stage2_control/baselines/semeval2018_es__{model}__seed{seed}"),
        Path(f"emoclin/runs/pivot/hybrid_v2_seed13_control/baselines/semeval2018_es__{model}__seed{seed}"),
        Path(f"emoclin/runs/pivot/hybrid_v2_stage2_control/baselines/semeval2018_es__{model}__seed{seed}"),
    ]
    for pdir in candidates:
        vp_path = pdir / "valid_predictions.csv"
        tp_path = pdir / "test_predictions.csv"
        if vp_path.exists() and tp_path.exists():
            vd = pd.read_csv(vp_path)
            td = pd.read_csv(tp_path)
            pcols = [f"prob_{e}" for e in labels]
            vp = np.clip(vd[pcols].to_numpy(dtype=np.float32), 1e-6, 1.0 - 1e-6)
            tp = np.clip(td[pcols].to_numpy(dtype=np.float32), 1e-6, 1.0 - 1e-6)
            return np.log(vp / (1.0 - vp)), np.log(tp / (1.0 - tp))
    return None


def export_benchmarks(
    out_root: Path,
    oof_by_seed: dict[int, dict[str, np.ndarray]],
    stage1_preds: dict[int, dict[str, np.ndarray]],
    xhel_preds: dict[int, dict[str, np.ndarray]],
) -> None:
    bench_dir = out_root / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    labels, _, (_, y_va, y_te) = load_semeval_splits(DEFAULT_SEMEVAL_DIR)

    per_seed_rows: list[dict[str, object]] = []
    per_label_rows: list[dict[str, object]] = []
    flip_rows: list[dict[str, object]] = []

    # 1. Pivot closed baselines (NRC, BETO, RoBERTuito, RigoBERTa [CLS])
    pivot_models = [
        ("nrc_baseline", "NRC (Lexicon control)"),
        ("beto_baseline", "BETO"),
        ("robertuito_baseline", "RoBERTuito"),
        ("rigoberta_baseline", "RigoBERTa ([CLS])"),
    ]
    for model_id, display_name in pivot_models:
        for seed in SEEDS:
            logits_pair = load_pivot_baseline_logits(model_id, seed, labels)
            m_json = json.loads(
                Path(f"emoclin/runs/pivot/baselines/semeval2018_es__{model_id}__seed{seed}/metrics.json").read_text()
            )["test"]
            if logits_pair is not None:
                va_l, te_l = logits_pair
                r = eval_full(y_va, y_te, va_l, te_l, labels)
            else:
                r = {"ece": float(m_json.get("mean_binary_ece", np.nan)), "globM": np.nan, "globMic": np.nan, "globSub": np.nan, "tunM": np.nan, "tunMic": np.nan, "tunSub": np.nan}
            per_seed_rows.append(
                {
                    "model_id": model_id,
                    "display_name": display_name,
                    "seed": seed,
                    "fixM": float(m_json["macro_f1"]),
                    "fixMic": float(m_json["micro_f1"]),
                    "fixSub": float(m_json["subset_accuracy"]),
                    "ece": float(m_json.get("mean_binary_ece", r["ece"])),
                    "globM": r["globM"],
                    "globMic": r["globMic"],
                    "globSub": r["globSub"],
                    "tunM": r["tunM"],
                    "tunMic": r["tunMic"],
                    "tunSub": r["tunSub"],
                }
            )

    # 2. Ungated residual fusion (rigoberta_nrc_residual_simple)
    ungated_dirs = {
        13: Path("emoclin/runs/pivot/hybrid_seed13_control/baselines/semeval2018_es__rigoberta_nrc_residual_simple__seed13"),
        21: Path("emoclin/runs/pivot/residual_stage2_control/baselines/semeval2018_es__rigoberta_nrc_residual_simple__seed21"),
        34: Path("emoclin/runs/pivot/residual_stage2_control/baselines/semeval2018_es__rigoberta_nrc_residual_simple__seed34"),
    }
    for seed, udir in ungated_dirs.items():
        vd = pd.read_csv(udir / "valid_predictions.csv")
        td = pd.read_csv(udir / "test_predictions.csv")
        pcols = [f"prob_{e}" for e in labels]
        vp = np.clip(vd[pcols].to_numpy(dtype=np.float32), 1e-6, 1.0 - 1e-6)
        tp = np.clip(td[pcols].to_numpy(dtype=np.float32), 1e-6, 1.0 - 1e-6)
        r = eval_full(y_va, y_te, np.log(vp / (1.0 - vp)), np.log(tp / (1.0 - tp)), labels)
        m_json = json.loads((udir / "metrics.json").read_text())["test"]
        per_seed_rows.append(
            {
                "model_id": "ungated_residual",
                "display_name": "Ungated residual fusion",
                "seed": seed,
                "fixM": float(m_json["macro_f1"]),
                "fixMic": float(m_json["micro_f1"]),
                "fixSub": float(m_json["subset_accuracy"]),
                "ece": float(m_json.get("mean_binary_ece", r["ece"])),
                "globM": r["globM"],
                "globMic": r["globMic"],
                "globSub": r["globSub"],
                "tunM": r["tunM"],
                "tunMic": r["tunMic"],
                "tunSub": r["tunSub"],
            }
        )

    # 3. Lexical branch standalone (0.55*LR + 0.45*NB deterministic, plus calibrated z_lex from XHEL)
    for seed in SEEDS:
        lz = oof_by_seed[seed]
        lex_va = 0.55 * lz["lr_va"] + 0.45 * lz["nb_va"]
        lex_te = 0.55 * lz["lr_te"] + 0.45 * lz["nb_te"]
        r = eval_full(y_va, y_te, lex_va, lex_te, labels)
        per_seed_rows.append(
            {
                "model_id": "lexpro_standalone",
                "display_name": "Lexical branch standalone (LexPro)",
                "seed": seed,
                "fixM": r["fixM"],
                "fixMic": r["fixMic"],
                "fixSub": r["fixSub"],
                "ece": r["ece"],
                "globM": r["globM"],
                "globMic": r["globMic"],
                "globSub": r["globSub"],
                "tunM": r["tunM"],
                "tunMic": r["tunMic"],
                "tunSub": r["tunSub"],
            }
        )

    # 4. Matched Stage-1 RigoBERTa [CLS; MeanPool] and Proposed XHEL (saved checkpoints!)
    for seed in SEEDS:
        cd = stage1_preds[seed]
        xd = xhel_preds[seed]
        rc = eval_full(y_va, y_te, cd["va_zf"], cd["te_zf"], labels)
        rx = eval_full(y_va, y_te, xd["va_zf"], xd["te_zf"], labels)
        rzl = eval_full(y_va, y_te, xd["va_zl"], xd["te_zl"], labels)

        for mid, dname, r in [
            ("rigoberta_meancls", "RigoBERTa ([CLS; MeanPool])", rc),
            ("xhel_z_lex_calibrated", "XHEL Lexical Branch (calibrated z_lex)", rzl),
            ("xhel", "XHEL (Proposed)", rx),
        ]:
            per_seed_rows.append(
                {
                    "model_id": mid,
                    "display_name": dname,
                    "seed": seed,
                    "fixM": r["fixM"],
                    "fixMic": r["fixMic"],
                    "fixSub": r["fixSub"],
                    "ece": r["ece"],
                    "globM": r["globM"],
                    "globMic": r["globMic"],
                    "globSub": r["globSub"],
                    "tunM": r["tunM"],
                    "tunMic": r["tunMic"],
                    "tunSub": r["tunSub"],
                }
            )
            if mid in {"rigoberta_meancls", "xhel"}:
                for row in r["per_label_fix"]:
                    per_label_rows.append(
                        {
                            "model_id": mid,
                            "evaluation_mode": "fixed_0_5",
                            "seed": seed,
                            "label": row["emotion"],
                            "precision": row["precision"],
                            "recall": row["recall"],
                            "f1": row["f1"],
                            "threshold": 0.5,
                        }
                    )
                for row in r["per_label_tun"]:
                    per_label_rows.append(
                        {
                            "model_id": mid,
                            "evaluation_mode": "per_label_valid_tuned",
                            "seed": seed,
                            "label": row["label"],
                            "precision": row["precision"],
                            "recall": row["recall"],
                            "f1": row["f1"],
                            "threshold": row["threshold"],
                        }
                    )

        # Decision flip diagnostics (both fixed 0.5 and tuned)
        for mode_key, p_x, p_c in [
            ("fixed_0_5", rx["pred_fix"], rc["pred_fix"]),
            ("per_label_valid_tuned", rx["pred_tun"], rc["pred_tun"]),
        ]:
            fl = int((p_x != p_c).sum())
            helped = int((np.abs(p_x - y_te) < np.abs(p_c - y_te)).sum())
            hurt = int((np.abs(p_x - y_te) > np.abs(p_c - y_te)).sum())
            near_mask = np.abs(xd["te_zt"]) <= 2.0
            near_fl = int(((p_x != p_c) & near_mask).sum())
            near_helped = int(((np.abs(p_x - y_te) < np.abs(p_c - y_te)) & near_mask).sum())
            near_hurt = int(((np.abs(p_x - y_te) > np.abs(p_c - y_te)) & near_mask).sum())
            res_arr = xd["te_zf"] - xd["te_zt"]
            flip_rows.append(
                {
                    "evaluation_mode": mode_key,
                    "seed": seed,
                    "total_decisions": int(y_te.size),
                    "flips": fl,
                    "helped": helped,
                    "hurt": hurt,
                    "net_flips": helped - hurt,
                    "boundary_flips_abs_z_le_2": near_fl,
                    "boundary_helped": near_helped,
                    "boundary_hurt": near_hurt,
                    "boundary_net_flips": near_helped - near_hurt,
                    "mean_lam": float(xd["te_lam"].mean()),
                    "mean_abs_residual": float(np.abs(res_arr).mean()),
                    "max_abs_residual": float(np.abs(res_arr).max()),
                }
            )

    # 5. Include recorded ablations from explore_hybrid_v3 if present (evaluated identically)
    ablation_dirs = [
        ("ablation_joint_e2e_convex", "Joint E2E (no OOF, no boundary)", "V4_Safe20_XHELv4_Convex"),
        ("ablation_oof_convex_bound20", "OOF Convex Boundary (alpha=1.0, sigma=2.0)", "XHELv4_OOF_ConvexBound20"),
        ("ablation_oof_centered_bound18", "OOF Centered Boundary (alpha=0.0, sigma=1.8)", "XHELv4_OOF_CenteredBound18"),
        ("ablation_oof_hybrid_mix055", "OOF Hybrid Boundary (alpha=0.55, sigma=2.0)", "XHELv4_OOF_HybridMix055"),
    ]
    for mid, dname, folder_prefix in ablation_dirs:
        for seed in SEEDS:
            npz_p = Path(f"emoclin/runs/explore_hybrid_v3/{folder_prefix}_seed{seed}/preds.npz")
            if not npz_p.exists():
                continue
            ad = np.load(npz_p)
            r = eval_full(y_va, y_te, ad["va_zf"], ad["te_zf"], labels)
            per_seed_rows.append(
                {
                    "model_id": mid,
                    "display_name": dname,
                    "seed": seed,
                    "fixM": r["fixM"],
                    "fixMic": r["fixMic"],
                    "fixSub": r["fixSub"],
                    "ece": r["ece"],
                    "globM": r["globM"],
                    "globMic": r["globMic"],
                    "globSub": r["globSub"],
                    "tunM": r["tunM"],
                    "tunMic": r["tunMic"],
                    "tunSub": r["tunSub"],
                }
            )

    df_seed = pd.DataFrame(per_seed_rows)
    df_seed.to_csv(bench_dir / "semeval_3seed_per_seed_metrics.csv", index=False)

    # Aggregate table (both ddof=1 sample std AND ddof=0 population std)
    metric_cols = ["fixM", "fixMic", "fixSub", "ece", "globM", "globMic", "globSub", "tunM", "tunMic", "tunSub"]
    agg_rows: list[dict[str, object]] = []
    for (mid, dname), grp in df_seed.groupby(["model_id", "display_name"], sort=False):
        row: dict[str, object] = {"model_id": mid, "display_name": dname, "n_seeds": len(grp)}
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std_ddof1"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            row[f"{col}_std_ddof0"] = float(grp[col].std(ddof=0))
        agg_rows.append(row)
    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(bench_dir / "semeval_3seed_aggregate.csv", index=False)

    # Paired t-tests: XHEL vs RigoBERTa [CLS; MeanPool] and vs RigoBERTa [CLS]
    paired_rows: list[dict[str, object]] = []
    xg = df_seed[df_seed["model_id"] == "xhel"].sort_values("seed")
    for baseline_id, baseline_name in [
        ("rigoberta_meancls", "RigoBERTa ([CLS; MeanPool])"),
        ("rigoberta_baseline", "RigoBERTa ([CLS])"),
    ]:
        bg = df_seed[df_seed["model_id"] == baseline_id].sort_values("seed")
        for col in metric_cols:
            xv = xg[col].to_numpy()
            bv = bg[col].to_numpy()
            diff = xv - bv
            t_stat, p_val = stats.ttest_rel(xv, bv)
            paired_rows.append(
                {
                    "comparison": f"xhel_vs_{baseline_id}",
                    "baseline_name": baseline_name,
                    "metric": col,
                    "xhel_mean": float(xv.mean()),
                    "xhel_std_ddof1": float(xv.std(ddof=1)),
                    "baseline_mean": float(bv.mean()),
                    "baseline_std_ddof1": float(bv.std(ddof=1)),
                    "delta_abs_mean": float(diff.mean()),
                    "delta_rel_pct": float(100.0 * diff.mean() / bv.mean()) if bv.mean() != 0 else 0.0,
                    "delta_std_ddof1": float(diff.std(ddof=1)),
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                }
            )
    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(bench_dir / "semeval_paired_tests.csv", index=False)

    # Per-label aggregate + deltas
    df_pl = pd.DataFrame(per_label_rows)
    pl_agg = (
        df_pl.groupby(["evaluation_mode", "model_id", "label"], sort=False)[["precision", "recall", "f1"]]
        .agg(["mean", lambda s: s.std(ddof=1), lambda s: s.std(ddof=0)])
        .reset_index()
    )
    pl_agg.columns = [
        "evaluation_mode",
        "model_id",
        "label",
        "precision_mean",
        "precision_std_ddof1",
        "precision_std_ddof0",
        "recall_mean",
        "recall_std_ddof1",
        "recall_std_ddof0",
        "f1_mean",
        "f1_std_ddof1",
        "f1_std_ddof0",
    ]
    pl_agg.to_csv(bench_dir / "semeval_per_label_f1.csv", index=False)

    delta_pl_rows: list[dict[str, object]] = []
    for mode_key in ["fixed_0_5", "per_label_valid_tuned"]:
        sub = pl_agg[pl_agg["evaluation_mode"] == mode_key]
        xm = sub[sub["model_id"] == "xhel"].set_index("label")
        rm = sub[sub["model_id"] == "rigoberta_meancls"].set_index("label")
        for lab in labels:
            x_seed = df_pl[(df_pl["evaluation_mode"] == mode_key) & (df_pl["model_id"] == "xhel") & (df_pl["label"] == lab)].sort_values("seed")["f1"].to_numpy()
            r_seed = df_pl[(df_pl["evaluation_mode"] == mode_key) & (df_pl["model_id"] == "rigoberta_meancls") & (df_pl["label"] == lab)].sort_values("seed")["f1"].to_numpy()
            _, pv = stats.ttest_rel(x_seed, r_seed)
            delta_pl_rows.append(
                {
                    "evaluation_mode": mode_key,
                    "label": lab,
                    "rigoberta_meancls_f1_mean": float(rm.loc[lab, "f1_mean"]),
                    "xhel_f1_mean": float(xm.loc[lab, "f1_mean"]),
                    "delta_f1_xhel_minus_rigoberta": float(xm.loc[lab, "f1_mean"] - rm.loc[lab, "f1_mean"]),
                    "p_value": float(pv),
                }
            )
    pd.DataFrame(delta_pl_rows).to_csv(bench_dir / "semeval_per_label_delta.csv", index=False)

    # Decision-rule deltas CSV (matching figure schema cleanly)
    dr_rows: list[dict[str, object]] = []
    for mode_key, mode_label, prefix in [
        ("fixed_0_5", "Fixed threshold (0.5)", "fix"),
        ("global_valid_tuned", "Global validation-tuned", "glob"),
        ("per_label_valid_tuned", "Per-label validation-tuned", "tun"),
    ]:
        for suffix, met_label in [
            ("M", "Macro-F1"),
            ("Mic", "Micro-F1"),
            ("Sub", "Subset accuracy"),
        ]:
            col = f"{prefix}{suffix}"
            row = df_paired[(df_paired["comparison"] == "xhel_vs_rigoberta_meancls") & (df_paired["metric"] == col)].iloc[0]
            dr_rows.append(
                {
                    "decision_rule": mode_key,
                    "decision_rule_label": mode_label,
                    "metric": met_label,
                    "rigoberta_meancls_mean": float(row["baseline_mean"]),
                    "xhel_mean": float(row["xhel_mean"]),
                    "delta_xhel_minus_rigoberta": float(row["delta_abs_mean"]),
                    "p_value": float(row["p_value"]),
                }
            )
        ece_row = df_paired[(df_paired["comparison"] == "xhel_vs_rigoberta_meancls") & (df_paired["metric"] == "ece")].iloc[0]
        dr_rows.append(
            {
                "decision_rule": mode_key,
                "decision_rule_label": mode_label,
                "metric": "ECE (lower is better)",
                "rigoberta_meancls_mean": float(ece_row["baseline_mean"]),
                "xhel_mean": float(ece_row["xhel_mean"]),
                "delta_xhel_minus_rigoberta": float(ece_row["delta_abs_mean"]),
                "p_value": float(ece_row["p_value"]),
            }
        )
    pd.DataFrame(dr_rows).to_csv(bench_dir / "semeval_decision_rule_deltas.csv", index=False)

    df_flips = pd.DataFrame(flip_rows)
    df_flips.to_csv(bench_dir / "semeval_flip_analysis.csv", index=False)

    print("\n=== SUMMARY AGGREGATE (mean +/- std ddof=1) ===", flush=True)
    for _, r in df_agg.iterrows():
        print(
            f"  {r['display_name']:42s} | fixM={r['fixM_mean']:.4f}+/-{r['fixM_std_ddof1']:.4f} fixMic={r['fixMic_mean']:.4f}+/-{r['fixMic_std_ddof1']:.4f} ECE={r['ece_mean']:.4f}+/-{r['ece_std_ddof1']:.4f} | tunM={r['tunM_mean']:.4f}+/-{r['tunM_std_ddof1']:.4f} tunSub={r['tunSub_mean']:.4f}+/-{r['tunSub_std_ddof1']:.4f}",
            flush=True,
        )
    print("\n=== PAIRED XHEL vs RigoBERTa [CLS; MeanPool] ===", flush=True)
    for _, r in df_paired[df_paired["comparison"] == "xhel_vs_rigoberta_meancls"].iterrows():
        print(f"  {r['metric']:8s}: {r['baseline_mean']:.4f} -> {r['xhel_mean']:.4f} (delta={r['delta_abs_mean']:+.4f}, rel={r['delta_rel_pct']:+.2f}%, p={r['p_value']:.4f})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=Path("emoclin/runs/xhel_final_clinical"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--lex-only", action="store_true")
    parser.add_argument("--recompute-oof", action="store_true")
    args = parser.parse_args()

    bundle, oof_by_seed = run_lexpro_stage(args.out_root, overwrite=args.overwrite)
    if args.lex_only:
        return
    z_oof = run_stage1_oof_if_needed(args.out_root, recompute_oof=args.recompute_oof)
    stage1_preds = run_stage1_checkpoints(args.out_root, oof_by_seed, overwrite=args.overwrite)
    xhel_preds = run_stage2_fusion(args.out_root, z_oof, oof_by_seed, stage1_preds, overwrite=args.overwrite)
    export_benchmarks(args.out_root, oof_by_seed, stage1_preds, xhel_preds)


if __name__ == "__main__":
    main()
