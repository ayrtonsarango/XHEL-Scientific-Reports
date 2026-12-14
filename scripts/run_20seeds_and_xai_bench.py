from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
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
    HybridCenteredBoundary,
    LexProDualBundle,
    MeanCLSEncoder,
    Stage1SemanticModel,
    build_lexpro_oof,
    eval_full,
    extract_gate_cues,
    load_pruned_nrc_lexicon,
    load_semeval_splits,
)

SEEDS_20 = [
    13, 21, 34, 42, 55,
    77, 88, 99, 101, 123,
    202, 303, 404, 505, 606,
    707, 808, 909, 1010, 1111,
]

def send_telegram(text: str) -> None:
    token = os.environ.get("XHEL_TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("XHEL_TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    try:
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode("utf-8")
        req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
    except Exception as exc:
        print(f"[Telegram warn] {type(exc).__name__}", flush=True)


def check_gpu_temp_and_cool(max_temp: int = 82) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        temp = int(out.splitlines()[0].strip())
    except Exception:
        return -1

    waited = 0
    while temp >= max_temp and waited < 180:
        print(f"[GPU Thermal Guard] Temp={temp}C >= {max_temp}C; cooling 45s...", flush=True)
        time.sleep(45)
        waited += 45
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            temp = int(out.splitlines()[0].strip())
        except Exception:
            break
    return temp


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def bootstrap_ci(arr: np.ndarray, n_boot: int = 10000, seed: int = 13) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def infer_stage1(model: Stage1SemanticModel, dl: DataLoader, dev: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for b in dl:
            tb = {"input_ids": b["input_ids"].to(dev), "attention_mask": b["attention_mask"].to(dev)}
            chunks.append(model(tb).cpu().numpy())
    return np.vstack(chunks)


def run_single_seed(
    seed: int,
    out_root: Path,
    bench_dir: Path,
    labels: list[str],
    tr_txt: list[str],
    va_txt: list[str],
    te_txt: list[str],
    y_tr: np.ndarray,
    y_va: np.ndarray,
    y_te: np.ndarray,
    lex_pruned,
    bundle: LexProDualBundle,
    z_oof: np.ndarray,
    lr_va: np.ndarray,
    nb_va: np.ndarray,
    r_va: np.ndarray,
    lr_te: np.ndarray,
    nb_te: np.ndarray,
    r_te: np.ndarray,
) -> dict:
    sdir = bench_dir / f"seed_{seed}"
    sdir.mkdir(parents=True, exist_ok=True)
    metrics_json = sdir / "metrics.json"
    s1_preds_file = sdir / "stage1_preds.npz"
    xhel_preds_file = sdir / "xhel_preds.npz"

    if metrics_json.exists() and s1_preds_file.exists() and xhel_preds_file.exists():
        print(f"[Seed {seed}] Already completed -> loading cached metrics.json", flush=True)
        return json.loads(metrics_json.read_text(encoding="utf-8"))

    temp_c = check_gpu_temp_and_cool(82)
    t0 = time.perf_counter()

    # Reuse existing checkpoints for 13, 21, 34 if present
    existing_s1 = out_root / "checkpoints" / f"stage1_ctrl_seed{seed}" / "preds.npz"
    existing_xhel = out_root / "checkpoints" / f"xhel_seed{seed}" / "preds.npz"
    existing_lex_oof = out_root / "checkpoints" / f"lexpro_oof_seed{seed}.npz"

    if existing_s1.exists():
        d1 = np.load(existing_s1)
        va_zt, te_zt = d1["va_zf"], d1["te_zf"]
        print(f"[Seed {seed}] Reused Stage-1 preds from {existing_s1} (GPU temp={temp_c}C)", flush=True)
    else:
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
        dev = torch.device("cuda")
        dummy_tr = np.zeros((len(tr_txt), 1), dtype=np.float32)
        dummy_va = np.zeros((len(va_txt), 1), dtype=np.float32)
        dummy_te = np.zeros((len(te_txt), 1), dtype=np.float32)

        tr_dl = DataLoader(
            PivotEmotionDataset(texts=tr_txt, labels=y_tr, lexical=dummy_tr, tokenizer=tok, max_length=128),
            batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(seed),
        )
        va_dl = DataLoader(
            PivotEmotionDataset(texts=va_txt, labels=y_va, lexical=dummy_va, tokenizer=tok, max_length=128),
            batch_size=32, shuffle=False,
        )
        te_dl = DataLoader(
            PivotEmotionDataset(texts=te_txt, labels=y_te, lexical=dummy_te, tokenizer=tok, max_length=128),
            batch_size=32, shuffle=False,
        )

        m = Stage1SemanticModel(enc, out_dim=len(labels)).to(dev)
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
            va_z = infer_stage1(m, va_dl, dev)
            vm = summarize_metrics(y_va, va_z, labels, "multi_label")
            print(f"[Seed {seed}] Epoch {ep + 1}/{epochs}: dev Macro-F1={vm['macro_f1']:.6f}, "
                  f"positive decisions={int((va_z >= 0).sum())}, finite={bool(np.isfinite(va_z).all())}",
                  flush=True)
            if vm["macro_f1"] > best_va:
                best_va = vm["macro_f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        m.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        va_zt = infer_stage1(m, va_dl, dev)
        te_zt = infer_stage1(m, te_dl, dev)
        del m, hf_enc, enc, best_state
        torch.cuda.empty_cache()

    np.savez(s1_preds_file, va_zf=va_zt, te_zf=te_zt)

    # Stage-2: LexPro OOF + HybridCenteredBoundary
    if existing_xhel.exists():
        dx = np.load(existing_xhel)
        va_zf, te_zf = dx["va_zf"], dx["te_zf"]
        te_zl, te_lam = dx["te_zl"], dx["te_lam"]
    else:
        if existing_lex_oof.exists():
            loof = np.load(existing_lex_oof)
            lr_oof, nb_oof, r_tr = loof["lr_oof"], loof["nb_oof"], loof["r_tr"]
        else:
            lr_oof, nb_oof, r_tr = build_lexpro_oof(tr_txt, y_tr, labels, lex_pruned, seed)

        sc = StandardScaler().fit(r_tr)
        mk = lambda r: torch.tensor(sc.transform(r), dtype=torch.float32)
        mc = lambda r: torch.tensor(extract_gate_cues(r), dtype=torch.float32)

        zt_tr_t = torch.tensor(z_oof, dtype=torch.float32)
        lr_tr_t, nb_tr_t = torch.tensor(lr_oof, dtype=torch.float32), torch.tensor(nb_oof, dtype=torch.float32)
        nrc_tr_t, cue_tr_t = mk(r_tr), mc(r_tr)
        ytr_t = torch.tensor(y_tr, dtype=torch.float32)

        zt_va_t = torch.tensor(va_zt, dtype=torch.float32)
        lr_va_t, nb_va_t = torch.tensor(lr_va, dtype=torch.float32), torch.tensor(nb_va, dtype=torch.float32)
        nrc_va_t, cue_va_t = mk(r_va), mc(r_va)

        zt_te_t = torch.tensor(te_zt, dtype=torch.float32)
        lr_te_t, nb_te_t = torch.tensor(lr_te, dtype=torch.float32), torch.tensor(nb_te, dtype=torch.float32)
        nrc_te_t, cue_te_t = mk(r_te), mc(r_te)

        set_seed(seed)
        mod = HybridCenteredBoundary(nrc_dim=nrc_tr_t.shape[1], out_dim=len(labels), sigma=2.0, max_lam=0.45, alpha_convex=0.42)
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=0.05)
        bce = nn.BCEWithLogitsLoss()
        yva_t = torch.tensor(y_va, dtype=torch.float32)
        best_score, best_st, best_mean = -1e9, None, None
        for _ in range(150):
            mod.train()
            opt.zero_grad()
            zl_raw = mod.forward_lex(lr_tr_t, nb_tr_t, nrc_tr_t)
            zl_m = zl_raw.mean(dim=0, keepdim=True)
            zl, _, zf = mod(zt_tr_t, lr_tr_t, nb_tr_t, nrc_tr_t, cue_tr_t, zl_mean=zl_m)
            loss = (
                bce(zf, ytr_t)
                + 0.5 * bce(zl, ytr_t)
                + 0.25 * ((torch.sigmoid(zf).mean(dim=0) - torch.sigmoid(zt_tr_t).mean(dim=0)).pow(2).sum())
            )
            loss.backward()
            opt.step()

            mod.eval()
            with torch.no_grad():
                zl_m_eval = mod.forward_lex(lr_tr_t, nb_tr_t, nrc_tr_t).mean(dim=0, keepdim=True)
                _, _, vzf = mod(zt_va_t, lr_va_t, nb_va_t, nrc_va_t, cue_va_t, zl_mean=zl_m_eval)
                vloss = float(bce(vzf, yva_t))
                vfixm = summarize_metrics(y_va, vzf.numpy(), labels, "multi_label")["macro_f1"]
                score = vfixm - 1.5 * vloss
            if score > best_score:
                best_score = score
                best_st = {k: v.clone() for k, v in mod.state_dict().items()}
                best_mean = zl_m_eval.clone()

        mod.load_state_dict(best_st)
        mod.eval()
        with torch.no_grad():
            _, _, vzf_t = mod(zt_va_t, lr_va_t, nb_va_t, nrc_va_t, cue_va_t, zl_mean=best_mean)
            tzl_t, tlam_t, tzf_t = mod(zt_te_t, lr_te_t, nb_te_t, nrc_te_t, cue_te_t, zl_mean=best_mean)
        va_zf = vzf_t.numpy()
        te_zf = tzf_t.numpy()
        te_zl = tzl_t.numpy()
        te_lam = tlam_t.numpy()
        torch.save({"state_dict": best_st, "zl_mean": best_mean}, sdir / "fusion_head.pt")

    np.savez(xhel_preds_file, va_zf=va_zf, te_zf=te_zf, te_zl=te_zl, te_lam=te_lam)

    r_s1 = eval_full(y_va, y_te, va_zt, te_zt, labels)
    r_xh = eval_full(y_va, y_te, va_zf, te_zf, labels)
    p_s1_tun, p_s1_fix = r_s1["pred_tun"], r_s1["pred_fix"]
    p_xh_tun, p_xh_fix = r_xh["pred_tun"], r_xh["pred_fix"]
    f1_s1_fix = [float(x["f1"]) for x in r_s1["per_label_fix"]]
    f1_xh_fix = [float(x["f1"]) for x in r_xh["per_label_fix"]]
    f1_s1_tun = [float(x["f1"]) for x in r_s1["per_label_tun"]]
    f1_xh_tun = [float(x["f1"]) for x in r_xh["per_label_tun"]]

    flips_fix = int((p_xh_fix != p_s1_fix).sum())
    helped_fix = int((np.abs(p_xh_fix - y_te) < np.abs(p_s1_fix - y_te)).sum())
    hurt_fix = int((np.abs(p_xh_fix - y_te) > np.abs(p_s1_fix - y_te)).sum())

    flips_tun = int((p_xh_tun != p_s1_tun).sum())
    helped_tun = int((np.abs(p_xh_tun - y_te) < np.abs(p_s1_tun - y_te)).sum())
    hurt_tun = int((np.abs(p_xh_tun - y_te) > np.abs(p_s1_tun - y_te)).sum())

    dt = time.perf_counter() - t0
    rec = {
        "seed": seed,
        "gpu_temp_c": temp_c,
        "elapsed_s": round(dt, 1),
        "s1_fixM": r_s1["fixM"], "s1_fixMic": r_s1["fixMic"], "s1_fixSub": r_s1["fixSub"], "s1_ece": r_s1["ece"],
        "s1_tunM": r_s1["tunM"], "s1_tunMic": r_s1["tunMic"], "s1_tunSub": r_s1["tunSub"],
        "xh_fixM": r_xh["fixM"], "xh_fixMic": r_xh["fixMic"], "xh_fixSub": r_xh["fixSub"], "xh_ece": r_xh["ece"],
        "xh_tunM": r_xh["tunM"], "xh_tunMic": r_xh["tunMic"], "xh_tunSub": r_xh["tunSub"],
        "flips_fix": flips_fix, "net_fix": helped_fix - hurt_fix,
        "flips_tun": flips_tun, "net_tun": helped_tun - hurt_tun,
        "s1_per_label_fix": f1_s1_fix, "xh_per_label_fix": f1_xh_fix,
        "s1_per_label_tun": f1_s1_tun, "xh_per_label_tun": f1_xh_tun,
    }
    metrics_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[Seed {seed} DONE in {dt:.1f}s | GPU {temp_c}C] "
        f"S1 fixM={rec['s1_fixM']:.4f} -> XHEL fixM={rec['xh_fixM']:.4f} | "
        f"S1 tunM={rec['s1_tunM']:.4f} -> XHEL tunM={rec['xh_tunM']:.4f} | "
        f"flips_fix={flips_fix} ({helped_fix - hurt_fix:+d})",
        flush=True,
    )
    return rec


def benchmark_real_perturbations(out_root: Path, n_samples: int = 100, k_perturb: int = 500) -> dict:
    """Measure real GPU perturbation latency across n_samples clinical interventions with K=500 masks."""
    turns_df = pd.read_csv("emoclin/data/clinical/processed/clinical_turns.csv").head(n_samples)
    texts = turns_df["text"].fillna("").astype(str).tolist()
    ckpt_path = out_root / "checkpoints" / "stage1_ctrl_seed13" / "best_model.pt"
    if not ckpt_path.exists():
        return {}

    dev = torch.device("cuda")
    hf_enc = build_encoder(
        {"encoder": {"encoder_type": "hf", "model_name": "IIC/RigoBERTa-2.0", "freeze_encoder": False, "use_lora": False, "local_files_only": True}}
    )
    enc = MeanCLSEncoder(hf_enc)
    tok = enc.tokenizer
    m = Stage1SemanticModel(enc, out_dim=11).to(dev)
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    m = m.to(dev)
    m.eval()

    rng = np.random.default_rng(13)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for txt in texts:
        words = txt.split()
        if not words:
            words = [""]
        perturbed = []
        for _ in range(k_perturb):
            if len(words) > 1:
                keep_mask = rng.random(len(words)) > 0.3
                if not keep_mask.any():
                    keep_mask[0] = True
                perturbed.append(" ".join(w for w, k in zip(words, keep_mask) if k))
            else:
                perturbed.append(txt)
        for i in range(0, k_perturb, 16):
            batch_txt = perturbed[i : i + 16]
            enc_in = tok(batch_txt, padding=True, truncation=True, max_length=128, return_tensors="pt")
            with torch.no_grad():
                _ = m({"input_ids": enc_in["input_ids"].to(dev), "attention_mask": enc_in["attention_mask"].to(dev)})
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    del m, hf_enc, enc
    torch.cuda.empty_cache()

    ms_per_pass = (elapsed / (n_samples * k_perturb)) * 1000.0
    proj_5319_k500_h = (elapsed / n_samples) * 5319 / 3600.0
    proj_5319_k1000_h = proj_5319_k500_h * 2.0
    res = {
        "n_clinical_interventions_benchmarked": n_samples,
        "k_perturbations": k_perturb,
        "measured_total_s": round(elapsed, 2),
        "measured_s_per_intervention_k500": round(elapsed / n_samples, 3),
        "measured_ms_per_forward_pass": round(ms_per_pass, 3),
        "projected_5319_lime_k500_hours": round(proj_5319_k500_h, 2),
        "projected_5319_kernelshap_k1000_hours": round(proj_5319_k1000_h, 2),
    }
    print(f"[Perturbation Bench] {res}", flush=True)
    return res


def main() -> None:
    out_root = HERE
    bench_dir = out_root / "benchmarks_20seeds"
    bench_dir.mkdir(parents=True, exist_ok=True)

    labels, (tr_txt, va_txt, te_txt), (y_tr, y_va, y_te) = load_semeval_splits(DEFAULT_SEMEVAL_DIR)
    lex_pruned, _ = load_pruned_nrc_lexicon(DEFAULT_LEXICON_PATH)
    bundle = LexProDualBundle.load(out_root / "checkpoints" / "lexpro_full_train.joblib")
    z_oof = np.load(out_root / "checkpoints" / "rigo_meancls_oof.npy")
    lr_va, nb_va, r_va, _ = bundle.transform(va_txt, lex_pruned, with_audit=False)
    lr_te, nb_te, r_te, _ = bundle.transform(te_txt, lex_pruned, with_audit=False)

    records = []
    for seed in SEEDS_20:
        rec = run_single_seed(
            seed, out_root, bench_dir, labels,
            tr_txt, va_txt, te_txt, y_tr, y_va, y_te,
            lex_pruned, bundle, z_oof, lr_va, nb_va, r_va, lr_te, nb_te, r_te,
        )
        records.append(rec)
        # Incremental CSV flush after every seed
        df_inc = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in records])
        df_inc.to_csv(bench_dir / "semeval_20seeds_per_seed.csv", index=False)

    # Aggregate 20-seed paired statistics
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in records])
    metrics_pairs = [
        ("fixM", "s1_fixM", "xh_fixM"),
        ("fixMic", "s1_fixMic", "xh_fixMic"),
        ("fixSub", "s1_fixSub", "xh_fixSub"),
        ("ece", "s1_ece", "xh_ece"),
        ("tunM", "s1_tunM", "xh_tunM"),
        ("tunMic", "s1_tunMic", "xh_tunMic"),
        ("tunSub", "s1_tunSub", "xh_tunSub"),
    ]
    summary_rows = []
    for name, c1, c2 in metrics_pairs:
        a = df[c1].to_numpy(dtype=float)
        b = df[c2].to_numpy(dtype=float)
        diff = b - a
        t_stat, p_t = stats.ttest_rel(b, a)
        w_stat, p_w = stats.wilcoxon(b, a)
        ci_lo, ci_hi = bootstrap_ci(diff, n_boot=10000, seed=13)
        cohen_dz = float(diff.mean() / max(diff.std(ddof=1), 1e-12))
        summary_rows.append({
            "metric": name,
            "n_seeds": len(df),
            "s1_mean": float(a.mean()), "s1_sd": float(a.std(ddof=1)),
            "s1_median": float(np.median(a)), "s1_min": float(a.min()), "s1_max": float(a.max()),
            "xh_mean": float(b.mean()), "xh_sd": float(b.std(ddof=1)),
            "xh_median": float(np.median(b)), "xh_min": float(b.min()), "xh_max": float(b.max()),
            "delta_mean": float(diff.mean()), "delta_min": float(diff.min()), "delta_max": float(diff.max()),
            "ci95_lo": ci_lo, "ci95_hi": ci_hi,
            "cohen_dz": cohen_dz,
            "t_stat_df19": float(t_stat), "p_ttest": float(p_t),
            "w_stat": float(w_stat), "p_wilcoxon": float(p_w),
        })
    pd.DataFrame(summary_rows).to_csv(bench_dir / "semeval_20seeds_paired_summary.csv", index=False)

    # Per-label 20-seed Holm-Bonferroni
    per_label_rows = []
    per_label_seed_rows = []
    for regime in ("fix", "tun"):
        raw_p = []
        tmp = []
        for idx, lbl in enumerate(labels):
            s1_vals = np.array([r[f"s1_per_label_{regime}"][idx] for r in records])
            xh_vals = np.array([r[f"xh_per_label_{regime}"][idx] for r in records])
            for record, s1_f1, xh_f1 in zip(records, s1_vals, xh_vals):
                per_label_seed_rows.append({
                    "seed": record["seed"], "regime": regime, "label": lbl,
                    "s1_f1": s1_f1, "xh_f1": xh_f1,
                })
            d = xh_vals - s1_vals
            t_v, p_v = stats.ttest_rel(xh_vals, s1_vals)
            raw_p.append(float(p_v))
            tmp.append((lbl, float(s1_vals.mean()), float(xh_vals.mean()), float(d.mean()), float(d.min()), float(d.max()), float(t_v), float(p_v)))
        adj_p = holm_bonferroni(raw_p)
        for row, ap in zip(tmp, adj_p):
            per_label_rows.append({
                "regime": regime, "label": row[0],
                "s1_mean": row[1], "xh_mean": row[2],
                "delta_mean": row[3], "delta_min": row[4], "delta_max": row[5],
                "t_stat": row[6], "p_raw": row[7], "p_holm": ap,
            })
    pd.DataFrame(per_label_rows).to_csv(bench_dir / "semeval_20seeds_per_label_holm.csv", index=False)

    pd.DataFrame(per_label_seed_rows).to_csv(
        bench_dir / "semeval_20seeds_per_label_per_seed.csv", index=False
    )

    # Real perturbation timing on 100 clinical interventions (K=500)
    perturb_bench = benchmark_real_perturbations(out_root, n_samples=100, k_perturb=500)

    final_summary = {
        "n_seeds": len(df),
        "seeds": SEEDS_20,
        "paired_summary": summary_rows,
        "perturbation_benchmark": perturb_bench,
    }
    (bench_dir / "semeval_20seeds_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

    # Telegram notification
    fix_row = next(r for r in summary_rows if r["metric"] == "fixM")
    tun_row = next(r for r in summary_rows if r["metric"] == "tunM")
    sub_row = next(r for r in summary_rows if r["metric"] == "tunSub")
    ece_row = next(r for r in summary_rows if r["metric"] == "ece")
    msg = (
        f"✅ 20 SEMILLAS + BENCHMARK PERTURBACIÓN COMPLETADOS (RTX 5070 Ti)\n"
        f"- fixM: {fix_row['s1_mean']:.4f} -> {fix_row['xh_mean']:.4f} (Δ={fix_row['delta_mean']:+.4f}, 95%CI [{fix_row['ci95_lo']:+.4f}, {fix_row['ci95_hi']:+.4f}], p_t={fix_row['p_ttest']:.2e}, p_W={fix_row['p_wilcoxon']:.2e})\n"
        f"- tunM: {tun_row['s1_mean']:.4f} -> {tun_row['xh_mean']:.4f} (Δ={tun_row['delta_mean']:+.4f}, p_t={tun_row['p_ttest']:.2e})\n"
        f"- tunSub: {sub_row['s1_mean']:.4f} -> {sub_row['xh_mean']:.4f} (Δ={sub_row['delta_mean']:+.4f}, p_t={sub_row['p_ttest']:.2e})\n"
        f"- ECE: {ece_row['s1_mean']:.4f} -> {ece_row['xh_mean']:.4f} (Δ={ece_row['delta_mean']:+.4f}, p_t={ece_row['p_ttest']:.2e})\n"
        f"- Perturbación real (100 int x K=500): {perturb_bench.get('measured_s_per_intervention_k500')} s/int -> LIME proj {perturb_bench.get('projected_5319_lime_k500_hours')} h"
    )
    print("\n" + msg, flush=True)
    send_telegram(msg)


if __name__ == "__main__":
    main()
