from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from emoclin.clinical.aggregate import write_analysis_outputs
from emoclin.clinical.contract import SEMEVAL_NATIVE_LABELS
from emoclin.ml.encoders import build_encoder
from xhel_core import (
    DEFAULT_LEXICON_PATH,
    NEGATIVE_EMOTIONS,
    POSITIVE_EMOTIONS,
    SEMEVAL_LABELS,
    HybridCenteredBoundary,
    LexProDualBundle,
    MeanCLSEncoder,
    Stage1SemanticModel,
    extract_gate_cues,
    load_pruned_nrc_lexicon,
    sha256_file,
)

CLINICAL_TURNS_PATH = Path("emoclin/data/clinical/processed/clinical_turns.csv")
FINAL_SOURCE_DATA_DIR = Path("articulo_xhel/08_manuscrito_scientific_reports_final/tables/source_data")
SEEDS = (13, 21, 34)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_stage1_model(seed: int, out_root: Path, dev: torch.device) -> tuple[Stage1SemanticModel, Any]:
    ckpt_path = out_root / "checkpoints" / f"stage1_ctrl_seed{seed}" / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing Stage-1 checkpoint: {ckpt_path}")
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
    model = Stage1SemanticModel(enc, out_dim=len(SEMEVAL_LABELS))
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model = model.to(dev)
    model.eval()
    return model, enc.tokenizer


def load_stage2_head(seed: int, out_root: Path) -> tuple[HybridCenteredBoundary, np.ndarray, np.ndarray, torch.Tensor]:
    head_path = out_root / "checkpoints" / f"xhel_seed{seed}" / "fusion_head.pt"
    if not head_path.exists():
        raise FileNotFoundError(f"Missing Stage-2 fusion head: {head_path}")
    ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    mod = HybridCenteredBoundary(
        nrc_dim=len(ckpt["r_scaler_mean"]),
        out_dim=len(SEMEVAL_LABELS),
        sigma=float(cfg["sigma"]),
        max_lam=float(cfg["max_lam"]),
        alpha_convex=float(cfg["alpha_convex"]),
    )
    mod.load_state_dict(ckpt["state_dict"])
    mod.eval()
    r_mean = np.asarray(ckpt["r_scaler_mean"], dtype=np.float32)
    r_scale = np.asarray(ckpt["r_scaler_scale"], dtype=np.float32)
    zl_mean = ckpt["zl_mean"]
    return mod, r_mean, r_scale, zl_mean


def run_gpu_timing_benchmark(
    texts: list[str],
    lex_bundle: LexProDualBundle,
    lex_pruned: Any,
    stage1_model: Stage1SemanticModel,
    tokenizer: Any,
    stage2_mod: HybridCenteredBoundary,
    r_mean: np.ndarray,
    r_scale: np.ndarray,
    zl_mean: torch.Tensor,
    dev: torch.device,
    *,
    batch_size: int = 16,
    max_length: int = 128,
) -> dict[str, Any]:
    """Measure exact RTX 5070 Ti inference latencies across all N=5,319 clinical interventions."""
    n = len(texts)

    # 1. Warmup GPU and CPU regex/sklearn paths
    _ = lex_bundle.transform(texts[:32], lex_pruned, with_audit=False)
    warm_enc = tokenizer(
        texts[:batch_size],
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    warm_tb = {k: v.to(dev) for k, v in warm_enc.items()}
    with torch.no_grad():
        for _ in range(3):
            _ = stage1_model(warm_tb)
    torch.cuda.synchronize()

    # 2. Measure CPU lexical extraction (PsychNRC57 + negation-scope + TF-IDF Word/Char + LR/NB)
    t0 = time.perf_counter()
    lr_logits, nb_logits, r_mat, _ = lex_bundle.transform(texts, lex_pruned, with_audit=False)
    t_lex_cpu_s = time.perf_counter() - t0

    # 3. Measure Stage-1 end-to-end (Tokenization + H2D + GPU forward + D2H)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    zt_chunks: list[np.ndarray] = []
    encoded_batches: list[dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_texts = texts[start : start + batch_size]
            enc_b = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            encoded_batches.append(enc_b)
            tb = {k: v.to(dev) for k, v in enc_b.items()}
            zt_chunks.append(stage1_model(tb).detach().cpu().numpy())
    torch.cuda.synchronize()
    t_stage1_e2e_s = time.perf_counter() - t1
    z_text = np.vstack(zt_chunks)

    # 4. Measure pure GPU forward pass (pre-tokenized H2D + GPU forward + D2H, excluding CPU tokenization)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    with torch.no_grad():
        for enc_b in encoded_batches:
            tb = {k: v.to(dev) for k, v in enc_b.items()}
            _ = stage1_model(tb).detach().cpu().numpy()
    torch.cuda.synchronize()
    t_stage1_gpu_fwd_s = time.perf_counter() - t2

    # 5. Measure Stage-2 boundary-aware fusion head
    t3 = time.perf_counter()
    nrc_std = ((r_mat - r_mean.reshape(1, -1)) / r_scale.reshape(1, -1)).astype(np.float32)
    cues = extract_gate_cues(r_mat)
    with torch.no_grad():
        _, _, _, _ = stage2_mod.forward_decomposed(
            torch.tensor(z_text, dtype=torch.float32),
            torch.tensor(lr_logits, dtype=torch.float32),
            torch.tensor(nb_logits, dtype=torch.float32),
            torch.tensor(nrc_std, dtype=torch.float32),
            torch.tensor(cues, dtype=torch.float32),
            zl_mean=zl_mean,
        )
    t_stage2_s = time.perf_counter() - t3

    t_xhel_total_s = t_lex_cpu_s + t_stage1_e2e_s + t_stage2_s
    ms_per_pass_e2e = 1000.0 * t_stage1_e2e_s / n
    ms_per_pass_gpu = 1000.0 * t_stage1_gpu_fwd_s / n
    ms_per_turn_xhel = 1000.0 * t_xhel_total_s / n

    lime_k = 500
    shap_k = 1000
    lime_total_s = lime_k * t_stage1_e2e_s
    shap_total_s = shap_k * t_stage1_e2e_s

    return {
        "n_interventions": n,
        "batch_size": batch_size,
        "max_length": max_length,
        "device_name": torch.cuda.get_device_name(0),
        "t_lex_cpu_s": t_lex_cpu_s,
        "t_stage1_e2e_s": t_stage1_e2e_s,
        "t_stage1_gpu_fwd_s": t_stage1_gpu_fwd_s,
        "t_stage2_fusion_s": t_stage2_s,
        "t_xhel_total_e2e_s": t_xhel_total_s,
        "ms_per_intervention_xhel_e2e": ms_per_turn_xhel,
        "ms_per_pass_stage1_e2e": ms_per_pass_e2e,
        "ms_per_pass_stage1_gpu": ms_per_pass_gpu,
        "xhel_overhead_ms_per_intervention": 1000.0 * (t_lex_cpu_s + t_stage2_s) / n,
        "lime_k": lime_k,
        "lime_passes": n * lime_k,
        "lime_overhead_s_per_intervention": lime_k * ms_per_pass_e2e / 1000.0,
        "lime_total_s": lime_total_s,
        "lime_total_hours": lime_total_s / 3600.0,
        "shap_k": shap_k,
        "shap_passes": n * shap_k,
        "shap_overhead_s_per_intervention": shap_k * ms_per_pass_e2e / 1000.0,
        "shap_total_s": shap_total_s,
        "shap_total_hours": shap_total_s / 3600.0,
        "speedup_vs_lime_wallclock": lime_total_s / t_xhel_total_s,
        "speedup_vs_shap_wallclock": shap_total_s / t_xhel_total_s,
    }


def predict_clinical_with_seed(
    turns: pd.DataFrame,
    lex_bundle: LexProDualBundle,
    lex_pruned: Any,
    stage1_model: Stage1SemanticModel,
    tokenizer: Any,
    stage2_mod: HybridCenteredBoundary,
    r_mean: np.ndarray,
    r_scale: np.ndarray,
    zl_mean: torch.Tensor,
    dev: torch.device,
    *,
    batch_size: int = 16,
    max_length: int = 128,
) -> dict[str, Any]:
    texts = turns["text"].fillna("").astype(str).tolist()
    lr_logits, nb_logits, r_mat, audit_rows = lex_bundle.transform(texts, lex_pruned, with_audit=True)
    nrc_std = ((r_mat - r_mean.reshape(1, -1)) / r_scale.reshape(1, -1)).astype(np.float32)
    cues = extract_gate_cues(r_mat)

    zt_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc_b = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            tb = {k: v.to(dev) for k, v in enc_b.items()}
            zt_chunks.append(stage1_model(tb).detach().cpu().numpy())
    z_text = np.vstack(zt_chunks)

    with torch.no_grad():
        z_lex_t, lam_t, delta_t, z_final_t = stage2_mod.forward_decomposed(
            torch.tensor(z_text, dtype=torch.float32),
            torch.tensor(lr_logits, dtype=torch.float32),
            torch.tensor(nb_logits, dtype=torch.float32),
            torch.tensor(nrc_std, dtype=torch.float32),
            torch.tensor(cues, dtype=torch.float32),
            zl_mean=zl_mean,
        )

    z_lex = z_lex_t.numpy()
    lam = lam_t.numpy()
    delta = delta_t.numpy()
    z_final = z_final_t.numpy()
    p_text = _sigmoid(z_text)
    p_final = _sigmoid(z_final)
    return {
        "lr_logits": lr_logits,
        "nb_logits": nb_logits,
        "r_mat": r_mat,
        "audit_rows": audit_rows,
        "z_text": z_text,
        "z_lex": z_lex,
        "lam": lam,
        "delta": delta,
        "z_final": z_final,
        "p_text": p_text,
        "p_final": p_final,
    }


def compute_clinical_derived_tables(
    turns: pd.DataFrame,
    pred_df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Compute role profile, role-phase valence, empirical transitions, and 101-point trajectories."""
    df = pred_df.copy()
    pos_cols = [f"score_{e}" for e in POSITIVE_EMOTIONS]
    neg_cols = [f"score_{e}" for e in NEGATIVE_EMOTIONS]
    df["xhel_valence"] = df[pos_cols].mean(axis=1) - df[neg_cols].mean(axis=1)

    # 1. Empirical phase transition points across 42 consultations (matching Sarango et al. / SciRep Fig 4)
    trans_rows: list[dict[str, float]] = []
    for cid, conv in turns.groupby("conversation_id", sort=True):
        conv = conv.sort_values("turn_index").reset_index(drop=True)
        n_c = len(conv)
        p1_count = int((conv["phase"] == "phase_1").sum())
        p2_count = int((conv["phase"] == "phase_2").sum())
        p3_count = int((conv["phase"] == "phase_3").sum())
        trans_rows.append(
            {
                "conversation_id": cid,
                "p1_end_pct": 100.0 * p1_count / n_c,
                "p2_end_pct": 100.0 * (p1_count + p2_count) / n_c,
                "p3_end_pct": 100.0 * (p1_count + p2_count + p3_count) / n_c,
            }
        )
    trans_df = pd.DataFrame(trans_rows)
    phase_bounds_df = pd.DataFrame(
        [
            {"transition": "P1->P2", "mean_pct": float(trans_df["p1_end_pct"].mean()), "std_ddof1_pct": float(trans_df["p1_end_pct"].std(ddof=1))},
            {"transition": "P2->P3", "mean_pct": float(trans_df["p2_end_pct"].mean()), "std_ddof1_pct": float(trans_df["p2_end_pct"].std(ddof=1))},
            {"transition": "P3->P4", "mean_pct": float(trans_df["p3_end_pct"].mean()), "std_ddof1_pct": float(trans_df["p3_end_pct"].std(ddof=1))},
        ]
    )

    # 2. Role profile (doctor vs patient, 10 polarized emotions + valence)
    dp = df[df["speaker_role"].isin(["doctor", "patient"])].copy()
    role_rows: list[dict[str, Any]] = []
    for role in ["doctor", "patient"]:
        sub = dp[dp["speaker_role"] == role]
        row: dict[str, Any] = {"speaker_role": role, "n_turns": int(len(sub))}
        for e in POSITIVE_EMOTIONS:
            row[f"signed_{e}_mean"] = float(sub[f"score_{e}"].mean())
        for e in NEGATIVE_EMOTIONS:
            row[f"signed_{e}_mean"] = float(-sub[f"score_{e}"].mean())
        row["xhel_valence_mean"] = float(sub["xhel_valence"].mean())
        row["xhel_valence_sem"] = float(sub["xhel_valence"].sem(ddof=1))
        if "nrc_coverage" in sub.columns:
            row["nrc_coverage_mean"] = float(sub["nrc_coverage"].mean())
        role_rows.append(row)
    role_profile_df = pd.DataFrame(role_rows)

    # 3. Role x Phase valence
    rp_rows: list[dict[str, Any]] = []
    for phase in ["phase_1", "phase_2", "phase_3", "phase_4"]:
        for role in ["doctor", "patient"]:
            sub = dp[(dp["phase"] == phase) & (dp["speaker_role"] == role)]
            row = {
                "phase": phase,
                "speaker_role": role,
                "n_turns": int(len(sub)),
                "xhel_valence_mean": float(sub["xhel_valence"].mean()),
                "xhel_valence_sem": float(sub["xhel_valence"].sem(ddof=1)),
            }
            for e in POSITIVE_EMOTIONS:
                row[f"signed_{e}_mean"] = float(sub[f"score_{e}"].mean())
            for e in NEGATIVE_EMOTIONS:
                row[f"signed_{e}_mean"] = float(-sub[f"score_{e}"].mean())
            rp_rows.append(row)
    role_phase_df = pd.DataFrame(rp_rows)

    # 4. Conversation x Role valence
    conv_role_df = (
        dp.groupby(["conversation_id", "speaker_role"], sort=True)
        .agg(n_turns=("turn_id", "count"), xhel_valence_mean=("xhel_valence", "mean"))
        .reset_index()
    )

    # 5. Normalized 101-point temporal trajectory
    grid = np.linspace(0.0, 100.0, 101)
    records: list[dict[str, Any]] = []
    for cid, conv in dp.groupby("conversation_id", sort=False):
        conv = conv.sort_values("turn_index")
        min_t = float(conv["turn_index"].min())
        max_t = float(conv["turn_index"].max())
        if max_t <= min_t:
            continue
        conv = conv.assign(progress=100.0 * (conv["turn_index"] - min_t) / (max_t - min_t))
        for role in ["doctor", "patient"]:
            rdf = conv[conv["speaker_role"] == role].sort_values("progress")
            if len(rdf) < 2:
                continue
            x = rdf["progress"].to_numpy(dtype=float)
            y = rdf["xhel_valence"].to_numpy(dtype=float)
            ux, uidx = np.unique(x, return_index=True)
            if len(ux) < 2:
                continue
            uy = y[uidx]
            interp = np.interp(grid, ux, uy)
            interp[(grid < ux.min()) | (grid > ux.max())] = np.nan
            for prog, val in zip(grid, interp):
                if np.isfinite(val):
                    records.append(
                        {
                            "conversation_id": cid,
                            "speaker_role": role,
                            "progress": float(prog),
                            "xhel_valence": float(val),
                        }
                    )
    long_df = pd.DataFrame(records)
    traj_summary = (
        long_df.groupby(["speaker_role", "progress"])["xhel_valence"]
        .agg(["mean", "sem", "count"])
        .reset_index()
        .rename(columns={"mean": "xhel_valence_mean", "sem": "xhel_valence_sem", "count": "n_conversations"})
    )
    traj_summary["xhel_valence_sem"] = traj_summary["xhel_valence_sem"].fillna(0.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    phase_bounds_df.to_csv(out_dir / "xhel_clinical_phase_boundaries.csv", index=False)
    role_profile_df.to_csv(out_dir / "xhel_clinical_role_profile.csv", index=False)
    role_phase_df.to_csv(out_dir / "xhel_clinical_role_phase_valence.csv", index=False)
    conv_role_df.to_csv(out_dir / "xhel_clinical_conversation_role_valence.csv", index=False)
    traj_summary.to_csv(out_dir / "xhel_clinical_valence_trajectory_by_role.csv", index=False)

    return {
        "phase_boundaries": phase_bounds_df,
        "role_profile": role_profile_df,
        "role_phase": role_phase_df,
        "conv_role": conv_role_df,
        "trajectory": traj_summary,
    }


def extract_audit_examples(
    turns: pd.DataFrame,
    res: dict[str, Any],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Consultation 30 inv 149 AND de-identified boundary-rescue clinical interventions."""
    labels = SEMEVAL_LABELS
    turn_ids = turns["turn_id"].tolist()
    audit_rows = res["audit_rows"]

    # 1. Specific Table 4 reference intervention: 30_91874_3__turn_0149
    idx_149 = turn_ids.index("30_91874_3__turn_0149")
    t149_rows = []
    for j, lab in enumerate(labels):
        t149_rows.append(
            {
                "turn_id": "30_91874_3__turn_0149",
                "conversation_id": str(turns.iloc[idx_149]["conversation_id"]),
                "turn_index": int(turns.iloc[idx_149]["turn_index"]),
                "speaker_role": str(turns.iloc[idx_149]["speaker_role"]),
                "phase": str(turns.iloc[idx_149]["phase"]),
                "text_hash": _hash_text(str(turns.iloc[idx_149]["text"])),
                "emotion": lab,
                "z_text": float(res["z_text"][idx_149, j]),
                "lr_logit": float(res["lr_logits"][idx_149, j]),
                "nb_logit": float(res["nb_logits"][idx_149, j]),
                "z_lex": float(res["z_lex"][idx_149, j]),
                "lambda": float(res["lam"][idx_149, j]),
                "delta": float(res["delta"][idx_149, j]),
                "lambda_delta": float(res["lam"][idx_149, j] * res["delta"][idx_149, j]),
                "z_final": float(res["z_final"][idx_149, j]),
                "p_text": float(res["p_text"][idx_149, j]),
                "p_final": float(res["p_final"][idx_149, j]),
                "delta_p": float(res["p_final"][idx_149, j] - res["p_text"][idx_149, j]),
                "nrc_top_hits": audit_rows[idx_149]["top_hits"],
                "nrc_coverage": audit_rows[idx_149]["coverage"],
                "negation_count": audit_rows[idx_149]["negation_count"],
                "negated_nrc_hits": audit_rows[idx_149]["negated_nrc_hits"],
                "n_valid_tokens": audit_rows[idx_149]["n_valid_tokens"],
                "n_hits": audit_rows[idx_149]["n_hits"],
            }
        )
    df_149 = pd.DataFrame(t149_rows)

    # 2. Boundary-rescue candidates across all 5,319 interventions (where |z_text| <= 2.0 and decision flips or |delta_p| is large!)
    p_t = res["p_text"]
    p_f = res["p_final"]
    zt = res["z_text"]
    zf = res["z_final"]
    lam = res["lam"]
    delta = res["delta"]
    rescue_rows: list[dict[str, Any]] = []
    for i in range(len(turns)):
        for j, lab in enumerate(labels):
            flipped = (p_t[i, j] >= 0.5) != (p_f[i, j] >= 0.5)
            dp = float(p_f[i, j] - p_t[i, j])
            if abs(zt[i, j]) <= 2.0 and (flipped or abs(dp) >= 0.08):
                rescue_rows.append(
                    {
                        "turn_id": str(turns.iloc[i]["turn_id"]),
                        "conversation_id": str(turns.iloc[i]["conversation_id"]),
                        "turn_index": int(turns.iloc[i]["turn_index"]),
                        "speaker_role": str(turns.iloc[i]["speaker_role"]),
                        "phase": str(turns.iloc[i]["phase"]),
                        "text_hash": _hash_text(str(turns.iloc[i]["text"])),
                        "emotion": lab,
                        "flipped_05": bool(flipped),
                        "flip_direction": ("rescued_0->1" if p_f[i, j] >= 0.5 else "suppressed_1->0") if flipped else "shift_only",
                        "z_text": float(zt[i, j]),
                        "z_lex": float(res["z_lex"][i, j]),
                        "lambda": float(lam[i, j]),
                        "delta": float(delta[i, j]),
                        "lambda_delta": float(lam[i, j] * delta[i, j]),
                        "z_final": float(zf[i, j]),
                        "p_text": float(p_t[i, j]),
                        "p_final": float(p_f[i, j]),
                        "delta_p": dp,
                        "abs_delta_p": abs(dp),
                        "nrc_top_hits": audit_rows[i]["top_hits"],
                        "nrc_coverage": audit_rows[i]["coverage"],
                        "negation_count": audit_rows[i]["negation_count"],
                        "negators_found": audit_rows[i]["negators_found"],
                        "negated_nrc_hits": audit_rows[i]["negated_nrc_hits"],
                        "n_valid_tokens": audit_rows[i]["n_valid_tokens"],
                        "n_hits": audit_rows[i]["n_hits"],
                    }
                )
    df_rescue = pd.DataFrame(rescue_rows).sort_values(["flipped_05", "abs_delta_p"], ascending=[False, False])
    out_dir.mkdir(parents=True, exist_ok=True)
    df_149.to_csv(out_dir / "audit_turn_30_149.csv", index=False)
    df_rescue.head(100).to_csv(out_dir / "audit_boundary_rescue_top100.csv", index=False)

    summary_stats = {
        "n_boundary_flips_total": int(df_rescue["flipped_05"].sum()),
        "n_rescued_0_to_1": int((df_rescue["flip_direction"] == "rescued_0->1").sum()),
        "n_suppressed_1_to_0": int((df_rescue["flip_direction"] == "suppressed_1->0").sum()),
        "flips_by_emotion": df_rescue[df_rescue["flipped_05"]].groupby("emotion")["flip_direction"].value_counts().to_dict(),
    }
    # Convert tuple keys to strings for json
    summary_stats["flips_by_emotion"] = {f"{k[0]}__{k[1]}": int(v) for k, v in summary_stats["flips_by_emotion"].items()}
    (out_dir / "audit_boundary_summary.json").write_text(json.dumps(summary_stats, indent=2), encoding="utf-8")
    return df_149, df_rescue


def export_final_source_data(
    out_root: Path,
    timing: dict[str, Any],
    derived: dict[str, pd.DataFrame],
    df_149: pd.DataFrame,
    df_rescue: pd.DataFrame,
    turns: pd.DataFrame,
) -> None:
    """Export all verified source_data CSVs to both out_root/source_data and manuscript tables/source_data."""
    bench_dir = out_root / "benchmarks"
    analysis_xhel = out_root / "clinical_analysis_xhel"
    dst_dirs = [out_root / "source_data", FINAL_SOURCE_DATA_DIR]
    for d in dst_dirs:
        d.mkdir(parents=True, exist_ok=True)

    # Copy core benchmark CSVs
    agg_df = pd.read_csv(bench_dir / "semeval_3seed_aggregate.csv")
    paired_df = pd.read_csv(bench_dir / "semeval_paired_tests.csv")
    per_seed_df = pd.read_csv(bench_dir / "semeval_3seed_per_seed_metrics.csv")
    pl_f1_df = pd.read_csv(bench_dir / "semeval_per_label_f1.csv")
    pl_delta_df = pd.read_csv(bench_dir / "semeval_per_label_delta.csv")
    dr_df = pd.read_csv(bench_dir / "semeval_decision_rule_deltas.csv")
    flips_df = pd.read_csv(bench_dir / "semeval_flip_analysis.csv")

    # Clinical corpus summary
    role_counts = turns["speaker_role"].value_counts().to_dict()
    phase_counts = turns["phase"].value_counts().to_dict()
    corpus_summary_df = pd.DataFrame(
        [
            {"metric": "conversations", "value": int(turns["conversation_id"].nunique()), "comment": "Total de-identified consultations"},
            {"metric": "interventions", "value": int(len(turns)), "comment": "Total conversational interventions"},
            {"metric": "doctor_interventions", "value": int(role_counts.get("doctor", 0)), "comment": "role_mapping=doctor"},
            {"metric": "patient_interventions", "value": int(role_counts.get("patient", 0)), "comment": "role_mapping=patient"},
            {"metric": "companion_interventions", "value": int(role_counts.get("companion", 0)), "comment": "role_mapping=companion"},
            {"metric": "phase_1_interventions", "value": int(phase_counts.get("phase_1", 0)), "comment": "Initial emotional state"},
            {"metric": "phase_2_interventions", "value": int(phase_counts.get("phase_2", 0)), "comment": "Explaining condition & history"},
            {"metric": "phase_3_interventions", "value": int(phase_counts.get("phase_3", 0)), "comment": "Treatment & lifestyle alternatives"},
            {"metric": "phase_4_interventions", "value": int(phase_counts.get("phase_4", 0)), "comment": "Final emotional state"},
        ]
    )

    # GPU timing table CSV
    timing_df = pd.DataFrame(
        [
            {
                "method": "LIME",
                "forward_passes_per_intervention": timing["lime_k"],
                "total_forward_passes": timing["lime_passes"],
                "xai_overhead_s_per_intervention": timing["lime_overhead_s_per_intervention"],
                "total_corpus_time_s": timing["lime_total_s"],
                "total_corpus_time_hours": timing["lime_total_hours"],
                "speedup_vs_xhel": timing["speedup_vs_lime_wallclock"],
                "consistency": "Stochastic",
            },
            {
                "method": "KernelSHAP",
                "forward_passes_per_intervention": timing["shap_k"],
                "total_forward_passes": timing["shap_passes"],
                "xai_overhead_s_per_intervention": timing["shap_overhead_s_per_intervention"],
                "total_corpus_time_s": timing["shap_total_s"],
                "total_corpus_time_hours": timing["shap_total_hours"],
                "speedup_vs_xhel": timing["speedup_vs_shap_wallclock"],
                "consistency": "Stochastic",
            },
            {
                "method": "XHEL",
                "forward_passes_per_intervention": 1,
                "total_forward_passes": timing["n_interventions"],
                "xai_overhead_s_per_intervention": timing["xhel_overhead_ms_per_intervention"] / 1000.0,
                "total_corpus_time_s": timing["t_xhel_total_e2e_s"],
                "total_corpus_time_hours": timing["t_xhel_total_e2e_s"] / 3600.0,
                "speedup_vs_xhel": 1.0,
                "consistency": "Deterministic",
            },
        ]
    )

    # Also build XHEL vs RigoBERTa [CLS; MeanPool] quick summary CSV
    xhel_vs_rigo = paired_df[paired_df["comparison"] == "xhel_vs_rigoberta_meancls"].copy()

    clinical_role_summary = pd.read_csv(analysis_xhel / "clinical_role_summary.csv")
    clinical_phase_role_summary = pd.read_csv(analysis_xhel / "clinical_phase_role_summary.csv")

    exports = {
        "semeval_3seed_aggregate.csv": agg_df,
        "semeval_3seed_per_seed_metrics.csv": per_seed_df,
        "semeval_paired_tests.csv": paired_df,
        "xhel_vs_rigoberta_metrics.csv": xhel_vs_rigo,
        "xhel_per_label_f1.csv": pl_f1_df,
        "xhel_per_label_delta.csv": pl_delta_df[pl_delta_df["evaluation_mode"] == "per_label_valid_tuned"].copy(),
        "xhel_per_label_delta_fixed05.csv": pl_delta_df[pl_delta_df["evaluation_mode"] == "fixed_0_5"].copy(),
        "semeval_per_label_delta_all.csv": pl_delta_df,
        "xhel_decision_rule_deltas.csv": dr_df,
        "xhel_flip_analysis.csv": flips_df,
        "xhel_gpu_timing_benchmark.csv": timing_df,
        "xhel_gpu_timing_raw.csv": pd.DataFrame([timing]),
        "clinical_corpus_summary.csv": corpus_summary_df,
        "clinical_role_summary.csv": clinical_role_summary,
        "clinical_phase_role_summary.csv": clinical_phase_role_summary,
        "xhel_clinical_phase_boundaries.csv": derived["phase_boundaries"],
        "xhel_clinical_role_profile.csv": derived["role_profile"],
        "xhel_clinical_role_phase_valence.csv": derived["role_phase"],
        "xhel_clinical_conversation_role_valence.csv": derived["conv_role"],
        "xhel_clinical_valence_trajectory_by_role.csv": derived["trajectory"],
        "xhel_audit_turn_30_149.csv": df_149,
        "xhel_audit_boundary_rescue_top25.csv": df_rescue.head(25),
    }
    for d in dst_dirs:
        for fname, frame in exports.items():
            frame.to_csv(d / fname, index=False)
    print(f"[SourceData] Exported {len(exports)} verified CSVs to {dst_dirs}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=Path("emoclin/runs/xhel_final_clinical"))
    parser.add_argument("--primary-seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    out_root = args.out_root
    inf_dir = out_root / "clinical_inference"
    inf_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    turns = pd.read_csv(CLINICAL_TURNS_PATH)
    assert len(turns) == 5319 and turns["conversation_id"].nunique() == 42, "Unexpected clinical corpus dimensions!"
    assert not turns["speaker_role"].str.startswith("unknown").any(), "Unmapped speaker_role found!"

    lex_pruned, _ = load_pruned_nrc_lexicon(DEFAULT_LEXICON_PATH)
    lex_bundle = LexProDualBundle.load(out_root / "checkpoints" / "lexpro_full_train.joblib")

    # Run primary seed clinical inference + RTX 5070 Ti timing benchmark
    s = args.primary_seed
    stage1_model, tokenizer = load_stage1_model(s, out_root, dev)
    stage2_mod, r_mean, r_scale, zl_mean = load_stage2_head(s, out_root)

    timing = run_gpu_timing_benchmark(
        turns["text"].fillna("").astype(str).tolist(),
        lex_bundle,
        lex_pruned,
        stage1_model,
        tokenizer,
        stage2_mod,
        r_mean,
        r_scale,
        zl_mean,
        dev,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    print("[GPU Timing]", json.dumps(timing, indent=2), flush=True)

    res = predict_clinical_with_seed(
        turns,
        lex_bundle,
        lex_pruned,
        stage1_model,
        tokenizer,
        stage2_mod,
        r_mean,
        r_scale,
        zl_mean,
        dev,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    # Export de-identified clinical predictions & NRC evidence (include_text=False!)
    now_iso = datetime.now(timezone.utc).isoformat()
    base_cols = turns[["conversation_id", "turn_id", "turn_index", "speaker_role", "phase"]].copy()
    text_hashes = turns["text"].fillna("").astype(str).map(_hash_text)

    # 1. RigoBERTa [CLS; MeanPool] clinical turn predictions
    rigo_df = base_cols.copy()
    rigo_df["model"] = f"rigoberta_meancls_semeval_seed{s}"
    rigo_df["inference_mode"] = "real_leakfree_xhel_inference"
    rigo_df["text_hash"] = text_hashes
    rigo_df["run_timestamp_utc"] = now_iso
    for j, lab in enumerate(SEMEVAL_LABELS):
        rigo_df[f"score_{lab}"] = res["p_text"][:, j]
    for j, lab in enumerate(SEMEVAL_LABELS):
        rigo_df[f"logit_{lab}"] = res["z_text"][:, j]
    rigo_df["top_emotion"] = [SEMEVAL_LABELS[int(i)] for i in res["p_text"].argmax(axis=1)]
    rigo_pred_path = inf_dir / "clinical_turn_predictions_rigoberta_meancls.csv"
    rigo_df.to_csv(rigo_pred_path, index=False)

    # 2. XHEL clinical turn predictions (with full decomposition & audit cues)
    xhel_df = base_cols.copy()
    xhel_df["model"] = f"xhel_semeval_seed{s}"
    xhel_df["inference_mode"] = "real_leakfree_xhel_inference"
    xhel_df["text_hash"] = text_hashes
    xhel_df["run_timestamp_utc"] = now_iso
    for j, lab in enumerate(SEMEVAL_LABELS):
        xhel_df[f"score_{lab}"] = res["p_final"][:, j]
    for j, lab in enumerate(SEMEVAL_LABELS):
        xhel_df[f"z_text_{lab}"] = res["z_text"][:, j]
        xhel_df[f"z_lex_{lab}"] = res["z_lex"][:, j]
        xhel_df[f"lambda_{lab}"] = res["lam"][:, j]
        xhel_df[f"delta_{lab}"] = res["delta"][:, j]
        xhel_df[f"z_final_{lab}"] = res["z_final"][:, j]
    xhel_df["top_emotion"] = [SEMEVAL_LABELS[int(i)] for i in res["p_final"].argmax(axis=1)]
    xhel_df["lexical_weight_mean"] = res["lam"].mean(axis=1)
    xhel_df["delta_abs_mean"] = np.abs(res["lam"] * res["delta"]).mean(axis=1)
    xhel_df["nrc_top_hits"] = [r["top_hits"] for r in res["audit_rows"]]
    xhel_df["nrc_coverage"] = [r["coverage"] for r in res["audit_rows"]]
    xhel_df["n_valid_tokens"] = [r["n_valid_tokens"] for r in res["audit_rows"]]
    xhel_df["n_hits"] = [r["n_hits"] for r in res["audit_rows"]]
    xhel_df["negation_count"] = [r["negation_count"] for r in res["audit_rows"]]
    xhel_df["negated_nrc_hits"] = [r["negated_nrc_hits"] for r in res["audit_rows"]]
    xhel_pred_path = inf_dir / "clinical_turn_predictions_xhel.csv"
    xhel_df.to_csv(xhel_pred_path, index=False)

    # 3. Pruned NRC + psych audit evidence CSV (no raw text!)
    ev_df = pd.DataFrame(res["audit_rows"])
    ev_df.insert(0, "turn_id", turns["turn_id"].tolist())
    ev_df.insert(0, "conversation_id", turns["conversation_id"].tolist())
    ev_df["text_hash"] = text_hashes
    ev_df.to_csv(inf_dir / "clinical_nrc_evidence.csv", index=False)

    # 4. Run clinical aggregation for both XHEL and RigoBERTa [CLS; MeanPool]
    write_analysis_outputs(xhel_pred_path, out_root / "clinical_analysis_xhel")
    write_analysis_outputs(rigo_pred_path, out_root / "clinical_analysis_rigoberta_meancls")

    derived = compute_clinical_derived_tables(turns, xhel_df, out_root / "clinical_analysis_xhel")
    df_149, df_rescue = extract_audit_examples(turns, res, out_root / "clinical_analysis_xhel")

    # Combine top explanation examples
    top_examples = pd.concat(
        [
            xhel_df[xhel_df["turn_id"] == "30_91874_3__turn_0149"],
            xhel_df.sort_values(["delta_abs_mean", "nrc_coverage"], ascending=False).head(15),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["turn_id"])
    keep_cols = [
        "conversation_id",
        "turn_id",
        "turn_index",
        "speaker_role",
        "phase",
        "model",
        "top_emotion",
        "text_hash",
        "nrc_top_hits",
        "nrc_coverage",
        "negation_count",
        "negated_nrc_hits",
        "lexical_weight_mean",
        "delta_abs_mean",
    ]
    top_examples[keep_cols].to_csv(inf_dir / "clinical_explanation_examples.csv", index=False)

    # Multi-seed clinical check across {13, 21, 34}
    del stage1_model
    torch.cuda.empty_cache()
    seed_role_valences: list[dict[str, Any]] = []
    seed_score_mats: dict[int, np.ndarray] = {s: res["p_final"]}
    for os_seed in SEEDS:
        if os_seed == s:
            rp = derived["role_profile"].set_index("speaker_role")
            seed_role_valences.append(
                {
                    "seed": os_seed,
                    "doctor_valence": float(rp.loc["doctor", "xhel_valence_mean"]),
                    "patient_valence": float(rp.loc["patient", "xhel_valence_mean"]),
                }
            )
            continue
        m_s, tok_s = load_stage1_model(os_seed, out_root, dev)
        mod_s, rm_s, rs_s, zlm_s = load_stage2_head(os_seed, out_root)
        res_s = predict_clinical_with_seed(
            turns, lex_bundle, lex_pruned, m_s, tok_s, mod_s, rm_s, rs_s, zlm_s, dev,
            batch_size=args.batch_size, max_length=args.max_length,
        )
        seed_score_mats[os_seed] = res_s["p_final"]
        tmp_df = base_cols.copy()
        for j, lab in enumerate(SEMEVAL_LABELS):
            tmp_df[f"score_{lab}"] = res_s["p_final"][:, j]
        pos_c = [f"score_{e}" for e in POSITIVE_EMOTIONS]
        neg_c = [f"score_{e}" for e in NEGATIVE_EMOTIONS]
        tmp_df["val"] = tmp_df[pos_c].mean(axis=1) - tmp_df[neg_c].mean(axis=1)
        seed_role_valences.append(
            {
                "seed": os_seed,
                "doctor_valence": float(tmp_df[tmp_df["speaker_role"] == "doctor"]["val"].mean()),
                "patient_valence": float(tmp_df[tmp_df["speaker_role"] == "patient"]["val"].mean()),
            }
        )
        del m_s
        torch.cuda.empty_cache()

    # Pairwise Pearson r of turn-level valence across seeds
    pos_idx = [SEMEVAL_LABELS.index(e) for e in POSITIVE_EMOTIONS]
    neg_idx = [SEMEVAL_LABELS.index(e) for e in NEGATIVE_EMOTIONS]
    val_by_seed = {
        sd: mat[:, pos_idx].mean(axis=1) - mat[:, neg_idx].mean(axis=1)
        for sd, mat in seed_score_mats.items()
    }
    corr_summary = {
        "r_13_21": float(stats.pearsonr(val_by_seed[13], val_by_seed[21])[0]),
        "r_13_34": float(stats.pearsonr(val_by_seed[13], val_by_seed[34])[0]),
        "r_21_34": float(stats.pearsonr(val_by_seed[21], val_by_seed[34])[0]),
        "role_valences": seed_role_valences,
    }
    (out_root / "clinical_analysis_xhel" / "clinical_multiseed_consistency.json").write_text(
        json.dumps(corr_summary, indent=2), encoding="utf-8"
    )
    print("[Multi-seed Clinical Consistency]", json.dumps(corr_summary, indent=2), flush=True)

    repro_cfg = {
        "mode": "real_leakfree_xhel_clinical_inference",
        "turns_path": str(CLINICAL_TURNS_PATH),
        "include_text": False,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "primary_seed": s,
        "artifacts": {
            "lexpro_bundle": {
                "path": str(out_root / "checkpoints" / "lexpro_full_train.joblib"),
                "sha256": sha256_file(out_root / "checkpoints" / "lexpro_full_train.joblib"),
            },
            "stage1_ckpt": {
                "path": str(out_root / "checkpoints" / f"stage1_ctrl_seed{s}" / "best_model.pt"),
                "sha256": sha256_file(out_root / "checkpoints" / f"stage1_ctrl_seed{s}" / "best_model.pt"),
            },
            "stage2_head": {
                "path": str(out_root / "checkpoints" / f"xhel_seed{s}" / "fusion_head.pt"),
                "sha256": sha256_file(out_root / "checkpoints" / f"xhel_seed{s}" / "fusion_head.pt"),
            },
        },
        "created_at_utc": now_iso,
    }
    (inf_dir / "clinical_inference_repro_config.yaml").write_text(
        yaml.safe_dump(repro_cfg, sort_keys=False), encoding="utf-8"
    )

    export_final_source_data(out_root, timing, derived, df_149, df_rescue, turns)
    print("[DONE] Full clinical inference, timing benchmarks, audits, and source_data exports complete!", flush=True)


if __name__ == "__main__":
    main()
