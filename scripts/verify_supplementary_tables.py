# -*- coding: utf-8 -*-
"""Offline integrity and consistency verification for XHEL supplementary source data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


REQUIRED_CSVS = [
    "clinical_corpus_summary.csv",
    "clinical_phase_role_summary.csv",
    "clinical_role_summary.csv",
    "semeval_3seed_aggregate.csv",
    "semeval_3seed_per_seed_metrics.csv",
    "semeval_paired_tests.csv",
    "semeval_per_label_delta_all.csv",
    "xhel_audit_boundary_rescue_top25.csv",
    "xhel_audit_turn_30_149.csv",
    "xhel_clinical_conversation_role_valence.csv",
    "xhel_clinical_phase_boundaries.csv",
    "xhel_clinical_role_phase_valence.csv",
    "xhel_clinical_role_profile.csv",
    "xhel_clinical_valence_trajectory_by_role.csv",
    "xhel_decision_rule_deltas.csv",
    "xhel_flip_analysis.csv",
    "xhel_gpu_timing_benchmark.csv",
    "xhel_gpu_timing_raw.csv",
    "xhel_per_label_delta.csv",
    "xhel_per_label_delta_fixed05.csv",
    "xhel_per_label_f1.csv",
    "xhel_vs_rigoberta_metrics.csv",
]


def check_source_data(data_dir: Path) -> None:
    missing = [name for name in REQUIRED_CSVS if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required source_data CSVs: {missing}")

    # 1. Verify 3-seed aggregation and paired t-tests directly from per-seed metrics
    per_seed = pd.read_csv(data_dir / "semeval_3seed_per_seed_metrics.csv")
    agg = pd.read_csv(data_dir / "semeval_3seed_aggregate.csv").set_index("model_id")
    paired = pd.read_csv(data_dir / "semeval_paired_tests.csv")

    xhel_rows = per_seed[per_seed["model_id"] == "xhel"].sort_values("seed")
    rigo_mc_rows = per_seed[per_seed["model_id"] == "rigoberta_meancls"].sort_values("seed")
    assert list(xhel_rows["seed"]) == [13, 21, 34]
    assert list(rigo_mc_rows["seed"]) == [13, 21, 34]

    for metric in ["fixM", "fixMic", "fixSub", "ece", "tunM", "tunMic", "tunSub"]:
        diff = xhel_rows[metric].to_numpy() - rigo_mc_rows[metric].to_numpy()
        t_val, p_val = stats.ttest_rel(xhel_rows[metric], rigo_mc_rows[metric])
        row = paired[
            (paired["comparison"] == "xhel_vs_rigoberta_meancls")
            & (paired["metric"] == metric)
        ].iloc[0]
        assert np.isclose(diff.mean(), row["delta_abs_mean"], atol=1e-10)
        assert np.isclose(t_val, row["t_stat"], atol=1e-8)
        assert np.isclose(p_val, row["p_value"], atol=1e-8)

    # Check aggregate ddof=1 consistency
    assert np.isclose(xhel_rows["fixM"].mean(), agg.loc["xhel", "fixM_mean"], atol=1e-10)
    assert np.isclose(xhel_rows["fixM"].std(ddof=1), agg.loc["xhel", "fixM_std_ddof1"], atol=1e-10)

    # 2. Verify clinical corpus partition sums
    corpus = pd.read_csv(data_dir / "clinical_corpus_summary.csv").set_index("metric")["value"]
    total_turns = int(corpus["interventions"])
    assert int(corpus["conversations"]) == 42
    assert total_turns == 5319
    assert (
        int(corpus["doctor_interventions"])
        + int(corpus["patient_interventions"])
        + int(corpus["companion_interventions"])
        == total_turns
    )
    assert (
        int(corpus["phase_1_interventions"])
        + int(corpus["phase_2_interventions"])
        + int(corpus["phase_3_interventions"])
        + int(corpus["phase_4_interventions"])
        == total_turns
    )

    # 3. Verify privacy hygiene (no raw text columns leaked into source data)
    forbidden_cols = {"text", "raw_text", "transcript", "utterance"}
    for name in REQUIRED_CSVS:
        df = pd.read_csv(data_dir / name, nrows=5)
        overlap = forbidden_cols.intersection({c.lower() for c in df.columns})
        if overlap:
            raise ValueError(f"Privacy check failed in {name}: forbidden columns {overlap}")

    # 4. Verify GPU benchmark ratios and Table 3 alignment
    gpu_raw = pd.read_csv(data_dir / "xhel_gpu_timing_raw.csv").iloc[0]
    assert int(gpu_raw["n_interventions"]) == 5319
    assert np.isclose(
        gpu_raw["lime_total_s"] / gpu_raw["t_xhel_total_e2e_s"],
        gpu_raw["speedup_vs_lime_wallclock"],
        atol=1e-6,
    )
    assert np.isclose(
        gpu_raw["shap_total_s"] / gpu_raw["t_xhel_total_e2e_s"],
        gpu_raw["speedup_vs_shap_wallclock"],
        atol=1e-6,
    )

    bench = pd.read_csv(data_dir / "xhel_gpu_timing_benchmark.csv").set_index("method")
    summary_20 = json.loads((data_dir / "semeval_20seeds_summary.json").read_text(encoding="utf-8"))
    perturb = summary_20["perturbation_benchmark"]
    per_int_k500 = perturb["measured_total_s"] / perturb["n_clinical_interventions_benchmarked"]
    for method, passes in (("LIME", 500), ("KernelSHAP", 1000)):
        scale = passes / perturb["k_perturbations"]
        row = bench.loc[method]
        assert int(row["forward_passes_per_intervention"]) == passes
        assert int(row["total_forward_passes"]) == 5319 * passes
        assert np.isclose(row["xai_overhead_s_per_intervention"], per_int_k500 * scale, atol=1e-10)
        assert np.isclose(row["total_corpus_time_s"], row["xai_overhead_s_per_intervention"] * 5319, atol=1e-8)
        assert np.isclose(row["total_corpus_time_hours"], row["total_corpus_time_s"] / 3600.0, atol=1e-10)
        assert np.isclose(row["speedup_vs_xhel"], row["total_corpus_time_s"] / gpu_raw["t_xhel_total_e2e_s"], atol=1e-6)
    assert np.isclose(round(float(bench.loc["LIME", "total_corpus_time_hours"]), 2), perturb["projected_5319_lime_k500_hours"])
    assert np.isclose(round(float(bench.loc["KernelSHAP", "total_corpus_time_hours"]), 2), perturb["projected_5319_kernelshap_k1000_hours"])
    xhel_row = bench.loc["XHEL"]
    assert int(xhel_row["forward_passes_per_intervention"]) == 1
    assert int(xhel_row["total_forward_passes"]) == 5319
    assert np.isclose(xhel_row["total_corpus_time_s"], gpu_raw["t_xhel_total_e2e_s"], atol=1e-10)
    assert np.isclose(xhel_row["xai_overhead_s_per_intervention"], gpu_raw["xhel_overhead_ms_per_intervention"] / 1000.0, atol=1e-10)
    assert np.isclose(xhel_row["total_corpus_time_hours"], xhel_row["total_corpus_time_s"] / 3600.0, atol=1e-10)
    assert np.isclose(xhel_row["speedup_vs_xhel"], 1.0, atol=1e-10)

    print(f"Verified {len(REQUIRED_CSVS)} source_data CSVs successfully in {data_dir}")
    print(f"  XHEL Fixed-0.5 Macro-F1 = {agg.loc['xhel', 'fixM_mean']:.4f} +/- {agg.loc['xhel', 'fixM_std_ddof1']:.4f}")
    print(f"  XHEL Tuned     Macro-F1 = {agg.loc['xhel', 'tunM_mean']:.4f} +/- {agg.loc['xhel', 'tunM_std_ddof1']:.4f}")
    print(f"  Clinical corpus         = {int(corpus['conversations'])} conversations, {total_turns} interventions")


def check_20_seed_results(data_dir: Path) -> None:
    runs = pd.read_csv(data_dir / "semeval_20seeds_per_seed.csv", float_precision="round_trip").set_index("seed")
    paired = pd.read_csv(data_dir / "semeval_20seeds_paired_summary.csv").set_index("metric")
    labels = pd.read_csv(data_dir / "semeval_20seeds_per_label_per_seed.csv")
    holm = pd.read_csv(data_dir / "semeval_20seeds_per_label_holm.csv")
    assert len(runs) == 20 and runs.index.is_unique
    assert set(paired.index) == {"fixM", "fixMic", "fixSub", "ece", "tunM", "tunMic", "tunSub"}
    assert set(labels["regime"]) == set(holm["regime"]) == {"fix", "tun"}
    assert len(labels) == 20 * 11 * 2

    for metric, reported in paired.iterrows():
        baseline = runs[f"s1_{metric}"].to_numpy()
        hybrid = runs[f"xh_{metric}"].to_numpy()
        delta = hybrid - baseline
        indices = np.random.default_rng(13).integers(0, len(delta), size=(10000, len(delta)))
        ci = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
        t, p_t = stats.ttest_rel(hybrid, baseline)
        w, p_w = stats.wilcoxon(hybrid, baseline)
        calculated = {
            "n_seeds": len(delta), "s1_median": np.median(baseline), "xh_median": np.median(hybrid),
            "s1_min": baseline.min(), "s1_max": baseline.max(),
            "xh_min": hybrid.min(), "xh_max": hybrid.max(),
            "delta_mean": delta.mean(), "ci95_lo": ci[0], "ci95_hi": ci[1],
            "t_stat_df19": t, "p_ttest": p_t, "w_stat": w, "p_wilcoxon": p_w,
        }
        np.testing.assert_allclose(reported[list(calculated)], list(calculated.values()), atol=1e-12,
                                   err_msg=f"Paired summary: {metric}")

    for regime, summary in holm.groupby("regime"):
        assert len(summary) == 11 and summary["label"].is_unique
        p_values = []
        for row in summary.itertuples(index=False):
            group = labels.loc[
                (labels["regime"] == regime) & (labels["label"] == row.label)
            ].set_index("seed")
            assert group.index.is_unique and set(group.index) == set(runs.index)
            delta = group["xh_f1"] - group["s1_f1"]
            t, p = stats.ttest_rel(group["xh_f1"], group["s1_f1"])
            np.testing.assert_allclose(
                [row.s1_mean, row.xh_mean, row.delta_mean, row.delta_min, row.delta_max,
                 row.t_stat, row.p_raw],
                [group["s1_f1"].mean(), group["xh_f1"].mean(), delta.mean(), delta.min(),
                 delta.max(), t, p], atol=1e-12, err_msg=f"{regime}/{row.label}",
            )
            p_values.append(p)
        order = np.argsort(p_values)
        adjusted = np.empty(len(order))
        adjusted[order] = np.minimum(
            1, np.maximum.accumulate(np.asarray(p_values)[order] * np.arange(len(order), 0, -1))
        )
        np.testing.assert_allclose(summary["p_holm"], adjusted, atol=1e-12, err_msg=regime)
    print("Verified 20 seeds, seven paired metrics, and both 11-label Holm families.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = Path(__file__).resolve().parents[1] / "source_data"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    args = parser.parse_args()
    check_source_data(args.data_dir)
    check_20_seed_results(args.data_dir)


if __name__ == "__main__":
    main()
