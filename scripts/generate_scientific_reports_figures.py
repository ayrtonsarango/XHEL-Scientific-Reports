# -*- coding: utf-8 -*-
"""Generate publication-ready figures for the XHEL Scientific Reports manuscript.

Generates clean vector PDFs and 300 DPI PNGs directly from verified source CSVs:
- Fig 2 (xhel_per_label_delta_f1): Two-panel per-label F1 delta (a: Fixed 0.5, b: Validation-tuned)
- Fig 3 (xhel_clinical_role_profile): Affective profile by speaker role (Doctor vs Patient)
- Fig 4 (xhel_clinical_valence_trajectory_by_role): Continuous emotional valence trajectories (P1-P4)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def generate_fig2_per_label_delta(
    source: Path,
    out_dir: Path,
) -> None:
    """Figure 2: mean paired F1 differences and Holm-adjusted significance."""
    data = pd.read_csv(source)
    deltas = data.pivot(index="label", columns="regime", values="delta_mean")
    adjusted_p = data.pivot(index="label", columns="regime", values="p_holm")
    order = deltas.mean(axis=1).sort_values().index
    merged = deltas.loc[order].reset_index()

    labels = [lbl.capitalize() for lbl in merged["label"]]
    y = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.7), sharey=True)
    panels = [
        (axes[0], "a  Fixed threshold (0.5)", merged["fix"].to_numpy()),
        (axes[1], "b  Validation-tuned thresholds", merged["tun"].to_numpy()),
    ]

    xlim_min, xlim_max = -0.0115, 0.0495

    for regime, (ax, title, deltas) in zip(("fix", "tun"), panels):
        colors = ["#2F5D7C" if d >= 0 else "#C44536" for d in deltas]
        ax.barh(y, deltas, height=0.62, color=colors, alpha=0.88, edgecolor="none")
        ax.axvline(0.0, color="#222222", lw=0.9, ls="-")
        ax.set_xlim(xlim_min, xlim_max)
        ax.set_xticks([-0.01, 0.00, 0.01, 0.02, 0.03, 0.04])
        ax.set_xticklabels(["-0.01", "0.00", "+0.01", "+0.02", "+0.03", "+0.04"])
        ax.grid(axis="x", color="#EAEAEA", lw=0.7, ls="--", alpha=0.85)
        ax.set_title(title, loc="left", fontsize=9.8, fontweight="bold", pad=16)

        for yi, d, p_value in zip(y, deltas, adjusted_p.loc[order, regime]):
            mark = "*" if p_value < 0.05 else ""
            txt = f"{d:+.4f}{mark}"
            if d >= 0:
                ax.text(
                    d + 0.0005, yi, txt,
                    va="center", ha="left", fontsize=8.0,
                    color="#1B3B4B", fontweight="medium",
                )
            else:
                ax.text(
                    d - 0.0005, yi, txt,
                    va="center", ha="right", fontsize=8.0,
                    color="#8B261D", fontweight="medium",
                )

        # Align directional cue cleanly over x = 0 without colliding with spine
        ax.text(
            -0.0006, 1.015, "← RigoBERTa",
            transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", fontsize=7.8, color="#555555", style="italic",
        )
        ax.text(
            0.0006, 1.015, "XHEL →",
            transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=7.8, color="#555555", style="italic",
        )

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[1].tick_params(axis="y", left=False)

    fig.supxlabel(
        "F1 score difference: F1(XHEL) − F1(RigoBERTa [CLS; MeanPool])",
        fontsize=9.5, y=0.01,
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])

    pdf_path = out_dir / "xhel_per_label_delta_f1.pdf"
    png_path = out_dir / "xhel_per_label_delta_f1.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Generated Fig 2: {pdf_path} and {png_path}")


def generate_fig3_role_profile(source_profile: Path, out_dir: Path) -> None:
    """Figure 3: Affective profile by speaker role (Doctor vs Patient) - Dumbbell chart."""
    df = pd.read_csv(source_profile).set_index("speaker_role")

    emotions = [
        ("joy", "Joy"),
        ("love", "Love"),
        ("optimism", "Optimism"),
        ("trust", "Trust"),
        ("anticipation", "Anticipation"),
        ("anger", "Anger"),
        ("disgust", "Disgust"),
        ("fear", "Fear"),
        ("pessimism", "Pessimism"),
        ("sadness", "Sadness"),
    ]

    emot_keys = [e[0] for e in emotions][::-1]
    emot_labels = [e[1] for e in emotions][::-1]

    doc_vals = [float(df.loc["doctor", f"signed_{k}_mean"]) for k in emot_keys]
    pat_vals = [float(df.loc["patient", f"signed_{k}_mean"]) for k in emot_keys]
    n_doc = int(df.loc["doctor", "n_turns"])
    n_pat = int(df.loc["patient", "n_turns"])

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    y = np.arange(len(emot_labels))

    ax.axvline(0.0, color="#333333", lw=0.9, ls="-", alpha=0.7)
    ax.axhline(4.5, color="#BBBBBB", lw=0.8, ls=":")
    ax.text(-0.205, 4.70, "Positive emotions ↑", fontsize=8.0, color="#2E7D32", fontweight="bold", ha="left")
    ax.text(-0.205, 4.30, "Negative emotions ↓", fontsize=8.0, color="#C44536", fontweight="bold", ha="left")

    for yi, d_val, p_val in zip(y, doc_vals, pat_vals):
        ax.plot([d_val, p_val], [yi, yi], color="#A0AAB2", lw=2.0, zorder=2)

    ax.scatter(
        doc_vals, y, color="#2F5D7C", s=75, zorder=3,
        label=f"Doctor (n = {n_doc:,} interventions)", edgecolor="#1B3B4B", lw=1.0,
    )
    ax.scatter(
        pat_vals, y, color="#D97A2B", s=75, zorder=3, marker="s",
        label=f"Patient (n = {n_pat:,} interventions)", edgecolor="#9C4F13", lw=1.0,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(emot_labels)
    ax.set_xlabel("Mean signed emotion score")
    ax.set_xlim(-0.22, 0.46)
    ax.grid(axis="x", color="#EAEAEA", lw=0.7, ls="--", alpha=0.8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right", framealpha=0.95)

    fig.tight_layout()
    pdf_path = out_dir / "xhel_clinical_role_profile.pdf"
    png_path = out_dir / "xhel_clinical_role_profile.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Generated Fig 3: {pdf_path} and {png_path}")


def generate_fig4_valence_trajectory(
    source_traj: Path,
    source_bounds: Path,
    source_profile: Path,
    out_dir: Path,
) -> None:
    """Figure 4: Continuous valence trajectory across consultation progression (P1-P4)."""
    df = pd.read_csv(source_traj)
    bounds_df = pd.read_csv(source_bounds).set_index("transition")
    prof_df = pd.read_csv(source_profile).set_index("speaker_role")

    n_doc = int(prof_df.loc["doctor", "n_turns"])
    n_pat = int(prof_df.loc["patient", "n_turns"])

    p1_end = float(bounds_df.loc["P1->P2", "mean_pct"])
    p2_end = float(bounds_df.loc["P2->P3", "mean_pct"])
    p3_end = float(bounds_df.loc["P3->P4", "mean_pct"])

    fig, ax = plt.subplots(figsize=(8.6, 4.7))

    role_colors = {"doctor": "#2F5D7C", "patient": "#D97A2B"}
    role_labels = {
        "doctor": f"Doctor (n = {n_doc:,} interventions)",
        "patient": f"Patient (n = {n_pat:,} interventions)",
    }

    phases = [
        (0.0, p1_end, "Phase 1", "Initial state", "#F8F9FA"),
        (p1_end, p2_end, "Phase 2", "Medical history", "#FFFFFF"),
        (p2_end, p3_end, "Phase 3", "Treatment & lifestyle alternatives", "#F8F9FA"),
        (p3_end, 100.0, "Phase 4", "Final state", "#FFFFFF"),
    ]

    for x_start, x_end, title, desc, bg_color in phases:
        ax.axvspan(x_start, x_end, color=bg_color, alpha=0.9, zorder=1)
        if x_start > 0:
            ax.axvline(x_start, color="#888888", lw=0.9, ls="--", zorder=2)

    for role in ["doctor", "patient"]:
        sub = df[df["speaker_role"] == role].sort_values("progress")
        x = sub["progress"].to_numpy()
        color = role_colors[role]
        ax.plot(x, sub["xhel_mean"], color=color, lw=2.2, label=role_labels[role], zorder=4)
        ax.plot(x, sub["encoder_mean"], color=color, lw=1.3, ls="--", zorder=4)
        ax.fill_between(x, sub["ci_low"], sub["ci_high"],
                        color=color, alpha=0.18, zorder=3, linewidth=0)

    for x_start, x_end, title, desc, _ in phases:
        x_center = 0.5 * (x_start + x_end)
        ax.text(
            x_center, 0.183, title,
            ha="center", va="center", fontsize=8.5, color="#1A202C", fontweight="bold", zorder=5,
        )
        sub_font = 7.0 if title == "Phase 1" else 7.5
        ax.text(
            x_center, 0.171, desc,
            ha="center", va="center", fontsize=sub_font, color="#4A5568", style="italic", zorder=5,
        )

    ax.axhline(0.0, color="#333333", lw=0.9, ls="-", alpha=0.65, zorder=2)
    ax.text(
        87.2, -0.023, "Neutral emotional valence (y = 0)",
        ha="right", va="top", fontsize=7.8, color="#555555", style="italic", zorder=5,
    )

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-0.055, 0.195)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_xlabel("Normalized consultation progress (%)")
    ax.set_ylabel("Inferred valence")
    ax.grid(axis="y", color="#E5E5E5", lw=0.7, ls="--", alpha=0.8, zorder=2)

    # Place legend cleanly above plot box so Phase 2 negative dip and bands remain completely unobstructed
    ax.legend(
        frameon=True, facecolor="white", edgecolor="#DDDDDD",
        loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, framealpha=0.95,
    )

    fig.tight_layout()
    pdf_path = out_dir / "xhel_clinical_valence_trajectory_by_role.pdf"
    png_path = out_dir / "xhel_clinical_valence_trajectory_by_role.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Generated Fig 4: {pdf_path} and {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_root = Path(__file__).resolve().parents[1]
    if (bundle_root / "source_data").is_dir():
        default_data = bundle_root / "source_data"
        default_out = bundle_root / "figures"
    else:
        manuscript = bundle_root.parent / "08_manuscrito_scientific_reports_final"
        default_data = manuscript / "tables" / "source_data"
        default_out = manuscript / "figures"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    args = parser.parse_args()

    setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    generate_fig2_per_label_delta(
        args.data_dir / "semeval_20seeds_per_label_holm.csv",
        args.out_dir,
    )
    generate_fig3_role_profile(
        args.data_dir / "xhel_clinical_role_profile.csv",
        args.out_dir,
    )
    generate_fig4_valence_trajectory(
        args.data_dir / "xhel_clinical_trajectory_bootstrap.csv",
        args.data_dir / "xhel_clinical_phase_boundaries.csv",
        args.data_dir / "xhel_clinical_role_profile.csv",
        args.out_dir,
    )


if __name__ == "__main__":
    main()
