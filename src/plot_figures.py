#!/usr/bin/env python3
"""
Generate 6 publication-quality 300-DPI figures for 2D-HistRF directly from
results/benchmark_results.json using portable pathlib.Path resolution.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "results" / "benchmark_results.json"
IMAGES_DIR = PROJECT_ROOT / "bao_cao" / "images"

# Shared cohesive palette matching main.tex & presentation.tex
C_TEAL = "#0F4C5C"
C_EMERALD = "#0D9488"
C_AMBER = "#D97706"
C_CRIMSON = "#B91C1C"
C_SLATE = "#475569"
C_MUTED = "#94A3B8"
C_LIGHT_TEAL = "#99D5DE"
C_BG = "#FFFFFF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
    "axes.axisbelow": True,
    "figure.facecolor": C_BG,
    "axes.facecolor": C_BG,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _style_ax(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, alpha=0.8)


def plot_fig1_ablation_sklearn(data: dict) -> Path:
    exp1a = data["exp1a_ablation"]
    exp1b = data["exp1b_vs_sklearn"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8))
    plt.subplots_adjust(hspace=0.38, wspace=0.28)

    # Panel (a): Kernel & Subspace Subtraction Training Ablation
    ax = axes[0, 0]
    _style_ax(ax, "y")
    labels_a = ["Naive\nNumba", "Opt Kernel\n(bynode)", "Subspace\nDirect", "Subspace\nSubtract"]
    vals_a = [
        exp1a["naive_numba"]["train_s"],
        exp1a["opt_kernel_blocked_inf"]["train_s"],
        exp1a["subspace_direct"]["train_s"],
        exp1a["subspace_subtraction"]["train_s"],
    ]
    colors_a = [C_SLATE, C_TEAL, C_AMBER, C_EMERALD]
    bars = ax.bar(labels_a, vals_a, color=colors_a, width=0.54, edgecolor="#1E293B", linewidth=0.6)
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.2f}s", ha="center", va="bottom", fontsize=9.3, fontweight="bold")
    ax.annotate(
        f"{exp1a['speedup_opt_train_vs_naive']:.2f}x faster",
        xy=(1, vals_a[1] + 2.5), xytext=(0.45, vals_a[0] * 0.90),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
        fontsize=9.2, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.25", fc="#E6F4F7", ec=C_TEAL, lw=0.8),
    )
    ax.annotate(
        f"{exp1a['speedup_subtraction_vs_direct']:.2f}x faster\n(exact MD5)",
        xy=(3, vals_a[3] + 2.5), xytext=(2.32, vals_a[2] * 0.96),
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=1.3),
        fontsize=8.8, fontweight="bold", color=C_EMERALD,
        bbox=dict(boxstyle="round,pad=0.25", fc="#CCFBF1", ec=C_EMERALD, lw=0.8),
    )
    ax.set_ylim(0, max(vals_a) * 1.24)
    ax.set_ylabel("Training Time (s)", fontsize=10)
    ax.set_title("(a) Kernel Ablation & Histogram Subtraction (Covertype 581k)", fontsize=10.5, fontweight="bold", pad=8)

    # Panel (b): CSR Memory & Cache-Blocked Inference (legend cleanly separated from badge)
    ax = axes[0, 1]
    _style_ax(ax, "y")
    labels_b = ["Naive\nNumba", "CSR\nUnblocked", "CSR Blocked\n(block=512)"]
    pred_vals = [
        exp1a["naive_numba"]["pred_s"],
        exp1a["opt_kernel_unblocked_inf"]["pred_s"],
        exp1a["opt_kernel_blocked_inf"]["pred_s"],
    ]
    mem_vals = [
        exp1a["naive_numba"]["forest_mem_mb"],
        exp1a["opt_kernel_unblocked_inf"]["forest_mem_mb"],
        exp1a["opt_kernel_blocked_inf"]["forest_mem_mb"],
    ]
    x = np.arange(len(labels_b))
    w = 0.35
    b1 = ax.bar(x - w / 2, pred_vals, width=w, color=C_TEAL, label="Inference Time (s)", edgecolor="#1E293B", linewidth=0.6)
    ax.set_ylabel("Inference Time (s)", fontsize=10, color=C_TEAL)
    ax.tick_params(axis="y", labelcolor=C_TEAL)
    ax.set_ylim(0, 3.65)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=9.5)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    b2 = ax2.bar(x + w / 2, mem_vals, width=w, color=C_AMBER, alpha=0.88, label="Forest Size (MB)", edgecolor="#1E293B", linewidth=0.6)
    ax2.set_ylabel("Forest Memory (MB)", fontsize=10, color=C_AMBER)
    ax2.tick_params(axis="y", labelcolor=C_AMBER)
    ax2.set_ylim(0, 118.0)

    for b, v in zip(b1, pred_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_TEAL)
    for b, v in zip(b2, mem_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f} MB", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#B45309")

    ax.annotate(
        f"{exp1a['speedup_blocked_vs_unblocked_csr']:.2f}x pred speedup\n{exp1a['forest_mem_reduction_x']:.1f}x smaller CSR",
        xy=(2 - w / 2, pred_vals[2] + 0.25), xytext=(1.28, 2.05),
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=1.3),
        fontsize=8.8, fontweight="bold", color=C_EMERALD,
        bbox=dict(boxstyle="round,pad=0.28", fc="#CCFBF1", ec=C_EMERALD, lw=0.8),
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, frameon=True)
    ax.set_title("(b) CSR Compaction & Cache-Blocked Inference (Covertype)", fontsize=10.5, fontweight="bold", pad=8)

    # Panel (c): Covertype 581k vs scikit-learn
    ax = axes[1, 0]
    _style_ax(ax, "x")
    cov = exp1b["covtype_581k"]
    cov_items = [
        ("sklearn (n_jobs=1)", cov["sklearn"]["n_jobs_1"]["train_s"], C_MUTED),
        ("sklearn (n_jobs=4)", cov["sklearn"]["n_jobs_4"]["train_s"], C_SLATE),
        ("sklearn (n_jobs=8)", cov["sklearn"]["n_jobs_8"]["train_s"], C_SLATE),
        ("sklearn (n_jobs=16)", cov["sklearn"]["n_jobs_16"]["train_s"], "#334155"),
        ("2D-HistRF RMA 1x1 (B256)", cov["ours"]["rma_1x1_B256"]["t_train_wall_s"], C_LIGHT_TEAL),
        ("2D-HistRF Data 1x8 (B256)", cov["ours"]["data_8x1_B256"]["t_train_wall_s"], C_AMBER),
        ("2D-HistRF Hybrid 4x2 (B256)", cov["ours"]["h2d_4x2_B256"]["t_train_wall_s"], C_EMERALD),
        ("2D-HistRF RMA 8x1 (B256)", cov["ours"]["rma_8x1_B256"]["t_train_wall_s"], C_TEAL),
        ("2D-HistRF RMA 8x1 (B64)", cov["ours"]["rma_8x1_B64"]["t_train_wall_s"], "#082F49"),
    ]
    y_pos = np.arange(len(cov_items))
    ax.barh(y_pos, [x[1] for x in cov_items], color=[x[2] for x in cov_items], height=0.62, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in cov_items], fontsize=8.8)
    ax.invert_yaxis()
    sk8_cov = cov["sklearn"]["n_jobs_8"]["train_s"]
    for idx_i, (lbl, val, _) in enumerate(cov_items):
        suf = f" ({sk8_cov / val:.1f}x vs sk-8)" if lbl.startswith("2D-HistRF") and idx_i >= 6 else ""
        ax.text(val + 1.2, idx_i, f"{val:.2f}s{suf}", va="center", fontsize=8.5, fontweight="bold" if idx_i >= 7 else "normal")
    ax.set_xlim(0, max(x[1] for x in cov_items) * 1.18)
    ax.set_xlabel("Training Wall Time (s) — Lower is Better", fontsize=10)
    ax.set_title("(c) vs scikit-learn: UCI Covertype (581k rows, 64 trees)", fontsize=10.5, fontweight="bold", pad=8)

    # Panel (d): Synthetic 1M vs scikit-learn
    ax = axes[1, 1]
    _style_ax(ax, "x")
    syn = exp1b["synthetic_1M"]
    syn_items = [
        ("sklearn (n_jobs=4)", syn["sklearn"]["n_jobs_4"]["train_s"], C_SLATE),
        ("sklearn (n_jobs=8)", syn["sklearn"]["n_jobs_8"]["train_s"], C_SLATE),
        ("sklearn (n_jobs=16)", syn["sklearn"]["n_jobs_16"]["train_s"], "#334155"),
        ("2D-HistRF RMA 1x1 (B64)", syn["ours"]["rma_1x1_B64"]["t_train_wall_s"], C_LIGHT_TEAL),
        ("2D-HistRF Data 1x8 (B64)", syn["ours"]["data_8x1_B64"]["t_train_wall_s"], C_AMBER),
        ("2D-HistRF Hybrid 4x2 (B64)", syn["ours"]["h2d_4x2_B64"]["t_train_wall_s"], C_EMERALD),
        ("2D-HistRF RMA 8x1 (B64)", syn["ours"]["rma_8x1_B64"]["t_train_wall_s"], C_TEAL),
        ("2D-HistRF RMA 8x1 (B256)", syn["ours"]["rma_8x1_B256"]["t_train_wall_s"], "#082F49"),
    ]
    y_pos_d = np.arange(len(syn_items))
    ax.barh(y_pos_d, [x[1] for x in syn_items], color=[x[2] for x in syn_items], height=0.60, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(y_pos_d)
    ax.set_yticklabels([x[0] for x in syn_items], fontsize=8.8)
    ax.invert_yaxis()
    sk8_syn = syn["sklearn"]["n_jobs_8"]["train_s"]
    for idx_i, (lbl, val, _) in enumerate(syn_items):
        suf = f" ({sk8_syn / val:.1f}x vs sk-8)" if lbl.startswith("2D-HistRF") and idx_i >= 5 else ""
        ax.text(val + 2.0, idx_i, f"{val:.2f}s{suf}", va="center", fontsize=8.5, fontweight="bold" if idx_i >= 6 else "normal")
    ax.set_xlim(0, max(x[1] for x in syn_items) * 1.19)
    ax.set_xlabel("Training Wall Time (s) — Lower is Better", fontsize=10)
    ax.set_title("(d) vs scikit-learn: Synthetic 1M (1M rows, 64 trees)", fontsize=10.5, fontweight="bold", pad=8)

    out = IMAGES_DIR / "fig_ablation_sklearn.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig2_paradigms_strong(data: dict) -> Path:
    exp2 = data["exp2_strong_scaling"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8))
    plt.subplots_adjust(hspace=0.35, wspace=0.22)

    for col_idx, (ds_key, ds_title) in enumerate([
        ("covtype_581k", "UCI Covertype 581k (Sparse Binary + Cont., B=256)"),
        ("synthetic_1M", "Synthetic 1M (Dense Continuous 32-D, B=64)"),
    ]):
        blk = exp2[ds_key]
        ax = axes[0, col_idx]
        _style_ax(ax, "both")
        p_grid = [1, 2, 4, 8, 12, 16]
        ax.plot(p_grid, p_grid, linestyle="--", color=C_MUTED, lw=1.3, label="Ideal Linear (S = P)")
        ax.axvline(8, color=C_CRIMSON, linestyle=":", lw=1.2, alpha=0.8)
        ax.text(8.25, 11.4 if col_idx == 0 else 8.8, "8 Physical Cores\n(HT above 8)", fontsize=8.2, color=C_CRIMSON)

        rma = blk["model_rma"]
        da = blk["data_allreduce"]
        hy = blk["hybrid_2d"]

        ax.plot([r["mpi_ranks"] for r in rma], [r["speedup_train"] for r in rma], "-o", color=C_TEAL, lw=2.2, ms=6.5, label="Model-Parallel (RMA)")
        ax.plot([r["mpi_ranks"] for r in da], [r["speedup_train"] for r in da], "-s", color=C_AMBER, lw=2.2, ms=6.5, label="Data-Parallel (Allreduce)")
        ax.plot([r["mpi_ranks"] for r in hy], [r["speedup_vs_rma1"] for r in hy], "-^", color=C_EMERALD, lw=2.2, ms=7.5, label="2D-Hybrid (2x2, 4x2, 4x4)")

        for r in rma:
            if r["mpi_ranks"] in (4, 8, 12, 16):
                dy = 0.42 if col_idx == 1 else (0.58 if r["mpi_ranks"] == 4 else 0.40)
                ax.text(r["mpi_ranks"], r["speedup_train"] + dy, f"{r['speedup_train']:.2f}x", ha="center", fontsize=8.3, fontweight="bold", color=C_TEAL)
        for r in hy:
            if col_idx == 0 and r["mpi_ranks"] == 4:
                ax.annotate(f"2x2: {r['speedup_vs_rma1']:.2f}x", xy=(4, r["speedup_vs_rma1"]), xytext=(5.1, 2.70),
                            arrowprops=dict(arrowstyle="-", color=C_EMERALD, lw=0.8), fontsize=8.0, fontweight="bold", color=C_EMERALD)
            else:
                ax.text(r["mpi_ranks"], r["speedup_vs_rma1"] + 0.36, f"{r['p_ens']}x{r['p_data']}: {r['speedup_vs_rma1']:.2f}x", ha="center", fontsize=8.0, fontweight="bold", color=C_EMERALD)
        for r in da:
            if r["mpi_ranks"] in (4, 12, 16):
                dy = -0.82 if col_idx == 1 or r["mpi_ranks"] in (4, 16) else 0.38
                ax.text(r["mpi_ranks"], r["speedup_train"] + dy, f"{r['speedup_train']:.2f}x", ha="center", fontsize=8.2, color="#B45309", fontweight="bold")

        ax.set_xticks(p_grid)
        ax.set_ylim(0, 12.8 if col_idx == 0 else 10.2)
        ax.set_xlabel("MPI Ranks (P)", fontsize=10)
        ax.set_ylabel("Training Speedup vs P=1", fontsize=10)
        ax.set_title(f"({'a' if col_idx==0 else 'b'}) Strong Scaling — {ds_title}", fontsize=10.2, fontweight="bold", pad=8)
        ax.legend(loc="upper left", fontsize=8.3, frameon=True)

        # Bottom row: Compute vs MPI.Allreduce Breakdown
        ax_b = axes[1, col_idx]
        _style_ax(ax_b, "y")
        labels_bd = [f"Data\nP={r['mpi_ranks']}" for r in da] + [f"2D\n{r['p_ens']}x{r['p_data']}" for r in hy]
        rows_bd = da + hy
        comp_t = [r["t_train_compute_s"] for r in rows_bd]
        comm_t = [r["t_comm_allreduce_s"] for r in rows_bd]
        xb = np.arange(len(labels_bd))
        ax_b.bar(xb, comp_t, width=0.58, color=C_TEAL, alpha=0.88, label="Local Numba Compute (s)", edgecolor="#1E293B", linewidth=0.5)
        ax_b.bar(xb, comm_t, width=0.58, bottom=comp_t, color=C_CRIMSON, alpha=0.82, label="MPI.Allreduce Comm (s)", edgecolor="#1E293B", linewidth=0.5)
        ax_b.axvline(5.5, color=C_SLATE, linestyle="--", lw=1.0)
        for i_b, (cp, cm, rw) in enumerate(zip(comp_t, comm_t, rows_bd)):
            tot = rw["t_train_wall_s"]
            pct = 100.0 * cm / max(1e-6, tot)
            ax_b.text(i_b, cp + cm + 0.4, f"{tot:.1f}s\n({pct:.0f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels(labels_bd, fontsize=8.3)
        ax_b.set_ylim(0, max(c + m for c, m in zip(comp_t, comm_t)) * 1.32)
        ax_b.set_ylabel("Wall Time (s) [Comm %]", fontsize=10)
        ax_b.set_title(f"({'c' if col_idx==0 else 'd'}) Compute vs Allreduce Comm — {ds_key}", fontsize=10.2, fontweight="bold", pad=8)
        ax_b.legend(loc="upper right", fontsize=8.3, frameon=True)

    out = IMAGES_DIR / "fig_paradigms_strong.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig3_weak_scaling(data: dict) -> Path:
    exp3 = data["exp3_weak_scaling"]
    ens = exp3["ensemble_weak_scaling"]
    dat = exp3["data_weak_scaling"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    plt.subplots_adjust(wspace=0.24)
    p_vals = [r["mpi_ranks"] for r in ens]

    # Left: Weak Scaling Efficiency
    ax = axes[0]
    _style_ax(ax, "both")
    ax.axhline(100.0, linestyle="--", color=C_MUTED, lw=1.3, label="Ideal Weak Scaling (100%)")
    ens_eff = [r["weak_efficiency"] * 100.0 for r in ens]
    dat_eff = [r["weak_efficiency"] * 100.0 for r in dat]
    ax.plot(p_vals, ens_eff, "-o", color=C_TEAL, lw=2.3, ms=7, label="Ensemble Weak (M = 16*P, N = 400k)")
    ax.plot(p_vals, dat_eff, "-s", color=C_AMBER, lw=2.3, ms=7, label="Data Weak (N = 250k*P -> 2M, M = 16)")
    for r in ens:
        e_pct = r["weak_efficiency"] * 100.0
        dy = -11.5 if r["mpi_ranks"] in (1, 2) else 4.2
        ax.text(r["mpi_ranks"], e_pct + dy, f"{e_pct:.1f}%\n({r['t_train_wall_s']:.2f}s)", ha="center", fontsize=8.2, fontweight="bold", color=C_TEAL)
    for r in dat:
        e_pct = r["weak_efficiency"] * 100.0
        dy = 4.5 if r["mpi_ranks"] != 8 else -11.8
        ax.text(r["mpi_ranks"], e_pct + dy, f"{e_pct:.1f}%\n({r['t_train_wall_s']:.2f}s)", ha="center", fontsize=8.2, fontweight="bold", color="#B45309")
    ax.set_xticks(p_vals)
    ax.set_xlim(0.55, 8.55)
    ax.set_ylim(25, 142)
    ax.set_xlabel("MPI Ranks (P)", fontsize=10)
    ax.set_ylabel("Weak Scaling Efficiency (%)", fontsize=10)
    ax.set_title("(a) Weak Scaling Efficiency (Constant Work/Rank)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Right: Gustafson Scaled Speedup
    ax = axes[1]
    _style_ax(ax, "both")
    ax.plot(p_vals, p_vals, linestyle="--", color=C_MUTED, lw=1.3, label="Ideal Gustafson Bound (S = P)")
    ax.plot(p_vals, [r["gustafson_scaled_speedup"] for r in ens], "-o", color=C_TEAL, lw=2.3, ms=7, label="Ensemble Weak (Model RMA)")
    ax.plot(p_vals, [r["gustafson_scaled_speedup"] for r in dat], "-s", color=C_EMERALD, lw=2.3, ms=7, label="Data Weak (Allreduce up to N=2M)")
    for r in ens:
        dy = 0.25 if r["mpi_ranks"] != 2 else -0.45
        ax.text(r["mpi_ranks"], r["gustafson_scaled_speedup"] + dy, f"{r['gustafson_scaled_speedup']:.2f}x", ha="center", fontsize=8.8, fontweight="bold", color=C_TEAL)
    for r in dat:
        dy = 0.28 if r["mpi_ranks"] == 2 else -0.48
        ax.text(r["mpi_ranks"], r["gustafson_scaled_speedup"] + dy, f"{r['gustafson_scaled_speedup']:.2f}x", ha="center", fontsize=8.8, fontweight="bold", color=C_EMERALD)
    ax.set_xticks(p_vals)
    ax.set_xlim(0.55, 8.55)
    ax.set_ylim(0, 8.8)
    ax.set_xlabel("MPI Ranks (P)", fontsize=10)
    ax.set_ylabel("Gustafson Scaled Speedup", fontsize=10)
    ax.set_title("(b) Gustafson Scaled Speedup (up to 2M Samples / 128 Trees)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    out = IMAGES_DIR / "fig_weak_scaling.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig4_2d_hybrid_oversub(data: dict) -> Path:
    exp4 = data["exp4_2d_hybrid_matrix"]
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 7.0), gridspec_kw={"width_ratios": [1.08, 1.05]})
    plt.subplots_adjust(wspace=0.27)

    cat_colors = {
        "baseline": C_MUTED,
        "pure_mpi_model": C_TEAL,
        "pure_mpi_data": C_AMBER,
        "pure_numba": C_EMERALD,
        "hybrid_1d": "#0284C7",
        "hybrid_2d": "#0D9488",
        "oversubscription": C_CRIMSON,
    }
    cat_labels_vi = {
        "baseline": "Baseline (1x1x1)",
        "pure_mpi_model": "Pure MPI Model",
        "pure_mpi_data": "Pure MPI Data",
        "pure_numba": "Pure Numba (SHM)",
        "hybrid_1d": "Hybrid 1D (MPI x T)",
        "hybrid_2d": "Hybrid 2D / 2D+T",
        "oversubscription": "Oversubscribed (>16T)",
    }

    # Left: Bar chart of Speedup across all 19 configs
    ax = axes[0]
    _style_ax(ax, "x")
    y_pos = np.arange(len(exp4))
    colors = [cat_colors[r["category"]] for r in exp4]
    speeds = [r["speedup_train"] for r in exp4]
    ax.barh(y_pos, speeds, color=colors, height=0.68, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["label"] for r in exp4], fontsize=8.3)
    ax.invert_yaxis()
    for i, r in enumerate(exp4):
        ax.text(r["speedup_train"] + 0.12, i, f"{r['speedup_train']:.2f}x ({r['t_train_wall_s']:.2f}s)", va="center", fontsize=7.9, fontweight="bold" if r["speedup_train"] >= 5.3 else "normal")
    ax.set_xlim(0, 7.8)
    ax.set_xlabel("Training Speedup vs 1x1x1 (15.82s) — All MD5=e8c72af16ff4", fontsize=9.8)
    ax.set_title("(a) 2D Grid Matrix: P_ens x P_data x T (Synthetic 1M, 32 trees)", fontsize=10.3, fontweight="bold", pad=8)

    # Right: Pareto Trade-off Speedup vs USS Memory
    ax2 = axes[1]
    _style_ax(ax2, "both")
    seen_cats = set()
    for r in exp4:
        c = r["category"]
        lbl = cat_labels_vi[c] if c not in seen_cats else None
        seen_cats.add(c)
        marker = "X" if c == "oversubscription" else ("D" if c == "hybrid_2d" else ("s" if c == "pure_numba" else "o"))
        ax2.scatter(r["uss_final_total_mb"], r["speedup_train"], s=95, color=cat_colors[c], marker=marker, edgecolor="#0F172A", linewidth=0.8, label=lbl, zorder=4)

    # Carefully chosen absolute coordinates for key Pareto / trade-off labels (zero overlap)
    callout_coords = {
        "1x1x1 (Baseline)": (290, 0.72),
        "1x1x4 (Pure Numba)": (260, 3.85),
        "1x1x8 (Pure Numba)": (120, 4.92),
        "1x1x16 (Pure Numba HT)": (130, 6.42),
        "2x1x4 (Hybrid 1D)": (380, 4.78),
        "4x1x2 (Hybrid 1D)": (460, 6.18),
        "4x1x8 (Oversub 32w)": (780, 5.95),
        "8x1x8 (Oversub 64w)": (970, 6.46),
        "8x1x1 (Pure MPI Model)": (920, 4.85),
        "4x2x2 (Hybrid 2D+T HT)": (950, 3.65),
        "2x2x2 (Hybrid 2D+T)": (770, 2.55),
        "1x8x1 (Pure MPI Data)": (860, 1.35),
    }
    for r in exp4:
        lbl = r["label"]
        if lbl in callout_coords:
            tx, ty = callout_coords[lbl]
            short = lbl.split(" (")[0]
            ax2.annotate(
                f"{short} ({r['speedup_train']:.2f}x, {r['uss_final_total_mb']:.0f}MB)",
                xy=(r["uss_final_total_mb"], r["speedup_train"]),
                xytext=(tx, ty),
                arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.75),
                fontsize=7.5, fontweight="bold", color="#1E293B",
            )

    ax2.set_xlim(90, 1520)
    ax2.set_ylim(0.4, 7.05)
    ax2.set_xlabel("Total USS Memory Footprint (MB) — Lower is Better", fontsize=9.8)
    ax2.set_ylabel("Training Speedup (x) — Higher is Better", fontsize=9.8)
    ax2.set_title("(b) Pareto Frontier: Speedup vs Memory & Oversubscription Trap", fontsize=10.3, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.9, frameon=True, ncol=3)

    out = IMAGES_DIR / "fig_2d_hybrid_oversub.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig5_rma_scheduling(data: dict) -> Path:
    exp5 = data["exp5_rma_scheduling"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    plt.subplots_adjust(wspace=0.24)

    groups = [("uniform", 4), ("uniform", 8), ("heterogeneous", 4), ("heterogeneous", 8)]
    g_labels = ["Uniform\nP = 4", "Uniform\nP = 8", "Heterogeneous\nP = 4", "Heterogeneous\nP = 8"]
    arches = [("model_static", "Static Contiguous", C_SLATE), ("model_mw", "Master-Worker", C_AMBER), ("model_rma", "Lock-Free MPI-3 RMA", C_TEAL)]

    lookup = {(r["depth_profile"], r["mpi_ranks"], r["arch"]): r for r in exp5}
    x = np.arange(len(groups))
    w = 0.27

    # Left: Train Time
    ax = axes[0]
    _style_ax(ax, "y")
    for idx_a, (akey, albl, acol) in enumerate(arches):
        vals = [lookup[(pr, p, akey)]["t_train_wall_s"] for pr, p in groups]
        bars = ax.bar(x + (idx_a - 1) * w, vals, width=w, color=acol, label=albl, edgecolor="#1E293B", linewidth=0.5)
        for idx_g, (b, v) in enumerate(zip(bars, vals)):
            dy = 0.08 if not (idx_g == 1 and akey == "model_mw") else 0.24
            ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if akey == "model_rma" else "normal")
    ax.annotate("RMA: 1.49x vs MW,\n1.31x vs Static", xy=(2 + w, 2.55), xytext=(1.55, 4.45),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
                fontsize=8.3, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="round,pad=0.25", fc="#E6F4F7", ec=C_TEAL, lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels, fontsize=9.5)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("Training Wall Time (s)", fontsize=10)
    ax.set_title("(a) Wall Time: Static vs Master-Worker vs Lock-Free RMA", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Right: Load Imbalance Factor (LIF)
    ax2 = axes[1]
    _style_ax(ax2, "y")
    ax2.axhline(1.0, linestyle="--", color=C_EMERALD, lw=1.3, label="Ideal Balance (LIF = 1.00)")
    for idx_a, (akey, albl, acol) in enumerate(arches):
        vals = [lookup[(pr, p, akey)]["load_imbalance_factor"] for pr, p in groups]
        bars = ax2.bar(x + (idx_a - 1) * w, vals, width=w, color=acol, label=albl, edgecolor="#1E293B", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if v > 1.2 else "normal")
    ax2.annotate("Static LIF = 1.42\n(42.4% idle wait!)", xy=(3 - w, 1.4235), xytext=(1.45, 1.38),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.2),
                 fontsize=8.4, fontweight="bold", color=C_CRIMSON,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEE2E2", ec=C_CRIMSON, lw=0.8))
    ax2.set_xticks(x)
    ax2.set_xticklabels(g_labels, fontsize=9.5)
    ax2.set_ylim(0.85, 1.54)
    ax2.set_ylabel("Load Imbalance Factor (LIF = T_max / T_mean)", fontsize=10)
    ax2.set_title("(b) Worker Load Imbalance Factor Across Depth Profiles", fontsize=10.3, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    out = IMAGES_DIR / "fig_rma_scheduling.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig6_memory_pipeline(data: dict) -> Path:
    exp6 = data["exp6_memory_and_binning"]
    mem_rows = exp6["memory_comparison"]
    bin_rows = exp6["binning_scaling"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    plt.subplots_adjust(wspace=0.24)

    # Left: Memory Comparison
    ax = axes[0]
    _style_ax(ax, "y")
    p_vals = [1, 2, 4, 8]
    mem_lk = {(r["ds_tag"], r["mem_strategy"], r["mpi_ranks"]): r for r in mem_rows}
    x = np.arange(len(p_vals))
    w = 0.25
    strats = [
        ("bcast", "MPI.Bcast (Per-Rank Copy)", C_CRIMSON),
        ("sharded", "Data-Parallel (1/P Shards)", C_AMBER),
        ("shm", "MPI-3 SHM (Allocate_shared)", C_TEAL),
    ]
    for idx_s, (skey, slbl, scol) in enumerate(strats):
        vals = [mem_lk[("synthetic_1M", skey, p)]["uss_dist_total_mb"] for p in p_vals]
        bars = ax.bar(x + (idx_s - 1) * w, vals, width=w, color=scol, label=slbl, edgecolor="#1E293B", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 18, f"{v:.0f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold" if skey == "shm" else "normal")

    b8 = mem_lk[("synthetic_1M", "bcast", 8)]["uss_dist_total_mb"]
    s8 = mem_lk[("synthetic_1M", "shm", 8)]["uss_dist_total_mb"]
    cov_b8 = mem_lk[("covtype_581k", "bcast", 8)]["uss_dist_total_mb"]
    cov_s8 = mem_lk[("covtype_581k", "shm", 8)]["uss_dist_total_mb"]
    ax.annotate(
        f"SHM P=8 saves {b8 - s8:.0f} MB (-{100*(b8-s8)/b8:.1f}%)\n"
        f"(Covertype P=8: {cov_b8:.0f}->{cov_s8:.0f} MB, -{100*(cov_b8-cov_s8)/cov_b8:.1f}%)\n"
        f"Base Python+LLVM floor ~134 MB/proc",
        xy=(3 + w, s8), xytext=(0.05, 960),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
        fontsize=8.0, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", fc="#E6F4F7", ec=C_TEAL, lw=0.8),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"P = {p}" for p in p_vals], fontsize=9.5)
    ax.set_ylim(0, 1540)
    ax.set_ylabel("Total Cluster USS Memory (MB)", fontsize=10)
    ax.set_title("(a) Data Distribution USS Footprint (Synthetic 1M, D=32)", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)

    # Right: Distributed Quantile Binning Scaling
    ax2 = axes[1]
    _style_ax(ax2, "both")
    ax2.plot(p_vals, p_vals, linestyle="--", color=C_MUTED, lw=1.3, label="Ideal Linear (S = P)")
    for ds_tag, lbl, col, mk in [
        ("synthetic_1M", "Synthetic 1M (Alltoallv, B=256)", C_TEAL, "-o"),
        ("covtype_581k", "UCI Covertype 581k (Alltoallv, B=256)", C_EMERALD, "-s"),
    ]:
        dist_rows = sorted(
            [r for r in bin_rows if r["ds_tag"] == ds_tag and r["mode"] == "distributed_alltoallv"],
            key=lambda z: z["mpi_ranks"],
        )
        seq_t = next(r["t_binning_s"] for r in bin_rows if r["ds_tag"] == ds_tag and r["mode"] == "sequential_rank0")
        ps = [r["mpi_ranks"] for r in dist_rows]
        sp = [r["speedup_binning"] for r in dist_rows]
        ax2.plot(ps, sp, mk, color=col, lw=2.3, ms=7, label=f"{lbl} [Seq={seq_t:.2f}s]")
        for r in dist_rows:
            p = r["mpi_ranks"]
            if ds_tag == "synthetic_1M":
                dx, dy = (0.35, 0.25) if p == 1 else (0.0, 0.28)
            else:
                dx, dy = (0.38, -0.58) if p == 1 else (0.28 if p in (2, 4) else 0.0, -0.68)
            ax2.text(p + dx, r["speedup_binning"] + dy, f"{r['speedup_binning']:.2f}x\n({r['t_binning_s']:.3f}s)", ha="center", fontsize=8.0, fontweight="bold", color=col)

    ax2.set_xticks(p_vals)
    ax2.set_xlim(0.55, 8.65)
    ax2.set_ylim(0, 8.8)
    ax2.set_xlabel("MPI Ranks (P_data)", fontsize=10)
    ax2.set_ylabel("Binning Speedup vs Sequential Rank 0", fontsize=10)
    ax2.set_title("(b) Distributed Quantile Binning Scaling (MPI.Alltoallv)", fontsize=10.3, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    out = IMAGES_DIR / "fig_memory_pipeline.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_split_report_figures(data: dict) -> list[Path]:
    """Generate larger, uncrowded split figures for Chapter 4 of the report."""
    generated: list[Path] = []
    exp1a = data["exp1a_ablation"]
    exp1b = data["exp1b_vs_sklearn"]
    exp2 = data["exp2_strong_scaling"]
    exp4 = data["exp4_2d_hybrid_matrix"]

    # --- Exp 1a: Kernel Ablation & CSR Cache-Blocked Inference (1x2) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    plt.subplots_adjust(wspace=0.30)

    ax = axes[0]
    _style_ax(ax, "y")
    labels_a = ["Naive\nNumba", "Opt Kernel\n(bynode)", "Subspace\nDirect", "Subspace\nSubtract"]
    vals_a = [
        exp1a["naive_numba"]["train_s"],
        exp1a["opt_kernel_blocked_inf"]["train_s"],
        exp1a["subspace_direct"]["train_s"],
        exp1a["subspace_subtraction"]["train_s"],
    ]
    colors_a = [C_SLATE, C_TEAL, C_AMBER, C_EMERALD]
    bars = ax.bar(labels_a, vals_a, color=colors_a, width=0.54, edgecolor="#1E293B", linewidth=0.6)
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.2f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate(
        f"{exp1a['speedup_opt_train_vs_naive']:.2f}x faster",
        xy=(1, vals_a[1] + 2.5), xytext=(0.42, vals_a[0] * 0.90),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
        fontsize=9.2, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.25", fc="#E6F4F7", ec=C_TEAL, lw=0.8),
    )
    ax.annotate(
        f"{exp1a['speedup_subtraction_vs_direct']:.2f}x faster\n(exact MD5)",
        xy=(3, vals_a[3] + 2.5), xytext=(2.22, vals_a[2] * 0.96),
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=1.3),
        fontsize=8.8, fontweight="bold", color=C_EMERALD,
        bbox=dict(boxstyle="round,pad=0.25", fc="#CCFBF1", ec=C_EMERALD, lw=0.8),
    )
    ax.set_ylim(0, max(vals_a) * 1.24)
    ax.set_ylabel("Training Time (s)", fontsize=10)
    ax.set_title("(a) Kernel Ablation & Histogram Subtraction", fontsize=10.5, fontweight="bold", pad=8)

    ax = axes[1]
    _style_ax(ax, "y")
    labels_b = ["Naive\nNumba", "CSR\nUnblocked", "CSR Blocked\n(block=512)"]
    pred_vals = [
        exp1a["naive_numba"]["pred_s"],
        exp1a["opt_kernel_unblocked_inf"]["pred_s"],
        exp1a["opt_kernel_blocked_inf"]["pred_s"],
    ]
    mem_vals = [
        exp1a["naive_numba"]["forest_mem_mb"],
        exp1a["opt_kernel_unblocked_inf"]["forest_mem_mb"],
        exp1a["opt_kernel_blocked_inf"]["forest_mem_mb"],
    ]
    x = np.arange(len(labels_b))
    w = 0.35
    b1 = ax.bar(x - w / 2, pred_vals, width=w, color=C_TEAL, label="Inference Time (s)", edgecolor="#1E293B", linewidth=0.6)
    ax.set_ylabel("Inference Time (s)", fontsize=10, color=C_TEAL)
    ax.tick_params(axis="y", labelcolor=C_TEAL)
    ax.set_ylim(0, 3.65)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=9.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    b2 = ax2.bar(x + w / 2, mem_vals, width=w, color=C_AMBER, alpha=0.88, label="Forest Size (MB)", edgecolor="#1E293B", linewidth=0.6)
    ax2.set_ylabel("Forest Memory (MB)", fontsize=10, color=C_AMBER)
    ax2.tick_params(axis="y", labelcolor=C_AMBER)
    ax2.set_ylim(0, 118.0)
    for b, v in zip(b1, pred_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.2f}s", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_TEAL)
    for b, v in zip(b2, mem_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f} MB", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#B45309")
    ax.annotate(
        f"{exp1a['speedup_blocked_vs_unblocked_csr']:.2f}x pred speedup\n{exp1a['forest_mem_reduction_x']:.1f}x smaller CSR",
        xy=(2 - w / 2, pred_vals[2] + 0.25), xytext=(1.15, 2.05),
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=1.3),
        fontsize=8.8, fontweight="bold", color=C_EMERALD,
        bbox=dict(boxstyle="round,pad=0.28", fc="#CCFBF1", ec=C_EMERALD, lw=0.8),
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, frameon=True)
    ax.set_title("(b) CSR Compaction & Cache-Blocked Inference", fontsize=10.5, fontweight="bold", pad=8)

    out = IMAGES_DIR / "fig_exp1a_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    generated.append(out)

    # --- Exp 1b: vs scikit-learn on Covertype & Synthetic 1M (1x2) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    plt.subplots_adjust(wspace=0.42)

    ax = axes[0]
    _style_ax(ax, "x")
    cov = exp1b["covtype_581k"]
    cov_items = [
        ("sklearn (n_jobs=1)", cov["sklearn"]["n_jobs_1"]["train_s"], C_MUTED),
        ("sklearn (n_jobs=4)", cov["sklearn"]["n_jobs_4"]["train_s"], C_SLATE),
        ("sklearn (n_jobs=8)", cov["sklearn"]["n_jobs_8"]["train_s"], C_SLATE),
        ("sklearn (n_jobs=16)", cov["sklearn"]["n_jobs_16"]["train_s"], "#334155"),
        ("RMA 1x1 (B256)", cov["ours"]["rma_1x1_B256"]["t_train_wall_s"], C_LIGHT_TEAL),
        ("Data 1x8 (B256)", cov["ours"]["data_8x1_B256"]["t_train_wall_s"], C_AMBER),
        ("Hybrid 4x2 (B256)", cov["ours"]["h2d_4x2_B256"]["t_train_wall_s"], C_EMERALD),
        ("RMA 8x1 (B256)", cov["ours"]["rma_8x1_B256"]["t_train_wall_s"], C_TEAL),
        ("RMA 8x1 (B64)", cov["ours"]["rma_8x1_B64"]["t_train_wall_s"], "#082F49"),
    ]
    y_pos = np.arange(len(cov_items))
    ax.barh(y_pos, [x[1] for x in cov_items], color=[x[2] for x in cov_items], height=0.62, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in cov_items], fontsize=9.2)
    ax.invert_yaxis()
    sk8_cov = cov["sklearn"]["n_jobs_8"]["train_s"]
    for idx_i, (lbl, val, _) in enumerate(cov_items):
        suf = f" ({sk8_cov / val:.1f}x)" if idx_i >= 6 else ""
        ax.text(val + 1.2, idx_i, f"{val:.2f}s{suf}", va="center", fontsize=8.8, fontweight="bold" if idx_i >= 7 else "normal")
    ax.set_xlim(0, max(x[1] for x in cov_items) * 1.18)
    ax.set_xlabel("Training Wall Time (s) — Lower is Better", fontsize=10)
    ax.set_title("(a) UCI Covertype (581k rows, 64 trees)", fontsize=10.5, fontweight="bold", pad=8)

    ax = axes[1]
    _style_ax(ax, "x")
    syn = exp1b["synthetic_1M"]
    syn_items = [
        ("sklearn (n_jobs=4)", syn["sklearn"]["n_jobs_4"]["train_s"], C_SLATE),
        ("sklearn (n_jobs=8)", syn["sklearn"]["n_jobs_8"]["train_s"], C_SLATE),
        ("sklearn (n_jobs=16)", syn["sklearn"]["n_jobs_16"]["train_s"], "#334155"),
        ("RMA 1x1 (B64)", syn["ours"]["rma_1x1_B64"]["t_train_wall_s"], C_LIGHT_TEAL),
        ("Data 1x8 (B64)", syn["ours"]["data_8x1_B64"]["t_train_wall_s"], C_AMBER),
        ("Hybrid 4x2 (B64)", syn["ours"]["h2d_4x2_B64"]["t_train_wall_s"], C_EMERALD),
        ("RMA 8x1 (B64)", syn["ours"]["rma_8x1_B64"]["t_train_wall_s"], C_TEAL),
        ("RMA 8x1 (B256)", syn["ours"]["rma_8x1_B256"]["t_train_wall_s"], "#082F49"),
    ]
    y_pos_d = np.arange(len(syn_items))
    ax.barh(y_pos_d, [x[1] for x in syn_items], color=[x[2] for x in syn_items], height=0.60, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(y_pos_d)
    ax.set_yticklabels([x[0] for x in syn_items], fontsize=9.2)
    ax.invert_yaxis()
    sk8_syn = syn["sklearn"]["n_jobs_8"]["train_s"]
    for idx_i, (lbl, val, _) in enumerate(syn_items):
        suf = f" ({sk8_syn / val:.1f}x)" if idx_i >= 5 else ""
        ax.text(val + 2.0, idx_i, f"{val:.2f}s{suf}", va="center", fontsize=8.8, fontweight="bold" if idx_i >= 6 else "normal")
    ax.set_xlim(0, max(x[1] for x in syn_items) * 1.19)
    ax.set_xlabel("Training Wall Time (s) — Lower is Better", fontsize=10)
    ax.set_title("(b) Synthetic 1M (1M rows, 64 trees)", fontsize=10.5, fontweight="bold", pad=8)

    out = IMAGES_DIR / "fig_exp1b_sklearn.png"
    fig.savefig(out)
    plt.close(fig)
    generated.append(out)

    # --- Exp 2a: Strong Scaling Speedup (1x2) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    plt.subplots_adjust(wspace=0.22)
    for col_idx, (ds_key, ds_title) in enumerate([
        ("covtype_581k", "UCI Covertype 581k (B=256)"),
        ("synthetic_1M", "Synthetic 1M (Dense 32-D, B=64)"),
    ]):
        blk = exp2[ds_key]
        ax = axes[col_idx]
        _style_ax(ax, "both")
        p_grid = [1, 2, 4, 8, 12, 16]
        ax.plot(p_grid, p_grid, linestyle="--", color=C_MUTED, lw=1.3, label="Ideal Linear (S = P)")
        ax.axvline(8, color=C_CRIMSON, linestyle=":", lw=1.2, alpha=0.8)
        ax.text(8.25, 11.2 if col_idx == 0 else 8.7, "8 Physical Cores\n(HT above 8)", fontsize=8.4, color=C_CRIMSON)
        rma, da, hy = blk["model_rma"], blk["data_allreduce"], blk["hybrid_2d"]
        ax.plot([r["mpi_ranks"] for r in rma], [r["speedup_train"] for r in rma], "-o", color=C_TEAL, lw=2.2, ms=6.5, label="Model-Parallel (RMA)")
        ax.plot([r["mpi_ranks"] for r in da], [r["speedup_train"] for r in da], "-s", color=C_AMBER, lw=2.2, ms=6.5, label="Data-Parallel (Allreduce)")
        ax.plot([r["mpi_ranks"] for r in hy], [r["speedup_vs_rma1"] for r in hy], "-^", color=C_EMERALD, lw=2.2, ms=7.5, label="2D-Hybrid (2x2, 4x2, 4x4)")
        for r in rma:
            if r["mpi_ranks"] in (4, 8, 12, 16):
                dy = 0.42 if col_idx == 1 else (0.58 if r["mpi_ranks"] == 4 else 0.40)
                ax.text(r["mpi_ranks"], r["speedup_train"] + dy, f"{r['speedup_train']:.2f}x", ha="center", fontsize=8.5, fontweight="bold", color=C_TEAL)
        for r in hy:
            if col_idx == 0 and r["mpi_ranks"] == 4:
                ax.annotate(f"2x2: {r['speedup_vs_rma1']:.2f}x", xy=(4, r["speedup_vs_rma1"]), xytext=(5.1, 2.70),
                            arrowprops=dict(arrowstyle="-", color=C_EMERALD, lw=0.8), fontsize=8.2, fontweight="bold", color=C_EMERALD)
            else:
                ax.text(r["mpi_ranks"], r["speedup_vs_rma1"] + 0.36, f"{r['p_ens']}x{r['p_data']}: {r['speedup_vs_rma1']:.2f}x", ha="center", fontsize=8.2, fontweight="bold", color=C_EMERALD)
        for r in da:
            if r["mpi_ranks"] in (4, 12, 16):
                dy = -0.82 if col_idx == 1 or r["mpi_ranks"] in (4, 16) else 0.38
                ax.text(r["mpi_ranks"], r["speedup_train"] + dy, f"{r['speedup_train']:.2f}x", ha="center", fontsize=8.4, color="#B45309", fontweight="bold")
        ax.set_xticks(p_grid)
        ax.set_ylim(0, 12.8 if col_idx == 0 else 10.2)
        ax.set_xlabel("MPI Ranks (P)", fontsize=10)
        ax.set_ylabel("Training Speedup vs P=1", fontsize=10)
        ax.set_title(f"({'a' if col_idx == 0 else 'b'}) {ds_title}", fontsize=10.5, fontweight="bold", pad=8)
        ax.legend(loc="upper left", fontsize=8.3, frameon=True)

    out = IMAGES_DIR / "fig_exp2a_strong_speedup.png"
    fig.savefig(out)
    plt.close(fig)
    generated.append(out)

    # --- Exp 2b: Compute vs Allreduce Comm Breakdown (1x2) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    plt.subplots_adjust(wspace=0.22)
    for col_idx, (ds_key, ds_title) in enumerate([
        ("covtype_581k", "UCI Covertype 581k (B=256)"),
        ("synthetic_1M", "Synthetic 1M (Dense 32-D, B=64)"),
    ]):
        blk = exp2[ds_key]
        da, hy = blk["data_allreduce"], blk["hybrid_2d"]
        ax_b = axes[col_idx]
        _style_ax(ax_b, "y")
        labels_bd = [f"Data\nP={r['mpi_ranks']}" for r in da] + [f"2D\n{r['p_ens']}x{r['p_data']}" for r in hy]
        rows_bd = da + hy
        comp_t = [r["t_train_compute_s"] for r in rows_bd]
        comm_t = [r["t_comm_allreduce_s"] for r in rows_bd]
        xb = np.arange(len(labels_bd))
        ax_b.bar(xb, comp_t, width=0.58, color=C_TEAL, alpha=0.88, label="Local Compute (s)", edgecolor="#1E293B", linewidth=0.5)
        ax_b.bar(xb, comm_t, width=0.58, bottom=comp_t, color=C_CRIMSON, alpha=0.82, label="Allreduce Comm (s)", edgecolor="#1E293B", linewidth=0.5)
        ax_b.axvline(5.5, color=C_SLATE, linestyle="--", lw=1.0)
        for i_b, (cp, cm, rw) in enumerate(zip(comp_t, comm_t, rows_bd)):
            tot = rw["t_train_wall_s"]
            pct = 100.0 * cm / max(1e-6, tot)
            ax_b.text(i_b, cp + cm + 0.4, f"{tot:.1f}s\n({pct:.0f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels(labels_bd, fontsize=8.4)
        ax_b.set_ylim(0, max(c + m for c, m in zip(comp_t, comm_t)) * 1.32)
        ax_b.set_ylabel("Wall Time (s) [Comm %]", fontsize=10)
        ax_b.set_title(f"({'a' if col_idx == 0 else 'b'}) Compute vs Allreduce — {ds_title}", fontsize=10.2, fontweight="bold", pad=8)
        ax_b.legend(loc="upper right", fontsize=8.5, frameon=True)

    out = IMAGES_DIR / "fig_exp2b_comm_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    generated.append(out)

    # --- Exp 3a: 2D Grid Matrix 19-Config Speedup Ranking (1x1) ---
    cat_colors = {
        "baseline": C_MUTED,
        "pure_mpi_model": C_TEAL,
        "pure_mpi_data": C_AMBER,
        "pure_numba": C_EMERALD,
        "hybrid_1d": "#0284C7",
        "hybrid_2d": "#0D9488",
        "oversubscription": C_CRIMSON,
    }
    cat_labels_vi = {
        "baseline": "Baseline (1x1x1)",
        "pure_mpi_model": "Pure MPI Model",
        "pure_mpi_data": "Pure MPI Data",
        "pure_numba": "Pure Numba",
        "hybrid_1d": "Hybrid 1D (MPI x T)",
        "hybrid_2d": "Hybrid 2D / 2D+T",
        "oversubscription": "Oversubscribed (>16T)",
    }

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    _style_ax(ax, "x")
    y_pos = np.arange(len(exp4))
    colors = [cat_colors[r["category"]] for r in exp4]
    speeds = [r["speedup_train"] for r in exp4]
    ax.barh(y_pos, speeds, color=colors, height=0.68, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["label"] for r in exp4], fontsize=9.2)
    ax.invert_yaxis()
    for i, r in enumerate(exp4):
        ax.text(r["speedup_train"] + 0.12, i, f"{r['speedup_train']:.2f}x ({r['t_train_wall_s']:.2f}s)", va="center", fontsize=8.8, fontweight="bold" if r["speedup_train"] >= 5.3 else "normal")
    ax.set_xlim(0, 7.8)
    ax.set_xlabel("Training Speedup vs 1x1x1 (15.82s) — All MD5=e8c72af16ff4", fontsize=10)
    ax.set_title("2D Grid Matrix: P_ens x P_data x T (Synthetic 1M, 32 trees)", fontsize=11, fontweight="bold", pad=10)
    out = IMAGES_DIR / "fig_exp3a_2d_ranking.png"
    fig.savefig(out)
    plt.close(fig)
    generated.append(out)

    # --- Exp 3b: Pareto Frontier Speedup vs USS Memory (1x1) ---
    fig, ax2 = plt.subplots(figsize=(9.2, 5.6))
    _style_ax(ax2, "both")
    seen_cats = set()
    for r in exp4:
        c = r["category"]
        lbl = cat_labels_vi[c] if c not in seen_cats else None
        seen_cats.add(c)
        marker = "X" if c == "oversubscription" else ("D" if c == "hybrid_2d" else ("s" if c == "pure_numba" else "o"))
        ax2.scatter(r["uss_final_total_mb"], r["speedup_train"], s=110, color=cat_colors[c], marker=marker, edgecolor="#0F172A", linewidth=0.8, label=lbl, zorder=4)

    callout_coords = {
        "1x1x1 (Baseline)": (300, 0.72),
        "1x1x4 (Pure Numba)": (260, 3.85),
        "1x1x8 (Pure Numba)": (120, 4.92),
        "1x1x16 (Pure Numba HT)": (130, 6.42),
        "2x1x4 (Hybrid 1D)": (380, 4.78),
        "4x1x2 (Hybrid 1D)": (460, 6.18),
        "4x1x8 (Oversub 32w)": (780, 5.95),
        "8x1x8 (Oversub 64w)": (970, 6.46),
        "8x1x1 (Pure MPI Model)": (920, 4.85),
        "4x2x2 (Hybrid 2D+T HT)": (950, 3.65),
        "2x2x2 (Hybrid 2D+T)": (770, 2.55),
        "1x8x1 (Pure MPI Data)": (860, 1.35),
    }
    for r in exp4:
        lbl = r["label"]
        if lbl in callout_coords:
            tx, ty = callout_coords[lbl]
            short = lbl.split(" (")[0]
            ax2.annotate(
                f"{short} ({r['speedup_train']:.2f}x, {r['uss_final_total_mb']:.0f}MB)",
                xy=(r["uss_final_total_mb"], r["speedup_train"]),
                xytext=(tx, ty),
                arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.85),
                fontsize=8.6, fontweight="bold", color="#1E293B",
            )

    ax2.set_xlim(90, 1520)
    ax2.set_ylim(0.4, 7.05)
    ax2.set_xlabel("Total USS Memory Footprint (MB) — Lower is Better", fontsize=10)
    ax2.set_ylabel("Training Speedup (x) — Higher is Better", fontsize=10)
    ax2.set_title("Pareto Frontier: Speedup vs Memory & Oversubscription Trap", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.8, frameon=True, ncol=4)
    out = IMAGES_DIR / "fig_exp3b_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    generated.append(out)

    return generated


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    outputs = [
        plot_fig1_ablation_sklearn(data),
        plot_fig2_paradigms_strong(data),
        plot_fig3_weak_scaling(data),
        plot_fig4_2d_hybrid_oversub(data),
        plot_fig5_rma_scheduling(data),
        plot_fig6_memory_pipeline(data),
        *plot_split_report_figures(data),
    ]
    for p in outputs:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
