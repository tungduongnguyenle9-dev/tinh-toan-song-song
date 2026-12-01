"""
Generate publication-quality, high-DPI figures from results/benchmark_results.json
directly into bao_cao/images/ for inclusion in the LaTeX report.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = r"D:\Tính toán song song"
RESULTS_PATH = os.path.join(PROJECT_DIR, "results", "benchmark_results.json")
IMG_DIR = os.path.join(PROJECT_DIR, "bao_cao", "images")

# Clean academic typography & palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})


def plot_strong_scaling(data):
    strong = data["exp2_strong_scaling"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    series = [
        ("synthetic_100k", "Synthetic 100k (20D, 5C)", "#1f77b4", "o"),
        ("synthetic_200k", "Synthetic 200k (20D, 5C)", "#2ca02c", "s"),
        ("synthetic_400k", "Synthetic 400k (20D, 5C)", "#ff7f0e", "^"),
        ("synthetic_800k", "Synthetic 800k (20D, 5C)", "#d62728", "D"),
        ("covtype_581k", "UCI Covertype 581k (54D, 7C)", "#9467bd", "P"),
    ]

    ranks = [r["mpi_ranks"] for r in strong["synthetic_400k"]]
    ax1.plot(ranks, ranks, "k--", linewidth=1.3, alpha=0.65, label="Lý tưởng (Linear S=P)")
    ax1.axvline(4, color="#555555", linestyle=":", linewidth=1.3, label="Giới hạn 4 nhân vật lý")
    ax2.axhline(100, color="k", linestyle="--", linewidth=1.2, alpha=0.6, label="Hiệu suất lý tưởng (100%)")
    ax2.axvline(4, color="#555555", linestyle=":", linewidth=1.3, label="Giới hạn 4 nhân vật lý")

    for key, lbl, color, mk in series:
        rows = strong[key]
        ps = [r["mpi_ranks"] for r in rows]
        sp = [r["speedup_train"] for r in rows]
        ef = [r["efficiency_train"] * 100.0 for r in rows]
        ax1.plot(ps, sp, marker=mk, color=color, linewidth=2.0, markersize=6, label=lbl)
        ax2.plot(ps, ef, marker=mk, color=color, linewidth=2.0, markersize=6, label=lbl)

    ax1.set_title("(a) Tăng tốc Strong Scaling — S(P) = T1 / TP")
    ax1.set_xlabel("Số tiến trình MPI (P)")
    ax1.set_ylabel("Tốc độ tăng tốc S(P)")
    ax1.set_xticks(ranks)
    ax1.set_ylim(0.5, 8.3)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    ax2.set_title("(b) Hiệu suất song song — E(P) = S(P) / P")
    ax2.set_xlabel("Số tiến trình MPI (P)")
    ax2.set_ylabel("Hiệu suất (%)")
    ax2.set_xticks(ranks)
    ax2.set_ylim(10, 120)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "fig_strong_scaling.png"))
    plt.close(fig)


def plot_weak_scaling(data):
    weak = data["exp3_weak_scaling"]
    tw = weak["tree_weak_scaling"]
    dw = weak["data_weak_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: Tree Weak Scaling (N=200k, trees=16*P)
    ps_t = [r["mpi_ranks"] for r in tw]
    times_t = [r["t_train_wall_s"] for r in tw]
    eff_t = [r["weak_efficiency"] * 100.0 for r in tw]
    x_pos = np.arange(len(ps_t))

    bars1 = ax1.bar(x_pos, times_t, width=0.52, color="#2b6cb0", alpha=0.88, edgecolor="black", linewidth=0.7)
    ax1.axhline(times_t[0], color="#e53e3e", linestyle="--", linewidth=1.3, label=f"Lý tưởng T1 = {times_t[0]:.2f}s")
    for b, t, e in zip(bars1, times_t, eff_t):
        ax1.text(b.get_x() + b.get_width() / 2, t + max(times_t) * 0.03,
                 f"{t:.2f}s\n({e:.0f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"P={p}\n({16*p} cây)" for p in ps_t])
    ax1.set_ylabel("Thời gian huấn luyện (giây)")
    ax1.set_title("(a) Weak Scaling theo số cây (N=200k, 16 cây/rank)")
    ax1.set_ylim(0, max(times_t) * 1.28)
    ax1.legend(loc="upper left")

    # Panel B: Data Weak Scaling (trees=32, N=100k*P)
    ps_d = [r["mpi_ranks"] for r in dw]
    times_d = [r["t_train_wall_s"] for r in dw]
    eff_d = [r["weak_efficiency"] * 100.0 for r in dw]

    bars2 = ax2.bar(x_pos, times_d, width=0.52, color="#2f855a", alpha=0.88, edgecolor="black", linewidth=0.7)
    ax2.axhline(times_d[0], color="#e53e3e", linestyle="--", linewidth=1.3, label=f"Lý tưởng T1 = {times_d[0]:.2f}s")
    for b, t, e in zip(bars2, times_d, eff_d):
        ax2.text(b.get_x() + b.get_width() / 2, t + max(times_d) * 0.03,
                 f"{t:.2f}s\n({e:.0f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P={p}\n(N={100*p}k)" for p in ps_d])
    ax2.set_ylabel("Thời gian huấn luyện (giây)")
    ax2.set_title("(b) Weak Scaling theo dữ liệu (32 cây, 100k mẫu/rank)")
    ax2.set_ylim(0, max(times_d) * 1.28)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "fig_weak_scaling.png"))
    plt.close(fig)


def plot_hybrid_oversub(data):
    rows = data["exp4_hybrid_and_oversubscription"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    color_map = {
        "baseline": "#718096",
        "pure_mpi": "#2b6cb0",
        "pure_numba": "#38a169",
        "hybrid_coarse": "#d69e2e",
        "hybrid_fine": "#805ad5",
        "oversubscription": "#e53e3e",
    }
    label_vi = {
        "baseline": "Tuần tự chuẩn (1x1)",
        "pure_mpi": "Pure MPI (P x 1)",
        "pure_numba": "Pure Numba (1 x T)",
        "hybrid_coarse": "Hybrid-A: MPI + Tree prange",
        "hybrid_fine": "Hybrid-B: MPI + Feature prange",
        "oversubscription": "Quá tải luồng (Oversubscription)",
    }

    y_pos = np.arange(len(rows))
    speedups = [r["speedup_train"] for r in rows]
    colors = [color_map[r["category"]] for r in rows]
    labels = [r["label"] for r in rows]

    bars = ax1.barh(y_pos, speedups, color=colors, edgecolor="black", linewidth=0.6, alpha=0.9)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlabel("Tốc độ tăng tốc S(P, T) = T(1x1) / T(P, T)")
    ax1.set_title("(a) So sánh Speedup các mô hình song song (400k mẫu, 64 cây)")
    ax1.set_xlim(0, max(speedups) * 1.18)

    for b, sp in zip(bars, speedups):
        ax1.text(sp + max(speedups) * 0.015, b.get_y() + b.get_height() / 2,
                 f"{sp:.2f}x", va="center", ha="left", fontsize=8.5, fontweight="bold")

    # Shared clean horizontal legend below both panels (zero overlap!)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color_map[k], edgecolor="black", linewidth=0.6) for k in color_map]
    fig.legend(handles, [label_vi[k] for k in color_map],
               loc="lower center", bbox_to_anchor=(0.5, -0.06),
               ncol=3, fontsize=8.6, frameon=True, framealpha=0.95)

    # Panel B: Wall Time vs Total Workers (custom non-overlapping offsets)
    custom_offsets = {
        "1x1 (Baseline)": (6, -3),
        "2x1 (Pure MPI)": (6, 2),
        "1x2 (Pure Numba)": (6, 2),
        "4x1 (Pure MPI)": (7, -8),
        "2x2 (Hybrid-A Tree)": (-28, -2),
        "1x4 (Pure Numba)": (7, 5),
        "2x2 (Hybrid-B Feat)": (7, 3),
        "8x1 (Pure MPI)": (7, -9),
        "1x8 (Pure Numba)": (-28, -4),
        "4x2 (Hybrid-A Tree)": (7, 1),
        "2x4 (Hybrid-A Tree)": (7, 6),
        "4x2 (Hybrid-B Feat)": (7, 3),
        "4x4 (Oversub 16w)": (6, 4),
        "4x8 (Oversub 32w)": (-24, 7),
        "8x4 (Oversub 32w)": (-24, 7),
    }
    for cat in ["baseline", "pure_mpi", "pure_numba", "hybrid_coarse", "hybrid_fine", "oversubscription"]:
        sub = [r for r in rows if r["category"] == cat]
        if not sub:
            continue
        xs = [r["total_workers"] for r in sub]
        ys = [r["t_train_wall_s"] for r in sub]
        ax2.scatter(xs, ys, color=color_map[cat], s=75, edgecolors="black", zorder=5)
        for r in sub:
            ox, oy = custom_offsets.get(r["label"], (5, 4))
            ax2.annotate(f"{r['mpi_ranks']}x{r['numba_threads']}",
                         (r["total_workers"], r["t_train_wall_s"]),
                         textcoords="offset points", xytext=(ox, oy), fontsize=8.0, fontweight="bold")

    ax2.axvline(4, color="#2b6cb0", linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.axvline(8, color="#e53e3e", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(4.2, max(r["t_train_wall_s"] for r in rows) * 0.90, "4 nhân\nvật lý", fontsize=8.0, color="#2b6cb0")
    ax2.text(8.6, max(r["t_train_wall_s"] for r in rows) * 0.90, "8 luồng logic\n(Ngưỡng quá tải)", fontsize=8.0, color="#c53030")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 32])
    ax2.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    ax2.set_xlim(0.8, 44)
    ax2.set_ylim(5.6, 18.0)
    ax2.set_xlabel("Tổng số đơn vị thực thi (P x T) — Thang log2")
    ax2.set_ylabel("Thời gian huấn luyện (giây)")
    ax2.set_title("(b) Thời gian chạy theo P x T và vùng quá tải")

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(IMG_DIR, "fig_hybrid_oversub.png"))
    plt.close(fig)


def plot_vs_sklearn(data):
    comp = data["exp1b_vs_sklearn"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    datasets = [
        ("synthetic_400k", "Synthetic 400k\n(20D, 5C, depth=12)"),
        ("covtype_581k", "UCI Covertype 581k\n(54D, 7C, depth=14)"),
    ]
    methods = [
        ("sklearn (1 core)", lambda d: d["sklearn"]["n_jobs_1"]["train_s"], "#a0aec0"),
        ("sklearn (4 cores)", lambda d: d["sklearn"]["n_jobs_4"]["train_s"], "#718096"),
        ("sklearn (8 threads)", lambda d: d["sklearn"]["n_jobs_8"]["train_s"], "#4a5568"),
        ("MPI+Numba (1x1)", lambda d: d["ours"]["mpi_1x1"]["t_train_wall_s"] + d["ours"]["mpi_1x1"]["t_binning_s"], "#63b3ed"),
        ("MPI+Numba (4x1)", lambda d: d["ours"]["mpi_4x1"]["t_train_wall_s"] + d["ours"]["mpi_4x1"]["t_binning_s"], "#2b6cb0"),
        ("Hybrid (2x4)", lambda d: d["ours"]["hybrid_2x4"]["t_train_wall_s"] + d["ours"]["hybrid_2x4"]["t_binning_s"], "#f6ad55"),
        ("Hybrid (4x2)", lambda d: d["ours"]["hybrid_4x2"]["t_train_wall_s"] + d["ours"]["hybrid_4x2"]["t_binning_s"], "#dd6b20"),
    ]

    x = np.arange(len(datasets))
    width = 0.115
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width

    for idx, (m_lbl, getter, color) in enumerate(methods):
        vals = [getter(comp[k]) for k, _ in datasets]
        bars = ax1.bar(x + offsets[idx], vals, width=width * 0.92, color=color, edgecolor="black", linewidth=0.5, label=m_lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}s",
                     ha="center", va="bottom", fontsize=7.3, rotation=90, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in datasets])
    ax1.set_ylabel("Tổng thời gian huấn luyện (+ Binning) [giây]")
    ax1.set_title("(a) Thời gian huấn luyện: Hệ thống đề xuất vs. scikit-learn")
    ax1.set_ylim(0, 200)
    ax1.legend(loc="upper right", fontsize=7.9, ncol=2, frameon=True, framealpha=0.95)

    # Panel B: Accuracy & Macro-F1 parity
    acc_sk = [comp[k]["sklearn"]["n_jobs_8"]["accuracy"] * 100 for k, _ in datasets]
    acc_our = [comp[k]["ours"]["mpi_8x1"]["accuracy"] * 100 for k, _ in datasets]
    f1_sk = [comp[k]["sklearn"]["n_jobs_8"]["macro_f1"] * 100 for k, _ in datasets]
    f1_our = [comp[k]["ours"]["mpi_8x1"]["macro_f1"] * 100 for k, _ in datasets]

    w2 = 0.18
    b1 = ax2.bar(x - 1.5 * w2, acc_sk, w2, label="scikit-learn Accuracy", color="#4a5568", edgecolor="black", linewidth=0.6)
    b2 = ax2.bar(x - 0.5 * w2, acc_our, w2, label="MPI+Numba Accuracy", color="#2b6cb0", edgecolor="black", linewidth=0.6)
    b3 = ax2.bar(x + 0.5 * w2, f1_sk, w2, label="scikit-learn Macro-F1", color="#a0aec0", edgecolor="black", linewidth=0.6)
    b4 = ax2.bar(x + 1.5 * w2, f1_our, w2, label="MPI+Numba Macro-F1", color="#38a169", edgecolor="black", linewidth=0.6)

    for grp in (b1, b2, b3, b4):
        for b in grp:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.2f}%",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in datasets])
    ax2.set_ylabel("Điểm đánh giá (%)")
    ax2.set_title("(b) So sánh chất lượng phân loại (Accuracy & Macro-F1)")
    ax2.set_ylim(45, 114)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "fig_vs_sklearn.png"))
    plt.close(fig)


def plot_memory_shm(data):
    mem = data["exp5_memory_and_scheduling"]["memory_bcast_vs_shm"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for ds_tag, label_ds, mk in [("synthetic_800k", "Synthetic 800k", "o"), ("covtype_581k", "Covertype 581k", "s")]:
        bcast_rows = [r for r in mem if r["ds_tag"] == ds_tag and r["data_mode"] == "bcast"]
        shm_rows = [r for r in mem if r["ds_tag"] == ds_tag and r["data_mode"] == "shm"]
        ps = [r["mpi_ranks"] for r in bcast_rows]

        c_b = "#e53e3e" if ds_tag == "synthetic_800k" else "#dd6b20"
        c_s = "#2b6cb0" if ds_tag == "synthetic_800k" else "#2f855a"

        ax1.plot(ps, [r["uss_dist_total_mb"] for r in bcast_rows], marker=mk, linestyle="--",
                 color=c_b, linewidth=2.0, label=f"{label_ds} — MPI.Bcast")
        ax1.plot(ps, [r["uss_dist_total_mb"] for r in shm_rows], marker=mk, linestyle="-",
                 color=c_s, linewidth=2.2, label=f"{label_ds} — MPI-3 SHM")

        ax2.plot(ps, [r["t_comm_data_s"] * 1000.0 for r in bcast_rows], marker=mk, linestyle="--",
                 color=c_b, linewidth=2.0, label=f"{label_ds} — MPI.Bcast")
        ax2.plot(ps, [r["t_comm_data_s"] * 1000.0 for r in shm_rows], marker=mk, linestyle="-",
                 color=c_s, linewidth=2.2, label=f"{label_ds} — MPI-3 SHM")

    ax1.set_title("(a) Tổng bộ nhớ riêng (USS) sau phân phối dữ liệu")
    ax1.set_xlabel("Số tiến trình MPI (P)")
    ax1.set_ylabel("Tổng bộ nhớ USS toàn hệ thống (MB)")
    ax1.set_xticks([1, 2, 4, 8])
    ax1.legend(loc="upper left", fontsize=8.3)

    ax2.set_title("(b) Chi phí thời gian phân phối dữ liệu")
    ax2.set_xlabel("Số tiến trình MPI (P)")
    ax2.set_ylabel("Thời gian truyền / ánh xạ (ms)")
    ax2.set_xticks([1, 2, 4, 8])
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "fig_memory_shm.png"))
    plt.close(fig)


def plot_profiling_and_sched(data):
    cov_strong = data["exp2_strong_scaling"]["covtype_581k"]
    sched = data["exp5_memory_and_scheduling"]["scheduling_static_vs_dynamic"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: End-to-End Pipeline Breakdown on Covertype 581k
    ps = [r["mpi_ranks"] for r in cov_strong]
    x = np.arange(len(ps))
    t_bin = np.array([r["t_binning_s"] for r in cov_strong])
    t_comm = np.array([r["t_comm_data_s"] for r in cov_strong])
    t_train = np.array([r["t_train_wall_s"] for r in cov_strong])
    t_pred = np.array([r["t_pred_wall_s"] for r in cov_strong])

    ax1.bar(x, t_train, width=0.55, label="Huấn luyện cây (Song song)", color="#2b6cb0", edgecolor="black", linewidth=0.5)
    ax1.bar(x, t_bin, bottom=t_train, width=0.55, label="Lượng tử hóa Binning (Rank 0)", color="#dd6b20", edgecolor="black", linewidth=0.5)
    ax1.bar(x, t_pred, bottom=t_train + t_bin, width=0.55, label="Dự đoán & MPI.Reduce Voting", color="#38a169", edgecolor="black", linewidth=0.5)
    ax1.bar(x, t_comm, bottom=t_train + t_bin + t_pred, width=0.55, label="Phân phối dữ liệu (SHM)", color="#805ad5", edgecolor="black", linewidth=0.5)

    totals = t_train + t_bin + t_pred + t_comm
    for xi, tot in zip(x, totals):
        ax1.text(xi, tot + max(totals) * 0.02, f"{tot:.2f}s", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"P={p}" for p in ps])
    ax1.set_ylabel("Thời gian thực thi toàn đường ống (giây)")
    ax1.set_title("(a) Phân rã thời gian Pipeline (UCI Covertype 581k)")
    ax1.set_ylim(0, max(totals) * 1.18)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: Static vs Dynamic Scheduling (Wall Time + LIF)
    labels_s = [f"P={r['mpi_ranks']}\n({r['schedule'].capitalize()})" for r in sched]
    times_s = [r["t_train_wall_s"] for r in sched]
    lifs_s = [r["load_imbalance_factor"] for r in sched]
    cols_s = ["#2b6cb0" if r["schedule"] == "static" else "#d69e2e" for r in sched]
    xs2 = np.arange(len(sched))

    bars = ax2.bar(xs2, times_s, width=0.52, color=cols_s, edgecolor="black", linewidth=0.6)
    for b, t, lif in zip(bars, times_s, lifs_s):
        ax2.text(b.get_x() + b.get_width() / 2, t + max(times_s) * 0.025,
                 f"{t:.2f}s\nLIF={lif:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax2.set_xticks(xs2)
    ax2.set_xticklabels(labels_s, fontsize=8.8)
    ax2.set_ylabel("Thời gian huấn luyện Wall-Clock (giây)")
    ax2.set_title("(b) Lập lịch Tĩnh (Static) vs. Động Master-Worker (Covertype)")
    ax2.set_ylim(0, max(times_s) * 1.25)

    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "fig_profiling_sched.png"))
    plt.close(fig)


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    plot_strong_scaling(data)
    plot_weak_scaling(data)
    plot_hybrid_oversub(data)
    plot_vs_sklearn(data)
    plot_memory_shm(data)
    plot_profiling_and_sched(data)
    print("Generated all 6 high-DPI figures in:", IMG_DIR)


if __name__ == "__main__":
    main()
