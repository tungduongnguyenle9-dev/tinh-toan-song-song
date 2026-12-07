"""
Comprehensive HPC Benchmark Suite for 2D-HistRF (mpi4py + Numba).

Executes all 6 empirical evaluation experiments under OpenMPI / MPICH:
  - Exp 1a: Kernel Ablation Study (Naive Numba -> Opt Hist -> Cache-Blocked Inf -> Subspace Subtraction)
  - Exp 1b: Resolution B=64 vs B=256 & Direct Benchmark vs scikit-learn (Covertype 581k & Synthetic 1M)
  - Exp 2 : Strong Scaling (P = 1..16) comparing Model-RMA, Data-Allreduce, and Hybrid-2D
  - Exp 3 : Weak Scaling (Gustafson's Law) — Ensemble Weak & Data-Parallel Weak (up to 2M samples)
  - Exp 4 : 2D Hybrid Process Grid (P_ens x P_data x T) & Thread Oversubscription Trap
  - Exp 5 : Lock-Free MPI-3 RMA vs Static vs Two-Sided Master-Worker (Uniform & Heterogeneous Depths)
  - Exp 6 : Memory Footprint (Bcast vs MPI-3 SHM vs Horizontal Sharding) & Distributed Binning Scaling

Saves durable incremental checkpoints to results/benchmark_results.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_PATH = RESULTS_DIR / "benchmark_results.json"
ENGINE_SCRIPT = SRC_DIR / "rf_engine.py"

sys.path.insert(0, str(SRC_DIR))
from data_pipeline import (
    generate_synthetic_full,
    load_covertype_dataset,
    sequential_quantile_binning,
)
from kernels_numba import (
    generate_tree_seeds,
    predict_proba_blocked_seq,
    predict_proba_naive_seq,
    train_forest_naive_numba,
    train_forest_opt,
    train_forest_subspace_subtract,
)


def _find_mpiexec() -> str:
    sibling = Path(sys.executable).resolve().parent / "mpiexec"
    if sibling.exists():
        return str(sibling)
    found = shutil.which("mpiexec")
    if found:
        return found
    raise FileNotFoundError("mpiexec not found")


def _save_results(data: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = RESULTS_DIR / "benchmark_results.json.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp_path.replace(RESULTS_PATH)


def _aggregate_runs(runs: list[dict]) -> dict:
    """Compute true mathematical median, IQR, and std across odd-numbered repeats."""
    if len(runs) == 1:
        r = dict(runs[0])
        r["repeats"] = 1
        r["t_train_std_s"] = 0.0
        r["t_train_iqr_s"] = 0.0
        r["t_train_runs_s"] = [r["t_train_wall_s"]]
        return r

    runs_sorted = sorted(runs, key=lambda r: r["t_train_wall_s"])
    n = len(runs_sorted)
    train_times = [r["t_train_wall_s"] for r in runs]
    pred_times = [r["t_pred_wall_s"] for r in runs]
    bin_times = [r["t_binning_s"] for r in runs]
    comm_times = [r["t_comm_data_s"] for r in runs]
    ar_times = [r["t_comm_allreduce_s"] for r in runs]

    med = dict(runs_sorted[n // 2])
    med["t_train_wall_s"] = round(float(np.median(train_times)), 4)
    med["t_pred_wall_s"] = round(float(np.median(pred_times)), 4)
    med["t_binning_s"] = round(float(np.median(bin_times)), 4)
    med["t_comm_data_s"] = round(float(np.median(comm_times)), 5)
    med["t_comm_allreduce_s"] = round(float(np.median(ar_times)), 5)
    med["t_train_compute_s"] = round(max(0.0, med["t_train_wall_s"] - med["t_comm_allreduce_s"]), 4)
    med["t_total_pipeline_s"] = round(
        med["t_binning_s"] + med["t_comm_data_s"] + med["t_train_wall_s"] + med["t_pred_wall_s"], 4
    )
    med["t_train_std_s"] = round(float(np.std(train_times)), 4)
    q75, q25 = np.percentile(train_times, [75, 25])
    med["t_train_iqr_s"] = round(float(q75 - q25), 4)
    med["t_train_runs_s"] = train_times
    med["repeats"] = n
    return med


def run_mpi_job(
    ranks: int,
    arch: str = "model_rma",
    numba_threads: int = 1,
    dataset: str = "synthetic",
    n_samples: int = 1_000_000,
    n_features: int = 32,
    n_classes: int = 8,
    n_trees: int = 64,
    max_depth: int = 12,
    depth_profile: str = "uniform",
    n_bins: int = 64,
    data_mode: str = "shm",
    chunk_size: int = 1,
    batch_size: int = 16,
    max_frontier: int = 256,
    p_ens: int = 1,
    p_data: int = 1,
    seed: int = 42,
    repeats: int = 3,
) -> dict:
    mpiexec = _find_mpiexec()
    cmd = [
        mpiexec, "-n", str(ranks),
        sys.executable, str(ENGINE_SCRIPT),
        "--arch", arch,
        "--dataset", dataset,
        "--data-dir", str(DATA_DIR),
        "--n-samples", str(n_samples),
        "--n-features", str(n_features),
        "--n-classes", str(n_classes),
        "--n-trees", str(n_trees),
        "--max-depth", str(max_depth),
        "--depth-profile", depth_profile,
        "--n-bins", str(n_bins),
        "--numba-threads", str(numba_threads),
        "--data-mode", data_mode,
        "--chunk-size", str(chunk_size),
        "--batch-size", str(batch_size),
        "--max-frontier", str(max_frontier),
        "--p-ens", str(p_ens),
        "--p-data", str(p_data),
        "--seed", str(seed),
    ]

    env = os.environ.copy()
    env["NUMBA_NUM_THREADS"] = str(numba_threads)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    env["PRTE_MCA_rmaps_default_mapping_policy"] = ":OVERSUBSCRIBE"
    env["OMPI_MCA_mpi_yield_when_idle"] = "1"

    runs = []
    for _ in range(repeats):
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
        parsed = None
        for raw_line in proc.stdout.splitlines():
            line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_line).strip()
            if "RESULT_JSON:" in line:
                parsed = json.loads(line.split("RESULT_JSON:", 1)[1].strip())
                break
        if parsed is None:
            raise RuntimeError(f"Failed to parse RESULT_JSON.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        runs.append(parsed)

    return _aggregate_runs(runs)


def exp1a_kernel_ablation():
    """Experiment 1a: In-depth single-core kernel ablation on UCI Covertype 581k (B=256, 64 trees, depth=14)."""
    print("\n[EXP 1a] Kernel Ablation Study on UCI Covertype 581k (1x1, 64 trees, depth=14, B=256)...")
    from numba import set_num_threads
    set_num_threads(1)

    X_tr, y_tr, X_te, y_te, K = load_covertype_dataset(DATA_DIR, test_ratio=0.2, seed=42)
    Xb_T, Xb_te, _, eff_bins = sequential_quantile_binning(X_tr, X_te, n_bins=256, seed=42)
    n_trees = 64
    max_depth = 14
    seeds = generate_tree_seeds(n_trees, base_seed=42)
    depths = np.full(n_trees, max_depth, dtype=np.int32)
    m_try = max(1, int(math.sqrt(X_tr.shape[1])))  # 7
    m_tree = 12  # Tree-level feature subspace size for Subtraction ablation

    # Warm up all kernels on a tiny slice
    tiny_X = np.ascontiguousarray(Xb_T[:, :256])
    tiny_y = np.ascontiguousarray(y_tr[:256])
    tiny_te = np.ascontiguousarray(Xb_te[:64])
    tiny_seeds = generate_tree_seeds(2, base_seed=0)
    tiny_d = np.full(2, 4, dtype=np.int32)
    nf, nth, nl, nr, npb, _ = train_forest_naive_numba(tiny_X, tiny_y, tiny_seeds, 4, 10, 5, 4, 256, K, 31)
    _ = predict_proba_naive_seq(tiny_te, nf, nth, nl, nr, npb)
    csr_w = train_forest_opt(tiny_X, tiny_y, eff_bins, tiny_seeds, tiny_d, 10, 5, 4, K)
    _ = predict_proba_blocked_seq(tiny_te, *csr_w, K, block_size=1)
    _ = predict_proba_blocked_seq(tiny_te, *csr_w, K, block_size=512)
    csr_s1 = train_forest_subspace_subtract(tiny_X, tiny_y, eff_bins, tiny_seeds, 4, 10, 5, 4, K, use_subtraction=False)
    csr_s2 = train_forest_subspace_subtract(tiny_X, tiny_y, eff_bins, tiny_seeds, 4, 10, 5, 4, K, use_subtraction=True)
    _ = predict_proba_blocked_seq(tiny_te, *csr_s1, K, block_size=512)

    repeats = 3
    max_nodes_14 = (1 << (max_depth + 1)) - 1

    # 1. Naive Numba baseline
    naive_tr_t, naive_pr_t, naive_mem_mb = [], [], 0.0
    naive_acc = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        fa, tha, la, ra, pa, _ = train_forest_naive_numba(
            Xb_T, y_tr, seeds, max_depth, 10, 5, m_try, 256, K, max_nodes_14
        )
        naive_tr_t.append(time.perf_counter() - t0)
        naive_mem_mb = (fa.nbytes + tha.nbytes + la.nbytes + ra.nbytes + pa.nbytes) / (1024.0 * 1024.0)
        t0 = time.perf_counter()
        pr = predict_proba_naive_seq(Xb_te, fa, tha, la, ra, pa)
        naive_pr_t.append(time.perf_counter() - t0)
        naive_acc = float(accuracy_score(y_te, np.argmax(pr, axis=1)))
        del fa, tha, la, ra, pa

    # 2 & 3. Opt Kernel + Unblocked (block=1) vs Cache-Blocked (block=512) Inference
    opt_tr_t, opt_pr1_t, opt_pr512_t, opt_mem_mb = [], [], [], 0.0
    opt_acc, opt_md5 = 0.0, ""
    for _ in range(repeats):
        t0 = time.perf_counter()
        csr_opt = train_forest_opt(Xb_T, y_tr, eff_bins, seeds, depths, 10, 5, m_try, K)
        opt_tr_t.append(time.perf_counter() - t0)
        opt_mem_mb = sum(a.nbytes for a in csr_opt) / (1024.0 * 1024.0)

        t0 = time.perf_counter()
        pr1 = predict_proba_blocked_seq(Xb_te, *csr_opt, K, block_size=1)
        opt_pr1_t.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        pr512 = predict_proba_blocked_seq(Xb_te, *csr_opt, K, block_size=512)
        opt_pr512_t.append(time.perf_counter() - t0)

        yp = np.argmax(np.round(pr512, 11), axis=1).astype(np.uint8)
        opt_acc = float(accuracy_score(y_te, yp))
        opt_md5 = hashlib.md5(yp.tobytes()).hexdigest()[:12]

    # 4 & 5. Subspace (bytree=12) Direct vs Histogram Subtraction Trick
    sub_dir_t, sub_sub_t = [], []
    sub_dir_md5, sub_sub_md5 = "", ""
    sub_acc = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        csr_d = train_forest_subspace_subtract(
            Xb_T, y_tr, eff_bins, seeds, max_depth, 10, 5, m_tree, K, use_subtraction=False
        )
        sub_dir_t.append(time.perf_counter() - t0)
        yp_d = np.argmax(np.round(predict_proba_blocked_seq(Xb_te, *csr_d, K, 512), 11), axis=1).astype(np.uint8)
        sub_dir_md5 = hashlib.md5(yp_d.tobytes()).hexdigest()[:12]

        t0 = time.perf_counter()
        csr_s = train_forest_subspace_subtract(
            Xb_T, y_tr, eff_bins, seeds, max_depth, 10, 5, m_tree, K, use_subtraction=True
        )
        sub_sub_t.append(time.perf_counter() - t0)
        yp_s = np.argmax(np.round(predict_proba_blocked_seq(Xb_te, *csr_s, K, 512), 11), axis=1).astype(np.uint8)
        sub_sub_md5 = hashlib.md5(yp_s.tobytes()).hexdigest()[:12]
        sub_acc = float(accuracy_score(y_te, yp_s))

    assert sub_dir_md5 == sub_sub_md5, "Histogram Subtraction checksum mismatch!"

    med_naive_tr = round(float(np.median(naive_tr_t)), 4)
    med_naive_pr = round(float(np.median(naive_pr_t)), 4)
    med_opt_tr = round(float(np.median(opt_tr_t)), 4)
    med_opt_pr1 = round(float(np.median(opt_pr1_t)), 4)
    med_opt_pr512 = round(float(np.median(opt_pr512_t)), 4)
    med_sub_dir = round(float(np.median(sub_dir_t)), 4)
    med_sub_sub = round(float(np.median(sub_sub_t)), 4)

    out = {
        "dataset": "covtype_581k",
        "n_trees": n_trees,
        "max_depth": max_depth,
        "n_bins": 256,
        "repeats": repeats,
        "naive_numba": {
            "train_s": med_naive_tr,
            "pred_s": med_naive_pr,
            "forest_mem_mb": round(naive_mem_mb, 2),
            "accuracy": round(naive_acc, 5),
            "train_runs_s": [round(x, 4) for x in naive_tr_t],
        },
        "opt_kernel_unblocked_inf": {
            "train_s": med_opt_tr,
            "pred_s": med_opt_pr1,
            "forest_mem_mb": round(opt_mem_mb, 2),
            "accuracy": round(opt_acc, 5),
            "pred_checksum": opt_md5,
        },
        "opt_kernel_blocked_inf": {
            "train_s": med_opt_tr,
            "pred_s": med_opt_pr512,
            "forest_mem_mb": round(opt_mem_mb, 2),
            "accuracy": round(opt_acc, 5),
            "pred_checksum": opt_md5,
            "train_runs_s": [round(x, 4) for x in opt_tr_t],
        },
        "subspace_direct": {
            "m_tree": m_tree,
            "train_s": med_sub_dir,
            "accuracy": round(sub_acc, 5),
            "pred_checksum": sub_dir_md5,
            "train_runs_s": [round(x, 4) for x in sub_dir_t],
        },
        "subspace_subtraction": {
            "m_tree": m_tree,
            "train_s": med_sub_sub,
            "accuracy": round(sub_acc, 5),
            "pred_checksum": sub_sub_md5,
            "train_runs_s": [round(x, 4) for x in sub_sub_t],
        },
        "speedup_opt_train_vs_naive": round(med_naive_tr / med_opt_tr, 2),
        "speedup_blocked_pred_vs_naive": round(med_naive_pr / med_opt_pr512, 2),
        "speedup_blocked_vs_unblocked_csr": round(med_opt_pr1 / med_opt_pr512, 2),
        "speedup_subtraction_vs_direct": round(med_sub_dir / med_sub_sub, 2),
        "forest_mem_reduction_x": round(naive_mem_mb / opt_mem_mb, 2),
    }
    print(f"  Naive={med_naive_tr}s (pred={med_naive_pr}s, mem={naive_mem_mb:.1f}MB) -> "
          f"Opt={med_opt_tr}s (pred={med_opt_pr512}s, mem={opt_mem_mb:.2f}MB) "
          f"[{out['speedup_opt_train_vs_naive']}x train, {out['speedup_blocked_pred_vs_naive']}x pred]")
    print(f"  Subspace Direct={med_sub_dir}s vs Subtraction={med_sub_sub}s "
          f"({out['speedup_subtraction_vs_direct']}x, MD5={sub_sub_md5})")
    return out


def exp1b_vs_sklearn():
    """Experiment 1b: B=64 vs B=256 and comparison against scikit-learn on Covertype 581k & Synthetic 1M."""
    print("\n[EXP 1b] Comparing 2D-HistRF (B=64 & B=256) vs scikit-learn...")
    results = {}

    # 1. UCI Covertype 581k
    Xc_tr, yc_tr, Xc_te, yc_te, _ = load_covertype_dataset(DATA_DIR, test_ratio=0.2, seed=42)
    sk_cov = {}
    for nj, rep in [(1, 1), (4, 3), (8, 3), (16, 3)]:
        fits, preds = [], []
        acc = f1 = 0.0
        for _ in range(rep):
            clf = RandomForestClassifier(
                n_estimators=64, max_depth=14, min_samples_split=10, min_samples_leaf=5,
                max_features="sqrt", n_jobs=nj, random_state=42,
            )
            t0 = time.perf_counter()
            clf.fit(Xc_tr, yc_tr)
            fits.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            yp = clf.predict(Xc_te)
            preds.append(time.perf_counter() - t0)
            acc = float(accuracy_score(yc_te, yp))
            f1 = float(f1_score(yc_te, yp, average="macro"))
        sk_cov[f"n_jobs_{nj}"] = {
            "train_s": round(float(np.median(fits)), 4),
            "pred_s": round(float(np.median(preds)), 4),
            "accuracy": round(acc, 5),
            "macro_f1": round(f1, 5),
            "repeats": rep,
        }
        print(f"  [covtype] sklearn n_jobs={nj}: train={sk_cov[f'n_jobs_{nj}']['train_s']}s, "
              f"pred={sk_cov[f'n_jobs_{nj}']['pred_s']}s, acc={acc:.4f}, f1={f1:.4f}")

    ours_cov = {}
    for lbl, arch, P, pe, pd, nb in [
        ("rma_1x1_B256", "model_rma", 1, 1, 1, 256),
        ("rma_4x1_B256", "model_rma", 4, 4, 1, 256),
        ("rma_8x1_B256", "model_rma", 8, 8, 1, 256),
        ("data_8x1_B256", "data_allreduce", 8, 1, 8, 256),
        ("h2d_4x2_B256", "hybrid_2d", 8, 4, 2, 256),
        ("rma_8x1_B64", "model_rma", 8, 8, 1, 64),
    ]:
        r = run_mpi_job(
            ranks=P, arch=arch, numba_threads=1, dataset="covtype",
            n_trees=64, max_depth=14, n_bins=nb, data_mode="shm",
            p_ens=pe, p_data=pd, batch_size=16, repeats=3,
        )
        ours_cov[lbl] = r
        print(f"  [covtype] ours {lbl}: train={r['t_train_wall_s']}s, pred={r['t_pred_wall_s']}s, "
              f"acc={r['accuracy']:.4f}, f1={r['macro_f1']:.4f}, md5={r['pred_checksum']}")
    results["covtype_581k"] = {"sklearn": sk_cov, "ours": ours_cov}

    # 2. Synthetic 1M
    Xs_tr, ys_tr, Xs_te, ys_te, _ = generate_synthetic_full(1_000_000, 32, 8, test_ratio=0.2, seed=42)
    sk_syn = {}
    for nj in [4, 8, 16]:
        clf = RandomForestClassifier(
            n_estimators=64, max_depth=12, min_samples_split=10, min_samples_leaf=5,
            max_features="sqrt", n_jobs=nj, random_state=42,
        )
        t0 = time.perf_counter()
        clf.fit(Xs_tr, ys_tr)
        tf = time.perf_counter() - t0
        t0 = time.perf_counter()
        yp = clf.predict(Xs_te)
        tp = time.perf_counter() - t0
        acc = float(accuracy_score(ys_te, yp))
        f1 = float(f1_score(ys_te, yp, average="macro"))
        sk_syn[f"n_jobs_{nj}"] = {
            "train_s": round(tf, 4),
            "pred_s": round(tp, 4),
            "accuracy": round(acc, 5),
            "macro_f1": round(f1, 5),
            "repeats": 1,
        }
        print(f"  [syn_1M] sklearn n_jobs={nj}: train={tf:.2f}s, pred={tp:.2f}s, acc={acc:.4f}")
    del Xs_tr, ys_tr, Xs_te, ys_te

    ours_syn = {}
    for lbl, arch, P, pe, pd, nb in [
        ("rma_1x1_B64", "model_rma", 1, 1, 1, 64),
        ("rma_4x1_B64", "model_rma", 4, 4, 1, 64),
        ("rma_8x1_B64", "model_rma", 8, 8, 1, 64),
        ("data_8x1_B64", "data_allreduce", 8, 1, 8, 64),
        ("h2d_4x2_B64", "hybrid_2d", 8, 4, 2, 64),
        ("rma_8x1_B256", "model_rma", 8, 8, 1, 256),
        ("h2d_4x2_B256", "hybrid_2d", 8, 4, 2, 256),
    ]:
        r = run_mpi_job(
            ranks=P, arch=arch, numba_threads=1, dataset="synthetic",
            n_samples=1_000_000, n_features=32, n_classes=8,
            n_trees=64, max_depth=12, n_bins=nb, data_mode="shm",
            p_ens=pe, p_data=pd, batch_size=16, repeats=3,
        )
        ours_syn[lbl] = r
        print(f"  [syn_1M] ours {lbl}: train={r['t_train_wall_s']}s, pred={r['t_pred_wall_s']}s, "
              f"acc={r['accuracy']:.4f}, md5={r['pred_checksum']}")
    results["synthetic_1M"] = {"sklearn": sk_syn, "ours": ours_syn}

    return results


def exp2_strong_scaling():
    """Experiment 2: Strong Scaling P in {1, 2, 4, 8, 12, 16} across Model-RMA, Data-Allreduce, Hybrid-2D."""
    print("\n[EXP 2] Strong Scaling across 3 Parallel Paradigms (P = 1, 2, 4, 8, 12, 16)...")
    rank_list = [1, 2, 4, 8, 12, 16]
    strong = {}

    for ds_key, ds_cfg in [
        ("covtype_581k", {"dataset": "covtype", "n_samples": 581_012, "n_features": 54, "n_classes": 7, "n_trees": 64, "max_depth": 14, "n_bins": 256}),
        ("synthetic_1M", {"dataset": "synthetic", "n_samples": 1_000_000, "n_features": 32, "n_classes": 8, "n_trees": 32, "max_depth": 12, "n_bins": 64}),
    ]:
        ds_out = {"model_rma": [], "data_allreduce": [], "hybrid_2d": []}

        for arch in ["model_rma", "data_allreduce"]:
            t1 = None
            for P in rank_list:
                rep = 5 if (ds_key == "covtype_581k" and P >= 4) else 3
                r = run_mpi_job(
                    ranks=P, arch=arch, numba_threads=1,
                    dataset=ds_cfg["dataset"], n_samples=ds_cfg["n_samples"],
                    n_features=ds_cfg["n_features"], n_classes=ds_cfg["n_classes"],
                    n_trees=ds_cfg["n_trees"], max_depth=ds_cfg["max_depth"],
                    n_bins=ds_cfg["n_bins"], data_mode="shm",
                    p_ens=(P if arch == "model_rma" else 1),
                    p_data=(1 if arch == "model_rma" else P),
                    batch_size=16, repeats=rep,
                )
                if P == 1:
                    t1 = r["t_train_wall_s"]
                r["speedup_train"] = round(t1 / r["t_train_wall_s"], 4)
                r["efficiency_train"] = round(r["speedup_train"] / P, 4)
                ds_out[arch].append(r)
                print(f"  [{ds_key}] {arch:14s} P={P:2d}: train={r['t_train_wall_s']:.3f}s (std={r['t_train_std_s']}), "
                      f"S={r['speedup_train']:.2f}x, E={r['efficiency_train']*100:.1f}%, md5={r['pred_checksum']}")

        t1_ref = ds_out["model_rma"][0]["t_train_wall_s"]
        for P, pe, pd in [(4, 2, 2), (8, 4, 2), (16, 4, 4)]:
            r = run_mpi_job(
                ranks=P, arch="hybrid_2d", numba_threads=1,
                dataset=ds_cfg["dataset"], n_samples=ds_cfg["n_samples"],
                n_features=ds_cfg["n_features"], n_classes=ds_cfg["n_classes"],
                n_trees=ds_cfg["n_trees"], max_depth=ds_cfg["max_depth"],
                n_bins=ds_cfg["n_bins"], data_mode="shm",
                p_ens=pe, p_data=pd, batch_size=16, repeats=3,
            )
            r["speedup_vs_rma1"] = round(t1_ref / r["t_train_wall_s"], 4)
            r["efficiency_vs_rma1"] = round(r["speedup_vs_rma1"] / P, 4)
            ds_out["hybrid_2d"].append(r)
            print(f"  [{ds_key}] hybrid_2d {pe}x{pd}  P={P:2d}: train={r['t_train_wall_s']:.3f}s, "
                  f"S={r['speedup_vs_rma1']:.2f}x, md5={r['pred_checksum']}")

        strong[ds_key] = ds_out

    return strong


def exp3_weak_scaling():
    """Experiment 3: Weak Scaling (Gustafson's Law) — Ensemble Weak & Data-Parallel Weak (up to 2M samples)."""
    print("\n[EXP 3] Weak Scaling Analysis (Gustafson's Law)...")
    rank_list = [1, 2, 4, 8]

    # 3a. Ensemble Weak Scaling: Model-RMA, N=400k, M = 16 * P
    ens_weak = []
    t1_e = None
    for P in rank_list:
        r = run_mpi_job(
            ranks=P, arch="model_rma", numba_threads=1, dataset="synthetic",
            n_samples=400_000, n_features=32, n_classes=8,
            n_trees=16 * P, max_depth=12, n_bins=64, data_mode="shm",
            p_ens=P, p_data=1, repeats=3,
        )
        if P == 1:
            t1_e = r["t_train_wall_s"]
        r["weak_efficiency"] = round(t1_e / r["t_train_wall_s"], 4)
        r["gustafson_scaled_speedup"] = round(P * r["weak_efficiency"], 4)
        ens_weak.append(r)
        print(f"  [Ens Weak]  P={P}, M={16*P:3d}: train={r['t_train_wall_s']:.3f}s, E_weak={r['weak_efficiency']*100:.1f}%")

    # 3b. Data-Parallel Weak Scaling: Data-Allreduce, M=16 trees, depth=10, 250k samples/rank (250k -> 2M)
    data_weak = []
    t1_d = None
    for P in rank_list:
        r = run_mpi_job(
            ranks=P, arch="data_allreduce", numba_threads=1, dataset="synthetic",
            n_samples=250_000 * P, n_features=32, n_classes=8,
            n_trees=16, max_depth=10, n_bins=64,
            p_ens=1, p_data=P, batch_size=16, repeats=3,
        )
        if P == 1:
            t1_d = r["t_train_wall_s"]
        r["weak_efficiency"] = round(t1_d / r["t_train_wall_s"], 4)
        r["gustafson_scaled_speedup"] = round(P * r["weak_efficiency"], 4)
        data_weak.append(r)
        print(f"  [Data Weak] P={P}, N={250_000*P:7d}: train={r['t_train_wall_s']:.3f}s "
              f"(comm={r['t_comm_allreduce_s']:.2f}s), E_weak={r['weak_efficiency']*100:.1f}%")

    return {"ensemble_weak_scaling": ens_weak, "data_weak_scaling": data_weak}


def exp4_2d_hybrid_matrix():
    """Experiment 4: 2D Hybrid Process Grid (P_ens x P_data x T) & Oversubscription on Synthetic 1M (8C/16T CPU)."""
    print("\n[EXP 4] 2D Hybrid Process Grid (P_ens x P_data x T) & Oversubscription (Synthetic 1M, 32 trees, B=64)...")
    configs = [
        # (label, arch, P, p_ens, p_data, T, category)
        ("1x1x1 (Baseline)", "model_static", 1, 1, 1, 1, "baseline"),
        ("4x1x1 (Pure MPI Model)", "model_rma", 4, 4, 1, 1, "pure_mpi_model"),
        ("8x1x1 (Pure MPI Model)", "model_rma", 8, 8, 1, 1, "pure_mpi_model"),
        ("1x4x1 (Pure MPI Data)", "data_allreduce", 4, 1, 4, 1, "pure_mpi_data"),
        ("1x8x1 (Pure MPI Data)", "data_allreduce", 8, 1, 8, 1, "pure_mpi_data"),
        ("1x1x4 (Pure Numba)", "model_static", 1, 1, 1, 4, "pure_numba"),
        ("1x1x8 (Pure Numba)", "model_static", 1, 1, 1, 8, "pure_numba"),
        ("1x1x16 (Pure Numba HT)", "model_static", 1, 1, 1, 16, "pure_numba"),
        ("2x1x4 (Hybrid 1D)", "model_static", 2, 2, 1, 4, "hybrid_1d"),
        ("4x1x2 (Hybrid 1D)", "model_static", 4, 4, 1, 2, "hybrid_1d"),
        ("2x1x8 (Hybrid 1D HT)", "model_static", 2, 2, 1, 8, "hybrid_1d"),
        ("2x2x1 (Hybrid 2D)", "hybrid_2d", 4, 2, 2, 1, "hybrid_2d"),
        ("2x4x1 (Hybrid 2D)", "hybrid_2d", 8, 2, 4, 1, "hybrid_2d"),
        ("4x2x1 (Hybrid 2D)", "hybrid_2d", 8, 4, 2, 1, "hybrid_2d"),
        ("2x2x2 (Hybrid 2D+T)", "hybrid_2d", 4, 2, 2, 2, "hybrid_2d"),
        ("4x2x2 (Hybrid 2D+T HT)", "hybrid_2d", 8, 4, 2, 2, "hybrid_2d"),
        ("4x1x8 (Oversub 32w)", "model_static", 4, 4, 1, 8, "oversubscription"),
        ("8x1x4 (Oversub 32w)", "model_static", 8, 8, 1, 4, "oversubscription"),
        ("8x1x8 (Oversub 64w)", "model_static", 8, 8, 1, 8, "oversubscription"),
    ]

    results = []
    t1 = None
    for label, arch, P, pe, pd, T, cat in configs:
        r = run_mpi_job(
            ranks=P, arch=arch, numba_threads=T, dataset="synthetic",
            n_samples=1_000_000, n_features=32, n_classes=8,
            n_trees=32, max_depth=12, n_bins=64, data_mode="shm",
            p_ens=pe, p_data=pd, batch_size=16, repeats=3,
        )
        if label == "1x1x1 (Baseline)":
            t1 = r["t_train_wall_s"]
        r["label"] = label
        r["category"] = cat
        r["speedup_train"] = round(t1 / r["t_train_wall_s"], 4)
        results.append(r)
        print(f"  {label:24s}: train={r['t_train_wall_s']:.3f}s, S={r['speedup_train']:.2f}x, "
              f"USS={r['uss_final_total_mb']:.0f}MB, md5={r['pred_checksum']}")

    return results


def exp5_rma_scheduling():
    """Experiment 5: Static vs Master-Worker vs Lock-Free MPI-3 RMA on Uniform & Heterogeneous Depths."""
    print("\n[EXP 5] Scheduling: Static vs Master-Worker vs Lock-Free MPI-3 RMA (Covertype 581k, 64 trees, B=256)...")
    sched_results = []
    for prof in ["uniform", "heterogeneous"]:
        for P in [4, 8]:
            for arch in ["model_static", "model_mw", "model_rma"]:
                r = run_mpi_job(
                    ranks=P, arch=arch, numba_threads=1, dataset="covtype",
                    n_trees=64, max_depth=14, depth_profile=prof, n_bins=256,
                    data_mode="shm", chunk_size=1, repeats=5,
                )
                sched_results.append(r)
                print(f"  [{prof:13s}] P={P} {arch:12s}: train={r['t_train_wall_s']:.3f}s, "
                      f"LIF={r['load_imbalance_factor']:.4f}, trees/rank={r['trees_per_rank']}")
    return sched_results


def exp6_memory_and_binning():
    """Experiment 6: Memory Footprint (Bcast vs SHM vs Sharded) & Distributed vs Sequential Binning."""
    print("\n[EXP 6] Memory Footprint & Distributed Quantile Binning Scaling...")

    # 6a. Memory comparison across Bcast, MPI-3 SHM, and Data-Parallel Sharding
    mem_results = []
    for ds_tag, ds_arg, N, D, K, md, nb in [
        ("synthetic_1M", "synthetic", 1_000_000, 32, 8, 10, 64),
        ("covtype_581k", "covtype", 581_012, 54, 7, 12, 256),
    ]:
        for label_mode, arch, dmode in [
            ("bcast", "model_static", "bcast"),
            ("shm", "model_static", "shm"),
            ("sharded", "data_allreduce", "sharded"),
        ]:
            for P in [1, 2, 4, 8]:
                r = run_mpi_job(
                    ranks=P, arch=arch, numba_threads=1, dataset=ds_arg,
                    n_samples=N, n_features=D, n_classes=K,
                    n_trees=16, max_depth=md, n_bins=nb, data_mode=dmode,
                    p_ens=(P if arch != "data_allreduce" else 1),
                    p_data=(1 if arch != "data_allreduce" else P),
                    batch_size=16, repeats=3,
                )
                r["ds_tag"] = ds_tag
                r["mem_strategy"] = label_mode
                mem_results.append(r)
                print(f"  [Mem {ds_tag}] {label_mode:7s} P={P}: comm={r['t_comm_data_s']*1000:.1f}ms, "
                      f"USS/rank={r['uss_dist_per_rank_mb']:.1f}MB, Total_USS={r['uss_dist_total_mb']:.1f}MB")

    # 6b. Sequential (Rank 0) vs Distributed Quantile Binning Scaling (B=256)
    bin_results = []
    for ds_tag, ds_arg, N, D, K in [
        ("synthetic_1M", "synthetic", 1_000_000, 32, 8),
        ("covtype_581k", "covtype", 581_012, 54, 7),
    ]:
        t_seq_ref = None
        for arch, P in [("model_static", 1), ("data_allreduce", 1), ("data_allreduce", 2), ("data_allreduce", 4), ("data_allreduce", 8)]:
            r = run_mpi_job(
                ranks=P, arch=arch, numba_threads=1, dataset=ds_arg,
                n_samples=N, n_features=D, n_classes=K,
                n_trees=4, max_depth=4, n_bins=256,
                data_mode="shm", p_ens=(P if arch != "data_allreduce" else 1),
                p_data=(1 if arch != "data_allreduce" else P),
                batch_size=4, repeats=5,
            )
            if arch == "model_static":
                t_seq_ref = r["t_binning_s"]
            entry = {
                "ds_tag": ds_tag,
                "mode": "sequential_rank0" if arch == "model_static" else "distributed_alltoallv",
                "mpi_ranks": P,
                "t_binning_s": r["t_binning_s"],
                "speedup_binning": round(t_seq_ref / max(1e-6, r["t_binning_s"]), 3),
            }
            bin_results.append(entry)
            print(f"  [Binning {ds_tag}] {entry['mode']:22s} P={P}: {entry['t_binning_s']:.3f}s "
                  f"(S={entry['speedup_binning']:.2f}x)")

    return {"memory_comparison": mem_results, "binning_scaling": bin_results}


def main():
    import mpi4py, numba, scipy, sklearn
    from mpi4py import MPI as _MPI

    t_all = time.perf_counter()
    sys_info = {
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_processors": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "numba": numba.__version__,
        "mpi4py": mpi4py.__version__,
        "psutil": psutil.__version__,
        "mpi_library": _MPI.Get_library_version().splitlines()[0],
    }
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            sys_info["cpu_brand"] = out
    except Exception:
        pass

    print("=== SYSTEM INFO ===", json.dumps(sys_info, indent=2))
    print("Pre-caching UCI Forest Covertype (.npz)...")
    _ = load_covertype_dataset(DATA_DIR)

    # Pre-warm Numba JIT disk cache for all 3 engine configurations
    for arch, T in [("model_static", 1), ("model_static", 2), ("data_allreduce", 1), ("data_allreduce", 2)]:
        _ = run_mpi_job(ranks=1, arch=arch, numba_threads=T, n_samples=10_000, n_trees=4, max_depth=6, n_bins=64, repeats=1)

    all_data = {"system_info": sys_info}
    _save_results(all_data)

    all_data["exp1a_ablation"] = exp1a_kernel_ablation()
    _save_results(all_data)

    all_data["exp1b_vs_sklearn"] = exp1b_vs_sklearn()
    _save_results(all_data)

    all_data["exp2_strong_scaling"] = exp2_strong_scaling()
    _save_results(all_data)

    all_data["exp3_weak_scaling"] = exp3_weak_scaling()
    _save_results(all_data)

    all_data["exp4_2d_hybrid_matrix"] = exp4_2d_hybrid_matrix()
    _save_results(all_data)

    all_data["exp5_rma_scheduling"] = exp5_rma_scheduling()
    _save_results(all_data)

    all_data["exp6_memory_and_binning"] = exp6_memory_and_binning()
    all_data["total_benchmark_wall_s"] = round(time.perf_counter() - t_all, 1)
    _save_results(all_data)

    print(f"\n=== ALL BENCHMARKS COMPLETED in {all_data['total_benchmark_wall_s']}s ===")
    print(f"Saved results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
