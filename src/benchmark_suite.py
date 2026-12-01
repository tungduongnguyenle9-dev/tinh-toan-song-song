"""
Automated Comprehensive HPC Benchmark Suite for:
  "Parallelizing Random Forest Training for Large-Scale Classification
   using Python (mpi4py and Numba)"

Runs all experiments cleanly using MS-MPI (mpiexec) + Numba + scikit-learn
and saves verified empirical data to results/benchmark_results.json.
"""

import json
import os
import platform
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import generate_synthetic_dataset
from forest_mpi import load_covertype_uci
from rf_pure_python import train_pure_python_rf
from tree_numba import (
    compute_bin_edges,
    quantize_feature_major,
    quantize_row_major,
)

PROJECT_DIR = r"D:\Tính toán song song"
SRC_DIR = os.path.join(PROJECT_DIR, "src")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FOREST_SCRIPT = os.path.join(SRC_DIR, "forest_mpi.py")
COVTYPE_PATH = os.path.join(PROJECT_DIR, "data", "covtype.data.gz")
MPIEXEC = r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
if not os.path.exists(MPIEXEC):
    MPIEXEC = "mpiexec"


def run_mpi_job(
    ranks: int,
    numba_threads: int = 1,
    dataset: str = "synthetic",
    n_samples: int = 400_000,
    n_features: int = 20,
    n_classes: int = 5,
    n_trees: int = 64,
    max_depth: int = 12,
    n_bins: int = 64,
    data_mode: str = "shm",
    schedule: str = "static",
    chunk_size: int = 2,
    parallel_mode: str = "seq",
    seed: int = 42,
    repeats: int = 1,
):
    """Launch forest_mpi.py under mpiexec and parse its JSON output (median over repeats)."""
    cmd = [
        MPIEXEC, "-n", str(ranks),
        sys.executable, FOREST_SCRIPT,
        "--dataset", dataset,
        "--covtype-path", COVTYPE_PATH,
        "--n-samples", str(n_samples),
        "--n-features", str(n_features),
        "--n-classes", str(n_classes),
        "--n-trees", str(n_trees),
        "--max-depth", str(max_depth),
        "--n-bins", str(n_bins),
        "--numba-threads", str(numba_threads),
        "--data-mode", data_mode,
        "--schedule", schedule,
        "--chunk-size", str(chunk_size),
        "--parallel-mode", parallel_mode,
        "--seed", str(seed),
    ]

    env = os.environ.copy()
    env["NUMBA_NUM_THREADS"] = str(numba_threads)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    runs = []
    for _ in range(repeats):
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
        parsed = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                parsed = json.loads(line[len("RESULT_JSON:"):])
                break
        if parsed is None:
            raise RuntimeError(f"Failed to parse RESULT_JSON.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        runs.append(parsed)

    if repeats == 1:
        return runs[0]

    # Pick median run by training wall time and attach std
    runs_sorted = sorted(runs, key=lambda r: r["t_train_wall_s"])
    med = dict(runs_sorted[len(runs_sorted) // 2])
    train_times = [r["t_train_wall_s"] for r in runs]
    med["t_train_std_s"] = round(float(np.std(train_times)), 4)
    med["t_train_runs_s"] = train_times
    return med


def exp1_pure_python_vs_numba():
    """Experiment 1a: Contrast uncompiled Pure Python interpreter vs Numba JIT (compiler acceleration)."""
    print("\n[EXP 1a] Pure Python vs Numba JIT (N=20,000, 8 trees, max_depth=10)...")
    X_tr, y_tr, X_te, y_te, K = generate_synthetic_dataset(n_samples=25_000, n_features=20, n_classes=5, seed=42)
    edges = compute_bin_edges(X_tr, n_bins=64, subsample=20_000, seed=42)
    Xb_T = quantize_feature_major(X_tr, edges)
    Xb_te = quantize_row_major(X_te, edges)

    t0 = time.perf_counter()
    trees = train_pure_python_rf(Xb_T, y_tr, n_trees=8, max_depth=10, n_bins=64, n_classes=K, seed=42)
    t_py_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    proba = np.zeros((X_te.shape[0], K), dtype=np.float64)
    for tr in trees:
        proba += tr.predict_proba_sum(Xb_te)
    t_py_pred = time.perf_counter() - t0
    acc_py = float(accuracy_score(y_te, np.argmax(proba, axis=1)))

    # Equivalent Numba 1-rank, 1-thread run
    res_nb = run_mpi_job(
        ranks=1, numba_threads=1, n_samples=25_000, n_trees=8, max_depth=10,
        data_mode="bcast", parallel_mode="seq", repeats=3
    )

    out = {
        "n_train": int(X_tr.shape[0]),
        "n_test": int(X_te.shape[0]),
        "n_trees": 8,
        "max_depth": 10,
        "pure_python_train_s": round(t_py_train, 4),
        "pure_python_pred_s": round(t_py_pred, 4),
        "pure_python_accuracy": round(acc_py, 5),
        "numba_seq_train_s": res_nb["t_train_wall_s"],
        "numba_seq_pred_s": res_nb["t_pred_wall_s"],
        "numba_seq_accuracy": res_nb["accuracy"],
        "compiler_speedup_train": round(t_py_train / max(1e-6, res_nb["t_train_wall_s"]), 2),
        "compiler_speedup_pred": round(t_py_pred / max(1e-6, res_nb["t_pred_wall_s"]), 2),
    }
    print(f"  Pure Python train={out['pure_python_train_s']}s vs Numba JIT train={out['numba_seq_train_s']}s "
          f"-> Compiler speedup = {out['compiler_speedup_train']}x")
    return out


def exp1b_vs_sklearn():
    """Experiment 1b: Accuracy & Execution Time comparison vs scikit-learn on Synthetic 400k & Covertype 581k."""
    print("\n[EXP 1b] Comparing MPI+Numba vs scikit-learn on Synthetic 400k & UCI Covertype 581k...")
    results = {}

    for ds_name, ds_cfg in [
        ("synthetic_400k", {"dataset": "synthetic", "n_samples": 400_000, "n_trees": 64, "max_depth": 12}),
        ("covtype_581k", {"dataset": "covtype", "n_samples": 581_012, "n_trees": 64, "max_depth": 14}),
    ]:
        if ds_cfg["dataset"] == "covtype":
            X_tr, y_tr, X_te, y_te, K = load_covertype_uci(COVTYPE_PATH, test_ratio=0.2, seed=42)
        else:
            X_tr, y_tr, X_te, y_te, K = generate_synthetic_dataset(
                n_samples=ds_cfg["n_samples"], n_features=20, n_classes=5, test_ratio=0.2, seed=42
            )

        sk_runs = {}
        for n_jobs in [1, 4, 8]:
            clf = RandomForestClassifier(
                n_estimators=ds_cfg["n_trees"],
                max_depth=ds_cfg["max_depth"],
                min_samples_split=10,
                min_samples_leaf=5,
                max_features="sqrt",
                n_jobs=n_jobs,
                random_state=42,
            )
            t0 = time.perf_counter()
            clf.fit(X_tr, y_tr)
            t_fit = time.perf_counter() - t0
            t0 = time.perf_counter()
            y_pred = clf.predict(X_te)
            t_pred = time.perf_counter() - t0
            acc = float(accuracy_score(y_te, y_pred))
            f1 = float(f1_score(y_te, y_pred, average="macro"))
            sk_runs[f"n_jobs_{n_jobs}"] = {
                "train_s": round(t_fit, 4),
                "pred_s": round(t_pred, 4),
                "accuracy": round(acc, 5),
                "macro_f1": round(f1, 5),
            }
            print(f"  [{ds_name}] sklearn (n_jobs={n_jobs}): train={t_fit:.2f}s, pred={t_pred:.2f}s, acc={acc:.4f}")

        # Our MPI + Numba runs (P=1, 4, 8 pure MPI & 2x4 hybrid)
        ours = {}
        for label, P, T, pmode in [
            ("mpi_1x1", 1, 1, "seq"),
            ("mpi_4x1", 4, 1, "seq"),
            ("mpi_8x1", 8, 1, "seq"),
            ("hybrid_2x4", 2, 4, "tree_par"),
            ("hybrid_4x2", 4, 2, "tree_par"),
        ]:
            r = run_mpi_job(
                ranks=P, numba_threads=T, dataset=ds_cfg["dataset"],
                n_samples=ds_cfg["n_samples"], n_trees=ds_cfg["n_trees"],
                max_depth=ds_cfg["max_depth"], n_bins=64,
                data_mode="shm", schedule="static", parallel_mode=pmode, repeats=2,
            )
            ours[label] = r
            print(f"  [{ds_name}] ours ({label}): train={r['t_train_wall_s']:.2f}s, "
                  f"bin={r['t_binning_s']:.2f}s, acc={r['accuracy']:.4f}, md5={r['pred_checksum']}")

        results[ds_name] = {"sklearn": sk_runs, "ours": ours}

    return results


def exp2_strong_scaling():
    """Experiment 2: Strong Scaling across dataset sizes (100k, 200k, 400k, 800k + Covertype 581k)."""
    print("\n[EXP 2] Strong Scaling Analysis (P = 1, 2, 4, 6, 8)...")
    sizes = [100_000, 200_000, 400_000, 800_000]
    rank_list = [1, 2, 4, 6, 8]
    strong = {}

    for N in sizes:
        key = f"synthetic_{N // 1000}k"
        strong[key] = []
        t1 = None
        for P in rank_list:
            r = run_mpi_job(
                ranks=P, numba_threads=1, dataset="synthetic",
                n_samples=N, n_trees=64, max_depth=12, n_bins=64,
                data_mode="shm", schedule="static", parallel_mode="seq", repeats=3,
            )
            if P == 1:
                t1 = r["t_train_wall_s"]
            r["speedup_train"] = round(t1 / r["t_train_wall_s"], 4)
            r["efficiency_train"] = round(r["speedup_train"] / P, 4)
            strong[key].append(r)
            print(f"  [{key}] P={P}: train={r['t_train_wall_s']:.3f}s (std={r['t_train_std_s']}), "
                  f"S={r['speedup_train']:.2f}x, E={r['efficiency_train']*100:.1f}%, md5={r['pred_checksum']}")

    # Real-world Covertype strong scaling
    strong["covtype_581k"] = []
    t1 = None
    for P in rank_list:
        r = run_mpi_job(
            ranks=P, numba_threads=1, dataset="covtype",
            n_samples=581_012, n_trees=64, max_depth=14, n_bins=64,
            data_mode="shm", schedule="static", parallel_mode="seq", repeats=2,
        )
        if P == 1:
            t1 = r["t_train_wall_s"]
        r["speedup_train"] = round(t1 / r["t_train_wall_s"], 4)
        r["efficiency_train"] = round(r["speedup_train"] / P, 4)
        strong["covtype_581k"].append(r)
        print(f"  [covtype_581k] P={P}: train={r['t_train_wall_s']:.3f}s, "
              f"S={r['speedup_train']:.2f}x, E={r['efficiency_train']*100:.1f}%, md5={r['pred_checksum']}")

    return strong


def exp3_weak_scaling():
    """Experiment 3: Weak Scaling (Gustafson's Law) — Data Weak Scaling & Tree Weak Scaling."""
    print("\n[EXP 3] Weak Scaling Analysis (Gustafson's Law)...")
    rank_list = [1, 2, 4, 8]

    # 3a. Tree Weak Scaling: Fixed N=200k, n_trees = 16 * P (constant 16 trees/rank)
    tree_weak = []
    t1_tree = None
    for P in rank_list:
        r = run_mpi_job(
            ranks=P, numba_threads=1, dataset="synthetic",
            n_samples=200_000, n_trees=16 * P, max_depth=12, n_bins=64,
            data_mode="shm", schedule="static", parallel_mode="seq", repeats=3,
        )
        if P == 1:
            t1_tree = r["t_train_wall_s"]
        r["weak_efficiency"] = round(t1_tree / r["t_train_wall_s"], 4)
        r["gustafson_scaled_speedup"] = round(P * r["weak_efficiency"], 4)
        tree_weak.append(r)
        print(f"  [Tree Weak] P={P}, trees={16*P}: train={r['t_train_wall_s']:.3f}s, "
              f"E_weak={r['weak_efficiency']*100:.1f}%")

    # 3b. Data Weak Scaling: Fixed n_trees=32, N = 100,000 * P (constant work/rank)
    data_weak = []
    t1_data = None
    for P in rank_list:
        r = run_mpi_job(
            ranks=P, numba_threads=1, dataset="synthetic",
            n_samples=100_000 * P, n_trees=32, max_depth=12, n_bins=64,
            data_mode="shm", schedule="static", parallel_mode="seq", repeats=3,
        )
        if P == 1:
            t1_data = r["t_train_wall_s"]
        r["weak_efficiency"] = round(t1_data / r["t_train_wall_s"], 4)
        r["gustafson_scaled_speedup"] = round(P * r["weak_efficiency"], 4)
        data_weak.append(r)
        print(f"  [Data Weak] P={P}, N={100_000*P}: train={r['t_train_wall_s']:.3f}s, "
              f"E_weak={r['weak_efficiency']*100:.1f}%")

    return {"tree_weak_scaling": tree_weak, "data_weak_scaling": data_weak}


def exp4_hybrid_and_oversubscription():
    """Experiment 4: Hybrid Matrix (P x T), Coarse vs Fine Granularity, & Oversubscription Trap."""
    print("\n[EXP 4] Hybrid Matrix (P x T), Coarse vs Fine Granularity & Oversubscription...")
    # N=400,000, n_trees=64, max_depth=12
    configs = [
        # (label, P, T, parallel_mode, category)
        ("1x1 (Baseline)", 1, 1, "seq", "baseline"),
        ("2x1 (Pure MPI)", 2, 1, "seq", "pure_mpi"),
        ("4x1 (Pure MPI)", 4, 1, "seq", "pure_mpi"),
        ("8x1 (Pure MPI)", 8, 1, "seq", "pure_mpi"),
        ("1x2 (Pure Numba)", 1, 2, "tree_par", "pure_numba"),
        ("1x4 (Pure Numba)", 1, 4, "tree_par", "pure_numba"),
        ("1x8 (Pure Numba)", 1, 8, "tree_par", "pure_numba"),
        ("2x2 (Hybrid-A Tree)", 2, 2, "tree_par", "hybrid_coarse"),
        ("2x4 (Hybrid-A Tree)", 2, 4, "tree_par", "hybrid_coarse"),
        ("4x2 (Hybrid-A Tree)", 4, 2, "tree_par", "hybrid_coarse"),
        ("2x2 (Hybrid-B Feat)", 2, 2, "feat_par", "hybrid_fine"),
        ("4x2 (Hybrid-B Feat)", 4, 2, "feat_par", "hybrid_fine"),
        ("4x4 (Oversub 16w)", 4, 4, "tree_par", "oversubscription"),
        ("4x8 (Oversub 32w)", 4, 8, "tree_par", "oversubscription"),
        ("8x4 (Oversub 32w)", 8, 4, "tree_par", "oversubscription"),
    ]

    results = []
    t1 = None
    for label, P, T, pmode, cat in configs:
        r = run_mpi_job(
            ranks=P, numba_threads=T, dataset="synthetic",
            n_samples=400_000, n_trees=64, max_depth=12, n_bins=64,
            data_mode="shm", schedule="static", parallel_mode=pmode, repeats=3,
        )
        if P == 1 and T == 1:
            t1 = r["t_train_wall_s"]
        r["label"] = label
        r["category"] = cat
        r["speedup_train"] = round(t1 / r["t_train_wall_s"], 4)
        results.append(r)
        print(f"  {label:22s}: train={r['t_train_wall_s']:.3f}s, S={r['speedup_train']:.2f}x, "
              f"USS={r['uss_final_total_mb']:.0f}MB, md5={r['pred_checksum']}")

    return results


def exp5_memory_and_scheduling():
    """Experiment 5: Memory footprint (Bcast vs MPI-3 SHM) & Scheduling (Static vs Dynamic RMA)."""
    print("\n[EXP 5] Memory (Bcast vs MPI-3 SHM) & Scheduling (Static vs Dynamic RMA)...")

    # 5a. Bcast vs SHM on large Synthetic 800k (D=20) & Covertype 581k (D=54)
    mem_results = []
    for ds_name, ds_arg, N, D in [
        ("synthetic_800k", "synthetic", 800_000, 20),
        ("covtype_581k", "covtype", 581_012, 54),
    ]:
        for mode in ["bcast", "shm"]:
            for P in [1, 2, 4, 8]:
                r = run_mpi_job(
                    ranks=P, numba_threads=1, dataset=ds_arg,
                    n_samples=N, n_features=D, n_trees=32, max_depth=12, n_bins=64,
                    data_mode=mode, schedule="static", parallel_mode="seq", repeats=2,
                )
                r["ds_tag"] = ds_name
                mem_results.append(r)
                print(f"  [Mem {ds_name}] mode={mode:5s} P={P}: comm={r['t_comm_data_s']*1000:.1f}ms, "
                      f"USS_dist={r['uss_dist_total_mb']:.1f}MB, RSS_dist={r['rss_dist_total_mb']:.1f}MB")

    # 5b. Static vs Dynamic Master-Worker Scheduling on Covertype (max_depth=14, 64 trees)
    sched_results = []
    for P, sched in [(4, "static"), (4, "dynamic"), (5, "dynamic"), (8, "static"), (8, "dynamic")]:
        r = run_mpi_job(
            ranks=P, numba_threads=1, dataset="covtype",
            n_samples=581_012, n_trees=64, max_depth=14, n_bins=64,
            data_mode="shm", schedule=sched, chunk_size=2, parallel_mode="seq", repeats=3,
        )
        sched_results.append(r)
        print(f"  [Sched covtype] P={P} {sched:7s}: train={r['t_train_wall_s']:.3f}s, "
              f"LIF={r['load_imbalance_factor']:.4f}, trees/rank={r['trees_per_rank']}")

    return {"memory_bcast_vs_shm": mem_results, "scheduling_static_vs_dynamic": sched_results}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_all = time.perf_counter()

    sys_info = {
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_processors": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "os": platform.platform(),
        "python": platform.python_version(),
    }
    print("=== SYSTEM INFO ===", json.dumps(sys_info, indent=2))
    # Pre-cache covtype.npz once so MPI jobs load binary NPZ instantaneously
    print("Pre-caching UCI Forest Covertype binary cache (.npz)...")
    _ = load_covertype_uci(COVTYPE_PATH)
    # Pre-compile all 3 Numba parallel modes once to warm disk cache
    for pm in ("seq", "tree_par", "feat_par"):
        _ = run_mpi_job(ranks=1, numba_threads=2 if pm != "seq" else 1, n_samples=10_000, n_trees=4, max_depth=6, parallel_mode=pm)

    all_data = {
        "system_info": sys_info,
        "exp1a_pure_python_vs_numba": exp1_pure_python_vs_numba(),
        "exp1b_vs_sklearn": exp1b_vs_sklearn(),
        "exp2_strong_scaling": exp2_strong_scaling(),
        "exp3_weak_scaling": exp3_weak_scaling(),
        "exp4_hybrid_and_oversubscription": exp4_hybrid_and_oversubscription(),
        "exp5_memory_and_scheduling": exp5_memory_and_scheduling(),
    }

    out_path = os.path.join(RESULTS_DIR, "benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)

    print(f"\n=== ALL BENCHMARKS COMPLETED in {time.perf_counter() - t_all:.1f}s ===")
    print(f"Saved results to: {out_path}")


if __name__ == "__main__":
    main()
