"""
Automated Correctness, Determinism & Parity Test Suite for 2D-HistRF.

Verifies:
  1. Bit-exact sharded synthetic data generation and distributed quantile binning.
  2. Exact node-for-node equivalence of Histogram Subtraction (`bytree`).
  3. Universal bit-exact MD5 parity across all 5 parallel architectures:
     model_static, model_rma, model_mw, data_allreduce, and hybrid_2d.
  4. Lock-free MPI-3 RMA Fetch_and_op full tree coverage (including Rank 0).
  5. Cache-blocked sequential vs parallel inference parity & boundary checks.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"
ENGINE_SCRIPT = SRC_DIR / "rf_engine.py"
sys.path.insert(0, str(SRC_DIR))

from data_pipeline import (
    generate_synthetic_full,
    generate_synthetic_shard,
    load_covertype_dataset,
    sequential_quantile_binning,
)
from kernels_numba import (
    generate_tree_seeds,
    predict_proba_blocked_par,
    predict_proba_blocked_seq,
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
    raise FileNotFoundError("mpiexec not found in PATH or alongside python executable")


def _run_engine_mpi(ranks: int, extra_args: list[str]) -> dict:
    mpiexec = _find_mpiexec()
    cmd = [mpiexec, "-n", str(ranks), sys.executable, str(ENGINE_SCRIPT)] + extra_args
    env = os.environ.copy()
    nb_threads = "1"
    if "--numba-threads" in extra_args:
        idx = extra_args.index("--numba-threads")
        if idx + 1 < len(extra_args):
            nb_threads = extra_args[idx + 1]
    env["NUMBA_NUM_THREADS"] = nb_threads
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    env["PRTE_MCA_rmaps_default_mapping_policy"] = ":OVERSUBSCRIBE"
    env["OMPI_MCA_mpi_yield_when_idle"] = "1"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    for raw_line in proc.stdout.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_line).strip()
        if "RESULT_JSON:" in line:
            payload = line.split("RESULT_JSON:", 1)[1].strip()
            return json.loads(payload)
    raise AssertionError(f"Missing RESULT_JSON in output.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def test_sharded_synthetic_data_exact():
    N, D, K = 35_000, 32, 8
    X_tr_full, y_tr_full, X_te_full, y_te_full, _ = generate_synthetic_full(N, D, K, seed=123)
    n_tr = X_tr_full.shape[0]
    cuts = [0, n_tr // 4, n_tr // 2 + 17, (3 * n_tr) // 4, n_tr]
    xs, ys = [], []
    for s, e in zip(cuts[:-1], cuts[1:]):
        xi, yi = generate_synthetic_shard(N, D, K, 0.2, s, e, split="train", seed=123)
        xs.append(xi)
        ys.append(yi)
    assert np.array_equal(np.vstack(xs), X_tr_full)
    assert np.array_equal(np.concatenate(ys), y_tr_full)

    n_te = X_te_full.shape[0]
    xt1, yt1 = generate_synthetic_shard(N, D, K, 0.2, 0, n_te // 2, split="test", seed=123)
    xt2, yt2 = generate_synthetic_shard(N, D, K, 0.2, n_te // 2, n_te, split="test", seed=123)
    assert np.array_equal(np.vstack([xt1, xt2]), X_te_full)
    assert np.array_equal(np.concatenate([yt1, yt2]), y_te_full)


def test_histogram_subtraction_exactness():
    X_tr, y_tr, X_te, y_te, K = generate_synthetic_full(20_000, 24, 6, seed=7)
    Xb_T, Xb_te, _, eff_bins = sequential_quantile_binning(X_tr, X_te, n_bins=256, seed=7)
    seeds = generate_tree_seeds(8, base_seed=7)

    csr_direct = train_forest_subspace_subtract(
        Xb_T, y_tr, eff_bins, seeds, max_depth=10,
        min_samples_split=10, min_samples_leaf=5, m_tree=8, n_classes=K, use_subtraction=False,
    )
    csr_sub = train_forest_subspace_subtract(
        Xb_T, y_tr, eff_bins, seeds, max_depth=10,
        min_samples_split=10, min_samples_leaf=5, m_tree=8, n_classes=K, use_subtraction=True,
    )
    for a, b in zip(csr_direct, csr_sub):
        assert np.array_equal(a, b)

    p1 = predict_proba_blocked_seq(Xb_te, *csr_direct, K)
    p2 = predict_proba_blocked_par(Xb_te, *csr_sub, K)
    assert np.allclose(p1, p2, atol=1e-12)


def test_nbins_validation():
    X_tr, _, X_te, _, _ = generate_synthetic_full(1000, 8, 3, seed=1)
    with pytest.raises(ValueError, match="n_bins"):
        sequential_quantile_binning(X_tr, X_te, n_bins=512, seed=1)


def test_universal_bit_exact_md5_across_all_architectures():
    """
    Every architecture (model_static, model_rma, model_mw, data_allreduce, hybrid_2d)
    and thread count must produce identical nodes, accuracy, F1, and MD5 checksum.
    """
    common = [
        "--dataset", "synthetic",
        "--n-samples", "30000",
        "--n-features", "24",
        "--n-classes", "6",
        "--n-trees", "16",
        "--max-depth", "10",
        "--n-bins", "256",
        "--seed", "42",
    ]
    configs = [
        (1, ["--arch", "model_static", "--data-mode", "bcast", "--numba-threads", "1"]),
        (2, ["--arch", "model_static", "--data-mode", "shm", "--numba-threads", "2"]),
        (4, ["--arch", "model_static", "--data-mode", "shm", "--numba-threads", "1"]),
        (4, ["--arch", "model_rma", "--data-mode", "shm", "--chunk-size", "1", "--numba-threads", "1"]),
        (3, ["--arch", "model_mw", "--data-mode", "shm", "--chunk-size", "2", "--numba-threads", "1"]),
        (1, ["--arch", "data_allreduce", "--numba-threads", "2", "--batch-size", "4"]),
        (2, ["--arch", "data_allreduce", "--numba-threads", "2", "--batch-size", "4"]),
        (4, ["--arch", "data_allreduce", "--numba-threads", "1", "--batch-size", "4"]),
        (4, ["--arch", "hybrid_2d", "--p-ens", "2", "--p-data", "2", "--numba-threads", "2", "--batch-size", "4"]),
    ]

    ref = None
    for ranks, extra in configs:
        res = _run_engine_mpi(ranks, common + extra)
        if ref is None:
            ref = res
        assert res["pred_checksum"] == ref["pred_checksum"], f"MD5 mismatch for {ranks} {extra}"
        assert res["accuracy"] == ref["accuracy"], f"Accuracy mismatch for {ranks} {extra}"
        assert res["macro_f1"] == ref["macro_f1"], f"F1 mismatch for {ranks} {extra}"
        assert res["avg_nodes_per_tree"] == ref["avg_nodes_per_tree"], f"Nodes mismatch for {ranks} {extra}"

        if res["arch"] == "model_rma":
            assert sum(res["trees_per_rank"]) == 16
            assert res["trees_per_rank"][0] > 0, "Rank 0 must compute in Lock-Free RMA!"
        if res["arch"] == "model_mw":
            assert sum(res["trees_per_rank"]) == 16
            assert res["trees_per_rank"][0] == 0


def test_covertype_and_heterogeneous_depths_parity():
    if not (DATA_DIR / "covtype.data.gz").exists() and not (DATA_DIR / "covtype.npz").exists():
        pytest.skip("Covertype dataset not present")

    common = [
        "--dataset", "covtype",
        "--n-trees", "16",
        "--max-depth", "12",
        "--depth-profile", "heterogeneous",
        "--n-bins", "256",
        "--seed", "42",
    ]
    r_stat = _run_engine_mpi(4, common + ["--arch", "model_static", "--data-mode", "shm"])
    r_rma = _run_engine_mpi(4, common + ["--arch", "model_rma", "--data-mode", "shm", "--chunk-size", "1"])
    r_data = _run_engine_mpi(4, common + ["--arch", "data_allreduce", "--batch-size", "4"])
    r_h2d = _run_engine_mpi(4, common + ["--arch", "hybrid_2d", "--p-ens", "2", "--p-data", "2", "--batch-size", "4"])

    for r in (r_rma, r_data, r_h2d):
        assert r["pred_checksum"] == r_stat["pred_checksum"]
        assert r["avg_nodes_per_tree"] == r_stat["avg_nodes_per_tree"]
        assert r["accuracy"] == r_stat["accuracy"]
    assert sum(r_rma["trees_per_rank"]) == 16 and r_rma["trees_per_rank"][0] > 0
