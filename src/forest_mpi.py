"""
Distributed & Hybrid Parallel Random Forest Classifier using mpi4py + Numba.

Supports:
  - Data distribution:
      * 'bcast': Zero-copy uppercase MPI.Bcast (buffer protocol, no pickle)
      * 'shm'  : Hierarchical MPI-3 Shared Memory (MPI.Win.Allocate_shared) for zero RAM duplication
  - Task scheduling:
      * 'static' : Even static partitioning of n_trees across MPI ranks
      * 'dynamic': Lock-free One-Sided MPI-3 RMA Atomic Counter (MPI.Win.Fetch_and_op)
  - Intra-rank compute backend:
      * 'seq'      : Single-threaded Numba JIT (Pure MPI / T_1 baseline)
      * 'tree_par' : Coarse-grained Numba prange over local trees (Pure Numba / Hybrid-A)
      * 'feat_par' : Fine-grained Numba prange over candidate features per node (Hybrid-B)
  - Distributed Soft-Voting Inference via uppercase MPI.Reduce(MPI.SUM).
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

# Ensure parent directory is importable when launched via mpiexec
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import psutil
from mpi4py import MPI
from numba import set_num_threads, get_num_threads
from sklearn.metrics import accuracy_score, f1_score

from datasets import generate_synthetic_dataset
from tree_numba import (
    compute_bin_edges,
    quantize_feature_major,
    quantize_row_major,
    generate_tree_seeds,
    train_forest_seq,
    train_forest_tree_parallel,
    train_forest_feature_parallel,
    predict_proba_sum_seq,
    predict_proba_sum_parallel,
)


def load_covertype_uci(data_path: str, test_ratio: float = 0.2, seed: int = 42):
    """Load real-world UCI Forest Covertype dataset from cached .npz or .data.gz."""
    npz_path = os.path.join(os.path.dirname(data_path), "covtype.npz")
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        X, y = d["X"], d["y"]
    else:
        import gzip
        with gzip.open(data_path, "rt") as f:
            raw = np.loadtxt(f, delimiter=",", dtype=np.float32)
        X = np.ascontiguousarray(raw[:, :-1], dtype=np.float32)
        y = np.ascontiguousarray(raw[:, -1].astype(np.int32) - 1, dtype=np.int32)
        np.savez(npz_path, X=X, y=y)

    n_classes = int(y.max()) + 1
    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    n_test = int(X.shape[0] * test_ratio)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    return (
        np.ascontiguousarray(X[train_idx]),
        np.ascontiguousarray(y[train_idx]),
        np.ascontiguousarray(X[test_idx]),
        np.ascontiguousarray(y[test_idx]),
        n_classes,
    )


def warmup_numba_kernels(parallel_mode: str, n_bins: int = 64, n_classes: int = 5):
    """Compile Numba kernels on a tiny synthetic array so JIT compile time is excluded from training."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    X_tiny = rng.standard_normal((128, 6)).astype(np.float32)
    y_tiny = rng.integers(0, n_classes, size=128, dtype=np.int32)
    edges = compute_bin_edges(X_tiny, n_bins=n_bins, subsample=128, seed=0)
    Xb_T = quantize_feature_major(X_tiny, edges)
    Xb_R = quantize_row_major(X_tiny[:16], edges)
    seeds = generate_tree_seeds(2, base_seed=0)
    max_nodes = 31

    if parallel_mode == "tree_par":
        f, th, l, r, p, _ = train_forest_tree_parallel(
            Xb_T, y_tiny, seeds, 4, 4, 2, 2, n_bins, n_classes, max_nodes
        )
        _ = predict_proba_sum_parallel(Xb_R, f, th, l, r, p)
    elif parallel_mode == "feat_par":
        f, th, l, r, p, _ = train_forest_feature_parallel(
            Xb_T, y_tiny, seeds, 4, 4, 2, 2, n_bins, n_classes, max_nodes, 32
        )
        _ = predict_proba_sum_parallel(Xb_R, f, th, l, r, p)
    else:
        f, th, l, r, p, _ = train_forest_seq(
            Xb_T, y_tiny, seeds, 4, 4, 2, 2, n_bins, n_classes, max_nodes
        )
        _ = predict_proba_sum_seq(Xb_R, f, th, l, r, p)

    return time.perf_counter() - t0


def distribute_data_bcast(comm, X_binned_T, y_train, X_test_binned, meta):
    """Zero-copy uppercase MPI.Bcast distribution (each rank holds a private copy)."""
    rank = comm.Get_rank()
    meta = comm.bcast(meta, root=0)
    n_train, n_test, n_features, n_classes = meta

    if rank != 0:
        X_binned_T = np.empty((n_features, n_train), dtype=np.uint8)
        y_train = np.empty(n_train, dtype=np.int32)
        X_test_binned = np.empty((n_test, n_features), dtype=np.uint8)

    comm.Bcast(X_binned_T, root=0)
    comm.Bcast(y_train, root=0)
    comm.Bcast(X_test_binned, root=0)
    return X_binned_T, y_train, X_test_binned, meta, []


def distribute_data_shm(comm, X_binned_T, y_train, X_test_binned, meta):
    """
    MPI-3 Shared Memory distribution (MPI.Win.Allocate_shared).
    All MPI ranks on the same physical node share a SINGLE read-only copy of
    X_binned_T, y_train, and X_test_binned in RAM (zero memory duplication).
    """
    shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    shm_rank = shm_comm.Get_rank()

    meta = comm.bcast(meta, root=0)
    n_train, n_test, n_features, n_classes = meta

    # Allocate shared windows on shm_rank == 0 only
    x_nbytes = n_features * n_train if shm_rank == 0 else 0
    y_nbytes = n_train * 4 if shm_rank == 0 else 0
    xt_nbytes = n_test * n_features if shm_rank == 0 else 0

    win_x = MPI.Win.Allocate_shared(x_nbytes, 1, comm=shm_comm)
    win_y = MPI.Win.Allocate_shared(y_nbytes, 4, comm=shm_comm)
    win_xt = MPI.Win.Allocate_shared(xt_nbytes, 1, comm=shm_comm)

    buf_x, _ = win_x.Shared_query(0)
    buf_y, _ = win_y.Shared_query(0)
    buf_xt, _ = win_xt.Shared_query(0)

    X_shm = np.ndarray(buffer=buf_x, dtype=np.uint8, shape=(n_features, n_train))
    y_shm = np.ndarray(buffer=buf_y, dtype=np.int32, shape=(n_train,))
    Xt_shm = np.ndarray(buffer=buf_xt, dtype=np.uint8, shape=(n_test, n_features))

    # Populate shared memory from node leader (supports multi-node via inter-leader comm)
    leader_color = 0 if shm_rank == 0 else MPI.UNDEFINED
    leader_comm = comm.Split(leader_color, comm.Get_rank())
    if shm_rank == 0:
        if comm.Get_rank() == 0:
            X_shm[:] = X_binned_T
            y_shm[:] = y_train
            Xt_shm[:] = X_test_binned
        if leader_comm.Get_size() > 1:
            leader_comm.Bcast(X_shm, root=0)
            leader_comm.Bcast(y_shm, root=0)
            leader_comm.Bcast(Xt_shm, root=0)
        leader_comm.Free()

    shm_comm.Barrier()
    return X_shm, y_shm, Xt_shm, meta, [win_x, win_y, win_xt, shm_comm]


def train_local_trees(
    X_binned_T, y_train, seeds,
    max_depth, min_samples_split, min_samples_leaf,
    max_features, n_bins, n_classes, max_nodes,
    parallel_mode, parallel_cutoff=2048
):
    if len(seeds) == 0:
        return (
            np.empty((0, max_nodes), dtype=np.int32),
            np.empty((0, max_nodes), dtype=np.uint8),
            np.empty((0, max_nodes), dtype=np.int32),
            np.empty((0, max_nodes), dtype=np.int32),
            np.empty((0, max_nodes, n_classes), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    if parallel_mode == "tree_par":
        return train_forest_tree_parallel(
            X_binned_T, y_train, seeds,
            max_depth, min_samples_split, min_samples_leaf,
            max_features, n_bins, n_classes, max_nodes,
        )
    elif parallel_mode == "feat_par":
        return train_forest_feature_parallel(
            X_binned_T, y_train, seeds,
            max_depth, min_samples_split, min_samples_leaf,
            max_features, n_bins, n_classes, max_nodes,
            parallel_cutoff,
        )
    else:
        return train_forest_seq(
            X_binned_T, y_train, seeds,
            max_depth, min_samples_split, min_samples_leaf,
            max_features, n_bins, n_classes, max_nodes,
        )


def run_distributed_rf(args):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    proc = psutil.Process(os.getpid())

    # Explicitly pin Numba threads to prevent oversubscription (or test it intentionally!)
    set_num_threads(args.numba_threads)
    actual_threads = get_num_threads()

    # 1. Warm up Numba JIT kernels before timing
    comm.Barrier()
    t_warmup = warmup_numba_kernels(args.parallel_mode, n_bins=args.n_bins, n_classes=args.n_classes)
    comm.Barrier()

    # 2. Load / generate dataset & quantize on Rank 0
    X_binned_T = None
    y_train = None
    X_test_binned = None
    y_test = None
    meta = None
    t_data_gen = 0.0
    t_binning = 0.0

    if rank == 0:
        t0 = MPI.Wtime()
        if args.dataset == "covtype":
            X_tr, y_tr, X_te, y_te, n_classes = load_covertype_uci(
                args.covtype_path, test_ratio=0.2, seed=args.seed
            )
        else:
            X_tr, y_tr, X_te, y_te, n_classes = generate_synthetic_dataset(
                n_samples=args.n_samples,
                n_features=args.n_features,
                n_classes=args.n_classes,
                test_ratio=0.2,
                seed=args.seed,
            )
        t_data_gen = MPI.Wtime() - t0

        t0 = MPI.Wtime()
        edges = compute_bin_edges(X_tr, n_bins=args.n_bins, subsample=min(100_000, X_tr.shape[0]), seed=args.seed)
        X_binned_T = quantize_feature_major(X_tr, edges)
        X_test_binned = quantize_row_major(X_te, edges)
        y_train = y_tr
        y_test = y_te
        t_binning = MPI.Wtime() - t0

        meta = (int(X_tr.shape[0]), int(X_te.shape[0]), int(X_tr.shape[1]), int(n_classes))
        # Free raw float32 matrices before measuring memory footprint of distributed representation
        del X_tr, X_te

    # 3. Distribute quantized dataset across MPI ranks (Bcast vs MPI-3 Shared Memory)
    comm.Barrier()
    t_comm_start = MPI.Wtime()
    if args.data_mode == "shm":
        X_local_T, y_local, X_test_local, meta, handles = distribute_data_shm(
            comm, X_binned_T, y_train, X_test_binned, meta
        )
        # Rank 0 releases its temporary private copies so only shared window remains
        if rank == 0:
            del X_binned_T, y_train, X_test_binned
    else:
        X_local_T, y_local, X_test_local, meta, handles = distribute_data_bcast(
            comm, X_binned_T, y_train, X_test_binned, meta
        )
    comm.Barrier()
    t_comm_data = MPI.Wtime() - t_comm_start

    n_train, n_test, n_features, n_classes = meta
    max_features = args.max_features if args.max_features > 0 else max(1, int(math.sqrt(n_features)))
    max_nodes = min((1 << (args.max_depth + 1)) - 1, 32767)

    # Measure RSS right after data distribution
    rss_after_dist_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    # Note: on Windows, shared memory pages mapped into each process appear in working set;
    # psutil private working set (uss / private) isolates non-shared memory accurately!
    try:
        mem_full = proc.memory_full_info()
        uss_after_dist_mb = mem_full.uss / (1024.0 * 1024.0)
    except Exception:
        uss_after_dist_mb = rss_after_dist_mb

    # 4. Generate deterministic per-tree seeds (identical for any P, T)
    all_seeds = generate_tree_seeds(args.n_trees, base_seed=args.seed)

    # 5. Parallel Tree Training (Static vs Dynamic MPI-3 RMA)
    comm.Barrier()
    t_train_start = MPI.Wtime()

    if args.schedule == "dynamic" and size > 1:
        # Classic Master-Worker Dynamic Task Pool (MPI.ANY_SOURCE, portable across clusters)
        TAG_REQ = 10
        TAG_TASK = 11
        TAG_STOP = 12

        if rank == 0:
            next_tid = 0
            active_workers = size - 1
            status = MPI.Status()
            while active_workers > 0:
                comm.recv(source=MPI.ANY_SOURCE, tag=TAG_REQ, status=status)
                worker = status.Get_source()
                if next_tid < args.n_trees:
                    end_tid = min(next_tid + args.chunk_size, args.n_trees)
                    comm.send((next_tid, end_tid), dest=worker, tag=TAG_TASK)
                    next_tid = end_tid
                else:
                    comm.send((-1, -1), dest=worker, tag=TAG_STOP)
                    active_workers -= 1
            local_tree_count = 0
            t_rank_train = MPI.Wtime() - t_train_start
            comm.Barrier()
            t_train_wall = MPI.Wtime() - t_train_start
            forest_feat, forest_thresh, forest_left, forest_right, forest_probs, forest_n_nodes = train_local_trees(
                X_local_T, y_local, np.empty(0, dtype=np.uint64),
                args.max_depth, args.min_samples_split, args.min_samples_leaf,
                max_features, args.n_bins, n_classes, max_nodes,
                args.parallel_mode, args.parallel_cutoff,
            )
        else:
            local_f_list, local_th_list, local_l_list, local_r_list, local_p_list, local_nn_list = [], [], [], [], [], []
            local_tree_count = 0
            status = MPI.Status()
            while True:
                comm.send(None, dest=0, tag=TAG_REQ)
                start_tid, end_tid = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
                if status.Get_tag() == TAG_STOP or start_tid < 0:
                    break
                batch_seeds = all_seeds[start_tid:end_tid]
                lf, lth, ll, lr, lp, lnn = train_local_trees(
                    X_local_T, y_local, batch_seeds,
                    args.max_depth, args.min_samples_split, args.min_samples_leaf,
                    max_features, args.n_bins, n_classes, max_nodes,
                    args.parallel_mode, args.parallel_cutoff,
                )
                local_f_list.append(lf)
                local_th_list.append(lth)
                local_l_list.append(ll)
                local_r_list.append(lr)
                local_p_list.append(lp)
                local_nn_list.append(lnn)
                local_tree_count += len(batch_seeds)

            t_rank_train = MPI.Wtime() - t_train_start
            comm.Barrier()
            t_train_wall = MPI.Wtime() - t_train_start

            if local_tree_count > 0:
                forest_feat = np.concatenate(local_f_list, axis=0)
                forest_thresh = np.concatenate(local_th_list, axis=0)
                forest_left = np.concatenate(local_l_list, axis=0)
                forest_right = np.concatenate(local_r_list, axis=0)
                forest_probs = np.concatenate(local_p_list, axis=0)
                forest_n_nodes = np.concatenate(local_nn_list, axis=0)
            else:
                forest_feat, forest_thresh, forest_left, forest_right, forest_probs, forest_n_nodes = train_local_trees(
                    X_local_T, y_local, np.empty(0, dtype=np.uint64),
                    args.max_depth, args.min_samples_split, args.min_samples_leaf,
                    max_features, args.n_bins, n_classes, max_nodes,
                    args.parallel_mode, args.parallel_cutoff,
                )
    else:
        # Static balanced partitioning: remainder distributed 1-by-1 to first (n_trees % size) ranks
        base = args.n_trees // size
        rem = args.n_trees % size
        start_tid = rank * base + min(rank, rem)
        end_tid = start_tid + base + (1 if rank < rem else 0)
        local_seeds = all_seeds[start_tid:end_tid]
        local_tree_count = len(local_seeds)

        forest_feat, forest_thresh, forest_left, forest_right, forest_probs, forest_n_nodes = train_local_trees(
            X_local_T, y_local, local_seeds,
            args.max_depth, args.min_samples_split, args.min_samples_leaf,
            max_features, args.n_bins, n_classes, max_nodes,
            args.parallel_mode, args.parallel_cutoff,
        )
        t_rank_train = MPI.Wtime() - t_train_start
        comm.Barrier()
        t_train_wall = MPI.Wtime() - t_train_start

    # 6. Distributed Soft-Voting Inference + Uppercase MPI.Reduce
    comm.Barrier()
    t_pred_start = MPI.Wtime()
    if args.parallel_mode in ("tree_par", "feat_par") and actual_threads > 1:
        local_proba_sum = predict_proba_sum_parallel(
            X_test_local, forest_feat, forest_thresh, forest_left, forest_right, forest_probs
        )
    else:
        local_proba_sum = predict_proba_sum_seq(
            X_test_local, forest_feat, forest_thresh, forest_left, forest_right, forest_probs
        )
    t_rank_pred = MPI.Wtime() - t_pred_start

    comm.Barrier()
    t_red_start = MPI.Wtime()
    global_proba_sum = np.zeros((n_test, n_classes), dtype=np.float64) if rank == 0 else None
    comm.Reduce(local_proba_sum, global_proba_sum, op=MPI.SUM, root=0)
    comm.Barrier()
    t_comm_reduce = MPI.Wtime() - t_red_start
    t_pred_wall = MPI.Wtime() - t_pred_start

    # Measure peak memory after training + prediction
    rss_final_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    try:
        uss_final_mb = proc.memory_full_info().uss / (1024.0 * 1024.0)
    except Exception:
        uss_final_mb = rss_final_mb

    # Gather profiling diagnostics to Rank 0
    all_train_times = comm.gather(t_rank_train, root=0)
    all_tree_counts = comm.gather(local_tree_count, root=0)
    total_nodes = comm.reduce(int(forest_n_nodes.sum()), op=MPI.SUM, root=0)
    total_rss_dist = comm.reduce(rss_after_dist_mb, op=MPI.SUM, root=0)
    total_uss_dist = comm.reduce(uss_after_dist_mb, op=MPI.SUM, root=0)
    total_rss_final = comm.reduce(rss_final_mb, op=MPI.SUM, root=0)
    total_uss_final = comm.reduce(uss_final_mb, op=MPI.SUM, root=0)
    max_warmup = comm.reduce(t_warmup, op=MPI.MAX, root=0)

    # Free MPI-3 shared memory handles cleanly
    for h in handles:
        h.Free()

    if rank == 0:
        y_pred = np.argmax(global_proba_sum, axis=1).astype(np.int32)
        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro"))
        pred_md5 = hashlib.md5(y_pred.tobytes()).hexdigest()[:12]

        worker_times = all_train_times[1:] if (args.schedule == "dynamic" and size > 1) else all_train_times
        mean_train = float(np.mean(worker_times))
        max_train = float(np.max(worker_times))
        min_train = float(np.min(worker_times))
        lif = max_train / mean_train if mean_train > 0 else 1.0

        result = {
            "dataset": args.dataset,
            "n_samples_total": n_train + n_test,
            "n_train": n_train,
            "n_test": n_test,
            "n_features": n_features,
            "n_classes": n_classes,
            "n_trees": args.n_trees,
            "max_depth": args.max_depth,
            "n_bins": args.n_bins,
            "mpi_ranks": size,
            "numba_threads": actual_threads,
            "total_workers": size * actual_threads,
            "data_mode": args.data_mode,
            "schedule": args.schedule,
            "parallel_mode": args.parallel_mode,
            "t_warmup_s": round(max_warmup, 4),
            "t_data_gen_s": round(t_data_gen, 4),
            "t_binning_s": round(t_binning, 4),
            "t_comm_data_s": round(t_comm_data, 5),
            "t_train_wall_s": round(t_train_wall, 4),
            "t_train_min_s": round(min_train, 4),
            "t_train_mean_s": round(mean_train, 4),
            "t_train_max_s": round(max_train, 4),
            "load_imbalance_factor": round(lif, 4),
            "t_pred_wall_s": round(t_pred_wall, 4),
            "t_comm_reduce_s": round(t_comm_reduce, 5),
            "t_total_pipeline_s": round(t_binning + t_comm_data + t_train_wall + t_pred_wall, 4),
            "avg_nodes_per_tree": round(total_nodes / max(1, args.n_trees), 1),
            "trees_per_rank": all_tree_counts,
            "rss_dist_total_mb": round(total_rss_dist, 1),
            "uss_dist_total_mb": round(total_uss_dist, 1),
            "rss_final_total_mb": round(total_rss_final, 1),
            "uss_final_total_mb": round(total_uss_final, 1),
            "accuracy": round(acc, 5),
            "macro_f1": round(f1, 5),
            "pred_checksum": pred_md5,
        }

        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
        print("RESULT_JSON:" + json.dumps(result))


def parse_args():
    p = argparse.ArgumentParser(description="Hybrid MPI + Numba Parallel Random Forest")
    p.add_argument("--dataset", choices=["synthetic", "covtype"], default="synthetic")
    p.add_argument("--covtype-path", default=r"D:\Tính toán song song\data\covtype.data.gz")
    p.add_argument("--n-samples", type=int, default=400_000)
    p.add_argument("--n-features", type=int, default=20)
    p.add_argument("--n-classes", type=int, default=5)
    p.add_argument("--n-trees", type=int, default=64)
    p.add_argument("--max-depth", type=int, default=12)
    p.add_argument("--min-samples-split", type=int, default=10)
    p.add_argument("--min-samples-leaf", type=int, default=5)
    p.add_argument("--max-features", type=int, default=0)
    p.add_argument("--n-bins", type=int, default=64)
    p.add_argument("--numba-threads", type=int, default=1)
    p.add_argument("--data-mode", choices=["bcast", "shm"], default="bcast")
    p.add_argument("--schedule", choices=["static", "dynamic"], default="static")
    p.add_argument("--chunk-size", type=int, default=2)
    p.add_argument("--parallel-mode", choices=["seq", "tree_par", "feat_par"], default="seq")
    p.add_argument("--parallel-cutoff", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", default="")
    return p.parse_args()


if __name__ == "__main__":
    run_distributed_rf(parse_args())
