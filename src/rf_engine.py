"""
2D-HistRF Distributed & Hybrid Parallel Random Forest Engine (mpi4py + Numba).

Architectures (--arch):
  1. model_static   : Model-parallel + static contiguous tree split + (SHM / Bcast)
  2. model_rma      : Model-parallel + lock-free MPI-3 RMA Fetch_and_op atomic pool (all P ranks compute!)
  3. model_mw       : Model-parallel + two-sided Master-Worker (MPI.ANY_SOURCE, Rank 0 master)
  4. data_allreduce : Data-parallel horizontal sharding + distributed quantile binning + batched level-wise MPI.Allreduce
  5. hybrid_2d      : 2D process grid (P_ens x P_data) combining ensemble-level & data-level parallelism
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import psutil
from mpi4py import MPI
from numba import get_num_threads, set_num_threads
from sklearn.metrics import accuracy_score, f1_score

from data_pipeline import (
    DEFAULT_DATA_DIR,
    distributed_quantile_binning,
    generate_synthetic_full,
    generate_synthetic_shard,
    load_covertype_dataset,
    quantize_feature_major,
    quantize_row_major,
    sequential_quantile_binning,
)
from kernels_numba import (
    _splitmix64,
    build_frontier_histograms_par,
    eval_frontier_splits_par,
    generate_tree_seeds,
    pack_csr_from_batches,
    partition_frontier_shards_par,
    predict_proba_blocked_par,
    predict_proba_blocked_seq,
    prepare_frontier_candidates,
    train_forest_data_parallel,
    train_forest_opt,
)


def merge_csr_forests(csr_list, n_classes: int):
    """Merge multiple CSR forest tuples (e.g. from dynamic RMA chunks) into one CSR forest."""
    non_empty = [c for c in csr_list if (c[0].shape[0] - 1) > 0]
    if not non_empty:
        return pack_csr_from_batches([], n_classes)
    if len(non_empty) == 1:
        return non_empty[0]

    total_trees = sum(int(c[0].shape[0] - 1) for c in non_empty)
    total_nodes = sum(int(c[1].shape[0]) for c in non_empty)

    tree_offsets = np.empty(total_trees + 1, dtype=np.int32)
    csr_feat = np.empty(total_nodes, dtype=np.int32)
    csr_thresh = np.empty(total_nodes, dtype=np.uint8)
    csr_left = np.empty(total_nodes, dtype=np.int32)
    csr_right = np.empty(total_nodes, dtype=np.int32)
    csr_probs = np.empty((total_nodes, n_classes), dtype=np.float32)

    t_cur = 0
    n_cur = 0
    tree_offsets[0] = 0
    for toff, cf, cth, cl, cr, cp in non_empty:
        nt = int(toff.shape[0] - 1)
        nn = int(cf.shape[0])
        if nn > 0:
            csr_feat[n_cur : n_cur + nn] = cf
            csr_thresh[n_cur : n_cur + nn] = cth
            csr_left[n_cur : n_cur + nn] = cl
            csr_right[n_cur : n_cur + nn] = cr
            csr_probs[n_cur : n_cur + nn] = cp
        tree_offsets[t_cur + 1 : t_cur + 1 + nt] = toff[1:] + n_cur
        t_cur += nt
        n_cur += nn

    return tree_offsets, csr_feat, csr_thresh, csr_left, csr_right, csr_probs


def build_tree_depths(n_trees: int, max_depth: int, profile: str, seed: int) -> np.ndarray:
    """Create per-tree max_depth array (uniform or deterministically skewed heterogeneous)."""
    if profile == "uniform":
        return np.full(n_trees, max_depth, dtype=np.int32)

    # Skewed heavy-tailed depths in [6, max_depth + 2] to benchmark dynamic load balancing
    palette = np.array(
        [6, 6, 6, 8, 8, 10, max(10, max_depth), min(16, max_depth + 2)],
        dtype=np.int32,
    )
    rng = np.random.default_rng(seed + 7919)
    return rng.choice(palette, size=n_trees, replace=True).astype(np.int32)


def warmup_numba_kernels(arch: str, numba_threads: int, n_bins: int = 256, n_classes: int = 5):
    """Pre-compile Numba JIT kernels on tiny arrays so compile latency is excluded from timing."""
    t0 = MPI.Wtime()
    rng = np.random.default_rng(0)
    X_tiny = rng.standard_normal((128, 6)).astype(np.float32)
    y_tiny = rng.integers(0, n_classes, size=128, dtype=np.uint8)
    Xb_T, Xb_R, _, eff_bins = sequential_quantile_binning(
        X_tiny, X_tiny[:32], n_bins=min(n_bins, 32), sketch_size=128, seed=0
    )
    seeds = generate_tree_seeds(4, base_seed=0)
    depths = np.full(4, 4, dtype=np.int32)

    if arch in ("data_allreduce", "hybrid_2d"):
        csr, _ = train_forest_data_parallel(
            MPI.COMM_SELF, Xb_T, y_tiny, eff_bins, seeds, depths,
            global_row_offset=0, min_samples_split=4, min_samples_leaf=2,
            m_try=2, n_classes=n_classes, batch_size=2, max_frontier=16,
        )
    else:
        csr = train_forest_opt(
            Xb_T, y_tiny, eff_bins, seeds, depths,
            min_samples_split=4, min_samples_leaf=2, m_try=2,
            n_classes=n_classes, numba_threads=numba_threads,
            parallel_trees=(numba_threads > 1),
        )

    if numba_threads > 1:
        _ = predict_proba_blocked_par(Xb_R, *csr, n_classes)
    else:
        _ = predict_proba_blocked_seq(Xb_R, *csr, n_classes)

    return MPI.Wtime() - t0


def distribute_model_bcast(comm, X_binned_T, y_train, X_test_binned, eff_bins, meta):
    """Distribute quantized arrays across all ranks using zero-copy uppercase MPI.Bcast."""
    rank = comm.Get_rank()
    meta = comm.bcast(meta, root=0)
    n_train, n_test, n_features, n_classes = meta

    if rank != 0:
        X_binned_T = np.empty((n_features, n_train), dtype=np.uint8)
        y_train = np.empty(n_train, dtype=np.uint8)
        X_test_binned = np.empty((n_test, n_features), dtype=np.uint8)
        eff_bins = np.empty(n_features, dtype=np.int32)

    comm.Bcast(X_binned_T, root=0)
    comm.Bcast(y_train, root=0)
    comm.Bcast(X_test_binned, root=0)
    comm.Bcast(eff_bins, root=0)
    return X_binned_T, y_train, X_test_binned, eff_bins, meta, []


def distribute_model_shm(comm, X_binned_T, y_train, X_test_binned, eff_bins, meta):
    """
    Hierarchical MPI-3 Shared Memory distribution (MPI.Win.Allocate_shared).
    Stores a single shared physical copy per compute node; multi-node safe via leader_comm.
    """
    shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    shm_rank = shm_comm.Get_rank()

    meta = comm.bcast(meta, root=0)
    n_train, n_test, n_features, n_classes = meta

    x_nbytes = n_features * n_train if shm_rank == 0 else 0
    y_nbytes = n_train if shm_rank == 0 else 0
    xt_nbytes = n_test * n_features if shm_rank == 0 else 0
    eb_nbytes = n_features * 4 if shm_rank == 0 else 0

    win_x = MPI.Win.Allocate_shared(x_nbytes, 1, comm=shm_comm)
    win_y = MPI.Win.Allocate_shared(y_nbytes, 1, comm=shm_comm)
    win_xt = MPI.Win.Allocate_shared(xt_nbytes, 1, comm=shm_comm)
    win_eb = MPI.Win.Allocate_shared(eb_nbytes, 4, comm=shm_comm)

    buf_x, _ = win_x.Shared_query(0)
    buf_y, _ = win_y.Shared_query(0)
    buf_xt, _ = win_xt.Shared_query(0)
    buf_eb, _ = win_eb.Shared_query(0)

    X_shm = np.ndarray(buffer=buf_x, dtype=np.uint8, shape=(n_features, n_train))
    y_shm = np.ndarray(buffer=buf_y, dtype=np.uint8, shape=(n_train,))
    Xt_shm = np.ndarray(buffer=buf_xt, dtype=np.uint8, shape=(n_test, n_features))
    eb_shm = np.ndarray(buffer=buf_eb, dtype=np.int32, shape=(n_features,))

    leader_color = 0 if shm_rank == 0 else MPI.UNDEFINED
    leader_comm = comm.Split(leader_color, comm.Get_rank())
    if shm_rank == 0:
        if comm.Get_rank() == 0:
            X_shm[:] = X_binned_T
            y_shm[:] = y_train
            Xt_shm[:] = X_test_binned
            eb_shm[:] = eff_bins
        if leader_comm.Get_size() > 1:
            leader_comm.Bcast(X_shm, root=0)
            leader_comm.Bcast(y_shm, root=0)
            leader_comm.Bcast(Xt_shm, root=0)
            leader_comm.Bcast(eb_shm, root=0)
        leader_comm.Free()

    shm_comm.Barrier()
    return X_shm, y_shm, Xt_shm, eb_shm, meta, [win_x, win_y, win_xt, win_eb, shm_comm]


def _scatter_covertype_to_grid(
    comm, ens_comm, data_comm, ens_id: int, data_id: int,
    p_ens: int, p_data: int, data_dir: str | Path, seed: int,
):
    """
    Load UCI Covertype on global Rank 0 and scatter disjoint 1/P_data shards across
    data_comm (ens_id == 0), then broadcast each shard down its ens_comm column.
    Rank 0 immediately frees the full raw arrays so steady-state memory is 1/P_data.
    """
    rank = comm.Get_rank()
    meta = None
    X_tr_full = y_tr_full = X_te_full = y_te_full = None

    comm.Barrier()
    t_load0 = MPI.Wtime()
    if rank == 0:
        X_tr_full, y_tr_full, X_te_full, y_te_full, n_classes = load_covertype_dataset(
            data_dir=data_dir, test_ratio=0.2, seed=seed
        )
        meta = (
            int(X_tr_full.shape[0]),
            int(X_te_full.shape[0]),
            int(X_tr_full.shape[1]),
            int(n_classes),
        )
    comm.Barrier()
    t_load_s = MPI.Wtime() - t_load0

    t_scat0 = MPI.Wtime()
    meta = comm.bcast(meta, root=0)
    n_train, n_test, n_features, n_classes = meta

    tr_base, tr_rem = n_train // p_data, n_train % p_data
    tr_counts = [tr_base + (1 if d < tr_rem else 0) for d in range(p_data)]
    tr_starts = [sum(tr_counts[:d]) for d in range(p_data)]

    te_base, te_rem = n_test // p_data, n_test % p_data
    te_counts = [te_base + (1 if d < te_rem else 0) for d in range(p_data)]
    te_starts = [sum(te_counts[:d]) for d in range(p_data)]

    my_tr_n = tr_counts[data_id]
    my_te_n = te_counts[data_id]
    my_tr_start = tr_starts[data_id]
    my_tr_end = my_tr_start + my_tr_n
    my_te_start = te_starts[data_id]
    my_te_end = my_te_start + my_te_n

    X_tr_shard = np.empty((my_tr_n, n_features), dtype=np.float32)
    y_tr_shard = np.empty(my_tr_n, dtype=np.uint8)
    X_te_shard = np.empty((my_te_n, n_features), dtype=np.float32)
    y_te_shard = np.empty(my_te_n, dtype=np.uint8)

    if ens_id == 0:
        if p_data == 1:
            X_tr_shard[:] = X_tr_full
            y_tr_shard[:] = y_tr_full
            X_te_shard[:] = X_te_full
            y_te_shard[:] = y_te_full
        else:
            tr_sc_x = [c * n_features for c in tr_counts]
            tr_dp_x = [s * n_features for s in tr_starts]
            te_sc_x = [c * n_features for c in te_counts]
            te_dp_x = [s * n_features for s in te_starts]

            data_comm.Scatterv(
                [X_tr_full.ravel(), tr_sc_x, tr_dp_x, MPI.FLOAT] if rank == 0 else None,
                X_tr_shard.ravel(),
                root=0,
            )
            data_comm.Scatterv(
                [y_tr_full, tr_counts, tr_starts, MPI.UNSIGNED_CHAR] if rank == 0 else None,
                y_tr_shard,
                root=0,
            )
            data_comm.Scatterv(
                [X_te_full.ravel(), te_sc_x, te_dp_x, MPI.FLOAT] if rank == 0 else None,
                X_te_shard.ravel(),
                root=0,
            )
            data_comm.Scatterv(
                [y_te_full, te_counts, te_starts, MPI.UNSIGNED_CHAR] if rank == 0 else None,
                y_te_shard,
                root=0,
            )

        if rank == 0:
            del X_tr_full, y_tr_full, X_te_full, y_te_full

    if p_ens > 1:
        ens_comm.Bcast(X_tr_shard, root=0)
        ens_comm.Bcast(y_tr_shard, root=0)
        ens_comm.Bcast(X_te_shard, root=0)
        ens_comm.Bcast(y_te_shard, root=0)

    comm.Barrier()
    t_scatter_s = MPI.Wtime() - t_scat0

    return (
        X_tr_shard, y_tr_shard, X_te_shard, y_te_shard,
        meta, my_tr_start, my_tr_end, my_te_start, my_te_end, te_counts, te_starts,
        t_load_s, t_scatter_s,
    )


def _measure_memory_mb(proc: psutil.Process):
    rss = proc.memory_info().rss / (1024.0 * 1024.0)
    try:
        uss = proc.memory_full_info().uss / (1024.0 * 1024.0)
    except Exception:
        uss = rss
    return rss, uss


def run_engine(args):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    proc = psutil.Process(os.getpid())

    set_num_threads(args.numba_threads)
    actual_threads = get_num_threads()

    if not (2 <= args.n_bins <= 256):
        raise ValueError(f"--n-bins must be in [2, 256], got {args.n_bins}")

    # Validate 2D process topology
    if args.arch == "hybrid_2d":
        p_ens = args.p_ens
        p_data = args.p_data
        if p_ens * p_data != size:
            raise ValueError(f"For hybrid_2d, p_ens * p_data ({p_ens}*{p_data}) must equal MPI size ({size})")
    elif args.arch == "data_allreduce":
        p_ens = 1
        p_data = size
    else:
        p_ens = size
        p_data = 1

    # 1. JIT Warm-up before timing
    comm.Barrier()
    t_warmup = warmup_numba_kernels(
        args.arch, actual_threads, n_bins=args.n_bins, n_classes=args.n_classes
    )
    comm.Barrier()

    all_seeds = generate_tree_seeds(args.n_trees, base_seed=args.seed)
    all_depths = build_tree_depths(args.n_trees, args.max_depth, args.depth_profile, args.seed)

    t_data_gen = 0.0
    t_binning = 0.0
    t_comm_data = 0.0
    t_allreduce = 0.0
    handles = []
    ens_comm = None
    data_comm = None
    y_test_full = None
    y_test_shard = None
    te_counts = None
    te_starts = None

    # ------------------------------------------------------------------
    # BRANCH A: DATA-PARALLEL OR 2D-HYBRID (HORIZONTAL SHARDING)
    # ------------------------------------------------------------------
    if args.arch in ("data_allreduce", "hybrid_2d"):
        ens_id = rank // p_data
        data_id = rank % p_data
        data_comm = comm.Split(color=ens_id, key=data_id)
        ens_comm = comm.Split(color=data_id, key=ens_id)

        if args.dataset == "covtype":
            (
                X_tr_shard, y_tr_shard, X_te_shard, y_te_shard,
                meta, tr_s, tr_e, te_s, te_e, te_counts, te_starts,
                t_data_gen, t_comm_data,
            ) = _scatter_covertype_to_grid(
                comm, ens_comm, data_comm, ens_id, data_id,
                p_ens, p_data, args.data_dir, args.seed,
            )
        else:
            n_test = int(args.n_samples * 0.2)
            n_train = args.n_samples - n_test
            tr_base, tr_rem = n_train // p_data, n_train % p_data
            tr_s = data_id * tr_base + min(data_id, tr_rem)
            tr_e = tr_s + tr_base + (1 if data_id < tr_rem else 0)

            te_base, te_rem = n_test // p_data, n_test % p_data
            te_counts = [te_base + (1 if d < te_rem else 0) for d in range(p_data)]
            te_starts = [sum(te_counts[:d]) for d in range(p_data)]
            te_s = te_starts[data_id]
            te_e = te_s + te_counts[data_id]

            comm.Barrier()
            t0 = MPI.Wtime()
            X_tr_shard, y_tr_shard = generate_synthetic_shard(
                n_total=args.n_samples, n_features=args.n_features, n_classes=args.n_classes,
                test_ratio=0.2, row_start=tr_s, row_end=tr_e, split="train", seed=args.seed,
            )
            X_te_shard, y_te_shard = generate_synthetic_shard(
                n_total=args.n_samples, n_features=args.n_features, n_classes=args.n_classes,
                test_ratio=0.2, row_start=te_s, row_end=te_e, split="test", seed=args.seed,
            )
            comm.Barrier()
            t_data_gen = MPI.Wtime() - t0
            meta = (n_train, n_test, args.n_features, args.n_classes)

        n_train, n_test, n_features, n_classes = meta
        global_row_offset = tr_s

        # Distributed parallel quantile binning within each data_comm
        comm.Barrier()
        t0 = MPI.Wtime()
        X_local_T, X_test_local, _, eff_bins = distributed_quantile_binning(
            data_comm, X_tr_shard, X_te_shard, n_train, tr_s, tr_e,
            n_bins=args.n_bins, sketch_size=args.sketch_size, seed=args.seed,
        )
        y_local = y_tr_shard
        y_test_shard = y_te_shard
        del X_tr_shard, X_te_shard
        comm.Barrier()
        t_binning = MPI.Wtime() - t0

        rss_dist_mb, uss_dist_mb = _measure_memory_mb(proc)
        m_try = args.max_features if args.max_features > 0 else max(1, int(math.sqrt(n_features)))

        # Assign ensemble tree slice for this ens_id group
        t_base = args.n_trees // p_ens
        t_rem = args.n_trees % p_ens
        tid_s = ens_id * t_base + min(ens_id, t_rem)
        tid_e = tid_s + t_base + (1 if ens_id < t_rem else 0)
        local_seeds = all_seeds[tid_s:tid_e]
        local_depths = all_depths[tid_s:tid_e]
        local_tree_count = len(local_seeds)

        comm.Barrier()
        t_train_start = MPI.Wtime()
        csr_forest, t_allreduce = train_forest_data_parallel(
            data_comm, X_local_T, y_local, eff_bins, local_seeds, local_depths,
            global_row_offset=global_row_offset,
            min_samples_split=args.min_samples_split, min_samples_leaf=args.min_samples_leaf,
            m_try=m_try, n_classes=n_classes,
            batch_size=args.batch_size, max_frontier=args.max_frontier,
        )
        t_rank_train = MPI.Wtime() - t_train_start
        comm.Barrier()
        t_train_wall = MPI.Wtime() - t_train_start

        # Inference on local test shard across local trees
        comm.Barrier()
        t_pred_start = MPI.Wtime()
        if actual_threads > 1:
            local_proba = predict_proba_blocked_par(X_test_local, *csr_forest, n_classes)
        else:
            local_proba = predict_proba_blocked_seq(X_test_local, *csr_forest, n_classes)

        t_red0 = MPI.Wtime()
        ens_proba = (
            np.zeros((X_test_local.shape[0], n_classes), dtype=np.float64)
            if ens_id == 0 else None
        )
        if p_ens > 1:
            ens_comm.Reduce(local_proba, ens_proba, op=MPI.SUM, root=0)
        else:
            ens_proba = local_proba

        # Gather test predictions onto global Rank 0 from ens_id == 0 row
        y_pred_full = np.empty(n_test, dtype=np.uint8) if rank == 0 else None
        if ens_id == 0:
            local_pred_shard = np.argmax(np.round(ens_proba, 11), axis=1).astype(np.uint8)
            if p_data > 1:
                data_comm.Gatherv(
                    local_pred_shard,
                    [y_pred_full, te_counts, te_starts, MPI.UNSIGNED_CHAR] if rank == 0 else None,
                    root=0,
                )
            else:
                y_pred_full[:] = local_pred_shard

        # Gather y_test_full to Rank 0 for metric evaluation
        if ens_id == 0:
            if rank == 0:
                y_test_full = np.empty(n_test, dtype=np.uint8)
            if p_data > 1:
                data_comm.Gatherv(
                    y_test_shard,
                    [y_test_full, te_counts, te_starts, MPI.UNSIGNED_CHAR] if rank == 0 else None,
                    root=0,
                )
            else:
                y_test_full[:] = y_test_shard

        comm.Barrier()
        t_comm_reduce = MPI.Wtime() - t_red0
        t_pred_wall = MPI.Wtime() - t_pred_start

    # ------------------------------------------------------------------
    # BRANCH B: MODEL-PARALLEL (STATIC / LOCK-FREE RMA / MASTER-WORKER)
    # ------------------------------------------------------------------
    else:
        X_binned_T = y_train = X_test_binned = eff_bins = meta = None
        if rank == 0:
            t0 = MPI.Wtime()
            if args.dataset == "covtype":
                X_tr, y_tr, X_te, y_te, n_classes = load_covertype_dataset(
                    data_dir=args.data_dir, test_ratio=0.2, seed=args.seed
                )
            else:
                X_tr, y_tr, X_te, y_te, n_classes = generate_synthetic_full(
                    n_total=args.n_samples, n_features=args.n_features, n_classes=args.n_classes,
                    test_ratio=0.2, seed=args.seed,
                )
            t_data_gen = MPI.Wtime() - t0

            t0 = MPI.Wtime()
            X_binned_T, X_test_binned, _, eff_bins = sequential_quantile_binning(
                X_tr, X_te, n_bins=args.n_bins, sketch_size=args.sketch_size, seed=args.seed
            )
            y_train = y_tr
            y_test_full = y_te
            t_binning = MPI.Wtime() - t0
            meta = (int(X_tr.shape[0]), int(X_te.shape[0]), int(X_tr.shape[1]), int(n_classes))
            del X_tr, X_te

        comm.Barrier()
        t_comm0 = MPI.Wtime()
        if args.data_mode == "shm":
            X_local_T, y_local, X_test_local, eff_bins, meta, handles = distribute_model_shm(
                comm, X_binned_T, y_train, X_test_binned, eff_bins, meta
            )
            if rank == 0:
                del X_binned_T, y_train, X_test_binned
        else:
            X_local_T, y_local, X_test_local, eff_bins, meta, handles = distribute_model_bcast(
                comm, X_binned_T, y_train, X_test_binned, eff_bins, meta
            )
        comm.Barrier()
        t_comm_data = MPI.Wtime() - t_comm0

        n_train, n_test, n_features, n_classes = meta
        rss_dist_mb, uss_dist_mb = _measure_memory_mb(proc)
        m_try = args.max_features if args.max_features > 0 else max(1, int(math.sqrt(n_features)))

        comm.Barrier()
        t_train_start = MPI.Wtime()

        if args.arch == "model_rma" and size > 1:
            # True Lock-Free One-Sided MPI-3 RMA Atomic Counter (all P ranks participate!)
            win_cnt = MPI.Win.Allocate(8 if rank == 0 else 0, disp_unit=8, comm=comm)
            if rank == 0:
                np.frombuffer(win_cnt.tomemory(), dtype=np.int64)[0] = 0
            comm.Barrier()

            inc_arr = np.array([args.chunk_size], dtype=np.int64)
            res_arr = np.array([0], dtype=np.int64)
            csr_chunks = []
            local_tree_count = 0

            while True:
                win_cnt.Lock(0, MPI.LOCK_SHARED)
                win_cnt.Fetch_and_op(inc_arr, res_arr, target_rank=0, target_disp=0, op=MPI.SUM)
                win_cnt.Flush(0)
                win_cnt.Unlock(0)
                tid_s = int(res_arr[0])
                if tid_s >= args.n_trees:
                    break
                tid_e = min(tid_s + args.chunk_size, args.n_trees)
                c_csr = train_forest_opt(
                    X_local_T, y_local, eff_bins,
                    all_seeds[tid_s:tid_e], all_depths[tid_s:tid_e],
                    args.min_samples_split, args.min_samples_leaf, m_try, n_classes,
                    numba_threads=actual_threads, parallel_trees=(actual_threads > 1),
                )
                csr_chunks.append(c_csr)
                local_tree_count += (tid_e - tid_s)

            t_rank_train = MPI.Wtime() - t_train_start
            comm.Barrier()
            t_train_wall = MPI.Wtime() - t_train_start
            win_cnt.Free()
            csr_forest = merge_csr_forests(csr_chunks, n_classes)

        elif args.arch == "model_mw" and size > 1:
            # Classic Two-Sided Master-Worker (Rank 0 coordinator builds 0 trees)
            TAG_REQ, TAG_TASK, TAG_STOP = 10, 11, 12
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
                csr_forest = pack_csr_from_batches([], n_classes)
            else:
                csr_chunks = []
                local_tree_count = 0
                status = MPI.Status()
                while True:
                    comm.send(None, dest=0, tag=TAG_REQ)
                    tid_s, tid_e = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
                    if status.Get_tag() == TAG_STOP or tid_s < 0:
                        break
                    c_csr = train_forest_opt(
                        X_local_T, y_local, eff_bins,
                        all_seeds[tid_s:tid_e], all_depths[tid_s:tid_e],
                        args.min_samples_split, args.min_samples_leaf, m_try, n_classes,
                        numba_threads=actual_threads, parallel_trees=(actual_threads > 1),
                    )
                    csr_chunks.append(c_csr)
                    local_tree_count += (tid_e - tid_s)
                t_rank_train = MPI.Wtime() - t_train_start
                comm.Barrier()
                t_train_wall = MPI.Wtime() - t_train_start
                csr_forest = merge_csr_forests(csr_chunks, n_classes)

        else:
            # Static balanced partitioning (also handles size == 1 for model_rma / model_mw)
            base = args.n_trees // size
            rem = args.n_trees % size
            tid_s = rank * base + min(rank, rem)
            tid_e = tid_s + base + (1 if rank < rem else 0)
            local_tree_count = tid_e - tid_s
            csr_forest = train_forest_opt(
                X_local_T, y_local, eff_bins,
                all_seeds[tid_s:tid_e], all_depths[tid_s:tid_e],
                args.min_samples_split, args.min_samples_leaf, m_try, n_classes,
                numba_threads=actual_threads, parallel_trees=(actual_threads > 1),
            )
            t_rank_train = MPI.Wtime() - t_train_start
            comm.Barrier()
            t_train_wall = MPI.Wtime() - t_train_start

        # Inference + Distributed Soft-Voting Reduce
        comm.Barrier()
        t_pred_start = MPI.Wtime()
        if actual_threads > 1:
            local_proba = predict_proba_blocked_par(X_test_local, *csr_forest, n_classes)
        else:
            local_proba = predict_proba_blocked_seq(X_test_local, *csr_forest, n_classes)

        comm.Barrier()
        t_red0 = MPI.Wtime()
        global_proba = np.zeros((n_test, n_classes), dtype=np.float64) if rank == 0 else None
        comm.Reduce(local_proba, global_proba, op=MPI.SUM, root=0)
        comm.Barrier()
        t_comm_reduce = MPI.Wtime() - t_red0
        t_pred_wall = MPI.Wtime() - t_pred_start

        if rank == 0:
            y_pred_full = np.argmax(np.round(global_proba, 11), axis=1).astype(np.uint8)

    # ------------------------------------------------------------------
    # DIAGNOSTICS, MEMORY ACCOUNTING & CLEANUP
    # ------------------------------------------------------------------
    rss_final_mb, uss_final_mb = _measure_memory_mb(proc)
    forest_nodes_local = int(csr_forest[1].shape[0])
    forest_bytes_local = (
        csr_forest[0].nbytes
        + csr_forest[1].nbytes
        + csr_forest[2].nbytes
        + csr_forest[3].nbytes
        + csr_forest[4].nbytes
        + csr_forest[5].nbytes
    )

    all_train_times = comm.gather(t_rank_train, root=0)
    all_tree_counts = comm.gather(local_tree_count, root=0)
    all_uss_dist = comm.gather(uss_dist_mb, root=0)
    all_uss_final = comm.gather(uss_final_mb, root=0)
    all_rss_dist = comm.gather(rss_dist_mb, root=0)
    all_rss_final = comm.gather(rss_final_mb, root=0)
    max_warmup = comm.reduce(t_warmup, op=MPI.MAX, root=0)
    max_allreduce = comm.reduce(t_allreduce, op=MPI.MAX, root=0)
    max_binning = comm.reduce(t_binning, op=MPI.MAX, root=0)
    max_data_gen = comm.reduce(t_data_gen, op=MPI.MAX, root=0)
    total_forest_mb = comm.reduce(forest_bytes_local / (1024.0 * 1024.0), op=MPI.SUM, root=0)

    # Average nodes per unique tree: in data_allreduce/hybrid_2d, p_data ranks build copies of the same tree
    if args.arch in ("data_allreduce", "hybrid_2d"):
        nodes_to_sum = forest_nodes_local if (rank % p_data == 0) else 0
        total_unique_nodes = comm.reduce(nodes_to_sum, op=MPI.SUM, root=0)
    else:
        total_unique_nodes = comm.reduce(forest_nodes_local, op=MPI.SUM, root=0)

    for h in handles:
        h.Free()
    if data_comm is not None:
        data_comm.Free()
    if ens_comm is not None:
        ens_comm.Free()

    if rank == 0:
        acc = float(accuracy_score(y_test_full, y_pred_full))
        f1 = float(f1_score(y_test_full, y_pred_full, average="macro"))
        pred_md5 = hashlib.md5(y_pred_full.tobytes()).hexdigest()[:12]

        worker_times = (
            all_train_times[1:] if (args.arch == "model_mw" and size > 1) else all_train_times
        )
        mean_train = float(np.mean(worker_times))
        max_train = float(np.max(worker_times))
        min_train = float(np.min(worker_times))
        lif = max_train / mean_train if mean_train > 0 else 1.0

        t_train_comp = max(0.0, t_train_wall - max_allreduce)
        result = {
            "arch": args.arch,
            "dataset": args.dataset,
            "n_samples_total": n_train + n_test,
            "n_train": n_train,
            "n_test": n_test,
            "n_features": n_features,
            "n_classes": n_classes,
            "n_trees": args.n_trees,
            "max_depth": args.max_depth,
            "depth_profile": args.depth_profile,
            "n_bins": args.n_bins,
            "mpi_ranks": size,
            "p_ens": p_ens,
            "p_data": p_data,
            "numba_threads": actual_threads,
            "total_workers": size * actual_threads,
            "data_mode": args.data_mode if args.arch not in ("data_allreduce", "hybrid_2d") else "sharded",
            "t_warmup_s": round(max_warmup, 4),
            "t_data_gen_s": round(max_data_gen, 4),
            "t_binning_s": round(max_binning, 4),
            "t_comm_data_s": round(t_comm_data, 5),
            "t_train_wall_s": round(t_train_wall, 4),
            "t_train_compute_s": round(t_train_comp, 4),
            "t_comm_allreduce_s": round(max_allreduce, 5),
            "t_train_min_s": round(min_train, 4),
            "t_train_mean_s": round(mean_train, 4),
            "t_train_max_s": round(max_train, 4),
            "load_imbalance_factor": round(lif, 4),
            "t_pred_wall_s": round(t_pred_wall, 4),
            "t_comm_reduce_s": round(t_comm_reduce, 5),
            "t_total_pipeline_s": round(max_binning + t_comm_data + t_train_wall + t_pred_wall, 4),
            "avg_nodes_per_tree": round(total_unique_nodes / max(1, args.n_trees), 1),
            "forest_mem_total_mb": round(total_forest_mb, 2),
            "trees_per_rank": all_tree_counts,
            "uss_dist_per_rank_mb": round(float(np.mean(all_uss_dist)), 1),
            "uss_dist_total_mb": round(float(np.sum(all_uss_dist)), 1),
            "uss_final_per_rank_mb": round(float(np.mean(all_uss_final)), 1),
            "uss_final_total_mb": round(float(np.sum(all_uss_final)), 1),
            "rss_dist_total_mb": round(float(np.sum(all_rss_dist)), 1),
            "rss_final_total_mb": round(float(np.sum(all_rss_final)), 1),
            "accuracy": round(acc, 5),
            "macro_f1": round(f1, 5),
            "pred_checksum": pred_md5,
        }

        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
        print("RESULT_JSON:" + json.dumps(result))


def parse_args():
    p = argparse.ArgumentParser(description="2D-HistRF: Hybrid 2D Parallel Random Forest Engine")
    p.add_argument(
        "--arch",
        choices=["model_static", "model_rma", "model_mw", "data_allreduce", "hybrid_2d"],
        default="model_rma",
    )
    p.add_argument("--dataset", choices=["synthetic", "covtype"], default="synthetic")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--n-samples", type=int, default=1_000_000)
    p.add_argument("--n-features", type=int, default=32)
    p.add_argument("--n-classes", type=int, default=8)
    p.add_argument("--n-trees", type=int, default=64)
    p.add_argument("--max-depth", type=int, default=12)
    p.add_argument("--depth-profile", choices=["uniform", "heterogeneous"], default="uniform")
    p.add_argument("--min-samples-split", type=int, default=10)
    p.add_argument("--min-samples-leaf", type=int, default=5)
    p.add_argument("--max-features", type=int, default=0)
    p.add_argument("--n-bins", type=int, default=256)
    p.add_argument("--sketch-size", type=int, default=32_768)
    p.add_argument("--numba-threads", type=int, default=1)
    p.add_argument("--data-mode", choices=["bcast", "shm", "sharded"], default="shm")
    p.add_argument("--chunk-size", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-frontier", type=int, default=256)
    p.add_argument("--p-ens", type=int, default=2)
    p.add_argument("--p-data", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", default="")
    return p.parse_args()


if __name__ == "__main__":
    run_engine(parse_args())
