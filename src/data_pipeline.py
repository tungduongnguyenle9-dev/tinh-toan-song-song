"""
Data loading, deterministic sharded synthetic generation, and bit-exact
distributed quantile binning for 2D-HistRF.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Tuple

import numpy as np
from numba import njit, prange

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_BLOCK_SIZE = 10_000


def _synthetic_model_params(n_features: int, n_classes: int, seed: int):
    """Deterministically build multi-cluster Gaussian mixture parameters."""
    rng = np.random.default_rng(seed)
    n_info = min(16, n_features)
    n_clusters = 4

    # Well-separated multi-modal cluster centers and anisotropic scales
    centers = rng.uniform(-2.6, 2.6, size=(n_classes, n_clusters, n_info)).astype(np.float32)
    scales = rng.uniform(0.85, 1.55, size=(n_classes, n_clusters, n_info)).astype(np.float32)
    proj = rng.normal(0.0, 0.35, size=(n_info, min(8, max(0, n_features - n_info)))).astype(np.float32)
    return n_info, n_clusters, centers, scales, proj


def generate_synthetic_shard(
    n_total: int = 1_000_000,
    n_features: int = 32,
    n_classes: int = 8,
    test_ratio: float = 0.2,
    row_start: int = 0,
    row_end: int | None = None,
    split: str = "train",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a bit-exact deterministic horizontal shard [row_start:row_end)
    of a large-scale non-linear multi-class classification dataset.

    Generating shards across P ranks and concatenating along axis 0 produces
    the exact bit-identical array as generating the full dataset on 1 rank.
    """
    n_test = int(n_total * test_ratio)
    n_train = n_total - n_test

    if split == "train":
        global_offset = 0
        split_len = n_train
    elif split == "test":
        global_offset = n_train
        split_len = n_test
    else:
        raise ValueError(f"Unknown split '{split}'; expected 'train' or 'test'.")

    if row_end is None:
        row_end = split_len
    row_start = max(0, int(row_start))
    row_end = min(split_len, int(row_end))
    n_out = max(0, row_end - row_start)

    if n_out == 0:
        return np.empty((0, n_features), dtype=np.float32), np.empty(0, dtype=np.uint8)

    n_info, n_clusters, centers, scales, proj = _synthetic_model_params(n_features, n_classes, seed)

    X_out = np.empty((n_out, n_features), dtype=np.float32)
    y_out = np.empty(n_out, dtype=np.uint8)

    g_start = global_offset + row_start
    g_end = global_offset + row_end
    blk_start = g_start // SYNTHETIC_BLOCK_SIZE
    blk_end = (g_end - 1) // SYNTHETIC_BLOCK_SIZE

    n_inter = min(8, max(0, n_features - n_info))
    n_noise = max(0, n_features - n_info - n_inter)

    write_pos = 0
    for blk_id in range(blk_start, blk_end + 1):
        blk_g0 = blk_id * SYNTHETIC_BLOCK_SIZE
        blk_g1 = min(n_total, blk_g0 + SYNTHETIC_BLOCK_SIZE)
        blk_len = blk_g1 - blk_g0

        # Deterministic per-block RNG independent of shard boundaries
        blk_rng = np.random.default_rng(np.random.SeedSequence([seed, blk_id]))
        y_blk = blk_rng.integers(0, n_classes, size=blk_len, dtype=np.uint8)
        c_ids = blk_rng.integers(0, n_clusters, size=blk_len)

        X_blk = np.empty((blk_len, n_features), dtype=np.float32)
        noise_info = blk_rng.normal(0.0, 1.0, size=(blk_len, n_info)).astype(np.float32)
        X_blk[:, :n_info] = centers[y_blk, c_ids] + scales[y_blk, c_ids] * noise_info

        # Mild radial shell warp so boundaries are non-axis-aligned
        rad = np.sqrt(np.mean(X_blk[:, :n_info] ** 2, axis=1, keepdims=True)).astype(np.float32)
        X_blk[:, :n_info] += np.float32(0.22) * np.sin(rad * np.float32(1.3))

        if n_inter > 0:
            inter_noise = blk_rng.normal(0.0, 0.45, size=(blk_len, n_inter)).astype(np.float32)
            base_inter = X_blk[:, :n_info] @ proj
            for j in range(n_inter):
                a = j % n_info
                b = (j + 3) % n_info
                X_blk[:, n_info + j] = (
                    base_inter[:, j]
                    + np.float32(0.35) * X_blk[:, a] * X_blk[:, b]
                    + np.float32(0.5) * np.cos(X_blk[:, a])
                    + inter_noise[:, j]
                )

        if n_noise > 0:
            X_blk[:, n_info + n_inter :] = blk_rng.normal(
                0.0, 1.4, size=(blk_len, n_noise)
            ).astype(np.float32)

        lo = max(g_start, blk_g0) - blk_g0
        hi = min(g_end, blk_g1) - blk_g0
        take = hi - lo
        X_out[write_pos : write_pos + take] = X_blk[lo:hi]
        y_out[write_pos : write_pos + take] = y_blk[lo:hi]
        write_pos += take

    return np.ascontiguousarray(X_out, dtype=np.float32), np.ascontiguousarray(y_out, dtype=np.uint8)


def generate_synthetic_full(
    n_total: int = 1_000_000,
    n_features: int = 32,
    n_classes: int = 8,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """Generate full train/test split identically to sharded generation."""
    X_tr, y_tr = generate_synthetic_shard(
        n_total=n_total,
        n_features=n_features,
        n_classes=n_classes,
        test_ratio=test_ratio,
        row_start=0,
        row_end=None,
        split="train",
        seed=seed,
    )
    X_te, y_te = generate_synthetic_shard(
        n_total=n_total,
        n_features=n_features,
        n_classes=n_classes,
        test_ratio=test_ratio,
        row_start=0,
        row_end=None,
        split="test",
        seed=seed,
    )
    return X_tr, y_tr, X_te, y_te, n_classes


def load_covertype_dataset(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Load UCI Forest Covertype (581,012 samples, 54 features, 7 classes 0..6)
    from cached .npz or compressed .data.gz.
    """
    data_path = Path(data_dir)
    npz_path = data_path / "covtype.npz"
    gz_path = data_path / "covtype.data.gz"

    if npz_path.exists():
        with np.load(npz_path) as d:
            X = np.ascontiguousarray(d["X"], dtype=np.float32)
            y = np.ascontiguousarray(d["y"], dtype=np.uint8)
    elif gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="ascii") as f:
            raw = np.loadtxt(f, delimiter=",", dtype=np.float32)
        X = np.ascontiguousarray(raw[:, :-1], dtype=np.float32)
        y = np.ascontiguousarray(raw[:, -1].astype(np.int32) - 1, dtype=np.uint8)
        np.savez(npz_path, X=X, y=y)
    else:
        raise FileNotFoundError(f"Covertype dataset not found at {gz_path} or {npz_path}")

    n_classes = int(y.max()) + 1
    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    n_test = int(X.shape[0] * test_ratio)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    return (
        np.ascontiguousarray(X[train_idx], dtype=np.float32),
        np.ascontiguousarray(y[train_idx], dtype=np.uint8),
        np.ascontiguousarray(X[test_idx], dtype=np.float32),
        np.ascontiguousarray(y[test_idx], dtype=np.uint8),
        n_classes,
    )


def _compute_edges_for_columns(
    X_sketch_cols: np.ndarray,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute quantile bin edges for a subset of features (F_sub, N_sketch).
    Returns:
      edges_sub: float32 (F_sub, n_bins - 1) padded with +inf
      eff_bins_sub: int32 (F_sub,) equal to (#finite_edges + 1), in [1, n_bins]
    """
    if not (2 <= n_bins <= 256):
        raise ValueError(f"n_bins must be in [2, 256] for uint8 quantization, got {n_bins}")

    n_feat_sub = X_sketch_cols.shape[0]
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges_sub = np.full((n_feat_sub, n_bins - 1), np.inf, dtype=np.float32)
    eff_bins_sub = np.empty(n_feat_sub, dtype=np.int32)

    for f in range(n_feat_sub):
        col = X_sketch_cols[f]
        q_vals = np.unique(np.quantile(col, quantiles).astype(np.float32))
        m = min(len(q_vals), n_bins - 1)
        edges_sub[f, :m] = q_vals[:m]
        eff_bins_sub[f] = m + 1

    return edges_sub, eff_bins_sub


@njit(parallel=True, cache=True)
def quantize_feature_major(
    X: np.ndarray,
    edges: np.ndarray,
    eff_bins: np.ndarray,
) -> np.ndarray:
    """Quantize X (N, D) float32 into Feature-Major uint8 (D, N)."""
    n_samples, n_features = X.shape
    out = np.empty((n_features, n_samples), dtype=np.uint8)

    for f in prange(n_features):
        eff_edges = eff_bins[f] - 1
        for i in range(n_samples):
            val = X[i, f]
            lo = 0
            hi = eff_edges
            while lo < hi:
                mid = (lo + hi) >> 1
                if val <= edges[f, mid]:
                    hi = mid
                else:
                    lo = mid + 1
            out[f, i] = np.uint8(lo)

    return out


@njit(parallel=True, cache=True)
def quantize_row_major(
    X: np.ndarray,
    edges: np.ndarray,
    eff_bins: np.ndarray,
) -> np.ndarray:
    """Quantize X (N, D) float32 into Row-Major uint8 (N, D) for fast inference."""
    n_samples, n_features = X.shape
    out = np.empty((n_samples, n_features), dtype=np.uint8)

    for i in prange(n_samples):
        for f in range(n_features):
            val = X[i, f]
            lo = 0
            hi = eff_bins[f] - 1
            while lo < hi:
                mid = (lo + hi) >> 1
                if val <= edges[f, mid]:
                    hi = mid
                else:
                    lo = mid + 1
            out[i, f] = np.uint8(lo)

    return out


def _select_sketch_indices(n_train: int, sketch_size: int, seed: int) -> np.ndarray:
    """Deterministically choose global training row indices for quantile estimation."""
    m = min(int(sketch_size), int(n_train))
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_train, size=m, replace=False)
    idx.sort()
    return idx


def sequential_quantile_binning(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    n_bins: int = 256,
    sketch_size: int = 32_768,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-rank quantile binning producing bit-exact edges matching distributed binning."""
    if not (2 <= n_bins <= 256):
        raise ValueError(f"n_bins must be in [2, 256], got {n_bins}")

    sketch_idx = _select_sketch_indices(X_tr.shape[0], sketch_size, seed)
    X_sketch_T = np.ascontiguousarray(X_tr[sketch_idx].T, dtype=np.float32)
    edges, eff_bins = _compute_edges_for_columns(X_sketch_T, n_bins=n_bins)

    Xb_tr_T = quantize_feature_major(X_tr, edges, eff_bins)
    Xb_te_R = quantize_row_major(X_te, edges, eff_bins)
    return Xb_tr_T, Xb_te_R, edges, eff_bins


def distributed_quantile_binning(
    comm,
    X_tr_shard: np.ndarray,
    X_te_shard: np.ndarray,
    n_train_total: int,
    row_start: int,
    row_end: int,
    n_bins: int = 256,
    sketch_size: int = 32_768,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Distributed parallel quantile binning across a communicator (`comm`):
      1. Each rank extracts its overlap with the deterministic global sketch S.
      2. Feature columns of the sketch are transposed via Alltoallv so each rank
         computes exact quantiles for ~D/P features in parallel.
      3. All ranks share the exact (D, n_bins - 1) bin edges and eff_bins, then
         quantize their own local train/test shards in parallel.

    Guaranteed bit-exact parity with `sequential_quantile_binning` for any P >= 1.
    """
    if not (2 <= n_bins <= 256):
        raise ValueError(f"n_bins must be in [2, 256], got {n_bins}")

    from mpi4py import MPI

    rank = comm.Get_rank()
    size = comm.Get_size()
    n_features = X_tr_shard.shape[1]

    sketch_idx = _select_sketch_indices(n_train_total, sketch_size, seed)
    lo = int(np.searchsorted(sketch_idx, row_start, side="left"))
    hi = int(np.searchsorted(sketch_idx, row_end, side="left"))
    local_sel = sketch_idx[lo:hi] - row_start
    local_sketch_T = np.ascontiguousarray(X_tr_shard[local_sel].T, dtype=np.float32)  # (D, n_loc)
    n_loc = local_sketch_T.shape[1]

    if size == 1:
        edges, eff_bins = _compute_edges_for_columns(local_sketch_T, n_bins=n_bins)
    else:
        # Partition features across ranks
        base_f = n_features // size
        rem_f = n_features % size
        feat_counts = [base_f + (1 if r < rem_f else 0) for r in range(size)]
        feat_starts = [sum(feat_counts[:r]) for r in range(size)]

        all_n_loc = comm.allgather(n_loc)
        total_sketch = sum(all_n_loc)

        # Pack feature chunks contiguously for Alltoallv: (D, n_loc) is already ordered by feature!
        send_counts = np.array([feat_counts[r] * n_loc for r in range(size)], dtype=np.int64)
        send_displs = np.array([feat_starts[r] * n_loc for r in range(size)], dtype=np.int64)

        my_f_count = feat_counts[rank]
        recv_counts = np.array([my_f_count * all_n_loc[r] for r in range(size)], dtype=np.int64)
        recv_displs = np.zeros(size, dtype=np.int64)
        for r in range(1, size):
            recv_displs[r] = recv_displs[r - 1] + recv_counts[r - 1]

        recv_buf = np.empty(my_f_count * total_sketch, dtype=np.float32)
        comm.Alltoallv(
            [local_sketch_T.ravel(), send_counts, send_displs, MPI.FLOAT],
            [recv_buf, recv_counts, recv_displs, MPI.FLOAT],
        )

        # Reassemble (my_f_count, total_sketch) from rank blocks of shape (my_f_count, all_n_loc[r])
        if my_f_count > 0:
            my_cols = np.empty((my_f_count, total_sketch), dtype=np.float32)
            col_off = 0
            for r in range(size):
                cnt_r = all_n_loc[r]
                if cnt_r > 0:
                    start_idx = int(recv_displs[r])
                    end_idx = start_idx + int(recv_counts[r])
                    my_cols[:, col_off : col_off + cnt_r] = recv_buf[start_idx:end_idx].reshape(
                        my_f_count, cnt_r
                    )
                    col_off += cnt_r
            my_edges, my_eff = _compute_edges_for_columns(my_cols, n_bins=n_bins)
        else:
            my_edges = np.empty((0, n_bins - 1), dtype=np.float32)
            my_eff = np.empty(0, dtype=np.int32)

        # Allgatherv edges & eff_bins to all ranks
        edges = np.empty((n_features, n_bins - 1), dtype=np.float32)
        eff_bins = np.empty(n_features, dtype=np.int32)

        edge_counts = np.array([fc * (n_bins - 1) for fc in feat_counts], dtype=np.int64)
        edge_displs = np.array([fs * (n_bins - 1) for fs in feat_starts], dtype=np.int64)
        comm.Allgatherv(
            [my_edges.ravel(), MPI.FLOAT],
            [edges.ravel(), edge_counts, edge_displs, MPI.FLOAT],
        )

        eff_counts = np.array(feat_counts, dtype=np.int64)
        eff_displs = np.array(feat_starts, dtype=np.int64)
        comm.Allgatherv(
            [my_eff, MPI.INT],
            [eff_bins, eff_counts, eff_displs, MPI.INT],
        )

    Xb_tr_shard_T = quantize_feature_major(X_tr_shard, edges, eff_bins)
    Xb_te_shard_R = quantize_row_major(X_te_shard, edges, eff_bins)
    return Xb_tr_shard_T, Xb_te_shard_R, edges, eff_bins
