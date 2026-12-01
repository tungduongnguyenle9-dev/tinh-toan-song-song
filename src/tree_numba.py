"""
High-Performance Numba JIT Histogram-based CART Decision Tree & Random Forest Kernels.

Key HPC Optimizations:
  1. Feature-Major (Column-Major) Quantized Matrix X_binned_T of shape (D, N), dtype uint8:
     - Reduces memory footprint by 4x (vs float32) / 8x (vs float64).
     - Sequential cache-friendly reads per candidate feature during histogram construction.
  2. Structure of Arrays (SoA) Flat Tree Storage:
     - Eliminates Python object allocation, pointer chasing, and GIL overhead.
     - Directly serializable / zero-copy compatible with MPI buffers.
  3. L1-Cache Histogram Split Finding:
     - Complexity O(n_node + B * K) per candidate feature instead of O(n_node * log(n_node)).
  4. In-Place Two-Pointer Sample Partitioning & Fixed-Depth Iterative DFS Stack:
     - Zero dynamic heap allocation per tree node; bounded stack depth <= max_depth + 2.
  5. Pure Thread-Safe SplitMix64 / XorShift64* PRNG seeded per tree via SeedSequence:
     - Guarantees bit-exact determinism regardless of MPI rank count or Numba thread count.
  6. Three Execution Kernels:
     - train_forest_seq: Single-threaded compiled kernel (baseline T_1 and Pure MPI worker).
     - train_forest_tree_parallel: Coarse-grained Numba prange over local trees (Pure Numba & Hybrid-A).
     - train_forest_feature_parallel: Fine-grained Numba prange over candidate features per node (Hybrid-B).
"""

import numpy as np
from numba import njit, prange


# =====================================================================
# 1. QUANTILE BINNING (PRE-PROCESSING)
# =====================================================================

def compute_bin_edges(X: np.ndarray, n_bins: int = 64, subsample: int = 100_000, seed: int = 42) -> np.ndarray:
    """
    Compute quantile bin edges of shape (D, n_bins - 1), dtype float32.
    Unused trailing slots (for low-cardinality / binary features) are filled with +inf
    so binary search works identically across all features.
    """
    n_samples, n_features = X.shape
    if n_samples > subsample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_samples, size=subsample, replace=False)
        X_sub = X[idx]
    else:
        X_sub = X

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.full((n_features, n_bins - 1), np.inf, dtype=np.float32)

    for f in range(n_features):
        col = X_sub[:, f]
        q_vals = np.unique(np.quantile(col, quantiles).astype(np.float32))
        m = min(len(q_vals), n_bins - 1)
        edges[f, :m] = q_vals[:m]

    return np.ascontiguousarray(edges, dtype=np.float32)


@njit(parallel=True, cache=True)
def quantize_feature_major(X: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    Quantize X (N, D) float32 into Feature-Major X_binned_T (D, N) uint8.
    Uses binary search over edges[f, :] parallelized across features.
    """
    n_samples, n_features = X.shape
    n_edges = edges.shape[1]
    X_binned_T = np.empty((n_features, n_samples), dtype=np.uint8)

    for f in prange(n_features):
        # Find effective number of finite edges for feature f
        eff_edges = n_edges
        for e in range(n_edges):
            if np.isinf(edges[f, e]):
                eff_edges = e
                break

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
            X_binned_T[f, i] = np.uint8(lo)

    return X_binned_T


@njit(parallel=True, cache=True)
def quantize_row_major(X: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    Quantize X_test (N_test, D) float32 into Row-Major X_test_binned (N_test, D) uint8
    for cache-friendly sample-by-sample tree traversal during inference.
    """
    n_samples, n_features = X.shape
    n_edges = edges.shape[1]
    eff_arr = np.empty(n_features, dtype=np.int32)
    for f in range(n_features):
        eff = n_edges
        for e in range(n_edges):
            if np.isinf(edges[f, e]):
                eff = e
                break
        eff_arr[f] = eff

    out = np.empty((n_samples, n_features), dtype=np.uint8)
    for i in prange(n_samples):
        for f in range(n_features):
            val = X[i, f]
            lo = 0
            hi = eff_arr[f]
            while lo < hi:
                mid = (lo + hi) >> 1
                if val <= edges[f, mid]:
                    hi = mid
                else:
                    lo = mid + 1
            out[i, f] = np.uint8(lo)

    return out


# =====================================================================
# 2. DETERMINISTIC THREAD-SAFE PRNG (SPLITMIX64)
# =====================================================================

@njit(inline="always")
def _splitmix64(state: np.uint64):
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return state, z


# =====================================================================
# 3. CORE SINGLE-TREE TRAINING (SEQUENTIAL PER TREE)
# =====================================================================

@njit(cache=True, fastmath=True)
def _train_single_tree_into(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    tree_seed: np.uint64,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features: int,
    n_bins: int,
    n_classes: int,
    feat_out: np.ndarray,
    thresh_out: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    probs_out: np.ndarray,
) -> int:
    """
    Build one Histogram-based CART Decision Tree into preallocated SoA arrays.
    Returns total number of allocated nodes in this tree.
    """
    n_features, n_samples = X_binned_T.shape
    max_nodes = feat_out.shape[0]
    rng = tree_seed

    # Bootstrap sample indices (drawn with replacement)
    idx = np.empty(n_samples, dtype=np.int32)
    u_n = np.uint64(n_samples)
    for i in range(n_samples):
        rng, r = _splitmix64(rng)
        idx[i] = np.int32(r % u_n)

    # Scratch arrays allocated once per tree (zero per-node malloc)
    hist = np.empty((n_bins, n_classes), dtype=np.int32)
    parent_counts = np.empty(n_classes, dtype=np.int32)
    left_counts = np.empty(n_classes, dtype=np.int32)
    feat_perm = np.arange(n_features, dtype=np.int32)

    # Iterative DFS stack: (node_id, start, end, depth)
    stack_cap = max_depth + 4
    st_node = np.empty(stack_cap, dtype=np.int32)
    st_start = np.empty(stack_cap, dtype=np.int32)
    st_end = np.empty(stack_cap, dtype=np.int32)
    st_depth = np.empty(stack_cap, dtype=np.int32)

    sp = 0
    st_node[0] = 0
    st_start[0] = 0
    st_end[0] = n_samples
    st_depth[0] = 0
    sp = 1
    next_node_id = 1

    while sp > 0:
        sp -= 1
        node_id = st_node[sp]
        start = st_start[sp]
        end = st_end[sp]
        depth = st_depth[sp]
        n_node = end - start

        # Count class distribution in current node
        for c in range(n_classes):
            parent_counts[c] = 0
        for i in range(start, end):
            parent_counts[y[idx[i]]] += 1

        parent_sq = 0.0
        for c in range(n_classes):
            pc = float(parent_counts[c])
            parent_sq += pc * pc

        inv_n = 1.0 / float(n_node)
        parent_score = parent_sq * inv_n

        # Stopping conditions -> make leaf
        is_pure = (parent_sq >= float(n_node) * float(n_node) - 0.5)
        if (
            depth >= max_depth
            or n_node < min_samples_split
            or is_pure
            or (next_node_id + 2 > max_nodes)
        ):
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        # Partial Fisher-Yates shuffle to sample max_features unique features
        for k in range(max_features):
            rng, r = _splitmix64(rng)
            j = k + int(r % np.uint64(n_features - k))
            tmp = feat_perm[k]
            feat_perm[k] = feat_perm[j]
            feat_perm[j] = tmp

        best_score = parent_score
        best_feat = -1
        best_bin = -1

        # Evaluate candidate features using L1-cache histograms
        for k in range(max_features):
            f = feat_perm[k]
            # Zero histogram
            for b in range(n_bins):
                for c in range(n_classes):
                    hist[b, c] = 0

            # Single linear pass over node's sample indices
            for i in range(start, end):
                s = idx[i]
                hist[X_binned_T[f, s], y[s]] += 1

            # Prefix sum sweep across bins 0 .. n_bins - 2
            for c in range(n_classes):
                left_counts[c] = 0
            n_left = 0

            for b in range(n_bins - 1):
                row_sum = 0
                for c in range(n_classes):
                    v = hist[b, c]
                    left_counts[c] += v
                    row_sum += v
                n_left += row_sum

                if n_left < min_samples_leaf:
                    continue
                n_right = n_node - n_left
                if n_right < min_samples_leaf:
                    break

                lsq = 0.0
                rsq = 0.0
                for c in range(n_classes):
                    lc = float(left_counts[c])
                    rc = float(parent_counts[c] - left_counts[c])
                    lsq += lc * lc
                    rsq += rc * rc

                score = lsq / float(n_left) + rsq / float(n_right)
                if score > best_score + 1e-9:
                    best_score = score
                    best_feat = f
                    best_bin = b

        # If no split improves Gini impurity -> leaf
        if best_feat == -1:
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        # In-place two-pointer partition on idx[start:end]
        lo = start
        hi = end - 1
        while lo <= hi:
            if X_binned_T[best_feat, idx[lo]] <= best_bin:
                lo += 1
            else:
                tmp = idx[lo]
                idx[lo] = idx[hi]
                idx[hi] = tmp
                hi -= 1
        mid = lo

        # Safety check in case of degenerate partition
        if mid <= start or mid >= end:
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        left_id = next_node_id
        right_id = next_node_id + 1
        next_node_id += 2

        feat_out[node_id] = best_feat
        thresh_out[node_id] = np.uint8(best_bin)
        left_out[node_id] = left_id
        right_out[node_id] = right_id

        # Push larger child first so stack depth stays <= max_depth + 2
        if (mid - start) >= (end - mid):
            st_node[sp] = left_id
            st_start[sp] = start
            st_end[sp] = mid
            st_depth[sp] = depth + 1
            sp += 1

            st_node[sp] = right_id
            st_start[sp] = mid
            st_end[sp] = end
            st_depth[sp] = depth + 1
            sp += 1
        else:
            st_node[sp] = right_id
            st_start[sp] = mid
            st_end[sp] = end
            st_depth[sp] = depth + 1
            sp += 1

            st_node[sp] = left_id
            st_start[sp] = start
            st_end[sp] = mid
            st_depth[sp] = depth + 1
            sp += 1

    return next_node_id


# =====================================================================
# 4. FINE-GRAINED FEATURE-PARALLEL SINGLE TREE (HYBRID-B)
# =====================================================================

@njit(parallel=True, cache=True, fastmath=True)
def _eval_features_parallel(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    idx: np.ndarray,
    start: int,
    end: int,
    cand_feats: np.ndarray,
    parent_counts: np.ndarray,
    n_bins: int,
    n_classes: int,
    min_samples_leaf: int,
    hist_3d: np.ndarray,
    scores_out: np.ndarray,
    bins_out: np.ndarray,
):
    """
    Evaluate all candidate features in parallel via Numba prange.
    Each candidate k writes exclusively to hist_3d[k], scores_out[k], bins_out[k].
    """
    m_try = cand_feats.shape[0]
    n_node = end - start

    for k in prange(m_try):
        f = cand_feats[k]
        for b in range(n_bins):
            for c in range(n_classes):
                hist_3d[k, b, c] = 0

        for i in range(start, end):
            s = idx[i]
            hist_3d[k, X_binned_T[f, s], y[s]] += 1

        left_counts = np.zeros(n_classes, dtype=np.int32)
        n_left = 0
        local_best_score = -1.0
        local_best_bin = -1

        for b in range(n_bins - 1):
            row_sum = 0
            for c in range(n_classes):
                v = hist_3d[k, b, c]
                left_counts[c] += v
                row_sum += v
            n_left += row_sum

            if n_left < min_samples_leaf:
                continue
            n_right = n_node - n_left
            if n_right < min_samples_leaf:
                break

            lsq = 0.0
            rsq = 0.0
            for c in range(n_classes):
                lc = float(left_counts[c])
                rc = float(parent_counts[c] - left_counts[c])
                lsq += lc * lc
                rsq += rc * rc

            score = lsq / float(n_left) + rsq / float(n_right)
            if score > local_best_score:
                local_best_score = score
                local_best_bin = b

        scores_out[k] = local_best_score
        bins_out[k] = local_best_bin


@njit(cache=True, fastmath=True)
def _train_single_tree_feature_parallel_into(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    tree_seed: np.uint64,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features: int,
    n_bins: int,
    n_classes: int,
    parallel_cutoff: int,
    feat_out: np.ndarray,
    thresh_out: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    probs_out: np.ndarray,
) -> int:
    """
    Fine-grained feature-parallel tree builder: dispatches to parallel feature evaluation
    whenever n_node >= parallel_cutoff, and falls back to L1-cached sequential sweep
    on small deep nodes to avoid thread-barrier overhead.
    """
    n_features, n_samples = X_binned_T.shape
    max_nodes = feat_out.shape[0]
    rng = tree_seed

    idx = np.empty(n_samples, dtype=np.int32)
    u_n = np.uint64(n_samples)
    for i in range(n_samples):
        rng, r = _splitmix64(rng)
        idx[i] = np.int32(r % u_n)

    hist_seq = np.empty((n_bins, n_classes), dtype=np.int32)
    hist_3d = np.empty((max_features, n_bins, n_classes), dtype=np.int32)
    scores_buf = np.empty(max_features, dtype=np.float64)
    bins_buf = np.empty(max_features, dtype=np.int32)
    parent_counts = np.empty(n_classes, dtype=np.int32)
    left_counts = np.empty(n_classes, dtype=np.int32)
    feat_perm = np.arange(n_features, dtype=np.int32)

    stack_cap = max_depth + 4
    st_node = np.empty(stack_cap, dtype=np.int32)
    st_start = np.empty(stack_cap, dtype=np.int32)
    st_end = np.empty(stack_cap, dtype=np.int32)
    st_depth = np.empty(stack_cap, dtype=np.int32)

    st_node[0] = 0
    st_start[0] = 0
    st_end[0] = n_samples
    st_depth[0] = 0
    sp = 1
    next_node_id = 1

    while sp > 0:
        sp -= 1
        node_id = st_node[sp]
        start = st_start[sp]
        end = st_end[sp]
        depth = st_depth[sp]
        n_node = end - start

        for c in range(n_classes):
            parent_counts[c] = 0
        for i in range(start, end):
            parent_counts[y[idx[i]]] += 1

        parent_sq = 0.0
        for c in range(n_classes):
            pc = float(parent_counts[c])
            parent_sq += pc * pc

        inv_n = 1.0 / float(n_node)
        parent_score = parent_sq * inv_n
        is_pure = (parent_sq >= float(n_node) * float(n_node) - 0.5)

        if (
            depth >= max_depth
            or n_node < min_samples_split
            or is_pure
            or (next_node_id + 2 > max_nodes)
        ):
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        for k in range(max_features):
            rng, r = _splitmix64(rng)
            j = k + int(r % np.uint64(n_features - k))
            tmp = feat_perm[k]
            feat_perm[k] = feat_perm[j]
            feat_perm[j] = tmp

        best_score = parent_score
        best_feat = -1
        best_bin = -1

        if n_node >= parallel_cutoff:
            cand_feats = feat_perm[:max_features]
            _eval_features_parallel(
                X_binned_T, y, idx, start, end, cand_feats,
                parent_counts, n_bins, n_classes, min_samples_leaf,
                hist_3d, scores_buf, bins_buf,
            )
            for k in range(max_features):
                if scores_buf[k] > best_score + 1e-9:
                    best_score = scores_buf[k]
                    best_feat = cand_feats[k]
                    best_bin = bins_buf[k]
        else:
            for k in range(max_features):
                f = feat_perm[k]
                for b in range(n_bins):
                    for c in range(n_classes):
                        hist_seq[b, c] = 0
                for i in range(start, end):
                    s = idx[i]
                    hist_seq[X_binned_T[f, s], y[s]] += 1
                for c in range(n_classes):
                    left_counts[c] = 0
                n_left = 0
                for b in range(n_bins - 1):
                    row_sum = 0
                    for c in range(n_classes):
                        v = hist_seq[b, c]
                        left_counts[c] += v
                        row_sum += v
                    n_left += row_sum
                    if n_left < min_samples_leaf:
                        continue
                    n_right = n_node - n_left
                    if n_right < min_samples_leaf:
                        break
                    lsq = 0.0
                    rsq = 0.0
                    for c in range(n_classes):
                        lc = float(left_counts[c])
                        rc = float(parent_counts[c] - left_counts[c])
                        lsq += lc * lc
                        rsq += rc * rc
                    score = lsq / float(n_left) + rsq / float(n_right)
                    if score > best_score + 1e-9:
                        best_score = score
                        best_feat = f
                        best_bin = b

        if best_feat == -1:
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        lo = start
        hi = end - 1
        while lo <= hi:
            if X_binned_T[best_feat, idx[lo]] <= best_bin:
                lo += 1
            else:
                tmp = idx[lo]
                idx[lo] = idx[hi]
                idx[hi] = tmp
                hi -= 1
        mid = lo

        if mid <= start or mid >= end:
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        left_id = next_node_id
        right_id = next_node_id + 1
        next_node_id += 2

        feat_out[node_id] = best_feat
        thresh_out[node_id] = np.uint8(best_bin)
        left_out[node_id] = left_id
        right_out[node_id] = right_id

        if (mid - start) >= (end - mid):
            st_node[sp] = left_id
            st_start[sp] = start
            st_end[sp] = mid
            st_depth[sp] = depth + 1
            sp += 1
            st_node[sp] = right_id
            st_start[sp] = mid
            st_end[sp] = end
            st_depth[sp] = depth + 1
            sp += 1
        else:
            st_node[sp] = right_id
            st_start[sp] = mid
            st_end[sp] = end
            st_depth[sp] = depth + 1
            sp += 1
            st_node[sp] = left_id
            st_start[sp] = start
            st_end[sp] = mid
            st_depth[sp] = depth + 1
            sp += 1

    return next_node_id


# =====================================================================
# 5. FOREST TRAINING WRAPPERS (SEQ / TREE-PARALLEL / FEATURE-PARALLEL)
# =====================================================================

@njit(cache=True, fastmath=True)
def train_forest_seq(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    tree_seeds: np.ndarray,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features: int,
    n_bins: int,
    n_classes: int,
    max_nodes: int,
):
    n_trees = tree_seeds.shape[0]
    forest_feat = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_thresh = np.zeros((n_trees, max_nodes), dtype=np.uint8)
    forest_left = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_right = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_probs = np.zeros((n_trees, max_nodes, n_classes), dtype=np.float32)
    forest_n_nodes = np.zeros(n_trees, dtype=np.int32)

    for t in range(n_trees):
        forest_n_nodes[t] = _train_single_tree_into(
            X_binned_T, y, tree_seeds[t],
            max_depth, min_samples_split, min_samples_leaf,
            max_features, n_bins, n_classes,
            forest_feat[t], forest_thresh[t], forest_left[t],
            forest_right[t], forest_probs[t],
        )

    return forest_feat, forest_thresh, forest_left, forest_right, forest_probs, forest_n_nodes


@njit(parallel=True, cache=True, fastmath=True)
def train_forest_tree_parallel(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    tree_seeds: np.ndarray,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features: int,
    n_bins: int,
    n_classes: int,
    max_nodes: int,
):
    """
    Coarse-grained shared-memory parallel training via Numba prange over trees.
    Used for Pure Numba (1 rank x T threads) and Hybrid-A (P ranks x T threads).
    """
    n_trees = tree_seeds.shape[0]
    forest_feat = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_thresh = np.zeros((n_trees, max_nodes), dtype=np.uint8)
    forest_left = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_right = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_probs = np.zeros((n_trees, max_nodes, n_classes), dtype=np.float32)
    forest_n_nodes = np.zeros(n_trees, dtype=np.int32)

    for t in prange(n_trees):
        forest_n_nodes[t] = _train_single_tree_into(
            X_binned_T, y, tree_seeds[t],
            max_depth, min_samples_split, min_samples_leaf,
            max_features, n_bins, n_classes,
            forest_feat[t], forest_thresh[t], forest_left[t],
            forest_right[t], forest_probs[t],
        )

    return forest_feat, forest_thresh, forest_left, forest_right, forest_probs, forest_n_nodes


@njit(cache=True, fastmath=True)
def train_forest_feature_parallel(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    tree_seeds: np.ndarray,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features: int,
    n_bins: int,
    n_classes: int,
    max_nodes: int,
    parallel_cutoff: int = 2048,
):
    """
    Fine-grained intra-tree parallel training (Hybrid-B): trees built sequentially,
    candidate feature histograms evaluated in parallel at large nodes.
    """
    n_trees = tree_seeds.shape[0]
    forest_feat = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_thresh = np.zeros((n_trees, max_nodes), dtype=np.uint8)
    forest_left = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_right = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    forest_probs = np.zeros((n_trees, max_nodes, n_classes), dtype=np.float32)
    forest_n_nodes = np.zeros(n_trees, dtype=np.int32)

    for t in range(n_trees):
        forest_n_nodes[t] = _train_single_tree_feature_parallel_into(
            X_binned_T, y, tree_seeds[t],
            max_depth, min_samples_split, min_samples_leaf,
            max_features, n_bins, n_classes, parallel_cutoff,
            forest_feat[t], forest_thresh[t], forest_left[t],
            forest_right[t], forest_probs[t],
        )

    return forest_feat, forest_thresh, forest_left, forest_right, forest_probs, forest_n_nodes


# =====================================================================
# 6. FAST INFERENCE KERNELS (DISTRIBUTED SOFT-VOTING ACCUMULATION)
# =====================================================================

@njit(cache=True)
def predict_proba_sum_seq(
    X_test_binned: np.ndarray,
    forest_feat: np.ndarray,
    forest_thresh: np.ndarray,
    forest_left: np.ndarray,
    forest_right: np.ndarray,
    forest_probs: np.ndarray,
) -> np.ndarray:
    n_test = X_test_binned.shape[0]
    n_trees = forest_feat.shape[0]
    n_classes = forest_probs.shape[2]
    proba_sum = np.zeros((n_test, n_classes), dtype=np.float64)

    for i in range(n_test):
        for t in range(n_trees):
            node = 0
            while True:
                f = forest_feat[t, node]
                if f == -1:
                    break
                if X_test_binned[i, f] <= forest_thresh[t, node]:
                    node = forest_left[t, node]
                else:
                    node = forest_right[t, node]
            for c in range(n_classes):
                proba_sum[i, c] += forest_probs[t, node, c]

    return proba_sum


@njit(parallel=True, cache=True)
def predict_proba_sum_parallel(
    X_test_binned: np.ndarray,
    forest_feat: np.ndarray,
    forest_thresh: np.ndarray,
    forest_left: np.ndarray,
    forest_right: np.ndarray,
    forest_probs: np.ndarray,
) -> np.ndarray:
    n_test = X_test_binned.shape[0]
    n_trees = forest_feat.shape[0]
    n_classes = forest_probs.shape[2]
    proba_sum = np.zeros((n_test, n_classes), dtype=np.float64)

    for i in prange(n_test):
        for t in range(n_trees):
            node = 0
            while True:
                f = forest_feat[t, node]
                if f == -1:
                    break
                if X_test_binned[i, f] <= forest_thresh[t, node]:
                    node = forest_left[t, node]
                else:
                    node = forest_right[t, node]
            for c in range(n_classes):
                proba_sum[i, c] += forest_probs[t, node, c]

    return proba_sum


def generate_tree_seeds(n_trees: int, base_seed: int = 42) -> np.ndarray:
    """
    Generate statistically independent uint64 seeds for each tree_id 0..n_trees-1
    using NumPy's SeedSequence (guaranteed identical regardless of rank partitioning).
    """
    ss = np.random.SeedSequence(base_seed)
    children = ss.spawn(n_trees)
    seeds = np.array([c.generate_state(1, dtype=np.uint64)[0] for c in children], dtype=np.uint64)
    return seeds
