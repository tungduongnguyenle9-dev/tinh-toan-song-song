"""
High-Performance Numba LLVM JIT Kernels for 2D-HistRF.

Implements:
  1. Deterministic SplitMix64 + Weighted Poisson(1) Bootstrap + Canonical Node Feature Sampling
     (guarantees 100% bit-exact parity across Model-Parallel, Data-Parallel, and 2D-Hybrid).
  2. Optimized Histogram CART Kernel:
       - Feature-Major uint8 matrix (D, N)
       - Co-partitioned (idx, w_arr, y_perm) for sequential label/weight reads
       - Sparse-aware eff_bins fast path (skips unused bins on binary/low-card features)
       - Zero-recount child class counts propagated down DFS stack
       - IEEE-754 float64 deterministic split criterion
  3. Subspace Histogram Subtraction Kernel (`bytree` + H_large = H_parent - H_small).
  4. Data-Parallel Batched Level-Wise Frontier Kernels (for MPI.Allreduce).
  5. Compact CSR Tree Packing + Cache-Blocked Tree-Outer Inference.
  6. Naive Numba Baseline Kernel (for Ablation Study Exp 1a).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


# =====================================================================
# 1. DETERMINISTIC PRNG, POISSON(1) BOOTSTRAP & CANONICAL SEEDING
# =====================================================================

def generate_tree_seeds(n_trees: int, base_seed: int = 42) -> np.ndarray:
    """Generate independent uint64 seeds per tree_id via NumPy SeedSequence."""
    ss = np.random.SeedSequence(base_seed)
    children = ss.spawn(n_trees)
    return np.array([c.generate_state(1, dtype=np.uint64)[0] for c in children], dtype=np.uint64)


@njit(inline="always")
def _splitmix64(x: np.uint64) -> np.uint64:
    x = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = x
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z


@njit(inline="always")
def _poisson1_from_u64(r: np.uint64) -> np.uint8:
    """Exact 64-bit inverse-CDF sampling for Poisson(lambda=1)."""
    if r < np.uint64(0x5E2D58D8B3BCDF1A):
        return np.uint8(0)
    if r < np.uint64(0xBC5AB1B16779BE35):
        return np.uint8(1)
    if r < np.uint64(0xEB715E1DC1582DC2):
        return np.uint8(2)
    if r < np.uint64(0xFB23979734A252F1):
        return np.uint8(3)
    if r < np.uint64(0xFF1025F59174DC3D):
        return np.uint8(4)
    if r < np.uint64(0xFFD90F3BA4055E19):
        return np.uint8(5)
    if r < np.uint64(0xFFFA8B71FC72C913):
        return np.uint8(6)
    if r < np.uint64(0xFFFF540C0914B3C9):
        return np.uint8(7)
    if r < np.uint64(0xFFFFED1F4AA8F120):
        return np.uint8(8)
    if r < np.uint64(0xFFFFFE216E641462):
        return np.uint8(9)
    if r < np.uint64(0xFFFFFFD4D85D3183):
        return np.uint8(10)
    if r < np.uint64(0xFFFFFFFC6DA262B4):
        return np.uint8(11)
    return np.uint8(12)


@njit(inline="always")
def _sample_node_features(
    tree_seed: np.uint64,
    cid: np.uint64,
    n_features: int,
    m_try: int,
    feat_perm: np.ndarray,
    out_feats: np.ndarray,
):
    """
    Stateless canonical node feature sampling (independent of DFS vs BFS order).
    Draws m_try unique feature indices without replacement into out_feats[:m_try].
    """
    for f in range(n_features):
        feat_perm[f] = f
    rng = tree_seed ^ (_splitmix64(cid) * np.uint64(0xBF58476D1CE4E5B9))
    eff_m = m_try if m_try <= n_features else n_features
    for k in range(eff_m):
        rng = _splitmix64(rng)
        j = k + int(rng % np.uint64(n_features - k))
        tmp = feat_perm[k]
        feat_perm[k] = feat_perm[j]
        feat_perm[j] = tmp
        out_feats[k] = feat_perm[k]


@njit(cache=True)
def init_bootstrap_shard(
    y_shard: np.ndarray,
    tree_seed: np.uint64,
    global_row_offset: int,
    n_classes: int,
):
    """
    Compute Weighted Poisson(1) bootstrap weights deterministically from global_row_id,
    retaining only ~63.2% active samples (w >= 1) in compact co-partitioned arrays.
    """
    n_local = y_shard.shape[0]
    w_tmp = np.empty(n_local, dtype=np.uint8)
    n_active = 0
    for i in range(n_local):
        gid = np.uint64(global_row_offset + i)
        h = _splitmix64(tree_seed ^ _splitmix64(gid + np.uint64(0x517CC1B727220A95)))
        w = _poisson1_from_u64(h)
        w_tmp[i] = w
        if w > 0:
            n_active += 1

    idx = np.empty(n_active, dtype=np.int32)
    w_arr = np.empty(n_active, dtype=np.uint8)
    y_perm = np.empty(n_active, dtype=np.uint8)
    root_counts = np.zeros(n_classes, dtype=np.int32)

    pos = 0
    for i in range(n_local):
        w = w_tmp[i]
        if w > 0:
            lbl = y_shard[i]
            idx[pos] = i
            w_arr[pos] = w
            y_perm[pos] = lbl
            root_counts[lbl] += np.int32(w)
            pos += 1

    return idx, w_arr, y_perm, root_counts


# =====================================================================
# 2. OPTIMIZED HISTOGRAM CART KERNEL (MODEL-PARALLEL / HYBRID-A)
# =====================================================================

@njit(cache=True)
def _train_single_tree_opt(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    eff_bins: np.ndarray,
    tree_seed: np.uint64,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    m_try: int,
    max_bins: int,
    n_classes: int,
    feat_out: np.ndarray,
    thresh_out: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    probs_out: np.ndarray,
) -> int:
    """
    Optimized single-tree Histogram CART kernel:
      - Weighted Poisson(1) active-sample compaction (~37% fewer reads)
      - Co-partitioned (idx, w_arr, y_perm) for sequential label/weight reads
      - eff_bins[f] fast path (skips unused trailing bins)
      - Zero-recount child class counts pushed directly onto DFS stack
      - Exact IEEE-754 float64 split comparison for bit-exact parity
    """
    n_features = X_binned_T.shape[0]
    max_nodes = feat_out.shape[0]

    idx, w_arr, y_perm, root_counts = init_bootstrap_shard(y, tree_seed, 0, n_classes)
    n_active = idx.shape[0]

    if n_active == 0:
        feat_out[0] = -1
        thresh_out[0] = 0
        left_out[0] = -1
        right_out[0] = -1
        inv_k = np.float32(1.0 / float(n_classes))
        for c in range(n_classes):
            probs_out[0, c] = inv_k
        return 1

    eff_m = m_try if m_try <= n_features else n_features
    hist = np.empty((max_bins, n_classes), dtype=np.int32)
    left_counts = np.empty(n_classes, dtype=np.int32)
    best_left_counts = np.empty(n_classes, dtype=np.int32)
    parent_counts = np.empty(n_classes, dtype=np.int32)
    feat_perm = np.empty(n_features, dtype=np.int32)
    cand_feats = np.empty(eff_m, dtype=np.int32)

    stack_cap = max_depth + 4
    st_node = np.empty(stack_cap, dtype=np.int32)
    st_cid = np.empty(stack_cap, dtype=np.uint64)
    st_start = np.empty(stack_cap, dtype=np.int32)
    st_end = np.empty(stack_cap, dtype=np.int32)
    st_depth = np.empty(stack_cap, dtype=np.int32)
    st_counts = np.empty((stack_cap, n_classes), dtype=np.int32)

    st_node[0] = 0
    st_cid[0] = np.uint64(1)
    st_start[0] = 0
    st_end[0] = n_active
    st_depth[0] = 0
    for c in range(n_classes):
        st_counts[0, c] = root_counts[c]
    sp = 1
    next_node_id = 1

    while sp > 0:
        sp -= 1
        node_id = st_node[sp]
        cid = st_cid[sp]
        start = st_start[sp]
        end = st_end[sp]
        depth = st_depth[sp]

        n_node = 0
        parent_sq_i64 = np.int64(0)
        for c in range(n_classes):
            pc = st_counts[sp, c]
            parent_counts[c] = pc
            n_node += pc
            pc64 = np.int64(pc)
            parent_sq_i64 += pc64 * pc64

        inv_n = 1.0 / float(n_node)
        parent_score = float(parent_sq_i64) * inv_n
        is_pure = parent_sq_i64 == np.int64(n_node) * np.int64(n_node)

        if (
            depth >= max_depth
            or n_node < min_samples_split
            or is_pure
            or (end - start) < 2
            or (next_node_id + 2 > max_nodes)
        ):
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        _sample_node_features(tree_seed, cid, n_features, eff_m, feat_perm, cand_feats)

        best_score = parent_score
        best_feat = -1
        best_bin = -1

        for k in range(eff_m):
            f = cand_feats[k]
            eb = eff_bins[f]
            if eb <= 1:
                continue

            for b in range(eb):
                for c in range(n_classes):
                    hist[b, c] = 0

            x_row = X_binned_T[f]
            for i in range(start, end):
                hist[x_row[idx[i]], y_perm[i]] += np.int32(w_arr[i])

            for c in range(n_classes):
                left_counts[c] = 0
            n_left = 0

            for b in range(eb - 1):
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

                score = (lsq / float(n_left)) + (rsq / float(n_right))
                if score > best_score + 1e-12:
                    best_score = score
                    best_feat = f
                    best_bin = b
                    for c in range(n_classes):
                        best_left_counts[c] = left_counts[c]

        if best_feat == -1:
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        # Co-partition idx, w_arr, and y_perm in-place
        x_best = X_binned_T[best_feat]
        lo = start
        hi = end - 1
        while lo <= hi:
            if x_best[idx[lo]] <= best_bin:
                lo += 1
            else:
                ti = idx[lo]
                idx[lo] = idx[hi]
                idx[hi] = ti
                tw = w_arr[lo]
                w_arr[lo] = w_arr[hi]
                w_arr[hi] = tw
                ty = y_perm[lo]
                y_perm[lo] = y_perm[hi]
                y_perm[hi] = ty
                hi -= 1
        mid = lo

        left_id = next_node_id
        right_id = next_node_id + 1
        next_node_id += 2

        feat_out[node_id] = best_feat
        thresh_out[node_id] = np.uint8(best_bin)
        left_out[node_id] = left_id
        right_out[node_id] = right_id

        left_cid = cid * np.uint64(2)
        right_cid = left_cid + np.uint64(1)

        # Push larger active slice first so DFS stack stays <= max_depth + 2
        if (mid - start) >= (end - mid):
            st_node[sp] = left_id
            st_cid[sp] = left_cid
            st_start[sp] = start
            st_end[sp] = mid
            st_depth[sp] = depth + 1
            for c in range(n_classes):
                st_counts[sp, c] = best_left_counts[c]
            sp += 1

            st_node[sp] = right_id
            st_cid[sp] = right_cid
            st_start[sp] = mid
            st_end[sp] = end
            st_depth[sp] = depth + 1
            for c in range(n_classes):
                st_counts[sp, c] = parent_counts[c] - best_left_counts[c]
            sp += 1
        else:
            st_node[sp] = right_id
            st_cid[sp] = right_cid
            st_start[sp] = mid
            st_end[sp] = end
            st_depth[sp] = depth + 1
            for c in range(n_classes):
                st_counts[sp, c] = parent_counts[c] - best_left_counts[c]
            sp += 1

            st_node[sp] = left_id
            st_cid[sp] = left_cid
            st_start[sp] = start
            st_end[sp] = mid
            st_depth[sp] = depth + 1
            for c in range(n_classes):
                st_counts[sp, c] = best_left_counts[c]
            sp += 1

    return next_node_id


# =====================================================================
# 3. COMPACT CSR FOREST PACKING & CACHE-BLOCKED INFERENCE
# =====================================================================

def pack_csr_from_batches(batches, n_classes: int):
    """Pack list of (feat, thresh, left, right, probs, n_nodes) batch tuples into compact CSR."""
    if not batches:
        return (
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, n_classes), dtype=np.float32),
        )

    total_trees = sum(int(b[5].shape[0]) for b in batches)
    total_nodes = sum(int(b[5].sum()) for b in batches)

    tree_offsets = np.empty(total_trees + 1, dtype=np.int32)
    csr_feat = np.empty(total_nodes, dtype=np.int32)
    csr_thresh = np.empty(total_nodes, dtype=np.uint8)
    csr_left = np.empty(total_nodes, dtype=np.int32)
    csr_right = np.empty(total_nodes, dtype=np.int32)
    csr_probs = np.empty((total_nodes, n_classes), dtype=np.float32)

    t_cursor = 0
    n_cursor = 0
    tree_offsets[0] = 0
    for f_arr, th_arr, l_arr, r_arr, p_arr, nn_arr in batches:
        for i in range(nn_arr.shape[0]):
            nn = int(nn_arr[i])
            csr_feat[n_cursor : n_cursor + nn] = f_arr[i, :nn]
            csr_thresh[n_cursor : n_cursor + nn] = th_arr[i, :nn]
            csr_left[n_cursor : n_cursor + nn] = l_arr[i, :nn]
            csr_right[n_cursor : n_cursor + nn] = r_arr[i, :nn]
            csr_probs[n_cursor : n_cursor + nn] = p_arr[i, :nn]
            n_cursor += nn
            t_cursor += 1
            tree_offsets[t_cursor] = n_cursor

    return tree_offsets, csr_feat, csr_thresh, csr_left, csr_right, csr_probs


@njit(cache=True)
def _train_batch_seq(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    eff_bins: np.ndarray,
    tree_seeds: np.ndarray,
    tree_depths: np.ndarray,
    min_samples_split: int,
    min_samples_leaf: int,
    m_try: int,
    max_bins: int,
    n_classes: int,
    max_nodes: int,
):
    n_trees = tree_seeds.shape[0]
    f_arr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    th_arr = np.zeros((n_trees, max_nodes), dtype=np.uint8)
    l_arr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    r_arr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    p_arr = np.zeros((n_trees, max_nodes, n_classes), dtype=np.float32)
    nn_arr = np.zeros(n_trees, dtype=np.int32)

    for t in range(n_trees):
        nn_arr[t] = _train_single_tree_opt(
            X_binned_T, y, eff_bins, tree_seeds[t],
            int(tree_depths[t]), min_samples_split, min_samples_leaf,
            m_try, max_bins, n_classes,
            f_arr[t], th_arr[t], l_arr[t], r_arr[t], p_arr[t],
        )
    return f_arr, th_arr, l_arr, r_arr, p_arr, nn_arr


@njit(parallel=True, cache=True)
def _train_batch_tree_par(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    eff_bins: np.ndarray,
    tree_seeds: np.ndarray,
    tree_depths: np.ndarray,
    min_samples_split: int,
    min_samples_leaf: int,
    m_try: int,
    max_bins: int,
    n_classes: int,
    max_nodes: int,
):
    n_trees = tree_seeds.shape[0]
    f_arr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    th_arr = np.zeros((n_trees, max_nodes), dtype=np.uint8)
    l_arr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    r_arr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    p_arr = np.zeros((n_trees, max_nodes, n_classes), dtype=np.float32)
    nn_arr = np.zeros(n_trees, dtype=np.int32)

    for t in prange(n_trees):
        nn_arr[t] = _train_single_tree_opt(
            X_binned_T, y, eff_bins, tree_seeds[t],
            int(tree_depths[t]), min_samples_split, min_samples_leaf,
            m_try, max_bins, n_classes,
            f_arr[t], th_arr[t], l_arr[t], r_arr[t], p_arr[t],
        )
    return f_arr, th_arr, l_arr, r_arr, p_arr, nn_arr


def _merge_csr_tuples(csr_list, n_classes: int):
    """Merge a list of CSR tuples into one compact CSR tuple."""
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


def train_forest_opt(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    eff_bins: np.ndarray,
    tree_seeds: np.ndarray,
    tree_depths: np.ndarray,
    min_samples_split: int,
    min_samples_leaf: int,
    m_try: int,
    n_classes: int,
    numba_threads: int = 1,
    parallel_trees: bool = False,
):
    """
    Train local trees in bounded-memory batches and immediately compact each batch
    into a CSR forest. Avoids silent node truncation for arbitrary tree depths up to 16+.
    """
    n_trees = len(tree_seeds)
    if n_trees == 0:
        return pack_csr_from_batches([], n_classes)

    max_bins = int(eff_bins.max()) if eff_bins.shape[0] > 0 else 64
    n_samples = X_binned_T.shape[1]

    if parallel_trees and numba_threads > 1 and n_trees > 1:
        batch_sz = min(n_trees, max(8, numba_threads * 2))
    else:
        batch_sz = 1 if n_trees > 8 else n_trees

    csr_batches = []
    for s in range(0, n_trees, batch_sz):
        e = min(n_trees, s + batch_sz)
        b_depths = tree_depths[s:e]
        b_max_d = int(b_depths.max())
        max_nodes = min(
            (1 << (b_max_d + 1)) - 1,
            max(1023, 2 * (n_samples // max(1, min_samples_leaf)) + 3),
        )
        if parallel_trees and numba_threads > 1 and (e - s) > 1:
            res = _train_batch_tree_par(
                X_binned_T, y, eff_bins, tree_seeds[s:e], b_depths,
                min_samples_split, min_samples_leaf, m_try, max_bins, n_classes, max_nodes,
            )
        else:
            res = _train_batch_seq(
                X_binned_T, y, eff_bins, tree_seeds[s:e], b_depths,
                min_samples_split, min_samples_leaf, m_try, max_bins, n_classes, max_nodes,
            )
        csr_batches.append(pack_csr_from_batches([res], n_classes))
        del res

    return _merge_csr_tuples(csr_batches, n_classes)


@njit(cache=True)
def predict_proba_blocked_seq(
    X_test_binned: np.ndarray,
    tree_offsets: np.ndarray,
    csr_feat: np.ndarray,
    csr_thresh: np.ndarray,
    csr_left: np.ndarray,
    csr_right: np.ndarray,
    csr_probs: np.ndarray,
    n_classes: int,
    block_size: int = 512,
) -> np.ndarray:
    """
    Cache-blocked tree-outer inference: keeps each tree hot in L1/L2 cache
    across a 512-sample tile even on 1 MPI rank.
    """
    n_test = X_test_binned.shape[0]
    n_trees = tree_offsets.shape[0] - 1
    proba_sum = np.zeros((n_test, n_classes), dtype=np.float64)
    if n_trees <= 0 or n_test <= 0:
        return proba_sum

    n_blocks = (n_test + block_size - 1) // block_size
    for blk in range(n_blocks):
        i0 = blk * block_size
        i1 = i0 + block_size
        if i1 > n_test:
            i1 = n_test
        for t in range(n_trees):
            base = tree_offsets[t]
            for i in range(i0, i1):
                node = 0
                while True:
                    idx_g = base + node
                    f = csr_feat[idx_g]
                    if f == -1:
                        break
                    if X_test_binned[i, f] <= csr_thresh[idx_g]:
                        node = csr_left[idx_g]
                    else:
                        node = csr_right[idx_g]
                leaf_g = base + node
                for c in range(n_classes):
                    proba_sum[i, c] += float(csr_probs[leaf_g, c])

    return proba_sum


@njit(parallel=True, cache=True)
def predict_proba_blocked_par(
    X_test_binned: np.ndarray,
    tree_offsets: np.ndarray,
    csr_feat: np.ndarray,
    csr_thresh: np.ndarray,
    csr_left: np.ndarray,
    csr_right: np.ndarray,
    csr_probs: np.ndarray,
    n_classes: int,
    block_size: int = 512,
) -> np.ndarray:
    """Multi-threaded cache-blocked inference across disjoint 512-sample tiles."""
    n_test = X_test_binned.shape[0]
    n_trees = tree_offsets.shape[0] - 1
    proba_sum = np.zeros((n_test, n_classes), dtype=np.float64)
    if n_trees <= 0 or n_test <= 0:
        return proba_sum

    n_blocks = (n_test + block_size - 1) // block_size
    for blk in prange(n_blocks):
        i0 = blk * block_size
        i1 = i0 + block_size
        if i1 > n_test:
            i1 = n_test
        for t in range(n_trees):
            base = tree_offsets[t]
            for i in range(i0, i1):
                node = 0
                while True:
                    idx_g = base + node
                    f = csr_feat[idx_g]
                    if f == -1:
                        break
                    if X_test_binned[i, f] <= csr_thresh[idx_g]:
                        node = csr_left[idx_g]
                    else:
                        node = csr_right[idx_g]
                leaf_g = base + node
                for c in range(n_classes):
                    proba_sum[i, c] += float(csr_probs[leaf_g, c])

    return proba_sum


# =====================================================================
# 4. SUBSPACE HISTOGRAM SUBTRACTION KERNEL (`bytree`, EXP 1a ABLATION)
# =====================================================================

@njit(cache=True)
def _build_subspace_hists(
    X_binned_T: np.ndarray,
    eff_bins: np.ndarray,
    idx: np.ndarray,
    w_arr: np.ndarray,
    y_perm: np.ndarray,
    start: int,
    end: int,
    tree_feats: np.ndarray,
    n_classes: int,
    hist_out: np.ndarray,
):
    m_tree = tree_feats.shape[0]
    for k in range(m_tree):
        f = tree_feats[k]
        eb = eff_bins[f]
        for b in range(eb):
            for c in range(n_classes):
                hist_out[k, b, c] = 0
        x_row = X_binned_T[f]
        for i in range(start, end):
            hist_out[k, x_row[idx[i]], y_perm[i]] += np.int32(w_arr[i])


@njit(cache=True)
def _train_single_tree_subspace_subtract(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    eff_bins: np.ndarray,
    tree_seed: np.uint64,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    m_tree: int,
    max_bins: int,
    n_classes: int,
    use_subtraction: int,
    feat_out: np.ndarray,
    thresh_out: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    probs_out: np.ndarray,
) -> int:
    """
    Tree-level subspace (bytree) CART kernel supporting exact Histogram Subtraction:
      H_large = H_parent - H_small (cuts histogram reads by ~50%).
    """
    n_features = X_binned_T.shape[0]
    max_nodes = feat_out.shape[0]
    eff_m = m_tree if m_tree <= n_features else n_features

    idx, w_arr, y_perm, root_counts = init_bootstrap_shard(y, tree_seed, 0, n_classes)
    n_active = idx.shape[0]
    if n_active == 0:
        feat_out[0] = -1
        thresh_out[0] = 0
        left_out[0] = -1
        right_out[0] = -1
        for c in range(n_classes):
            probs_out[0, c] = np.float32(1.0 / float(n_classes))
        return 1

    feat_perm = np.empty(n_features, dtype=np.int32)
    tree_feats = np.empty(eff_m, dtype=np.int32)
    _sample_node_features(tree_seed, np.uint64(1), n_features, eff_m, feat_perm, tree_feats)

    left_counts = np.empty(n_classes, dtype=np.int32)
    best_left_counts = np.empty(n_classes, dtype=np.int32)
    parent_counts = np.empty(n_classes, dtype=np.int32)

    stack_cap = max_depth + 4
    st_node = np.empty(stack_cap, dtype=np.int32)
    st_start = np.empty(stack_cap, dtype=np.int32)
    st_end = np.empty(stack_cap, dtype=np.int32)
    st_depth = np.empty(stack_cap, dtype=np.int32)
    st_counts = np.empty((stack_cap, n_classes), dtype=np.int32)
    st_hist = np.empty((stack_cap, eff_m, max_bins, n_classes), dtype=np.int32)
    st_has_hist = np.zeros(stack_cap, dtype=np.uint8)

    cur_hist = np.empty((eff_m, max_bins, n_classes), dtype=np.int32)

    st_node[0] = 0
    st_start[0] = 0
    st_end[0] = n_active
    st_depth[0] = 0
    for c in range(n_classes):
        st_counts[0, c] = root_counts[c]
    st_has_hist[0] = 0
    sp = 1
    next_node_id = 1

    while sp > 0:
        sp -= 1
        node_id = st_node[sp]
        start = st_start[sp]
        end = st_end[sp]
        depth = st_depth[sp]
        has_h = st_has_hist[sp]

        n_node = 0
        parent_sq_i64 = np.int64(0)
        for c in range(n_classes):
            pc = st_counts[sp, c]
            parent_counts[c] = pc
            n_node += pc
            pc64 = np.int64(pc)
            parent_sq_i64 += pc64 * pc64

        inv_n = 1.0 / float(n_node)
        parent_score = float(parent_sq_i64) * inv_n
        is_pure = parent_sq_i64 == np.int64(n_node) * np.int64(n_node)

        if (
            depth >= max_depth
            or n_node < min_samples_split
            or is_pure
            or (end - start) < 2
            or (next_node_id + 2 > max_nodes)
        ):
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        if has_h == 1 and use_subtraction == 1:
            for k in range(eff_m):
                eb = eff_bins[tree_feats[k]]
                for b in range(eb):
                    for c in range(n_classes):
                        cur_hist[k, b, c] = st_hist[sp, k, b, c]
        else:
            _build_subspace_hists(
                X_binned_T, eff_bins, idx, w_arr, y_perm, start, end, tree_feats, n_classes, cur_hist
            )

        best_score = parent_score
        best_feat = -1
        best_bin = -1

        for k in range(eff_m):
            f = tree_feats[k]
            eb = eff_bins[f]
            if eb <= 1:
                continue
            for c in range(n_classes):
                left_counts[c] = 0
            n_left = 0

            for b in range(eb - 1):
                row_sum = 0
                for c in range(n_classes):
                    v = cur_hist[k, b, c]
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

                score = (lsq / float(n_left)) + (rsq / float(n_right))
                if score > best_score + 1e-12:
                    best_score = score
                    best_feat = f
                    best_bin = b
                    for c in range(n_classes):
                        best_left_counts[c] = left_counts[c]

        if best_feat == -1:
            feat_out[node_id] = -1
            thresh_out[node_id] = 0
            left_out[node_id] = -1
            right_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        x_best = X_binned_T[best_feat]
        lo = start
        hi = end - 1
        while lo <= hi:
            if x_best[idx[lo]] <= best_bin:
                lo += 1
            else:
                ti = idx[lo]
                idx[lo] = idx[hi]
                idx[hi] = ti
                tw = w_arr[lo]
                w_arr[lo] = w_arr[hi]
                w_arr[hi] = tw
                ty = y_perm[lo]
                y_perm[lo] = y_perm[hi]
                y_perm[hi] = ty
                hi -= 1
        mid = lo

        left_id = next_node_id
        right_id = next_node_id + 1
        next_node_id += 2

        feat_out[node_id] = best_feat
        thresh_out[node_id] = np.uint8(best_bin)
        left_out[node_id] = left_id
        right_out[node_id] = right_id

        left_act = mid - start
        right_act = end - mid
        child_depth = depth + 1

        # Determine if children will need histograms at next depth
        need_child_hists = (use_subtraction == 1) and (child_depth < max_depth)

        if left_act >= right_act:
            # Left is larger, Right is smaller
            if need_child_hists and left_act >= 2:
                # Build Right's histogram directly on smaller slice, subtract for Left
                _build_subspace_hists(
                    X_binned_T, eff_bins, idx, w_arr, y_perm, mid, end,
                    tree_feats, n_classes, st_hist[sp + 1],
                )
                for k in range(eff_m):
                    eb = eff_bins[tree_feats[k]]
                    for b in range(eb):
                        for c in range(n_classes):
                            st_hist[sp, k, b, c] = cur_hist[k, b, c] - st_hist[sp + 1, k, b, c]
                st_has_hist[sp] = 1
                st_has_hist[sp + 1] = 1
            else:
                st_has_hist[sp] = 0
                st_has_hist[sp + 1] = 0

            st_node[sp] = left_id
            st_start[sp] = start
            st_end[sp] = mid
            st_depth[sp] = child_depth
            for c in range(n_classes):
                st_counts[sp, c] = best_left_counts[c]

            st_node[sp + 1] = right_id
            st_start[sp + 1] = mid
            st_end[sp + 1] = end
            st_depth[sp + 1] = child_depth
            for c in range(n_classes):
                st_counts[sp + 1, c] = parent_counts[c] - best_left_counts[c]
            sp += 2
        else:
            # Right is larger, Left is smaller
            if need_child_hists and right_act >= 2:
                _build_subspace_hists(
                    X_binned_T, eff_bins, idx, w_arr, y_perm, start, mid,
                    tree_feats, n_classes, st_hist[sp + 1],
                )
                for k in range(eff_m):
                    eb = eff_bins[tree_feats[k]]
                    for b in range(eb):
                        for c in range(n_classes):
                            st_hist[sp, k, b, c] = cur_hist[k, b, c] - st_hist[sp + 1, k, b, c]
                st_has_hist[sp] = 1
                st_has_hist[sp + 1] = 1
            else:
                st_has_hist[sp] = 0
                st_has_hist[sp + 1] = 0

            st_node[sp] = right_id
            st_start[sp] = mid
            st_end[sp] = end
            st_depth[sp] = child_depth
            for c in range(n_classes):
                st_counts[sp, c] = parent_counts[c] - best_left_counts[c]

            st_node[sp + 1] = left_id
            st_start[sp + 1] = start
            st_end[sp + 1] = mid
            st_depth[sp + 1] = child_depth
            for c in range(n_classes):
                st_counts[sp + 1, c] = best_left_counts[c]
            sp += 2

    return next_node_id


def train_forest_subspace_subtract(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    eff_bins: np.ndarray,
    tree_seeds: np.ndarray,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    m_tree: int,
    n_classes: int,
    use_subtraction: bool = True,
):
    """Build forest using tree-level feature subspace + optional Histogram Subtraction Trick."""
    n_trees = len(tree_seeds)
    max_bins = int(eff_bins.max())
    n_samples = X_binned_T.shape[1]
    max_nodes = min((1 << (max_depth + 1)) - 1, max(1023, 2 * (n_samples // max(1, min_samples_leaf)) + 3))

    @njit(cache=True)
    def _run(Xb_T, y_arr, eb_arr, seeds, md, mss, msl, mt, mb, nc, mn, use_sub):
        nt = seeds.shape[0]
        fa = np.full((nt, mn), -1, dtype=np.int32)
        tha = np.zeros((nt, mn), dtype=np.uint8)
        la = np.full((nt, mn), -1, dtype=np.int32)
        ra = np.full((nt, mn), -1, dtype=np.int32)
        pa = np.zeros((nt, mn, nc), dtype=np.float32)
        nna = np.zeros(nt, dtype=np.int32)
        for t in range(nt):
            nna[t] = _train_single_tree_subspace_subtract(
                Xb_T, y_arr, eb_arr, seeds[t], md, mss, msl, mt, mb, nc, use_sub,
                fa[t], tha[t], la[t], ra[t], pa[t],
            )
        return fa, tha, la, ra, pa, nna

    batches = []
    for s in range(0, n_trees, 1 if n_trees > 8 else n_trees):
        e = min(n_trees, s + (1 if n_trees > 8 else n_trees))
        batches.append(
            _run(
                X_binned_T, y, eff_bins, tree_seeds[s:e], max_depth,
                min_samples_split, min_samples_leaf, m_tree, max_bins, n_classes,
                max_nodes, 1 if use_subtraction else 0,
            )
        )
    return pack_csr_from_batches(batches, n_classes)


# =====================================================================
# 5. DATA-PARALLEL BATCHED LEVEL-WISE FRONTIER KERNELS (MPI.ALLREDUCE)
# =====================================================================

@njit(cache=True)
def prepare_frontier_candidates(
    batch_seeds: np.ndarray,
    f_tree: np.ndarray,
    f_cid: np.ndarray,
    eff_bins: np.ndarray,
    n_features: int,
    m_try: int,
    n_classes: int,
):
    """
    Deterministically sample m_try candidate features for all F frontier nodes
    and compute compact packed offsets in the Allreduce histogram buffer.
    """
    n_front = f_tree.shape[0]
    eff_m = m_try if m_try <= n_features else n_features
    cand_feats = np.empty((n_front, eff_m), dtype=np.int32)
    hist_offsets = np.empty((n_front, eff_m), dtype=np.int32)
    feat_perm = np.empty(n_features, dtype=np.int32)
    row_feats = np.empty(eff_m, dtype=np.int32)

    cursor = 0
    for u in range(n_front):
        t_idx = f_tree[u]
        _sample_node_features(batch_seeds[t_idx], f_cid[u], n_features, eff_m, feat_perm, row_feats)
        for k in range(eff_m):
            f = row_feats[k]
            cand_feats[u, k] = f
            hist_offsets[u, k] = cursor
            eb = eff_bins[f]
            if eb > 1:
                cursor += eb * n_classes

    return cand_feats, hist_offsets, cursor


@njit(parallel=True, cache=True)
def build_frontier_histograms_par(
    X_local_T: np.ndarray,
    eff_bins: np.ndarray,
    tree_idx_flat: np.ndarray,
    tree_w_flat: np.ndarray,
    tree_y_flat: np.ndarray,
    tree_sample_offsets: np.ndarray,
    f_tree: np.ndarray,
    f_start: np.ndarray,
    f_end: np.ndarray,
    cand_feats: np.ndarray,
    hist_offsets: np.ndarray,
    n_classes: int,
    total_ints: int,
) -> np.ndarray:
    """
    Flat parallel accumulation over (frontier_node u, candidate_feature k) into
    a single compact int32 buffer ready for MPI.Allreduce(MPI.SUM).
    """
    n_front = f_tree.shape[0]
    eff_m = cand_feats.shape[1]
    local_buf = np.zeros(total_ints, dtype=np.int32)
    total_tasks = n_front * eff_m

    for task in prange(total_tasks):
        u = task // eff_m
        k = task % eff_m
        f = cand_feats[u, k]
        eb = eff_bins[f]
        if eb <= 1:
            continue

        t_q = f_tree[u]
        t_base = tree_sample_offsets[t_q]
        s0 = t_base + f_start[u]
        s1 = t_base + f_end[u]
        if s0 >= s1:
            continue

        off = hist_offsets[u, k]
        x_row = X_local_T[f]
        for i in range(s0, s1):
            b = x_row[tree_idx_flat[i]]
            c = tree_y_flat[i]
            local_buf[off + b * n_classes + c] += np.int32(tree_w_flat[i])

    return local_buf


@njit(parallel=True, cache=True)
def eval_frontier_splits_par(
    global_buf: np.ndarray,
    eff_bins: np.ndarray,
    cand_feats: np.ndarray,
    hist_offsets: np.ndarray,
    f_pcounts: np.ndarray,
    n_classes: int,
    min_samples_leaf: int,
):
    """
    Evaluate global summed histograms in parallel across all F frontier nodes.
    Uses exact IEEE-754 float64 split scoring matching _train_single_tree_opt.
    """
    n_front = cand_feats.shape[0]
    eff_m = cand_feats.shape[1]
    best_feat_out = np.full(n_front, -1, dtype=np.int32)
    best_bin_out = np.full(n_front, -1, dtype=np.int32)
    best_left_out = np.zeros((n_front, n_classes), dtype=np.int32)

    for u in prange(n_front):
        pcounts = f_pcounts[u]
        n_node = 0
        parent_sq_i64 = np.int64(0)
        for c in range(n_classes):
            pc = pcounts[c]
            n_node += pc
            pc64 = np.int64(pc)
            parent_sq_i64 += pc64 * pc64

        best_score = float(parent_sq_i64) / float(n_node)
        best_feat = -1
        best_bin = -1

        left_counts = np.empty(n_classes, dtype=np.int32)
        loc_best_left = np.zeros(n_classes, dtype=np.int32)

        for k in range(eff_m):
            f = cand_feats[u, k]
            eb = eff_bins[f]
            if eb <= 1:
                continue
            off = hist_offsets[u, k]

            for c in range(n_classes):
                left_counts[c] = 0
            n_left = 0

            for b in range(eb - 1):
                base = off + b * n_classes
                row_sum = 0
                for c in range(n_classes):
                    v = global_buf[base + c]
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
                    rc = float(pcounts[c] - left_counts[c])
                    lsq += lc * lc
                    rsq += rc * rc

                score = (lsq / float(n_left)) + (rsq / float(n_right))
                if score > best_score + 1e-12:
                    best_score = score
                    best_feat = f
                    best_bin = b
                    for c in range(n_classes):
                        loc_best_left[c] = left_counts[c]

        best_feat_out[u] = best_feat
        best_bin_out[u] = best_bin
        if best_feat != -1:
            for c in range(n_classes):
                best_left_out[u, c] = loc_best_left[c]

    return best_feat_out, best_bin_out, best_left_out


@njit(parallel=True, cache=True)
def partition_frontier_shards_par(
    X_local_T: np.ndarray,
    tree_idx_flat: np.ndarray,
    tree_w_flat: np.ndarray,
    tree_y_flat: np.ndarray,
    tree_sample_offsets: np.ndarray,
    f_tree: np.ndarray,
    f_start: np.ndarray,
    f_end: np.ndarray,
    best_feat_arr: np.ndarray,
    best_bin_arr: np.ndarray,
) -> np.ndarray:
    """
    Partition local sample slices in-place in parallel across all F frontier nodes.
    Returns mid_arr (relative to tree sample offset) for each node u.
    """
    n_front = f_tree.shape[0]
    mid_arr = np.empty(n_front, dtype=np.int32)

    for u in prange(n_front):
        bf = best_feat_arr[u]
        if bf == -1:
            mid_arr[u] = f_start[u]
            continue

        bb = best_bin_arr[u]
        t_q = f_tree[u]
        t_base = tree_sample_offsets[t_q]
        start = f_start[u]
        end = f_end[u]
        lo = t_base + start
        hi = t_base + end - 1

        x_best = X_local_T[bf]
        while lo <= hi:
            if x_best[tree_idx_flat[lo]] <= bb:
                lo += 1
            else:
                ti = tree_idx_flat[lo]
                tree_idx_flat[lo] = tree_idx_flat[hi]
                tree_idx_flat[hi] = ti
                tw = tree_w_flat[lo]
                tree_w_flat[lo] = tree_w_flat[hi]
                tree_w_flat[hi] = tw
                ty = tree_y_flat[lo]
                tree_y_flat[lo] = tree_y_flat[hi]
                tree_y_flat[hi] = ty
                hi -= 1
        mid_arr[u] = lo - t_base

    return mid_arr


@njit(cache=True)
def _filter_frontier_nodes(
    cur_tree: np.ndarray,
    cur_node: np.ndarray,
    cur_cid: np.ndarray,
    cur_start: np.ndarray,
    cur_end: np.ndarray,
    cur_pcounts: np.ndarray,
    b_depths: np.ndarray,
    depth: int,
    min_samples_split: int,
    n_classes: int,
    f_mat: np.ndarray,
    th_mat: np.ndarray,
    l_mat: np.ndarray,
    r_mat: np.ndarray,
    p_mat: np.ndarray,
):
    """Filter stopping nodes as leaves in C speed and return active frontier arrays."""
    n_cur = cur_tree.shape[0]
    keep = np.zeros(n_cur, dtype=np.uint8)
    n_keep = 0

    for u in range(n_cur):
        q = cur_tree[u]
        nid = cur_node[u]
        n_node = 0
        psq = np.int64(0)
        for c in range(n_classes):
            pc = cur_pcounts[u, c]
            n_node += pc
            pc64 = np.int64(pc)
            psq += pc64 * pc64

        if n_node == 0:
            f_mat[q, nid] = -1
            th_mat[q, nid] = 0
            l_mat[q, nid] = -1
            r_mat[q, nid] = -1
            inv_k = np.float32(1.0 / float(n_classes))
            for c in range(n_classes):
                p_mat[q, nid, c] = inv_k
            continue

        is_pure = psq == (np.int64(n_node) * np.int64(n_node))
        if depth >= b_depths[q] or n_node < min_samples_split or is_pure:
            f_mat[q, nid] = -1
            th_mat[q, nid] = 0
            l_mat[q, nid] = -1
            r_mat[q, nid] = -1
            inv_n = 1.0 / float(n_node)
            for c in range(n_classes):
                p_mat[q, nid, c] = np.float32(float(cur_pcounts[u, c]) * inv_n)
        else:
            keep[u] = 1
            n_keep += 1

    act_tree = np.empty(n_keep, dtype=np.int32)
    act_node = np.empty(n_keep, dtype=np.int32)
    act_cid = np.empty(n_keep, dtype=np.uint64)
    act_start = np.empty(n_keep, dtype=np.int32)
    act_end = np.empty(n_keep, dtype=np.int32)
    act_pcounts = np.empty((n_keep, n_classes), dtype=np.int32)

    pos = 0
    for u in range(n_cur):
        if keep[u] == 1:
            act_tree[pos] = cur_tree[u]
            act_node[pos] = cur_node[u]
            act_cid[pos] = cur_cid[u]
            act_start[pos] = cur_start[u]
            act_end[pos] = cur_end[u]
            for c in range(n_classes):
                act_pcounts[pos, c] = cur_pcounts[u, c]
            pos += 1

    return act_tree, act_node, act_cid, act_start, act_end, act_pcounts


@njit(cache=True)
def _advance_frontier_round(
    sub_tree: np.ndarray,
    sub_node: np.ndarray,
    sub_cid: np.ndarray,
    sub_start: np.ndarray,
    sub_end: np.ndarray,
    sub_pcounts: np.ndarray,
    best_feat_arr: np.ndarray,
    best_bin_arr: np.ndarray,
    best_left_arr: np.ndarray,
    mid_arr: np.ndarray,
    n_classes: int,
    f_mat: np.ndarray,
    th_mat: np.ndarray,
    l_mat: np.ndarray,
    r_mat: np.ndarray,
    p_mat: np.ndarray,
    next_nid: np.ndarray,
    nxt_tree: np.ndarray,
    nxt_node: np.ndarray,
    nxt_cid: np.ndarray,
    nxt_start: np.ndarray,
    nxt_end: np.ndarray,
    nxt_pcounts: np.ndarray,
    nxt_pos: int,
) -> int:
    """Apply split decisions in C speed and append child nodes into preallocated nxt_* buffers."""
    n_sub = sub_tree.shape[0]
    for u in range(n_sub):
        q = sub_tree[u]
        nid = sub_node[u]
        bf = best_feat_arr[u]
        if bf == -1:
            n_node = 0
            for c in range(n_classes):
                n_node += sub_pcounts[u, c]
            inv_n = 1.0 / float(n_node)
            f_mat[q, nid] = -1
            th_mat[q, nid] = 0
            l_mat[q, nid] = -1
            r_mat[q, nid] = -1
            for c in range(n_classes):
                p_mat[q, nid, c] = np.float32(float(sub_pcounts[u, c]) * inv_n)
        else:
            lid = next_nid[q]
            rid = lid + 1
            next_nid[q] += 2

            f_mat[q, nid] = bf
            th_mat[q, nid] = np.uint8(best_bin_arr[u])
            l_mat[q, nid] = lid
            r_mat[q, nid] = rid

            l_cid = sub_cid[u] * np.uint64(2)
            r_cid = l_cid + np.uint64(1)
            m_pos = mid_arr[u]

            nxt_tree[nxt_pos] = q
            nxt_node[nxt_pos] = lid
            nxt_cid[nxt_pos] = l_cid
            nxt_start[nxt_pos] = sub_start[u]
            nxt_end[nxt_pos] = m_pos
            for c in range(n_classes):
                nxt_pcounts[nxt_pos, c] = best_left_arr[u, c]
            nxt_pos += 1

            nxt_tree[nxt_pos] = q
            nxt_node[nxt_pos] = rid
            nxt_cid[nxt_pos] = r_cid
            nxt_start[nxt_pos] = m_pos
            nxt_end[nxt_pos] = sub_end[u]
            for c in range(n_classes):
                nxt_pcounts[nxt_pos, c] = sub_pcounts[u, c] - best_left_arr[u, c]
            nxt_pos += 1

    return nxt_pos


def train_forest_data_parallel(
    data_comm,
    X_local_T: np.ndarray,
    y_local: np.ndarray,
    eff_bins: np.ndarray,
    tree_seeds: np.ndarray,
    tree_depths: np.ndarray,
    global_row_offset: int,
    min_samples_split: int,
    min_samples_leaf: int,
    m_try: int,
    n_classes: int,
    batch_size: int = 16,
    max_frontier: int = 256,
):
    """
    Data-Parallel Batched Level-Wise Random Forest training using MPI.Allreduce.
    Produces bit-exact identical trees and predictions to Model-Parallel `train_forest_opt`.
    Returns (csr_tuple, t_allreduce_s).
    """
    from mpi4py import MPI

    n_trees = len(tree_seeds)
    if n_trees == 0:
        return pack_csr_from_batches([], n_classes), 0.0

    n_features = X_local_T.shape[0]
    t_allreduce = 0.0
    csr_batches = []

    for b_start in range(0, n_trees, batch_size):
        b_end = min(n_trees, b_start + batch_size)
        B = b_end - b_start
        b_seeds = tree_seeds[b_start:b_end]
        b_depths = tree_depths[b_start:b_end]
        b_max_d = int(b_depths.max())

        # 1. Initialize local Poisson(1) bootstrap shards for the B trees
        idx_list, w_list, y_list = [], [], []
        local_root_counts = np.empty((B, n_classes), dtype=np.int32)
        tree_sample_offsets = np.empty(B + 1, dtype=np.int32)
        tree_sample_offsets[0] = 0

        for q in range(B):
            iq, wq, yq, rcq = init_bootstrap_shard(y_local, b_seeds[q], global_row_offset, n_classes)
            idx_list.append(iq)
            w_list.append(wq)
            y_list.append(yq)
            local_root_counts[q] = rcq
            tree_sample_offsets[q + 1] = tree_sample_offsets[q] + iq.shape[0]

        tree_idx_flat = np.concatenate(idx_list) if idx_list else np.empty(0, dtype=np.int32)
        tree_w_flat = np.concatenate(w_list) if w_list else np.empty(0, dtype=np.uint8)
        tree_y_flat = np.concatenate(y_list) if y_list else np.empty(0, dtype=np.uint8)

        # Synchronize global root counts across data_comm
        global_root_counts = np.empty((B, n_classes), dtype=np.int32)
        t_ar0 = MPI.Wtime()
        data_comm.Allreduce(local_root_counts, global_root_counts, op=MPI.SUM)
        t_allreduce += MPI.Wtime() - t_ar0

        # Pre-sized batch node matrices (grown smoothly if needed)
        cap = min((1 << (b_max_d + 1)) - 1, 16383)
        f_mat = np.full((B, cap), -1, dtype=np.int32)
        th_mat = np.zeros((B, cap), dtype=np.uint8)
        l_mat = np.full((B, cap), -1, dtype=np.int32)
        r_mat = np.full((B, cap), -1, dtype=np.int32)
        p_mat = np.zeros((B, cap, n_classes), dtype=np.float32)
        next_nid = np.ones(B, dtype=np.int32)

        def _ensure_mat_cap(need_cap: int):
            nonlocal cap, f_mat, th_mat, l_mat, r_mat, p_mat
            if need_cap <= cap:
                return
            new_cap = max(need_cap, cap * 2)
            nf = np.full((B, new_cap), -1, dtype=np.int32)
            nth = np.zeros((B, new_cap), dtype=np.uint8)
            nl = np.full((B, new_cap), -1, dtype=np.int32)
            nr = np.full((B, new_cap), -1, dtype=np.int32)
            npb = np.zeros((B, new_cap, n_classes), dtype=np.float32)
            nf[:, :cap] = f_mat
            nth[:, :cap] = th_mat
            nl[:, :cap] = l_mat
            nr[:, :cap] = r_mat
            npb[:, :cap] = p_mat
            f_mat, th_mat, l_mat, r_mat, p_mat = nf, nth, nl, nr, npb
            cap = new_cap

        cur_tree = np.arange(B, dtype=np.int32)
        cur_node = np.zeros(B, dtype=np.int32)
        cur_cid = np.ones(B, dtype=np.uint64)
        cur_start = np.zeros(B, dtype=np.int32)
        cur_end = np.array(
            [tree_sample_offsets[q + 1] - tree_sample_offsets[q] for q in range(B)], dtype=np.int32
        )
        cur_pcounts = global_root_counts

        for depth in range(b_max_d + 1):
            if cur_tree.shape[0] == 0:
                break

            act_tree, act_node, act_cid, act_start, act_end, act_pcounts = _filter_frontier_nodes(
                cur_tree, cur_node, cur_cid, cur_start, cur_end, cur_pcounts,
                b_depths, depth, min_samples_split, n_classes,
                f_mat, th_mat, l_mat, r_mat, p_mat,
            )
            n_act_nodes = act_tree.shape[0]
            if n_act_nodes == 0:
                break

            max_nxt = 2 * n_act_nodes
            nxt_tree = np.empty(max_nxt, dtype=np.int32)
            nxt_node = np.empty(max_nxt, dtype=np.int32)
            nxt_cid = np.empty(max_nxt, dtype=np.uint64)
            nxt_start = np.empty(max_nxt, dtype=np.int32)
            nxt_end = np.empty(max_nxt, dtype=np.int32)
            nxt_pcounts = np.empty((max_nxt, n_classes), dtype=np.int32)
            nxt_pos = 0

            for s_off in range(0, n_act_nodes, max_frontier):
                e_off = min(n_act_nodes, s_off + max_frontier)
                sub_tree = act_tree[s_off:e_off]
                sub_node = act_node[s_off:e_off]
                sub_cid = act_cid[s_off:e_off]
                sub_start = act_start[s_off:e_off]
                sub_end = act_end[s_off:e_off]
                sub_pcounts = act_pcounts[s_off:e_off]

                cand_feats, hist_offsets, total_ints = prepare_frontier_candidates(
                    b_seeds, sub_tree, sub_cid, eff_bins, n_features, m_try, n_classes
                )

                if total_ints > 0:
                    local_buf = build_frontier_histograms_par(
                        X_local_T, eff_bins, tree_idx_flat, tree_w_flat, tree_y_flat,
                        tree_sample_offsets, sub_tree, sub_start, sub_end,
                        cand_feats, hist_offsets, n_classes, total_ints,
                    )
                    global_buf = np.empty(total_ints, dtype=np.int32)
                    t_ar0 = MPI.Wtime()
                    data_comm.Allreduce(local_buf, global_buf, op=MPI.SUM)
                    t_allreduce += MPI.Wtime() - t_ar0

                    best_feat_arr, best_bin_arr, best_left_arr = eval_frontier_splits_par(
                        global_buf, eff_bins, cand_feats, hist_offsets,
                        sub_pcounts, n_classes, min_samples_leaf,
                    )
                    mid_arr = partition_frontier_shards_par(
                        X_local_T, tree_idx_flat, tree_w_flat, tree_y_flat,
                        tree_sample_offsets, sub_tree, sub_start, sub_end,
                        best_feat_arr, best_bin_arr,
                    )
                else:
                    n_sub = sub_tree.shape[0]
                    best_feat_arr = np.full(n_sub, -1, dtype=np.int32)
                    best_bin_arr = np.full(n_sub, -1, dtype=np.int32)
                    best_left_arr = np.zeros((n_sub, n_classes), dtype=np.int32)
                    mid_arr = sub_start

                _ensure_mat_cap(int(next_nid.max()) + 2 * sub_tree.shape[0])
                nxt_pos = _advance_frontier_round(
                    sub_tree, sub_node, sub_cid, sub_start, sub_end, sub_pcounts,
                    best_feat_arr, best_bin_arr, best_left_arr, mid_arr, n_classes,
                    f_mat, th_mat, l_mat, r_mat, p_mat, next_nid,
                    nxt_tree, nxt_node, nxt_cid, nxt_start, nxt_end, nxt_pcounts, nxt_pos,
                )

            if nxt_pos == 0:
                break

            cur_tree = nxt_tree[:nxt_pos]
            cur_node = nxt_node[:nxt_pos]
            cur_cid = nxt_cid[:nxt_pos]
            cur_start = nxt_start[:nxt_pos]
            cur_end = nxt_end[:nxt_pos]
            cur_pcounts = nxt_pcounts[:nxt_pos]

        csr_batches.append(pack_csr_from_batches([(f_mat, th_mat, l_mat, r_mat, p_mat, next_nid)], n_classes))

    return _merge_csr_tuples(csr_batches, n_classes), t_allreduce


# =====================================================================
# 6. NAIVE NUMBA BASELINE KERNEL (FOR EXP 1a ABLATION STUDY)
# =====================================================================

@njit(cache=True)
def _train_single_tree_naive(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    tree_seed: np.uint64,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    m_try: int,
    n_bins: int,
    n_classes: int,
    feat_out: np.ndarray,
    thresh_out: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    probs_out: np.ndarray,
) -> int:
    """
    Naive Numba baseline (without Weighted Poisson, without co-partitioned y,
    without eff_bins sparse skipping, and without child-count propagation).
    """
    n_features, n_samples = X_binned_T.shape
    max_nodes = feat_out.shape[0]
    eff_m = m_try if m_try <= n_features else n_features

    idx = np.empty(n_samples, dtype=np.int32)
    rng = tree_seed
    u_n = np.uint64(n_samples)
    for i in range(n_samples):
        rng = _splitmix64(rng)
        idx[i] = np.int32(rng % u_n)

    hist = np.empty((n_bins, n_classes), dtype=np.int32)
    parent_counts = np.empty(n_classes, dtype=np.int32)
    left_counts = np.empty(n_classes, dtype=np.int32)
    feat_perm = np.arange(n_features, dtype=np.int32)

    stack_cap = max_depth + 4
    st_node = np.empty(stack_cap, dtype=np.int32)
    st_start = np.empty(stack_cap, dtype=np.int32)
    st_end = np.empty(stack_cap, dtype=np.int32)
    st_depth = np.empty(stack_cap, dtype=np.int32)
    st_node[0], st_start[0], st_end[0], st_depth[0] = 0, 0, n_samples, 0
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

        parent_sq = np.int64(0)
        for c in range(n_classes):
            pc = np.int64(parent_counts[c])
            parent_sq += pc * pc

        inv_n = 1.0 / float(n_node)
        parent_score = float(parent_sq) * inv_n
        is_pure = parent_sq == (np.int64(n_node) * np.int64(n_node))

        if depth >= max_depth or n_node < min_samples_split or is_pure or (next_node_id + 2 > max_nodes):
            feat_out[node_id] = -1
            for c in range(n_classes):
                probs_out[node_id, c] = np.float32(float(parent_counts[c]) * inv_n)
            continue

        for k in range(eff_m):
            rng = _splitmix64(rng)
            j = k + int(rng % np.uint64(n_features - k))
            tmp = feat_perm[k]
            feat_perm[k] = feat_perm[j]
            feat_perm[j] = tmp

        best_score = parent_score
        best_feat = -1
        best_bin = -1

        for k in range(eff_m):
            f = feat_perm[k]
            for b in range(n_bins):
                for c in range(n_classes):
                    hist[b, c] = 0
            for i in range(start, end):
                s = idx[i]
                hist[X_binned_T[f, s], y[s]] += 1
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
                score = (lsq / float(n_left)) + (rsq / float(n_right))
                if score > best_score + 1e-12:
                    best_score = score
                    best_feat = f
                    best_bin = b

        if best_feat == -1:
            feat_out[node_id] = -1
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

        lid = next_node_id
        rid = lid + 1
        next_node_id += 2
        feat_out[node_id] = best_feat
        thresh_out[node_id] = np.uint8(best_bin)
        left_out[node_id] = lid
        right_out[node_id] = rid

        if (mid - start) >= (end - mid):
            st_node[sp], st_start[sp], st_end[sp], st_depth[sp] = lid, start, mid, depth + 1
            st_node[sp + 1], st_start[sp + 1], st_end[sp + 1], st_depth[sp + 1] = rid, mid, end, depth + 1
        else:
            st_node[sp], st_start[sp], st_end[sp], st_depth[sp] = rid, mid, end, depth + 1
            st_node[sp + 1], st_start[sp + 1], st_end[sp + 1], st_depth[sp + 1] = lid, start, mid, depth + 1
        sp += 2

    return next_node_id


@njit(cache=True)
def train_forest_naive_numba(
    X_binned_T: np.ndarray,
    y: np.ndarray,
    tree_seeds: np.ndarray,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    m_try: int,
    n_bins: int,
    n_classes: int,
    max_nodes: int,
):
    nt = tree_seeds.shape[0]
    fa = np.full((nt, max_nodes), -1, dtype=np.int32)
    tha = np.zeros((nt, max_nodes), dtype=np.uint8)
    la = np.full((nt, max_nodes), -1, dtype=np.int32)
    ra = np.full((nt, max_nodes), -1, dtype=np.int32)
    pa = np.zeros((nt, max_nodes, n_classes), dtype=np.float32)
    nna = np.zeros(nt, dtype=np.int32)
    for t in range(nt):
        nna[t] = _train_single_tree_naive(
            X_binned_T, y, tree_seeds[t], max_depth, min_samples_split, min_samples_leaf,
            m_try, n_bins, n_classes, fa[t], tha[t], la[t], ra[t], pa[t],
        )
    return fa, tha, la, ra, pa, nna


@njit(cache=True)
def predict_proba_naive_seq(
    X_test_binned: np.ndarray,
    forest_feat: np.ndarray,
    forest_thresh: np.ndarray,
    forest_left: np.ndarray,
    forest_right: np.ndarray,
    forest_probs: np.ndarray,
) -> np.ndarray:
    """Unblocked sample-outer, tree-inner inference (cache-unfriendly baseline)."""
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
                proba_sum[i, c] += float(forest_probs[t, node, c])
    return proba_sum
