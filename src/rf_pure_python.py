"""
Pure Python Histogram-based CART Decision Tree & Random Forest Classifier.
Used strictly as an uncompiled Python baseline to quantify Python interpreter
overhead vs. Numba LLVM JIT compilation (NOT used as T_1 for MPI parallel speedup).
"""

import math
import numpy as np


class PurePythonNode:
    __slots__ = ("feature", "threshold", "left", "right", "probs")

    def __init__(self, feature=-1, threshold=0, left=None, right=None, probs=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.probs = probs


class PurePythonDecisionTree:
    def __init__(self, max_depth=10, min_samples_split=10, min_samples_leaf=5,
                 max_features=None, n_bins=64, n_classes=5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_bins = n_bins
        self.n_classes = n_classes
        self.root = None

    def fit(self, X_binned_T, y, rng):
        n_features, n_samples = X_binned_T.shape
        m_try = self.max_features or max(1, int(math.sqrt(n_features)))
        indices = rng.integers(0, n_samples, size=n_samples).tolist()
        X_lists = X_binned_T.tolist()
        y_list = y.tolist()
        self.root = self._build(X_lists, y_list, indices, 0, n_features, m_try, rng)
        return self

    def _build(self, X_lists, y_list, indices, depth, n_features, m_try, rng):
        n = len(indices)
        K = self.n_classes
        counts = [0] * K
        for idx in indices:
            counts[y_list[idx]] += 1

        parent_sq = sum(c * c for c in counts)
        if depth >= self.max_depth or n < self.min_samples_split or parent_sq == n * n:
            probs = [c / n for c in counts]
            return PurePythonNode(probs=probs)

        parent_score = parent_sq / n
        best_score = parent_score
        best_feat = -1
        best_bin = -1

        cand_feats = rng.choice(n_features, size=m_try, replace=False).tolist()
        B = self.n_bins

        for f in cand_feats:
            col = X_lists[f]
            # Build 2D histogram in pure Python
            hist = [[0] * K for _ in range(B)]
            for idx in indices:
                hist[col[idx]][y_list[idx]] += 1

            left_counts = [0] * K
            n_left = 0
            for b in range(B - 1):
                hb = hist[b]
                row_sum = 0
                for c in range(K):
                    v = hb[c]
                    left_counts[c] += v
                    row_sum += v
                n_left += row_sum
                if n_left < self.min_samples_leaf:
                    continue
                n_right = n - n_left
                if n_right < self.min_samples_leaf:
                    break

                lsq = 0
                rsq = 0
                for c in range(K):
                    lc = left_counts[c]
                    rc = counts[c] - lc
                    lsq += lc * lc
                    rsq += rc * rc
                score = lsq / n_left + rsq / n_right
                if score > best_score + 1e-12:
                    best_score = score
                    best_feat = f
                    best_bin = b

        if best_feat == -1:
            probs = [c / n for c in counts]
            return PurePythonNode(probs=probs)

        col = X_lists[best_feat]
        left_idx = [idx for idx in indices if col[idx] <= best_bin]
        right_idx = [idx for idx in indices if col[idx] > best_bin]

        left_child = self._build(X_lists, y_list, left_idx, depth + 1, n_features, m_try, rng)
        right_child = self._build(X_lists, y_list, right_idx, depth + 1, n_features, m_try, rng)
        return PurePythonNode(feature=best_feat, threshold=best_bin, left=left_child, right=right_child)

    def predict_proba_sum(self, X_test_binned):
        n_test = X_test_binned.shape[0]
        X_rows = X_test_binned.tolist()
        out = np.zeros((n_test, self.n_classes), dtype=np.float64)
        for i in range(n_test):
            row = X_rows[i]
            node = self.root
            while node.feature != -1:
                if row[node.feature] <= node.threshold:
                    node = node.left
                else:
                    node = node.right
            out[i] += node.probs
        return out


def train_pure_python_rf(X_binned_T, y, n_trees=4, max_depth=10,
                         min_samples_split=10, min_samples_leaf=5,
                         max_features=None, n_bins=64, n_classes=5, seed=42):
    ss = np.random.SeedSequence(seed)
    child_seeds = ss.spawn(n_trees)
    trees = []
    for t in range(n_trees):
        rng = np.random.default_rng(child_seeds[t])
        tree = PurePythonDecisionTree(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            n_bins=n_bins,
            n_classes=n_classes,
        )
        tree.fit(X_binned_T, y, rng)
        trees.append(tree)
    return trees
