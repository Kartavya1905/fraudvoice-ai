"""Evaluation metrics written with numpy only (no sklearn dependency)."""
from __future__ import annotations

import numpy as np


def roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative (ties = 0.5)."""
    p, n = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    if len(p) == 0 or len(n) == 0:
        raise ValueError("need both classes")
    greater = (p[:, None] > n[None, :]).sum()
    ties = (p[:, None] == n[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(p) * len(n)))


def eer(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[float, float]:
    """Equal error rate and its threshold. Positives are expected to score HIGHER.

    Decision rule: score >= threshold -> positive.
    """
    p, n = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    thresholds = np.unique(np.concatenate([p, n, [np.inf]]))
    best = (1.0, float("nan"), 1.0)
    for t in thresholds:
        frr = float(np.mean(p < t))   # positives rejected
        far = float(np.mean(n >= t))  # negatives accepted
        gap = abs(frr - far)
        if gap < best[0] or (gap == best[0] and (frr + far) / 2 < best[2]):
            best = (gap, float(t), (frr + far) / 2)
    return best[2], best[1]


def binary_report(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    """Metrics with 1 = positive class. Returns counts and rates (NaN-free: 0 when undefined)."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((yt == 1) & (yp == 1)).sum()); tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum()); fn = int(((yt == 1) & (yp == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": len(yt), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": (tp + tn) / len(yt) if len(yt) else 0.0, "precision": prec, "recall": rec, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "fnr": fn / (fn + tp) if fn + tp else 0.0}


def bootstrap_ci(values_fn, pos: np.ndarray, neg: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap CI of a two-sample statistic (resampling each class)."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        stats.append(values_fn(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)
