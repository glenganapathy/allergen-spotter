"""Evaluation shared by every model. Y and scores are [N, 9] arrays in ALLERGENS order.

AP        average precision: ranking quality, needs no threshold. A model that knows nothing
          scores the allergen's prevalence, so AP must always be read next to prevalence.
mAP       mean AP over the 9 allergens, each counted equally (rare ones matter as much as common).
F1        at one fixed threshold per allergen. Thresholds are picked on TRAIN, never on the data
          being reported.
P@90R     precision at 90% recall: if we insist on catching at least 90% of the dishes that contain
          the allergen, how often is an alarm right? The safety-oriented number.
Bootstrap resamples the evaluated photos (or whole clusters, e.g. several photos of one dish).
          All models see the same resamples, so differences between models are paired.
"""
import numpy as np
import pandas as pd

from allergen_rules import ALLERGENS

RECALL_TARGET = 0.90


def _curve(y: np.ndarray, s: np.ndarray, weights: np.ndarray | None = None):
    """Precision and recall at every distinct threshold (high to low).

    `weights` [B, N] counts how often each photo was drawn in B resamples; the default is one
    ordinary pass over the data (B = 1). Returns thresholds [T], precision [B, T], recall [B, T].
    """
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    w = np.ones((1, len(y))) if weights is None else weights[:, order]
    ends = np.append(np.flatnonzero(np.diff(s)), len(s) - 1)  # last index of each group of tied scores
    tp = np.cumsum(w * y, axis=1)
    flagged = np.cumsum(w, axis=1)[:, ends]
    total = tp[:, -1:]
    tp = tp[:, ends]
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(flagged > 0, tp / flagged, 0.0)
        recall = tp / total  # nan if a resample has no positives
    return s[ends], precision, recall


def average_precision(y: np.ndarray, s: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """AP per resample, shape [B] (same definition as scikit-learn)."""
    _, precision, recall = _curve(y, s, weights)
    return np.sum(np.diff(recall, axis=1, prepend=0.0) * precision, axis=1)


def precision_at_recall(y: np.ndarray, s: np.ndarray, target: float = RECALL_TARGET) -> float:
    _, precision, recall = _curve(y, s)
    return float(precision[0][recall[0] >= target - 1e-12].max())


def best_f1_thresholds(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Per allergen, the score cutoff (flag if score >= cutoff) with the highest F1 on this data."""
    out = []
    for j in range(Y.shape[1]):
        thresholds, p, r = _curve(Y[:, j], S[:, j])
        f1 = 2 * p[0] * r[0] / np.maximum(p[0] + r[0], 1e-12)
        out.append(thresholds[int(f1.argmax())])
    return np.array(out)


def evaluate(Y: np.ndarray, S: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """One row per allergen plus a 'mean' row (so mean AP = mAP, mean F1 = macro F1)."""
    rows = []
    for j, allergen in enumerate(ALLERGENS):
        y, s = Y[:, j], S[:, j]
        flag = s >= thresholds[j]
        tp = int((flag & (y == 1)).sum())
        rows.append({"allergen": allergen, "positives": int(y.sum()), "prevalence": y.mean(),
                     "AP": average_precision(y, s)[0],
                     "F1": 2 * tp / max(int(flag.sum()) + int(y.sum()), 1),
                     "precision": tp / max(int(flag.sum()), 1), "recall": tp / max(int(y.sum()), 1),
                     "P@90R": precision_at_recall(y, s)})
    table = pd.DataFrame(rows)
    mean = table.drop(columns="allergen").mean().to_dict()
    return pd.concat([table, pd.DataFrame([{"allergen": "mean", **mean}])], ignore_index=True)


def bootstrap_weights(n: int, clusters: np.ndarray | None = None, draws: int = 2000, seed: int = 441) -> np.ndarray:
    """[draws, n] counts of how often each photo is drawn. With `clusters`, whole clusters are drawn."""
    groups = np.arange(n) if clusters is None else np.unique(clusters, return_inverse=True)[1]
    k = int(groups.max()) + 1
    counts = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=draws)
    return counts[:, groups].astype(float)


def bootstrap_map(Y: np.ndarray, S: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """mAP in every resample. Pass the same `weights` for two models to compare them pairwise."""
    return np.nanmean([average_precision(Y[:, j], S[:, j], weights) for j in range(Y.shape[1])], axis=0)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-corrected p-values: accounts for testing several allergens at once."""
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out


def paired_comparison(Y: np.ndarray, S_old: np.ndarray, S_new: np.ndarray, weights: np.ndarray) -> pd.DataFrame:
    """Is S_new better than S_old? AP difference per allergen plus a 'mean' row (= mAP difference).

    Both models are scored on the same resamples. p is the two-sided bootstrap p-value (smallest
    possible: 2 / (draws + 1)); p_holm corrects the 9 per-allergen tests.
    """
    def boot(S):
        return np.array([average_precision(Y[:, j], S[:, j], weights) for j in range(Y.shape[1])])

    def point(S):
        return np.array([average_precision(Y[:, j], S[:, j])[0] for j in range(Y.shape[1])])

    old, new, diff = point(S_old), point(S_new), boot(S_new) - boot(S_old)
    old, new, diff = np.append(old, old.mean()), np.append(new, new.mean()), np.vstack([diff, diff.mean(axis=0)])
    tail = np.minimum((diff <= 0).sum(axis=1), (diff >= 0).sum(axis=1))
    p = np.minimum(2 * (tail + 1) / (diff.shape[1] + 1), 1.0)
    lo, hi = np.percentile(diff, [2.5, 97.5], axis=1)
    return pd.DataFrame({"allergen": [*ALLERGENS, "mean"], "AP_old": old, "AP_new": new, "diff": new - old,
                         "ci_low": lo, "ci_high": hi, "p": p, "p_holm": np.append(holm(p[:-1]), p[-1])})
