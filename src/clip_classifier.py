"""CLIP + classifier: one logistic regression per label on frozen CLIP image features (a "linear probe").

The regularisation strength C is picked per label by 5-fold cross-validation on TRAIN. The same
folds give out-of-fold (OOF) scores: every train photo is scored by a model that never saw it.
Thresholds (and later the blend weights) are tuned on those, so VAL stays untouched.
"""
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from metrics import average_precision

# scikit-learn 1.6.1 passes an option that newer SciPy ignores; harmless.
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")

C_GRID = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
SEED = 441


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float) -> tuple[np.ndarray, float]:
    """Logistic regression on standardised features, returned as (w, b) for the ORIGINAL features."""
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-8
    lr = LogisticRegression(C=C, max_iter=2000).fit((X - mean) / std, y)
    w = lr.coef_[0] / std
    return w, float(lr.intercept_[0] - w @ mean)


def cross_validate(X: np.ndarray, y: np.ndarray, folds: int = 5) -> tuple[float, np.ndarray, list[float]]:
    """(best C, OOF logits at that C, OOF average precision for every C in C_GRID)."""
    oof = np.zeros((len(C_GRID), len(y)))
    for train, held_out in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y):
        for i, C in enumerate(C_GRID):
            w, b = fit_logistic(X[train], y[train], C)
            oof[i, held_out] = X[held_out] @ w + b
    aps = [float(average_precision(y, s)[0]) for s in oof]
    best = int(np.argmax(aps))
    return C_GRID[best], oof[best], aps


@dataclass
class Probe:
    """Linear model for K labels: logits = X @ W.T + b."""
    W: np.ndarray  # [K, D]
    b: np.ndarray  # [K]
    C: np.ndarray  # [K] chosen regularisation

    def logits(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W.T + self.b


def train_probe(X: np.ndarray, Y: np.ndarray) -> tuple[Probe, np.ndarray, np.ndarray]:
    """Tune C per label, refit on all of X. Returns (probe, OOF logits [N, K], CV AP [K, len(C_GRID)])."""
    X = X.astype(np.float64)
    W, b, Cs, oofs, curves = [], [], [], [], []
    for k in range(Y.shape[1]):
        C, oof, aps = cross_validate(X, Y[:, k])
        w, bias = fit_logistic(X, Y[:, k], C)
        W.append(w), b.append(bias), Cs.append(C), oofs.append(oof), curves.append(aps)
    return Probe(np.array(W), np.array(b), np.array(Cs)), np.column_stack(oofs), np.array(curves)
