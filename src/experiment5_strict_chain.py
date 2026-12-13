"""Experiment 5: does the order matter? A strict chain against our final version.

  final version   the classifier and the dish names each look at the photo, then their scores are combined
  strict chain    photo -> dish names -> classifier: the classifier sees only the dish names, never the photo

We built the chain in two ways: the classifier gets either the nine votes of the 100 closest recipe names, or the
average CLIP text vector of those names. Everything is fitted on TRAIN and reported on VAL, with ViT-H/14 only.
The final version is the saved one from experiment 4.

Usage:  .venv\\Scripts\\python.exe -I src\\experiment5_strict_chain.py
Output: results/experiment5_strict_chain.txt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from clip_classifier import SEED, fit_logistic  # noqa: E402
from clip_dish_names import title_embeddings, vote  # noqa: E402
from dataset import ROOT, load_split, load_table  # noqa: E402
from final_test import score_all  # noqa: E402
from metrics import average_precision, bootstrap_weights, paired_comparison  # noqa: E402

BACKBONE = "h14"
C_VOTES = (1e-3, 1e-2, 1e-1, 1.0)
C_NAMES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)


def mean_ap(Y: np.ndarray, S: np.ndarray) -> float:
    return float(np.mean([average_precision(Y[:, j], S[:, j])[0] for j in range(Y.shape[1])]))


def closest_names(X: np.ndarray, T: np.ndarray, Y: np.ndarray, k: int, temperature: float, hide_own: bool,
                  chunk: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """What the k closest recipe names say about each photo: their votes [N, 9] and their average text vector [N, D].
    For training photos the photo's own recipe is hidden (`hide_own`), as in experiment 4."""
    votes, names = [], []
    for start in range(0, len(X), chunk):
        similarity = X[start:start + chunk] @ T.T
        if hide_own:
            similarity[np.arange(len(similarity)), np.arange(start, start + len(similarity))] = -np.inf
        votes.append(vote(similarity, Y, Y.mean(axis=0), k, temperature))
        top = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(similarity, top, axis=1)
        w = np.exp((s - s.max(axis=1, keepdims=True)) / temperature)
        names.append(np.einsum("nk,nkd->nd", w / w.sum(axis=1, keepdims=True), T[top]))
    return np.concatenate(votes), np.concatenate(names).astype(np.float64)


def train_and_score(A: np.ndarray, Y: np.ndarray, A_val: np.ndarray, Cs: tuple[float, ...]) -> np.ndarray:
    """One logistic regression per allergen on A, scored on A_val. C is picked on 20% of the training recipes."""
    fit, held_out = train_test_split(np.arange(len(A)), test_size=0.2, random_state=SEED)
    scores = []
    for j in range(Y.shape[1]):
        def held_out_ap(C):
            w, b = fit_logistic(A[fit], Y[fit, j], C)
            return average_precision(Y[held_out, j], A[held_out] @ w + b)[0]
        w, b = fit_logistic(A, Y[:, j], max(Cs, key=held_out_ap))
        scores.append(A_val @ w + b)
    return np.column_stack(scores)


def main() -> None:
    table = load_table()
    titles = table.loc[table["split"] == "train", "title"].to_numpy().tolist()
    X, Y = load_split(BACKBONE, "train")
    X_val, Y_val = load_split(BACKBONE, "val")
    T = title_embeddings(BACKBONE, titles)
    saved = np.load(ROOT / "models" / f"dish_blend_{BACKBONE}.npz")
    k, temperature = int(saved["k"]), float(saved["temperature"])
    votes, names = closest_names(X, T, Y.astype(np.float64), k, temperature, hide_own=True)
    # validation photos still get their votes from the TRAINING recipes
    votes_val, names_val = closest_names(X_val, T, Y.astype(np.float64), k, temperature, hide_own=False)

    final = score_all(BACKBONE, X_val)["clf+dish"][0]
    chains = {"strict chain, from the votes": train_and_score(votes, Y, votes_val, C_VOTES),
              "strict chain, from the names": train_and_score(names, Y, names_val, C_NAMES)}

    log = [f"Does the order matter? {BACKBONE}, {len(Y_val)} validation photos", f"  {'model':<32}{'mAP':>7}",
           *(f"  {m:<32}{mean_ap(Y_val, S):>7.3f}" for m, S in {"final version, side by side": final, **chains}.items())]
    weights = bootstrap_weights(len(Y_val), draws=5000)
    for m, S in chains.items():
        log.append(f"\nPaired bootstrap, AP: final version -> {m}\n"
                   + paired_comparison(Y_val, final, S, weights).round(4).to_string(index=False))
    report = "\n".join(log)
    (ROOT / "results" / "experiment5_strict_chain.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
