"""CLIP + classifier + dish names, our final version: "what dish does this look like, and what is usually in it?"

CLIP compares the photo with the TITLES of the training recipes ("Pad Thai", "Shrimp Scampi", ...).
The K best-matching titles vote with their recipes' allergens, closer titles counting more. No image
classifier is trained: the knowledge comes from CLIP's text side plus the recipes' ingredient lists.
This can reach ingredients nobody can see, e.g. fish sauce in a pad thai.
Blend then combines the dish names' vote with the classifier's score.

Title embeddings are cached in features/<backbone>_titles.npz (arrays: titles, emb).
"""
from dataclasses import dataclass

import numpy as np

from clip_classifier import fit_logistic
from embed import cached_text_embeddings
from metrics import average_precision

PROMPT = "a photo of {}"
K_GRID = (25, 50, 100, 200, 400)
TEMPERATURE_GRID = (0.01, 0.02, 0.04, 0.08)


def title_embeddings(backbone: str, titles: list[str]) -> np.ndarray:
    """[N, D] text embedding per title. Blank titles (5 recipes) get a zero vector, so no photo is
    ever matched to them."""
    real = np.array([bool(t.strip()) for t in titles])
    emb = cached_text_embeddings(backbone, "titles", [t for t in titles if t.strip()], PROMPT)
    out = np.zeros((len(titles), emb.shape[1]), dtype=np.float32)
    out[real] = emb
    return out


def vote(similarity: np.ndarray, Y: np.ndarray, prior: np.ndarray, k: int, temperature: float) -> np.ndarray:
    """Log-odds [N, L] from the k most similar recipes of each row of `similarity` [N, recipes]."""
    k = min(k, similarity.shape[1])
    top = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
    s = np.take_along_axis(similarity, top, axis=1)
    w = np.exp((s - s.max(axis=1, keepdims=True)) / temperature)
    w /= w.sum(axis=1, keepdims=True)
    p = np.einsum("nk,nkl->nl", w, Y[top])
    p = (k * p + prior) / (k + 1)  # one extra vote for the average recipe keeps p away from 0 and 1
    return np.log(p / (1 - p))


@dataclass
class DishNames:
    titles: list[str]
    T: np.ndarray  # [R, D] title embeddings of the training recipes
    Y: np.ndarray  # [R, L] their labels
    k: int
    temperature: float

    def logits(self, X: np.ndarray, chunk: int = 1000) -> np.ndarray:
        prior = self.Y.mean(axis=0)
        return np.concatenate([vote(X[i:i + chunk] @ self.T.T, self.Y, prior, self.k, self.temperature)
                               for i in range(0, len(X), chunk)])

    def looks_like(self, x: np.ndarray, top: int = 3) -> list[str]:
        """Best-matching dish names for one photo, for explanations."""
        return [self.titles[i] for i in np.argsort(-(self.T @ x))[:top]]


def train_dish_names(X: np.ndarray, titles: list[str], T: np.ndarray, Y: np.ndarray,
                     chunk: int = 1000) -> tuple[DishNames, np.ndarray, dict[tuple[int, float], np.ndarray]]:
    """Pick k and temperature by mAP on the training photos.

    Row i of X, titles, T and Y is the same recipe. Each photo is scored with its OWN recipe hidden
    (leave-one-out), otherwise its own title would give the answer away. Returns the model, the
    leave-one-out logits at the chosen setting, and the logits for every setting.
    """
    Y, prior = Y.astype(np.float64), Y.mean(axis=0)
    settings = [(k, t) for k in K_GRID for t in TEMPERATURE_GRID]
    loo = {s: np.empty(Y.shape) for s in settings}
    for start in range(0, len(X), chunk):
        rows = np.arange(start, min(start + chunk, len(X)))
        similarity = X[rows] @ T.T
        similarity[np.arange(len(rows)), rows] = -np.inf
        for k, t in settings:
            loo[k, t][rows] = vote(similarity, Y, prior, k, t)

    def mean_ap(S):
        return np.mean([average_precision(Y[:, j], S[:, j])[0] for j in range(Y.shape[1])])

    k, t = max(settings, key=lambda s: mean_ap(loo[s]))
    return DishNames(titles, T, Y, k, t), loo[k, t], loo


# ---------------------------------------------------------------- combining the classifier and the dish names
# One small logistic regression per allergen decides how much to trust each model. It is trained on out-of-fold
# scores, i.e. on how the models behave on photos they have not seen, so it cannot reward a model for memorising.
@dataclass
class Blend:
    W: np.ndarray  # [9, M] weight per allergen and model (on the raw scores)
    b: np.ndarray  # [9]

    def logits(self, scores: list[np.ndarray]) -> np.ndarray:
        return np.einsum("nkm,km->nk", np.stack(scores, axis=-1), self.W) + self.b


def train_blend(scores: list[np.ndarray], Y: np.ndarray) -> Blend:
    stacked = np.stack(scores, axis=-1).astype(np.float64)  # [N, 9, M]
    fits = [fit_logistic(stacked[:, j], Y[:, j], C=1.0) for j in range(Y.shape[1])]
    return Blend(np.array([w for w, _ in fits]), np.array([b for _, b in fits]))
