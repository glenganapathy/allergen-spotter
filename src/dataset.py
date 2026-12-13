"""Load cached CLIP features lined up with the allergen labels."""
from pathlib import Path

import numpy as np
import pandas as pd

from allergen_rules import ALLERGENS

ROOT = Path(__file__).resolve().parents[1]
RECIPES_CSV = ROOT / "data" / "processed" / "recipes.csv"
# CLIP sizes whose recipe features have been computed, smallest to largest
BACKBONES = tuple(b for b in ("b32", "l14", "h14") if (ROOT / "features" / f"{b}_recipes.npz").exists())


def load_table(csv: Path = RECIPES_CSV) -> pd.DataFrame:
    return pd.read_csv(csv, keep_default_na=False)


def load_features(backbone: str, images: list[str], name: str = "recipes") -> np.ndarray:
    """L2-normalised image embeddings, one row per entry of `images`, in the same order."""
    cached = np.load(ROOT / "features" / f"{backbone}_{name}.npz")
    row = {k: i for i, k in enumerate(cached["keys"].tolist())}
    missing = [k for k in images if k not in row]
    if missing:
        raise KeyError(f"{len(missing)} images have no {backbone} features, e.g. {missing[0]}")
    return cached["emb"][[row[k] for k in images]]


def load_split(backbone: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """(features [N, D], labels [N, 9] in ALLERGENS order) for split 'train' or 'val'."""
    df = load_table()
    df = df[df["split"] == split]
    return load_features(backbone, df["image"].to_numpy().tolist()), df[list(ALLERGENS)].to_numpy(dtype=int)
