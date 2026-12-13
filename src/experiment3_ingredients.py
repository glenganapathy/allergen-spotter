"""Experiment 3: ingredient-first model, photo -> ingredient groups (learned) -> allergens (fixed lookup).

Step A: one logistic regression per ingredient group (butter, shrimp, soy sauce, ...) on CLIP features.
Step B: no learning. GROUP_ALLERGENS says which groups carry which allergen, and the group
        probabilities are combined with a "noisy-or": the allergen is absent only if every one of its
        groups is absent, so P(allergen) = 1 - product of (1 - P(group)).
Because step B is a lookup, each prediction can be explained by the groups behind it.

It is compared, alone and blended, with the classifier from experiment 2.

Everything is fitted on TRAIN (blends on out-of-fold scores) and reported on VAL. The main blend,
fixed in advance, is zero-shot + classifier + ingredient-first; the two-model blends are shown only
to see which part matters.

Usage:  .venv\\Scripts\\python.exe -I src\\experiment3_ingredients.py
Output: results/experiment3_ingredients.txt, models/ingredients_<backbone>.npz, models/blend_<backbone>.npz,
        features/oof_groups_<backbone>.npz (git-ignored)
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from allergen_rules import ALLERGENS, GROUP_ALLERGENS, GROUPS  # noqa: E402
from clip_alone import ZeroShot  # noqa: E402
from clip_classifier import Probe, train_probe  # noqa: E402
from clip_dish_names import train_blend  # noqa: E402
from dataset import BACKBONES, ROOT, load_split, load_table  # noqa: E402
from metrics import (average_precision, best_f1_thresholds, bootstrap_map, bootstrap_weights,  # noqa: E402
                     evaluate, paired_comparison)

OUT = ROOT / "results"
BLENDS = {"blend zs+clf": (0, 1), "blend clf+ingr": (1, 2), "blend all 3": (0, 1, 2)}
MIN_POSITIVES = 20  # groups seen in fewer training photos cannot be learned and are left out


def group_matrix(table: pd.DataFrame, groups: list[str]) -> np.ndarray:
    """[N, G] 0/1: which ingredient groups each recipe contains."""
    present = [set(s.split("|")) for s in table["groups"].to_numpy().tolist()]
    return np.array([[int(g in p) for g in groups] for p in present])


def learnable_groups(train: pd.DataFrame) -> list[str]:
    counts = group_matrix(train, list(GROUPS)).sum(axis=0)
    return [g for g, n in zip(GROUPS, counts) if n >= MIN_POSITIVES]


def carries(groups: list[str]) -> np.ndarray:
    """[G, 9] 0/1 lookup: does this ingredient group carry this allergen?"""
    return np.array([[int(a in GROUP_ALLERGENS[g]) for a in ALLERGENS] for g in groups])


def allergen_logits(group_logits: np.ndarray, groups: list[str]) -> np.ndarray:
    """Noisy-or over each allergen's groups, returned as log-odds [N, 9]."""
    log_absent = -np.logaddexp(0, group_logits) @ carries(groups)  # log of product of (1 - p)
    log_absent = np.minimum(log_absent, -1e-12)
    return np.log(-np.expm1(log_absent)) - log_absent


@dataclass
class IngredientFirst:
    groups: list[str]
    probe: Probe

    def group_probabilities(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-self.probe.logits(X)))

    def logits(self, X: np.ndarray) -> np.ndarray:
        return allergen_logits(self.probe.logits(X), self.groups)

    def explain(self, p: np.ndarray, allergen: str, top: int = 2) -> list[tuple[str, float]]:
        """The most likely ingredient groups behind `allergen` for one photo's group probabilities."""
        idx = [i for i, g in enumerate(self.groups) if allergen in GROUP_ALLERGENS[g]]
        idx.sort(key=lambda i: -p[i])
        return [(self.groups[i], float(p[i])) for i in idx[:top]]


def train_ingredient_first(X: np.ndarray, train: pd.DataFrame) -> tuple[IngredientFirst, np.ndarray]:
    """Returns the model and its out-of-fold GROUP logits on the training photos."""
    groups = learnable_groups(train)
    probe, oof, _ = train_probe(X, group_matrix(train, groups))
    return IngredientFirst(groups, probe), oof


def main() -> None:
    choice = json.loads((OUT / "zero_shot_choice.json").read_text(encoding="utf-8"))
    table = load_table()
    train, val = (table[table["split"] == s] for s in ("train", "val"))
    scores, tables, log, group_rows = {}, {}, [], []
    Y_val = np.empty((0, 9))
    for bb in BACKBONES:
        X_tr, Y_tr = load_split(bb, "train")
        X_val, Y_val = load_split(bb, "val")
        clip, saved = ZeroShot(bb), np.load(ROOT / "models" / f"probe_{bb}.npz")
        ingr, group_oof = train_ingredient_first(X_tr, train)
        np.savez(ROOT / "features" / f"oof_groups_{bb}.npz", oof=group_oof)

        # [zero-shot, classifier, ingredient-first] on train (out-of-fold) and val
        tr = [clip.score(X_tr, choice[bb]), np.load(ROOT / "features" / f"oof_probe_{bb}.npz")["oof"],
              allergen_logits(group_oof, ingr.groups)]
        va = [clip.score(X_val, choice[bb]), X_val @ saved["W"].T + saved["b"], ingr.logits(X_val)]
        for name, s_tr, s_va in zip(("zero-shot", "classifier", "ingredient-first"), tr, va):
            scores[f"{name} {bb}"] = s_va
            tables[f"{name} {bb}"] = evaluate(Y_val, s_va, best_f1_thresholds(Y_tr, s_tr))
        np.savez(ROOT / "models" / f"ingredients_{bb}.npz", groups=np.array(ingr.groups),
                 W=ingr.probe.W.astype(np.float32), b=ingr.probe.b.astype(np.float32), C=ingr.probe.C,
                 thresholds=best_f1_thresholds(Y_tr, tr[2]))
        for name, parts in BLENDS.items():
            blend = train_blend([tr[i] for i in parts], Y_tr)
            s_va = blend.logits([va[i] for i in parts])
            thresholds = best_f1_thresholds(Y_tr, blend.logits([tr[i] for i in parts]))
            scores[f"{name} {bb}"] = s_va
            tables[f"{name} {bb}"] = evaluate(Y_val, s_va, thresholds)
            if name == "blend all 3":
                np.savez(ROOT / "models" / f"blend_{bb}.npz", W=blend.W, b=blend.b, thresholds=thresholds)

        # How well are single ingredients recognised, and is the explanation right?
        G_val, p_val = group_matrix(val, ingr.groups), ingr.group_probabilities(X_val)
        G_tr = group_matrix(train, ingr.groups)
        for k, g in enumerate(ingr.groups):
            y = G_val[:, k]
            group_rows.append({"backbone": bb, "group": g, "allergens": ",".join(GROUP_ALLERGENS[g]),
                               "val_positives": int(y.sum()), "prevalence": y.mean(),
                               "AP": average_precision(y, p_val[:, k])[0] if y.any() else np.nan})
        log.append(f"\nExplanations, {bb}: among val photos that contain the allergen, how often is the ingredient "
                   "named first really in the recipe?\n"
                   f"  {'allergen':<10}{'photos':>7}{'model':>8}{'always name the commonest':>28}")
        hits = []
        for j, a in enumerate(ALLERGENS):
            idx = np.array([k for k, g in enumerate(ingr.groups) if a in GROUP_ALLERGENS[g]])
            rows = np.flatnonzero(Y_val[:, j])
            named = idx[p_val[np.ix_(rows, idx)].argmax(axis=1)]
            common = idx[G_tr[:, idx].sum(axis=0).argmax()]
            hits.append((G_val[rows, named].mean(), G_val[rows, common].mean()))
            log.append(f"  {a:<10}{len(rows):>7}{hits[-1][0]:>8.3f}{hits[-1][1]:>28.3f}")
        log.append(f"  {'mean':<10}{'':>7}{np.mean([h[0] for h in hits]):>8.3f}{np.mean([h[1] for h in hits]):>28.3f}")

    weights = bootstrap_weights(len(Y_val), draws=5000)
    head = [f"Validation summary ({len(Y_val)} photos; 95% bootstrap interval for mAP)",
            f"  {'model':<22}{'mAP':>7}{'95% interval':>18}{'macro F1':>10}{'P@90R':>8}"]
    for m, t in tables.items():
        lo, hi = np.percentile(bootstrap_map(Y_val, scores[m], weights), [2.5, 97.5])
        mean = t.iloc[-1]
        head.append(f"  {m:<22}{mean['AP']:>7.3f}{f'[{lo:.3f}, {hi:.3f}]':>18}{mean['F1']:>10.3f}{mean['P@90R']:>8.3f}")
    for bb in reversed(BACKBONES):
        for new in ("ingredient-first", "blend all 3", "blend zs+clf", "blend clf+ingr"):
            c = paired_comparison(Y_val, scores[f"classifier {bb}"], scores[f"{new} {bb}"], weights)
            shown = c if new in ("ingredient-first", "blend all 3") else c.tail(1)
            head.append(f"\nPaired bootstrap, AP: classifier {bb} -> {new} {bb}\n" + shown.round(4).to_string(index=False))
    best = BACKBONES[-1]
    for metric in ("AP", "F1", "P@90R"):
        wide = pd.DataFrame({m: t.set_index("allergen")[metric] for m, t in tables.items() if m.endswith(best)})
        head.append(f"\n{metric} per allergen (val, {best})\n" + wide.round(3).to_string())
    groups = pd.DataFrame(group_rows)
    shown = groups[(groups["backbone"] == best) & (groups["val_positives"] >= 20)].sort_values("AP", ascending=False)
    log.append(f"\nIngredient groups, {best} (val, at least 20 photos)\n"
               + shown.drop(columns="backbone").round(3).to_string(index=False))

    report = "\n".join(head + log)
    (OUT / "experiment3_ingredients.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
