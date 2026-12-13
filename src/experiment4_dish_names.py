"""Experiment 4: dish-name model, alone and blended with the classifier from experiment 2.

Everything is fitted on TRAIN and reported on VAL. The main model, fixed in advance, is the blend
classifier + dish names; "blend all 4" (zero-shot, classifier, ingredient-first, dish names) is
secondary. Run after experiments 1, 2 and 3.

Usage:  .venv\\Scripts\\python.exe -I src\\experiment4_dish_names.py
Output: results/experiment4_dish_names.txt,
        models/dish_blend_<backbone>.npz
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clip_alone import ZeroShot  # noqa: E402
from clip_dish_names import title_embeddings, train_blend, train_dish_names  # noqa: E402
from dataset import BACKBONES, ROOT, load_split, load_table  # noqa: E402
from experiment3_ingredients import allergen_logits  # noqa: E402
from metrics import (average_precision, best_f1_thresholds, bootstrap_map, bootstrap_weights,  # noqa: E402
                     evaluate, paired_comparison)

OUT = ROOT / "results"
MODELS = ROOT / "models"


def main() -> None:
    choice = json.loads((OUT / "zero_shot_choice.json").read_text(encoding="utf-8"))
    table = load_table()
    train_titles = table.loc[table["split"] == "train", "title"].to_numpy().tolist()
    scores, tables, log = {}, {}, []
    Y_val = np.empty((0, 9))
    for bb in BACKBONES:
        X_tr, Y_tr = load_split(bb, "train")
        X_val, Y_val = load_split(bb, "val")
        dish, dish_tr, settings = train_dish_names(X_tr, train_titles, title_embeddings(bb, train_titles), Y_tr)
        cv = {s: np.mean([average_precision(Y_tr[:, j], S[:, j])[0] for j in range(9)]) for s, S in settings.items()}
        log.append(f"\nDish names, {bb}: train mAP (own recipe hidden) by number of titles k and temperature; "
                   f"chosen k={dish.k}, temperature={dish.temperature}\n"
                   + pd.Series(cv).unstack().round(3).to_string())

        clip, probe = ZeroShot(bb), np.load(MODELS / f"probe_{bb}.npz")
        ingr = np.load(MODELS / f"ingredients_{bb}.npz")
        groups = ingr["groups"].tolist()
        # scores on train (out-of-fold or own recipe hidden) and on val
        tr = {"zero-shot": clip.score(X_tr, choice[bb]),
              "classifier": np.load(ROOT / "features" / f"oof_probe_{bb}.npz")["oof"],
              "ingredient-first": allergen_logits(np.load(ROOT / "features" / f"oof_groups_{bb}.npz")["oof"], groups),
              "dish names": dish_tr}
        va = {"zero-shot": clip.score(X_val, choice[bb]), "classifier": X_val @ probe["W"].T + probe["b"],
              "ingredient-first": allergen_logits(X_val @ ingr["W"].T + ingr["b"], groups), "dish names": dish.logits(X_val)}
        for name, parts in {"clf+dish": ["classifier", "dish names"], "all 4": list(va)}.items():
            blend = train_blend([tr[p] for p in parts], Y_tr)
            tr[name], va[name] = blend.logits([tr[p] for p in parts]), blend.logits([va[p] for p in parts])
            if name == "clf+dish":
                np.savez(MODELS / f"dish_blend_{bb}.npz", W=blend.W, b=blend.b, k=dish.k, temperature=dish.temperature,
                         thresholds=best_f1_thresholds(Y_tr, tr[name]))
        for name in va:
            scores[f"{name} {bb}"] = va[name]
            tables[f"{name} {bb}"] = evaluate(Y_val, va[name], best_f1_thresholds(Y_tr, tr[name]))

    weights = bootstrap_weights(len(Y_val), draws=5000)
    head = [f"Validation summary ({len(Y_val)} photos; 95% bootstrap interval for mAP)",
            f"  {'model':<22}{'mAP':>7}{'95% interval':>18}{'macro F1':>10}{'P@90R':>8}"]
    for m, t in tables.items():
        lo, hi = np.percentile(bootstrap_map(Y_val, scores[m], weights), [2.5, 97.5])
        mean = t.iloc[-1]
        head.append(f"  {m:<22}{mean['AP']:>7.3f}{f'[{lo:.3f}, {hi:.3f}]':>18}{mean['F1']:>10.3f}{mean['P@90R']:>8.3f}")
    pairs = [(f"{old} {bb}", f"{new} {bb}") for bb in reversed(BACKBONES)
             for old, new in (("classifier", "clf+dish"), ("clf+dish", "all 4"), ("zero-shot", "clf+dish"))]
    pairs += [(f"{m} {small}", f"{m} {big}") for small, big in zip(BACKBONES, BACKBONES[1:]) for m in ("classifier", "clf+dish")]
    for old, new in pairs:
        c = paired_comparison(Y_val, scores[old], scores[new], weights)
        head.append(f"\nPaired bootstrap, AP: {old} -> {new}\n" + c.round(4).to_string(index=False))
    best = BACKBONES[-1]
    for metric in ("AP", "F1", "P@90R"):
        wide = pd.DataFrame({m: t.set_index("allergen")[metric] for m, t in tables.items() if m.endswith(best)})
        head.append(f"\n{metric} per allergen (val, {best})\n" + wide.round(3).to_string())

    report = "\n".join(head + log)
    (OUT / "experiment4_dish_names.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
