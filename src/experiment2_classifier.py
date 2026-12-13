"""Experiment 2: CLIP + classifier versus standalone (zero-shot) CLIP - the project's main hypothesis.

Trains one logistic regression per allergen on frozen CLIP features (TRAIN only: regularisation and
F1 thresholds come from 5-fold out-of-fold scores) and compares it on VAL with the zero-shot model
from experiment 1, using a paired bootstrap over photos.

Usage:  .venv\\Scripts\\python.exe -I src\\experiment2_classifier.py
Output: results/experiment2_classifier.txt,
        models/probe_<backbone>.npz (weights), features/oof_probe_<backbone>.npz (git-ignored)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from allergen_rules import ALLERGENS  # noqa: E402
from dataset import BACKBONES, ROOT, load_split  # noqa: E402
from metrics import (best_f1_thresholds, bootstrap_map, bootstrap_weights, evaluate,  # noqa: E402
                     paired_comparison)
from clip_classifier import C_GRID, train_probe  # noqa: E402
from clip_alone import ZeroShot  # noqa: E402

OUT = ROOT / "results"


def main() -> None:
    choice = json.loads((OUT / "zero_shot_choice.json").read_text(encoding="utf-8"))
    (ROOT / "models").mkdir(exist_ok=True)
    scores, tables, log = {}, {}, []
    Y_val = np.empty((0, 9))
    for backbone in BACKBONES:
        X_tr, Y_tr = load_split(backbone, "train")
        X_val, Y_val = load_split(backbone, "val")
        clip = ZeroShot(backbone)
        zs = f"zero-shot {backbone}"
        scores[zs] = clip.score(X_val, choice[backbone])
        tables[zs] = evaluate(Y_val, scores[zs], best_f1_thresholds(Y_tr, clip.score(X_tr, choice[backbone])))

        probe, oof, curves = train_probe(X_tr, Y_tr)
        thresholds = best_f1_thresholds(Y_tr, oof)
        np.savez(ROOT / "models" / f"probe_{backbone}.npz", allergens=np.array(ALLERGENS), W=probe.W, b=probe.b,
                 C=probe.C, thresholds=thresholds)
        np.savez(ROOT / "features" / f"oof_probe_{backbone}.npz", oof=oof)
        clf = f"classifier {backbone}"
        scores[clf] = probe.logits(X_val)
        tables[clf] = evaluate(Y_val, scores[clf], thresholds)
        train_fit = evaluate(Y_tr, probe.logits(X_tr), thresholds).iloc[-1]["AP"]
        log.append(f"{clf}: mAP on photos it trained on {train_fit:.3f} | cross-validated {curves.max(axis=1).mean():.3f}"
                   f" | validation {tables[clf].iloc[-1]['AP']:.3f}")
        log.append("  chosen C: " + ", ".join(f"{a} {C:g}" for a, C in zip(ALLERGENS, probe.C))
                   + f"  (searched {C_GRID[0]:g} to {C_GRID[-1]:g})")

    weights = bootstrap_weights(len(Y_val), draws=5000)
    log.append(f"\nValidation summary ({len(Y_val)} photos; 95% bootstrap interval for mAP)")
    log.append(f"  {'model':<16}{'mAP':>7}{'95% interval':>18}{'macro F1':>10}{'P@90R':>8}")
    for m, t in tables.items():
        lo, hi = np.percentile(bootstrap_map(Y_val, scores[m], weights), [2.5, 97.5])
        mean = t.iloc[-1]
        log.append(f"  {m:<16}{mean['AP']:>7.3f}{f'[{lo:.3f}, {hi:.3f}]':>18}{mean['F1']:>10.3f}{mean['P@90R']:>8.3f}")

    pairs = [(f"zero-shot {b}", f"classifier {b}") for b in reversed(BACKBONES)]
    pairs += [(f"classifier {small}", f"classifier {big}") for small, big in zip(BACKBONES, BACKBONES[1:])]
    for old, new in pairs:
        c = paired_comparison(Y_val, scores[old], scores[new], weights)
        log.append(f"\nPaired bootstrap, AP: {old} -> {new}\n" + c.round(4).to_string(index=False))
    for metric in ("AP", "F1", "precision", "recall", "P@90R"):
        wide = pd.DataFrame({m: t.set_index("allergen")[metric] for m, t in tables.items()})
        wide.insert(0, "prevalence", tables[f"zero-shot {BACKBONES[0]}"].set_index("allergen")["prevalence"])
        log.append(f"\n{metric} per allergen (val)\n" + wide.round(3).to_string())

    report = "\n".join(log)
    (OUT / "experiment2_classifier.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
