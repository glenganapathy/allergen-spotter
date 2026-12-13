"""Experiment 1: how far do we get without training a classifier?

  prevalence     same score for every photo (how common the allergen is in train)
  zero-shot CLIP each available CLIP size (b32, l14, h14), prompt variant chosen on TRAIN by mAP
All numbers are reported on VAL, which is not used to choose anything.

Usage:  .venv\\Scripts\\python.exe -I src\\experiment1_clip_alone.py
Output: results/experiment1_clip_alone.txt, results/zero_shot_choice.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dataset import BACKBONES, ROOT, load_split  # noqa: E402
from metrics import average_precision, best_f1_thresholds, bootstrap_map, bootstrap_weights, evaluate  # noqa: E402
from clip_alone import VARIANTS, ZeroShot  # noqa: E402

OUT = ROOT / "results"


def mean_ap(Y: np.ndarray, S: np.ndarray) -> float:
    return float(np.mean([average_precision(Y[:, j], S[:, j])[0] for j in range(Y.shape[1])]))


def main() -> None:
    tables, val_scores, choice, log = {}, {}, {}, []
    Y_val = np.empty((0, 9))
    for backbone in BACKBONES:
        X_tr, Y_tr = load_split(backbone, "train")
        X_val, Y_val = load_split(backbone, "val")
        if not tables:
            prior = Y_tr.mean(axis=0)
            S = np.tile(prior, (len(Y_val), 1))
            tables["prevalence"], val_scores["prevalence"] = evaluate(Y_val, S, prior), S
        clip = ZeroShot(backbone)
        train_map = {v: mean_ap(Y_tr, clip.score(X_tr, v)) for v in VARIANTS}
        best = max(train_map, key=lambda v: train_map[v])
        choice[backbone] = best
        log.append(f"Zero-shot {backbone}: mAP per prompt variant (chosen on train)")
        log.append(f"  {'variant':<20}{'train':>7}{'val':>7}")
        log += [f"  {v:<20}{m:>7.3f}{mean_ap(Y_val, clip.score(X_val, v)):>7.3f}{'  <- chosen' if v == best else ''}"
                for v, m in train_map.items()]
        S = clip.score(X_val, best)
        name = f"zero-shot {backbone}"
        tables[name] = evaluate(Y_val, S, best_f1_thresholds(Y_tr, clip.score(X_tr, best)))
        val_scores[name] = S

    weights = bootstrap_weights(len(Y_val))
    boot = {m: bootstrap_map(Y_val, S, weights) for m, S in val_scores.items()}
    log.append(f"\nValidation summary ({len(Y_val)} photos; 95% bootstrap interval for mAP)")
    log.append(f"  {'model':<16}{'mAP':>7}{'95% interval':>18}{'macro F1':>10}{'P@90R':>8}")
    for m, t in tables.items():
        mean = t.iloc[-1]
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        log.append(f"  {m:<16}{mean['AP']:>7.3f}{f'[{lo:.3f}, {hi:.3f}]':>18}{mean['F1']:>10.3f}{mean['P@90R']:>8.3f}")
    for metric in ("AP", "F1", "P@90R"):
        wide = pd.DataFrame({m: t.set_index("allergen")[metric] for m, t in tables.items()})
        wide.insert(0, "positives", tables["prevalence"].set_index("allergen")["positives"].round().astype(int))
        log.append(f"\n{metric} per allergen (val)\n" + wide.round(3).to_string())

    report = "\n".join(log)
    (OUT / "experiment1_clip_alone.txt").write_text(report + "\n", encoding="utf-8")
    (OUT / "zero_shot_choice.json").write_text(json.dumps(choice, indent=1) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
