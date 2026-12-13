"""The final test. Scores the locked models once on our own restaurant photos.

Nothing is trained or tuned here: model weights, prompts and yes/no cut-offs were all fixed on TRAIN in experiments 1-4.
Decided before the first run:
  main result      ViT-H/14 (our best CLIP on validation): zero-shot CLIP, + classifier, + classifier + dish names
  hypothesis       zero-shot -> classifier, paired bootstrap on mAP
  our extra idea   classifier -> classifier + dish names, same test
  also reported    the two smaller CLIPs (no significance tests), visible vs hidden allergens, menu vs customer photos
Two photos of one dish are not independent, so the bootstrap draws whole dishes.

Usage:  .venv\\Scripts\\python.exe -I src\\final_test.py --split val    # rehearsal: must repeat experiment 4's numbers
        .venv\\Scripts\\python.exe -I src\\embed.py h14 --csv data/processed/test_set.csv --name test   (also b32, l14)
        .venv\\Scripts\\python.exe -I src\\final_test.py
Output: results/final_test.txt and results/final_test_predictions.csv (every answer; the web app and its charts use it)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from allergen_rules import ALLERGENS  # noqa: E402
from clip_alone import ZeroShot  # noqa: E402
from clip_dish_names import Blend, DishNames, title_embeddings  # noqa: E402
from dataset import ROOT, load_features, load_split, load_table  # noqa: E402
from metrics import best_f1_thresholds, bootstrap_map, bootstrap_weights, evaluate, paired_comparison  # noqa: E402

OUT, MODELS = ROOT / "results", ROOT / "models"
MAIN, SMALLER = "h14", ("l14", "b32")
VERSIONS = ("zero-shot", "classifier", "clf+dish")
MIN_PHOTOS = 5  # an allergen needs this many photos on each side of a visible/hidden or menu/customer comparison
DRAWS = 5000


def score_all(backbone: str, X: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{version: (scores [N, 9], cut-offs [9])} for image features X, using the saved models."""
    variant = json.loads((OUT / "zero_shot_choice.json").read_text(encoding="utf-8"))[backbone]
    X_tr, Y_tr = load_split(backbone, "train")
    table = load_table()
    titles = table.loc[table["split"] == "train", "title"].to_numpy().tolist()
    clip, probe, both = ZeroShot(backbone), np.load(MODELS / f"probe_{backbone}.npz"), np.load(MODELS / f"dish_blend_{backbone}.npz")
    dish = DishNames(titles, title_embeddings(backbone, titles), Y_tr.astype(np.float64), int(both["k"]), float(both["temperature"]))
    classifier = X @ probe["W"].T + probe["b"]
    return {"zero-shot": (clip.score(X, variant), best_f1_thresholds(Y_tr, clip.score(X_tr, variant))),
            "classifier": (classifier, probe["thresholds"]),
            "clf+dish": (Blend(both["W"], both["b"]).logits([classifier, dish.logits(X)]), both["thresholds"])}


def auc(s: np.ndarray, pos: np.ndarray, neg: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Chance that a random `pos` photo scores higher than a random `neg` photo, per resample [B]. Guessing gives 0.5.
    Unlike AP it does not depend on how common the allergen is, so groups of different sizes can be compared."""
    higher = np.sign(s[pos][:, None] - s[neg][None, :]) / 2 + 0.5
    wp, wn = weights[:, pos], weights[:, neg]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.einsum("bp,pn,bn->b", wp, higher, wn, optimize=True) / (wp.sum(1) * wn.sum(1))


def interval(draws: np.ndarray) -> str:
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return f"[{lo:.3f}, {hi:.3f}]"


def summary(Y: np.ndarray, scores: dict, weights: np.ndarray) -> tuple[list[str], dict[str, pd.DataFrame]]:
    tables = {m: evaluate(Y, S, cut) for m, (S, cut) in scores.items()}
    lines = [f"  {'model':<18}{'mAP':>7}{'95% interval':>18}{'macro F1':>10}{'P@90R':>8}",
             f"  {'guessing':<18}{Y.mean():>7.3f}"]
    for m, t in tables.items():
        mean = t.iloc[-1]
        lines.append(f"  {m:<18}{mean['AP']:>7.3f}{interval(bootstrap_map(Y, scores[m][0], weights)):>18}"
                     f"{mean['F1']:>10.3f}{mean['P@90R']:>8.3f}")
    return lines, tables


def visible_hidden(Y: np.ndarray, V: np.ndarray, scores: dict, weights: np.ndarray) -> tuple[list[str], pd.DataFrame]:
    """Same photos without the allergen on one side; photos where it is visible, or hidden, on the other."""
    one = np.ones((1, len(Y)))
    rows, lines = [], []
    for m, (S, cut) in scores.items():
        draws = []
        for j, a in enumerate(ALLERGENS):
            vis, hid, neg = (np.flatnonzero(c) for c in (V[:, j] == 1, (Y[:, j] == 1) & (V[:, j] == 0), Y[:, j] == 0))
            enough = min(len(vis), len(hid)) >= MIN_PHOTOS
            flag = S[:, j] >= cut[j]
            rows.append({"model": m, "allergen": a, "visible": len(vis), "hidden": len(hid), "compared": enough,
                         **{f"AUC_{n}": auc(S[:, j], g, neg, one)[0] if enough else np.nan for n, g in (("visible", vis), ("hidden", hid))},
                         **{f"found_{n}": flag[g].mean() if len(g) else np.nan for n, g in (("visible", vis), ("hidden", hid))}})
            if enough:
                draws.append([auc(S[:, j], g, neg, weights) for g in (vis, hid)])
        t = pd.DataFrame([r for r in rows if r["model"] == m and r["compared"]])
        gap = np.nanmean([v - h for v, h in draws], axis=0)
        lines.append(f"  {m:<18}{t['AUC_visible'].mean():>9.3f}{t['AUC_hidden'].mean():>8.3f}"
                     f"{t['AUC_visible'].mean() - t['AUC_hidden'].mean():>8.3f}{interval(gap):>18}"
                     f"{t['found_visible'].mean():>10.0%}{t['found_hidden'].mean():>8.0%}")
    used = [r["allergen"] for r in rows[:len(ALLERGENS)] if r["compared"]]
    head = [f"Mean over {', '.join(used)} (at least {MIN_PHOTOS} photos of each kind). 'found' = flagged at the fixed cut-off.",
            f"  {'model':<18}{'visible':>9}{'hidden':>8}{'gap':>8}{'95% interval':>18}{'found vis':>10}{'hid':>8}"]
    return head + lines, pd.DataFrame(rows)


def menu_customer(T: pd.DataFrame, Y: np.ndarray, scores: dict, weights: np.ndarray) -> list[str]:
    menu = (T["photo_type"] == "menu").to_numpy()
    use = [j for j in range(len(ALLERGENS)) if all(min(Y[g, j].sum(), (1 - Y[g, j]).sum()) >= MIN_PHOTOS for g in (menu, ~menu))]
    pair = T.groupby("dish_id")["photo_type"].transform("nunique").eq(2).to_numpy()
    lines = [f"AUC, mean over {', '.join(ALLERGENS[j] for j in use)}; then F1 over all 9 answers for the "
             f"{T.loc[pair, 'dish_id'].nunique()} dishes that have both photos.",
             f"  {'model':<18}{'menu':>7}{'customer':>10}{'gap':>8}{'95% interval':>18}{'F1 menu':>10}{'F1 cust.':>10}"]
    for m, (S, cut) in scores.items():
        def mean_auc(g, w):
            return np.nanmean([auc(S[:, j], np.flatnonzero(g & (Y[:, j] == 1)), np.flatnonzero(g & (Y[:, j] == 0)), w) for j in use], axis=0)
        one = np.ones((1, len(Y)))
        a, b = mean_auc(menu, one)[0], mean_auc(~menu, one)[0]
        flag, f1 = S >= cut, []
        for g in (menu & pair, ~menu & pair):
            f1.append(2 * (flag[g] & (Y[g] == 1)).sum() / (flag[g].sum() + Y[g].sum()))
        lines.append(f"  {m:<18}{a:>7.3f}{b:>10.3f}{a - b:>8.3f}{interval(mean_auc(menu, weights) - mean_auc(~menu, weights)):>18}"
                     f"{f1[0]:>10.3f}{f1[1]:>10.3f}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), default="test")
    split = ap.parse_args().split
    if split == "val":
        X, Y = load_split(MAIN, "val")
        print("\n".join(summary(Y, score_all(MAIN, X), bootstrap_weights(len(Y), draws=DRAWS))[0]))
        return

    T = load_table(ROOT / "data" / "processed" / "test_set.csv")
    Y, V = T[list(ALLERGENS)].to_numpy(int), T[[f"visible_{a}" for a in ALLERGENS]].to_numpy(int)
    images = T["image"].to_numpy().tolist()
    weights = bootstrap_weights(len(T), clusters=T["dish_id"].to_numpy(), draws=DRAWS)
    main_scores = score_all(MAIN, load_features(MAIN, images, "test"))
    md5 = hashlib.md5((ROOT / "data" / "test" / "labels.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    lines, tables = summary(Y, main_scores, weights)
    log = [f"FINAL TEST: {len(T)} photos of {T['dish_id'].nunique()} dishes from {T['restaurant'].nunique()} restaurants "
           f"(labels.csv md5 {md5[:8]})", "95% intervals: bootstrap over dishes.", "", f"Main result, {MAIN}", *lines]
    for old, new in (("zero-shot", "classifier"), ("classifier", "clf+dish"), ("zero-shot", "clf+dish")):
        c = paired_comparison(Y, main_scores[old][0], main_scores[new][0], weights)
        log.append(f"\nPaired bootstrap, AP: {old} -> {new}\n" + c.round(4).to_string(index=False))
    for metric in ("AP", "F1", "precision", "recall", "P@90R"):
        wide = pd.DataFrame({m: t.set_index("allergen")[metric] for m, t in tables.items()})
        wide.insert(0, "prevalence", tables[VERSIONS[0]].set_index("allergen")["prevalence"])
        log.append(f"\n{metric} per allergen\n" + wide.round(3).to_string())
    lines, _ = visible_hidden(Y, V, main_scores, weights)
    log += ["", "Visible vs hidden allergens (AUC, 0.5 = guessing)", *lines]
    log += ["", "Menu vs customer photos", *menu_customer(T, Y, main_scores, weights)]
    for backbone in SMALLER:
        lines, _ = summary(Y, score_all(backbone, load_features(backbone, images, "test")), weights)
        log += ["", f"Smaller CLIP, {backbone}", *lines]

    out = T[["dish_id", "photo_type", "restaurant", "dish_name"]].copy()
    for j, a in enumerate(ALLERGENS):
        out[f"true_{a}"] = np.where(Y[:, j] == 0, "no", np.where(V[:, j] == 1, "visible", "hidden"))
        for m, (S, cut) in main_scores.items():
            out[f"{m}_{a}"] = (S[:, j] >= cut[j]).astype(int)
            out[f"{m}_{a}_margin"] = (S[:, j] - cut[j]).round(4)  # above 0 = flagged
    report = "\n".join(log)
    (OUT / "final_test.txt").write_text(report + "\n", encoding="utf-8")
    out.to_csv(OUT / "final_test_predictions.csv", index=False)
    print(report)


if __name__ == "__main__":
    main()
