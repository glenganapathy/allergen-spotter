"""Was the final test easier than validation? The same three versions, scored on both.

mAP can't answer this, because it rises when an allergen is more common, and the restaurant photos contain more
allergens than the recipes. AUC doesn't depend on that: it is the chance that a photo with the allergen scores higher
than a photo without it, and guessing always gives 0.5.

Nothing is trained here. Validation is scored with the saved models; the test answers come from final_test.py's file.

Usage:  .venv\\Scripts\\python.exe -I src\\validation_vs_test.py
Output: results/validation_vs_test.txt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from allergen_rules import ALLERGENS  # noqa: E402
from dataset import ROOT, load_split  # noqa: E402
from final_test import MAIN, VERSIONS, score_all  # noqa: E402
from metrics import average_precision  # noqa: E402

NAMES = {"zero-shot": "CLIP alone", "classifier": "CLIP + classifier", "clf+dish": "CLIP + classifier + dish names"}


def per_allergen(Y: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(AP [9], AUC [9])"""
    cols = range(Y.shape[1])
    return (np.array([average_precision(Y[:, j], S[:, j])[0] for j in cols]),
            np.array([roc_auc_score(Y[:, j], S[:, j]) for j in cols]))


def main() -> None:
    X_val, Y_val = load_split(MAIN, "val")
    val = {m: S for m, (S, _) in score_all(MAIN, X_val).items()}
    answers = pd.read_csv(ROOT / "results" / "final_test_predictions.csv")
    Y_test = (answers[[f"true_{a}" for a in ALLERGENS]] != "no").to_numpy(int)
    # a margin is the score minus a fixed cut-off per allergen, so it ranks the photos exactly like the score
    test = {m: answers[[f"{m}_{a}_margin" for a in ALLERGENS]].to_numpy(float) for m in VERSIONS}

    log = [f"Validation ({len(Y_val)} recipes) against the final test ({len(Y_test)} restaurant photos), {MAIN}",
           "Mean over the nine allergens.", f"  {'':<32}{'mAP':^14}{'AUC':^14}",
           f"  {'version':<32}{'val':>7}{'test':>7}{'val':>7}{'test':>7}",
           f"  {'guessing':<32}{Y_val.mean():>7.3f}{Y_test.mean():>7.3f}{0.5:>7.3f}{0.5:>7.3f}"]
    aucs = {}
    for m in VERSIONS:
        (ap_val, auc_val), (ap_test, auc_test) = per_allergen(Y_val, val[m]), per_allergen(Y_test, test[m])
        log.append(f"  {NAMES[m]:<32}{ap_val.mean():>7.3f}{ap_test.mean():>7.3f}{auc_val.mean():>7.3f}{auc_test.mean():>7.3f}")
        short = NAMES[m].replace("CLIP + classifier", "classifier").replace("classifier + dish names", "+ dish names")
        aucs[f"{short}, val"], aucs[f"{short}, test"] = auc_val, auc_test
    log.append("\nAUC per allergen\n" + pd.DataFrame(aucs, index=list(ALLERGENS)).round(3).to_string())
    report = "\n".join(log)
    (ROOT / "results" / "validation_vs_test.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
