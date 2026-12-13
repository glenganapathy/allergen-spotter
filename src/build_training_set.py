"""Build the training/validation table from Epicurious + TheMealDB.

  1. unpack the Epicurious Kaggle zip    -> data/raw/epicurious/{recipes.csv, images/}
  2. download TheMealDB meals + photos   -> data/raw/themealdb/{meals.json, images/}
  3. label every recipe with allergen_rules; drop unreadable, tiny, blank and shared photos
     and duplicate recipes
  4. stratified 85/15 train/val split    -> data/processed/recipes.csv
                                            results/training_data_summary.txt
Re-runnable: finished downloads/extractions are skipped.

The saved recipes.csv also leaves out 184 photos that are near-identical to another recipe's photo (CLIP similarity of
0.96 or more). We found those separately, so a new run of this script keeps slightly more recipes than our table has.

Usage: .venv\\Scripts\\python.exe -I src\\build_training_set.py "<epicurious zip>"
"""
import ast
import hashlib
import io
import json
import string
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from PIL import Image, ImageStat  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from allergen_rules import ALLERGENS, label_recipe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EPI_DIR = ROOT / "data" / "raw" / "epicurious"
MDB_DIR = ROOT / "data" / "raw" / "themealdb"
OUT_CSV = ROOT / "data" / "processed" / "recipes.csv"
SUMMARY = ROOT / "results" / "training_data_summary.txt"

MDB_API = "https://www.themealdb.com/api/json/v1/1/search.php"
HEADERS = {"User-Agent": "course-project-allergen-detector/0.1"}
SEED = 441
VAL_FRACTION = 0.15
MIN_SIDE = 100   # px; smaller images are too blurry to be useful
MIN_PIXEL_STD = 15.0  # grayscale std below this = blank frame / plain background (checked by eye)


# ---------------------------------------------------------------- 1. Epicurious
def unpack_epicurious(zip_path: Path) -> tuple[Path, Path]:
    csv_path, img_dir = EPI_DIR / "recipes.csv", EPI_DIR / "images"
    if csv_path.exists() and img_dir.exists():
        print("Epicurious already unpacked")
        return csv_path, img_dir
    img_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            base = Path(info.filename).name  # flatten: never trust paths inside an archive
            if info.is_dir() or not base.lower().endswith((".jpg", ".csv")):
                continue
            target = csv_path if base.lower().endswith(".csv") else img_dir / base
            with z.open(info) as src:
                target.write_bytes(src.read())
    print(f"Unpacked Epicurious: {sum(1 for _ in img_dir.iterdir())} images")
    return csv_path, img_dir


def epicurious_records(csv_path: Path, img_dir: Path) -> list[dict]:
    df = pd.read_csv(csv_path)
    records = []
    for i, row in df.iterrows():
        img = img_dir / f"{row['Image_Name']}.jpg"
        if not isinstance(row["Image_Name"], str) or not img.exists():
            continue
        records.append({"id": f"epi_{i:05d}", "source": "epicurious",
                        "title": row["Title"] if isinstance(row["Title"], str) else "",
                        "image": img, "lines": ast.literal_eval(row["Ingredients"])})
    return records


# ---------------------------------------------------------------- 2. TheMealDB
def _get(url: str, **kwargs) -> requests.Response:
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30, **kwargs)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_themealdb() -> list[dict]:
    img_dir, meta = MDB_DIR / "images", MDB_DIR / "meals.json"
    img_dir.mkdir(parents=True, exist_ok=True)
    if meta.exists():
        meals = json.loads(meta.read_text(encoding="utf-8"))
    else:
        by_id = {}
        for letter in string.ascii_lowercase:
            for m in _get(MDB_API, params={"f": letter}).json().get("meals") or []:
                by_id[m["idMeal"]] = m
            time.sleep(0.3)  # be polite to the free API
        meals = list(by_id.values())
        meta.write_text(json.dumps(meals, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"TheMealDB: {len(meals)} meals")

    def download(meal: dict) -> None:
        target = img_dir / f"{meal['idMeal']}.jpg"
        if meal.get("strMealThumb") and not target.exists():
            target.write_bytes(_get(meal["strMealThumb"]).content)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, meals))

    records = []
    for m in meals:
        lines = [f"{m.get(f'strMeasure{k}') or ''} {m[f'strIngredient{k}']}".strip()
                 for k in range(1, 21) if (m.get(f"strIngredient{k}") or "").strip()]
        img = img_dir / f"{m['idMeal']}.jpg"
        if img.exists():
            records.append({"id": f"mdb_{m['idMeal']}", "source": "themealdb",
                            "title": m["strMeal"], "image": img, "lines": lines})
    return records


# ---------------------------------------------------------------- 3. label + clean
def inspect_image(path: Path) -> tuple[str | None, int, int, float]:
    """(md5, width, height, grayscale pixel std); md5 is None if the file cannot be decoded."""
    try:
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            std = ImageStat.Stat(im.convert("L")).stddev[0]
            return hashlib.md5(data).hexdigest(), im.size[0], im.size[1], std
    except Exception:
        return None, 0, 0, 0.0


def build_table(records: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    log = [f"Recipes with a photo file: {len(records)} "
           f"(epicurious {sum(r['source'] == 'epicurious' for r in records)}, "
           f"themealdb {sum(r['source'] == 'themealdb' for r in records)})"]
    rows = []
    for r in records:
        lab = label_recipe(r["lines"])
        rows.append({"id": r["id"], "source": r["source"], "title": r["title"],
                     "image": r["image"].relative_to(ROOT).as_posix(), "_path": r["image"],
                     "n_ingredients": len(r["lines"]), **lab.allergens,
                     "groups": "|".join(sorted(lab.groups))})
    df = pd.DataFrame(rows)

    with ThreadPoolExecutor(max_workers=8) as pool:
        info = list(pool.map(inspect_image, df["_path"]))
    df["md5"], df["width"], df["height"], df["pixel_std"] = zip(*info)
    df = df.drop(columns="_path")

    def drop(mask, reason):
        nonlocal df
        log.append(f"  - {reason}: {int(mask.sum())}")
        df = df[~mask]

    log.append("Removed:")
    drop(df["md5"].isna(), "unreadable image")
    drop(df[["width", "height"]].min(axis=1) < MIN_SIDE, f"image smaller than {MIN_SIDE}px")
    drop(df["pixel_std"] < MIN_PIXEL_STD, f"blank frame / plain background (pixel std < {MIN_PIXEL_STD:g})")
    # The same photo attached to different recipes is a cookbook cover or article photo, not
    # the dish (e.g. one cover is shared by a bean salad, egg drop soup and a stew): drop all copies.
    drop(df["md5"].duplicated(keep=False), "photo shared by 2+ different recipes (cookbook covers etc.)")
    norm_title = df["title"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    drop(norm_title.duplicated() & (norm_title != ""), "duplicate recipe title (kept first)")
    log.append(f"Kept: {len(df)}")
    return df.reset_index(drop=True), log


# ---------------------------------------------------------------- 4. split
def split(df: pd.DataFrame) -> pd.DataFrame:
    """Stratify on each recipe's rarest allergen so every allergen keeps its share in val."""
    Y = df[list(ALLERGENS)].to_numpy()
    key = np.full(len(df), "none", dtype=object)
    for j in np.argsort(-Y.mean(axis=0)):  # most common first, so the rarest present allergen wins
        key[Y[:, j] == 1] = ALLERGENS[j]
    _, val_idx = train_test_split(df.index, test_size=VAL_FRACTION, random_state=SEED, stratify=key)
    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    return df


def summarize(df: pd.DataFrame, log: list[str]) -> str:
    out = list(log)
    sizes = {c: df[c].to_numpy() for c in ("width", "height")}
    out.append("\nImage size (px): " + ", ".join(
        f"{c} median {int(np.median(v))} [min {v.min()}, max {v.max()}]" for c, v in sizes.items()))
    out.append("\nSplit sizes: " + ", ".join(f"{s} {n}" for s, n in df["split"].value_counts().items()))
    out.append(pd.crosstab(df["source"], df["split"], margins=True).to_string())
    out.append("\nPositives per allergen:")
    out.append(f"  {'allergen':<10} {'train':>6} {'train%':>7} {'val':>5} {'val%':>6}")
    split_col, source = df["split"].to_numpy(), df["source"].to_numpy()
    for a in ALLERGENS:
        y = df[a].to_numpy()
        tr, va = y[split_col == "train"], y[split_col == "val"]
        out.append(f"  {a:<10} {tr.sum():>6} {100 * tr.mean():>6.1f}% {va.sum():>5} {100 * va.mean():>5.1f}%")
    out.append("\nTheMealDB positives (both splits): "
               + ", ".join(f"{a} {int(df[a].to_numpy()[source == 'themealdb'].sum())}" for a in ALLERGENS))
    return "\n".join(out)


def main(zip_path: str) -> None:
    csv_path, img_dir = unpack_epicurious(Path(zip_path))
    records = epicurious_records(csv_path, img_dir) + fetch_themealdb()
    df, log = build_table(records)
    df = split(df)
    cols = ["id", "source", "split", "title", "image", "width", "height", "n_ingredients",
            *ALLERGENS, "groups", "md5"]
    df[cols].to_csv(OUT_CSV, index=False, encoding="utf-8")
    report = summarize(df, log)
    SUMMARY.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nWrote {OUT_CSV.relative_to(ROOT)} and {SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1])
