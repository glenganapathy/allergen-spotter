"""Compute CLIP image embeddings once and cache them to features/.

Everything else (zero-shot, classifiers, evaluation) works on these cached vectors, so the
slow image encoder runs only once per image set.

Usage
  .venv\\Scripts\\python.exe -I src\\embed.py b32                       # recipe photos (train/val)
  .venv\\Scripts\\python.exe -I src\\embed.py b32 --csv <csv> --name test  # any CSV with an `image` column
Output: features/<model>_<name>.npz with
  keys  image paths exactly as in the CSV's `image` column (used to join back)
  emb   float32 [N, D], L2-normalised image embeddings
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# OpenAI CLIP weights need QuickGELU; the "-quickgelu" configs build the model to match.
MODELS = {
    "b32": ("ViT-B-32-quickgelu", "openai"),
    "l14": ("ViT-L-14-quickgelu", "openai"),
    "h14": ("ViT-H-14-quickgelu", "dfn5b"),  # newer CLIP trained on 5B filtered image-text pairs
}


class ImageList(torch.utils.data.Dataset):
    def __init__(self, paths, preprocess):
        self.paths, self.preprocess = list(paths), preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(ROOT / self.paths[index]) as im:
            return self.preprocess(im.convert("RGB"))


def load_model(key: str, device: str = "cpu"):
    arch, weights = MODELS[key]
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=weights, device=device)
    return model.eval(), preprocess, open_clip.get_tokenizer(arch)


@torch.inference_mode()
def embed_images(model, preprocess, paths, batch_size=64, device="cpu", log_every=20) -> np.ndarray:
    loader = torch.utils.data.DataLoader(ImageList(paths, preprocess), batch_size=batch_size)
    out, start, done = [], time.perf_counter(), 0
    for b, batch in enumerate(loader):
        feats = model.encode_image(batch.to(device)).float()
        out.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
        done += len(batch)
        if b % log_every == 0 or done == len(paths):
            rate = done / (time.perf_counter() - start)
            print(f"  {done:>6}/{len(paths)}  {rate:5.1f} img/s  ETA {(len(paths) - done) / rate / 60:4.1f} min",
                  flush=True)
    return np.concatenate(out)


def cached_text_embeddings(backbone: str, name: str, texts: list[str], template: str = "{}") -> np.ndarray:
    """L2-normalised text embedding per entry of `texts`, kept in features/<backbone>_<name>.npz.

    The file holds the arrays <name> (the texts) and emb. The model is loaded only if something is
    not cached yet. `template` is wrapped around each text before encoding.
    """
    cache = ROOT / "features" / f"{backbone}_{name}.npz"
    known, emb = [], None
    if cache.exists():
        saved = np.load(cache)
        known, emb = saved[name].tolist(), saved["emb"]
    todo = sorted(set(texts) - set(known))
    if todo:
        print(f"Embedding {len(todo)} {name} with {MODELS[backbone]} on CPU", flush=True)
        model, _, tokenizer = load_model(backbone)
        with torch.inference_mode():
            new = [torch.nn.functional.normalize(
                model.encode_text(tokenizer([template.format(t) for t in todo[i:i + 128]])).float(), dim=-1).numpy()
                for i in range(0, len(todo), 128)]
        emb = np.concatenate(new if emb is None else [emb, *new]).astype(np.float32)
        known = known + todo
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, **{name: np.array(known), "emb": emb})
    assert emb is not None
    row = {t: i for i, t in enumerate(known)}
    return emb[[row[t] for t in texts]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--csv", default="data/processed/recipes.csv")
    ap.add_argument("--name", default="recipes")
    args = ap.parse_args()

    keys = pd.read_csv(ROOT / args.csv)["image"].drop_duplicates().to_numpy().tolist()
    out = ROOT / "features" / f"{args.model}_{args.name}.npz"
    out.parent.mkdir(exist_ok=True)
    # Incremental: keep what is already cached, embed only new images.
    old_keys, old_emb = [], None
    if out.exists():
        cached = np.load(out)
        old_keys, old_emb = cached["keys"].tolist(), cached["emb"]
    todo = [k for k in keys if k not in set(old_keys)]
    print(f"{len(keys)} images; {len(keys) - len(todo)} cached, embedding {len(todo)} with "
          f"{MODELS[args.model]} on CPU", flush=True)
    if not todo:
        return
    model, preprocess, _ = load_model(args.model)
    new_emb = embed_images(model, preprocess, todo)
    all_keys = old_keys + todo
    emb = new_emb if old_emb is None else np.concatenate([old_emb, new_emb])
    np.savez(out, keys=np.array(all_keys), emb=emb.astype(np.float32))
    print(f"Saved {out.relative_to(ROOT)}: {emb.shape}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
