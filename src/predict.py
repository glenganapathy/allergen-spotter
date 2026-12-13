"""One photo in, the answers of all three versions out. Used by the web app (app/app.py).

  clip        standalone CLIP: the photo against written food words
  classifier  CLIP + classifier
  final       CLIP + classifier + dish names (our final version, the one the app's warnings come from)

Everything is loaded from models/, so nothing is trained here. The answers are the same as in the final test.
"""
import json
import logging

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps

from allergen_rules import ALLERGENS, GROUP_ALLERGENS
from clip_alone import FOODS, ZeroShot
from clip_dish_names import Blend, DishNames, title_embeddings
from dataset import ROOT, load_split, load_table
from embed import MODELS as MODELS_CLIP
from embed import cached_text_embeddings
from metrics import best_f1_thresholds

BACKBONE = "h14"
MODELS = ROOT / "models"
VERSIONS = ("clip", "classifier", "final")
MIN_SOURCE = 0.2  # an ingredient is only named as a possible source if it is at least this likely
FOOD = ["a photo of food", "a photo of a meal", "a photo of a drink", "a photo of a dessert", "a photo of a snack"]
NOT_FOOD = ["a photo of a person", "a photo of an animal", "a photo of a building", "a photo of a landscape", "a photo of a car",
            "a photo of a room", "a photo of a street", "a photo of a plant", "a photo of clothes", "a photo of a toy",
            "a photo of an electronic device", "a screenshot", "a document with text", "a chart", "a logo", "a drawing"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def zero_shot_scale(clip: ZeroShot, variant: str) -> dict[str, np.ndarray]:
    """Cut-offs for standalone CLIP (best F1 on TRAIN, as in final_test.py), plus the range its scores have there.

    Saved in models/, because working them out needs the features of all training photos.
    """
    path = MODELS / f"zero_shot_{BACKBONE}.npz"
    if not path.exists():
        X, Y = load_split(BACKBONE, "train")
        S = clip.score(X, variant)
        low, high = np.percentile(S, [1, 99.5], axis=0)
        np.savez(path, thresholds=best_f1_thresholds(Y, S), low=low, high=high)
    return dict(np.load(path))


def photo_half():
    """CLIP's image encoder and its photo preparation, using about a third of the memory embed.load_model needs.

    The model is first built empty, then its weights are read straight from the downloaded file as they are used.
    """
    arch, weights = MODELS_CLIP[BACKBONE]
    path = open_clip.download_pretrained(open_clip.get_pretrained_cfg(arch, weights))
    logging.disable(logging.WARNING)  # it warns that the empty model has no weights yet
    with torch.device("meta"):
        model, _, prepare = open_clip.create_model_and_transforms(arch, pretrained=weights, load_weights=False, device="meta")
    logging.disable(logging.NOTSET)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = {k.removeprefix("visual."): v for k, v in state.get("state_dict", state).items() if k.startswith("visual.")}
    model.visual.load_state_dict(state, assign=True)
    return model.visual.eval(), prepare


class Spotter:
    def __init__(self):
        train = load_table()
        train = train[train["split"] == "train"]
        titles = train["title"].tolist()
        self.variant = json.loads((ROOT / "results" / "zero_shot_choice.json").read_text(encoding="utf-8"))[BACKBONE]
        self.zero_shot = ZeroShot(BACKBONE)
        self.scale = zero_shot_scale(self.zero_shot, self.variant)
        self.probe = np.load(MODELS / f"probe_{BACKBONE}.npz")
        self.both = np.load(MODELS / f"dish_blend_{BACKBONE}.npz")
        self.dishes = DishNames(titles, title_embeddings(BACKBONE, titles), train[list(ALLERGENS)].to_numpy(np.float64),
                                int(self.both["k"]), float(self.both["temperature"]))
        self.ingredients = dict(np.load(MODELS / f"ingredients_{BACKBONE}.npz"))  # from experiment3_ingredients.py
        self.food_words = [(word, emb) for a in ALLERGENS for word, emb in zip(FOODS[a], self.zero_shot.foods[ALLERGENS.index(a)])]
        self.is_food = cached_text_embeddings(BACKBONE, "food_check", FOOD + NOT_FOOD)
        self.clip, self.prepare = photo_half()

    @torch.inference_mode()
    def embed(self, photo: Image.Image) -> np.ndarray:
        photo = ImageOps.exif_transpose(photo).convert("RGB")  # phone photos can be stored sideways
        x = self.clip(self.prepare(photo).unsqueeze(0)).float()
        return torch.nn.functional.normalize(x, dim=-1).numpy()

    def scores(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{version: (scores [9], cut-offs [9])} for one embedded photo [1, D]."""
        classifier = x @ self.probe["W"].T + self.probe["b"]
        final = Blend(self.both["W"], self.both["b"]).logits([classifier, self.dishes.logits(x)])
        return {"clip": (self.zero_shot.score(x, self.variant)[0], self.scale["thresholds"]),
                "classifier": (classifier[0], self.probe["thresholds"]), "final": (final[0], self.both["thresholds"])}

    def explain(self, x: np.ndarray) -> dict:
        """What each version bases its answer on, in words."""
        x = x[0]
        fit = {}
        for word, emb in self.food_words:  # a few words belong to two allergens, such as "cake"
            fit[word] = max(fit.get(word, -1.0), float(emb @ x))
        words = sorted(fit, key=fit.get, reverse=True)
        typical = float(np.mean(list(fit.values())))
        closest = np.argsort(-(self.dishes.T @ x))[:self.dishes.k]
        return {"numbers": x.round(3).tolist(),
                # 1 = the best-fitting word, 0 = an average one
                "words": [{"word": w, "fit": round((fit[w] - typical) / (fit[words[0]] - typical), 3)} for w in words[:6]],
                "recipes": [{"name": self.dishes.titles[i], "has": np.flatnonzero(self.dishes.Y[i]).tolist()} for i in closest],
                "votes": [int(n) for n in self.dishes.Y[closest].sum(axis=0)],
                "sources": self.possible_sources(x)}

    def possible_sources(self, x: np.ndarray) -> dict[str, list[str]]:
        """{allergen: the one or two likeliest ingredient groups that carry it}, for "Could be butter or cheese"."""
        groups, likely = self.ingredients["groups"].tolist(), sigmoid(self.ingredients["W"] @ x + self.ingredients["b"])
        order = [i for i in np.argsort(-likely, kind="stable") if likely[i] >= MIN_SOURCE]
        return {a: [groups[i] for i in order if a in GROUP_ALLERGENS[groups[i]]][:2] for a in ALLERGENS}

    def looks_like_food(self, x: np.ndarray) -> bool:
        s = self.is_food @ x[0]
        return bool(s[:len(FOOD)].max() >= s[len(FOOD):].max())

    def check(self, photo: Image.Image) -> dict:
        x = self.embed(photo)
        out = {}
        for version, (s, cut) in self.scores(x).items():
            if version == "clip":  # similarities have no natural 0 to 1 scale, so use their range on the training photos
                low, width = self.scale["low"], self.scale["high"] - self.scale["low"]
                shown = [np.clip((v - low) / width, 0, 1) for v in (s, cut)]
            else:
                shown = [sigmoid(s), sigmoid(cut)]
            out[version] = {"flag": (s >= cut).tolist(), "score": shown[0].round(4).tolist(), "cut": shown[1].round(4).tolist()}
        return {"versions": out, "food": self.looks_like_food(x), **self.explain(x)}
