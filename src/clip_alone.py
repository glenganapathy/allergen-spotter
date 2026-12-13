"""Standalone (zero-shot) CLIP: score a photo by how well it matches text about an allergen.

No training happens here. To give zero-shot CLIP a fair chance, several standard ways of writing
and scoring the prompts are offered; experiment1_clip_alone.py picks one per backbone on TRAIN.

How the text is written
  name      one prompt: "a photo of a dish containing {allergen}"
  name_ens  average of 6 phrasings of that prompt (prompt ensembling, as in the CLIP paper)
  foods_avg average over typical foods with the allergen (milk -> cheese, butter, ice cream, ...)
  foods_max the single best-matching food from the same list
How the photo is scored
  raw       cosine similarity(photo, text)
  vs_without  similarity minus similarity to "a photo of a dish without {allergen}"
  vs_food   similarity minus similarity to generic prompts ("a photo of food", ...)
"""
import numpy as np

from allergen_rules import ALLERGENS
from embed import cached_text_embeddings

NAMES = {"milk": "milk", "egg": "egg", "fish": "fish", "shellfish": "shellfish", "tree_nut": "tree nuts",
         "peanut": "peanuts", "wheat": "wheat", "soy": "soy", "sesame": "sesame"}
FOODS = {
    "milk": ["milk", "cheese", "melted cheese", "butter", "cream", "yogurt", "ice cream", "creamy sauce",
             "whipped cream", "cheesecake"],
    "egg": ["egg", "fried egg", "omelette", "scrambled eggs", "boiled egg", "quiche", "custard", "meringue",
            "mayonnaise", "cake"],
    "fish": ["fish", "salmon", "tuna", "cod", "grilled fish fillet", "anchovies", "smoked salmon", "fish tacos"],
    "shellfish": ["shellfish", "shrimp", "crab", "lobster", "mussels", "clams", "oysters", "scallops", "squid"],
    "tree_nut": ["nuts", "almonds", "walnuts", "pecans", "cashews", "pistachios", "hazelnuts", "pine nuts", "pesto"],
    "peanut": ["peanuts", "peanut butter", "peanut sauce", "satay", "pad thai", "peanut butter cookies"],
    "wheat": ["bread", "pasta", "noodles", "cake", "cookies", "pie", "pizza", "sandwich", "breaded fried food",
              "pastry", "flour tortilla"],
    "soy": ["soy sauce", "tofu", "edamame", "miso soup", "stir fry", "teriyaki", "tempeh", "sushi"],
    "sesame": ["sesame seeds", "tahini", "hummus", "sesame oil", "sesame seed bun", "sesame noodles", "sesame chicken"],
}
TEMPLATES = ["a photo of {}", "a photo of a dish containing {}", "a photo of food made with {}",
             "a close-up photo of a dish with {}", "a plate of food with {}", "a meal that contains {}"]
GENERIC = ["a photo of food", "a photo of a dish", "a plate of food", "a meal", "a close-up photo of a dish"]

VARIANTS = ("name/raw", "name/vs_without", "name/vs_food", "name_ens/raw", "name_ens/vs_food",
            "foods_avg/raw", "foods_avg/vs_food", "foods_max/raw", "foods_max/vs_food")


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class ZeroShot:
    """Text side of CLIP for one backbone; score(X, variant) gives [N, 9] scores for image features X."""

    def __init__(self, backbone: str):
        name = [f"a photo of a dish containing {NAMES[a]}" for a in ALLERGENS]
        without = [f"a photo of a dish without {NAMES[a]}" for a in ALLERGENS]
        things = [*NAMES.values(), *(f for foods in FOODS.values() for f in foods)]
        prompts = [*name, *without, *GENERIC, *(t.format(x) for x in things for t in TEMPLATES)]
        text = dict(zip(prompts, cached_text_embeddings(backbone, "prompts", prompts)))

        def encode(wanted: list[str]) -> np.ndarray:
            return np.stack([text[p] for p in wanted])

        def ensemble(thing: str) -> np.ndarray:
            return _unit(encode([t.format(thing) for t in TEMPLATES]).mean(axis=0))

        self.name, self.without = encode(name), encode(without)
        self.name_ens = np.stack([ensemble(NAMES[a]) for a in ALLERGENS])
        self.foods = [np.stack([ensemble(f) for f in FOODS[a]]) for a in ALLERGENS]
        self.generic = _unit(encode(GENERIC).mean(axis=0))

    def score(self, X: np.ndarray, variant: str) -> np.ndarray:
        text, scoring = variant.split("/")
        if text == "foods_max":
            S = np.column_stack([(X @ foods.T).max(axis=1) for foods in self.foods])
        elif text == "foods_avg":
            S = X @ np.stack([_unit(foods.mean(axis=0)) for foods in self.foods]).T
        else:
            S = X @ {"name": self.name, "name_ens": self.name_ens}[text].T
        if scoring == "vs_without":
            S = S - X @ self.without.T
        elif scoring == "vs_food":
            S = S - (X @ self.generic)[:, None]
        return S
