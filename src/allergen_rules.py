"""Rule-based allergen labels from free-text recipe ingredient lines.

Turns each recipe's ingredient list into
  * 9 binary allergen labels (the training targets), and
  * a set of canonical ingredient groups (used later by the ingredient-first model).

How one ingredient line is labelled
  1. normalise: lowercase, strip accents (creme fraiche == crème fraîche), unify quotes.
  2. for each Rule: blank out its `masks` (look-alikes, e.g. "coconut milk" for the
     dairy-milk rule), then search its `patterns` as whole words.
  3. line-level suppressors cancel allergens for "vegan ...", "gluten-free ...", etc.
A recipe's labels are the union over its lines.

Labelling policy (the hand-labelled test set must follow the same policy):
  * shellfish = crustaceans AND mollusks (clams, mussels, oysters, scallops, squid, ...).
  * coconut is NOT a tree nut (FDA dropped it from the list in 2025); nutmeg,
    water chestnut and butternut squash are not nuts.
  * highly refined oils (peanut oil, soybean oil) and flavour extracts/liqueurs
    (almond extract) are NOT allergens; sesame oil IS (it is usually unrefined).
  * "X or Y" alternatives and optional garnishes count as present (safer to over-flag).
  * dark/semisweet chocolate and margarine are not labelled milk; milk/white chocolate,
    caramel sauce, toffee, fudge and buttercream are.
  * kimchi -> fish + shellfish and Thai red/green curry paste -> shellfish (they usually
    contain fish sauce / shrimp paste).
  * wheat means wheat (incl. spelt, farro, semolina, couscous, soy sauce, most soba);
    barley, rye, oats and buckwheat are not wheat.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

ALLERGENS = ("milk", "egg", "fish", "shellfish", "tree_nut", "peanut", "wheat", "soy", "sesame")


def _words(alternatives) -> re.Pattern:
    """Compile alternatives into one whole-word regex."""
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b")


class Rule:
    """One canonical ingredient group and the allergens it implies."""

    def __init__(self, group, allergens, patterns, masks=()):
        unknown = set(allergens) - set(ALLERGENS)
        assert not unknown, f"{group}: unknown allergens {unknown}"
        self.group = group
        self.allergens = tuple(allergens)
        self.pattern = _words(patterns)
        self.mask = _words(masks) if masks else None

    def matches(self, text: str) -> bool:
        if self.mask is not None:
            text = self.mask.sub(" ", text)
        return self.pattern.search(text) is not None


# ---------------------------------------------------------------- shared look-alikes
_PLANT_MILK_SOURCES = (r"(?:coconut|almond|soy|soya|oat|rice|cashew|hemp|hazelnut|macadamia|pea"
                       r"|nut|flax|pistachio|walnut|pecan|quinoa)")
_NON_WHEAT_FLOURS = (r"(?:almond|rice|brown rice|white rice|sweet rice|glutinous rice|coconut|chickpea"
                     r"|garbanzo|garbanzo bean|gram|besan|chana|corn|buckwheat|oat|potato|tapioca"
                     r"|cassava|sorghum|millet|teff|quinoa|arrowroot|rye|masa|banana|soy|soya|peanut"
                     r"|hazelnut|nut|chestnut|mochiko|lentil|pea|fava|amaranth|acorn|plantain"
                     r"|flaxseed|hemp|tigernut|cricket) flours?")
_NON_WHEAT_NOODLES = [
    r"rice vermicelli(?: noodles)?", r"vermicelli rice noodles?", r"rice sticks?(?: noodles)?",
    r"(?:rice|brown rice|glass|cellophane|bean thread|mung bean|shirataki|kelp|zucchini"
    r"|sweet potato|konjac|yam|tofu|squash|pad thai|100% buckwheat) noodles?",
]
_NON_WHEAT_PASTA = (r"(?:rice|brown rice|chickpea|lentil|bean|black bean|edamame|quinoa|corn|zucchini"
                    r"|veggie|vegetable|konjac|shirataki|kelp) (?:pastas?|spaghetti|macaroni|penne"
                    r"|fusilli|rotini|lasagna|elbows?)")
# "assorted wild mushrooms (such as oyster ...)", "lobster mushrooms"
_MUSHROOM_LOOKALIKES = [r"mushrooms?[^.;]*?\b(?:oysters?|lobsters?)", r"(?:oysters?|lobsters?)(?=[^.;]*mushroom)"]
# Kitchen equipment that contains a food word.
_BAKEWARE = [r"cake (?:pans?|rings?|stands?|tins?|molds?|testers?|boards?)",
             r"(?:cookie|biscuit) (?:sheets?|cutters?|scoops?)", r"cupcake (?:liners?|pans?|papers?|tins?)"]

_CHEESES = [
    r"cheeses?", r"parmesan", r"parmigiano", r"reggiano", r"pecorino", r"grana padano",
    r"mozzarella", r"burrata", r"stracciatella", r"cheddar", r"ricotta", r"feta", r"gruyere",
    r"gouda", r"brie", r"camembert", r"mascarpone", r"fontina", r"provolone", r"emmen?th?al(?:er)?",
    r"comte", r"asiago", r"gorgonzola", r"roquefort", r"stilton", r"monterey jack", r"pepper ?jack",
    r"colby", r"havarti", r"taleggio", r"raclette", r"manchego", r"halloumi", r"paneer", r"quesos?",
    r"cotija", r"chevre", r"boursin", r"jarlsberg", r"mu?enster", r"edam", r"neufchatel",
    r"fromage(?: blanc)?", r"kasseri", r"kefalotyri", r"mizithra", r"manouri", r"scamorza",
    r"caciocavallo", r"robiola", r"stracchino", r"velveeta", r"romano", r"curds",
]
_FISH = [
    r"\w*fish(?:es)?", r"salmon", r"tuna", r"cod", r"lingcod", r"halibut", r"trout", r"tilapia",
    r"sardines?", r"anchov(?:y|ies)", r"mackerel", r"haddock", r"snapper", r"bass", r"sole",
    r"flounder", r"mahi(?:[- ]mahi)?", r"poll[ao]ck", r"herrings?", r"branzin[oi]", r"grouper",
    r"perch", r"pike", r"carp", r"eels?", r"unagi", r"arctic char", r"skate", r"sturgeon", r"hake",
    r"smelts?", r"lox", r"gravlax", r"bottarga", r"bacalao", r"baccala", r"kippers?", r"pompano",
    r"barramundi", r"yellowtail", r"hamachi", r"bream", r"dorade", r"turbot", r"whiting",
    r"wahoo", r"cobia", r"sashimi", r"pilchards?",
]

# ---------------------------------------------------------------- the rule table
RULES: list[Rule] = [
    # ---- milk
    Rule("milk", ["milk"], [r"milks?", r"buttermilk", r"half[- ]and[- ]half", r"dulce de leche"],
         masks=[_PLANT_MILK_SOURCES + r" milks?"]),
    Rule("butter", ["milk"], [r"butter(?:s|ed)?", r"ghee", r"beurre", r"butterscotch"],
         masks=[r"(?:peanut|almond|cashew|nut|seed|sunflower|sunflower seed|sesame|apple|pear|pumpkin"
                r"|cocoa|cacao|shea|cookie|pistachio|hazelnut|walnut|pecan|macadamia|soy|soy nut"
                r"|coconut) butter", r"butter ?beans?", r"butter (?:lettuce|leaf lettuce)"]),
    Rule("cream", ["milk"], [r"creams?", r"creme fraiche", r"crema"],
         masks=[r"cream of tartar", r"cream of coconut", r"(?:coconut|cashew|soy|oat|almond|rice) creams?",
                r"cream sherry", r"cream soda", r"ice creams?", r"cream cheese", r"cream of wheat",
                r"tofu sour cream"]),
    Rule("cheese", ["milk"], _CHEESES,
         masks=[r"(?:vegan|cashew|nut|plant[- ]based) cheeses?", r"cheese ?cloth", r"romano (?:beans?|peppers?)"]),
    Rule("yogurt", ["milk"], [r"yogh?urts?", r"skyr", r"kefir", r"lassi", r"tzatziki", r"raita",
                              r"labneh?", r"quark"],
         masks=[r"(?:coconut|soy|almond|cashew|oat) yogh?urts?"]),
    Rule("ice cream", ["milk"], [r"ice creams?", r"gelato", r"panna cotta"],
         masks=[r"ice cream (?:makers?|machines?|scoops?)"]),
    Rule("dairy (other)", ["milk"], [r"whey", r"casein(?:ate)?", r"bechamel", r"alfredo",
                                     r"(?:milk|white) chocolate", r"dairy", r"caramel sauce", r"caramels",
                                     r"toffees?", r"fudge", r"buttercream"]),
    # ---- egg
    Rule("egg", ["egg"], [r"eggs?", r"egg ?whites?", r"yolks?", r"meringues?", r"pavlova"],
         masks=[r"(?:flax|flaxseed|chia)(?: seed)? eggs?", r"egg ?replacers?", r"egg ?plants?",
                r"(?:salmon|trout|fish|herring|lumpfish|flying fish|cod) (?:eggs|roe)"]),
    Rule("mayonnaise", ["egg"], [r"mayonnaise", r"mayo", r"aioli", r"remoulade", r"tartare? sauce"]),
    Rule("custard & curd", ["egg", "milk"], [
        r"custards?", r"creme anglaise", r"pastry cream", r"zabaglione", r"sabayon",
        r"(?:lemon|lime|orange|passion ?fruit|grapefruit) curd", r"hollandaise", r"bearnaise", r"eggnog"],
         masks=[r"custard (?:cups?|powder)"]),
    Rule("caesar dressing", ["fish", "egg", "milk"], [r"caesar (?:salad )?dressing"]),
    # ---- fish
    Rule("fish", ["fish"], _FISH,
         masks=[r"(?:cray|craw|shell|cuttle|jelly|star|gold)fish(?:es)?",
                r"fish (?:sauce|stock|broth|paste)", r"fish ?(?:cakes?|balls?)", r"anchovy paste"]),
    Rule("roe & caviar", ["fish"], [r"roe", r"caviar", r"ikura", r"tobiko", r"masago"]),
    Rule("fish sauce & seasonings", ["fish"], [
        r"fish (?:sauce|stock|broth|paste)", r"nam pla", r"nuoc mam", r"worcestershire",
        r"anchovy paste", r"dashi", r"hondashi", r"bonito(?: flakes)?", r"katsuobushi", r"colatura",
        r"prahok"],
         masks=[r"(?:kombu|kelp|vegetarian|shiitake|mushroom) dashi"]),
    Rule("surimi & fish cakes", ["fish"], [r"surimi", r"kamaboko", r"imitation crab(?:meat)?",
                                           r"crab sticks?", r"fish ?cakes?", r"fish ?balls?"]),
    # ---- shellfish (crustaceans + mollusks)
    Rule("shrimp & prawns", ["shellfish"], [r"shrimps?", r"prawns?", r"scampi", r"langoustines?", r"krill"],
         masks=[r"shrimp paste"]),
    Rule("crab & lobster", ["shellfish"], [r"crabs?", r"crab ?meat", r"lobsters?", r"crawfish(?:es)?",
                                           r"crayfish(?:es)?"],
         masks=[r"crab ?apples?", r"imitation crab(?:meat)?", r"crab sticks?", *_MUSHROOM_LOOKALIKES]),
    Rule("mollusks", ["shellfish"], [
        r"clams?", r"mussels?", r"oysters?", r"scallops?", r"squid", r"calamari", r"octopus(?:es)?",
        r"cuttlefish", r"abalone", r"cockles?", r"conchs?", r"whelks?", r"periwinkles?", r"escargots?",
        r"snails?", r"geoducks?"],
         masks=[r"oyster (?:crackers?|sauce)", *_MUSHROOM_LOOKALIKES,
                r"(?:veal|pork|turkey|chicken) scallops?", r"snails?(?=[^.;]*\bpasta)"]),
    Rule("shellfish sauces", ["shellfish"], [r"oyster sauce", r"shrimp paste", r"xo sauce", r"belacan",
                                             r"bagoong"],
         masks=[r"(?:vegetarian|vegan|mushroom) oyster sauce"]),
    Rule("seafood (generic)", ["shellfish"], [r"shellfish", r"seafood"],
         masks=[r"seafood (?:seasoning|spice|boil seasoning)"]),
    # Usually made with shrimp paste / fish sauce + salted shrimp.
    Rule("thai curry paste", ["shellfish"], [r"(?:red|green|yellow|panang|massaman) curry paste"]),
    Rule("kimchi", ["fish", "shellfish"], [r"kimchee?", r"kimchi"]),
    # ---- tree nuts
    Rule("almond", ["tree_nut"], [r"almonds?", r"marzipan", r"almond paste", r"frangipane", r"amaretti",
                                  r"orgeat"],
         masks=[r"almond (?:extract|essence|flavou?ring|liqueur)"]),
    Rule("walnut", ["tree_nut"], [r"walnuts?"], masks=[r"walnut (?:extract|liqueur)"]),
    Rule("pecan", ["tree_nut"], [r"pecans?", r"pralines?"]),
    Rule("cashew", ["tree_nut"], [r"cashews?"]),
    Rule("pistachio", ["tree_nut"], [r"pistachios?"]),
    Rule("hazelnut", ["tree_nut"], [r"haz(?:el|le)nuts?", r"filberts?"],
         masks=[r"hazelnut (?:extract|liqueur|syrup)"]),
    Rule("pine nut", ["tree_nut"], [r"pine ?nuts?", r"pignoli", r"pinoli", r"pinon nuts?"]),
    Rule("other tree nuts", ["tree_nut"], [r"macadamias?", r"brazil ?nuts?", r"chestnuts?", r"nuts?",
                                           r"romesco", r"nougat"],
         masks=[r"water ?chestnuts?", r"grape[- ]?nuts?", r"chestnut mushrooms?", r"ground ?nut oils?",
                r"(?:monkey|tiger|kola|betel|pine|mixed|soy|corn) nuts?"]),
    Rule("pesto", ["tree_nut", "milk"], [r"pestos?"]),
    Rule("mixed nuts", ["tree_nut", "peanut"], [r"mixed nuts"]),
    Rule("dukkah", ["tree_nut", "sesame"], [r"dukk?ah"]),
    Rule("nutella", ["tree_nut", "milk"], [r"nutella", r"gianduja", r"chocolate[- ]hazelnut spread"]),
    Rule("baklava", ["tree_nut", "wheat"], [r"baklava"]),
    # ---- peanut
    Rule("peanut butter", ["peanut"], [r"peanut butter"]),
    Rule("peanut", ["peanut"], [r"peanuts?", r"groundnuts?", r"monkey nuts", r"satay", r"arachis"],
         masks=[r"peanut (?:oil|butter)", r"ground ?nut oils?",                     # UK name for peanut oil
                r"peanut (?:or|and) [a-z\- ]*?oils?",                               # "peanut or canola oil"
                r"oils?\b[^.;]*?\bpeanut(?!s| butter)",                          # "oil (such as peanut)"
                r"peanut potato(?:es)?"]),
    # ---- wheat
    Rule("flour", ["wheat"], [r"flours?", r"wondra", r"tempura"], masks=[_NON_WHEAT_FLOURS]),
    Rule("bread", ["wheat"], [
        r"breads?", r"cornbread", r"baguettes?", r"ciabatta", r"sourdough", r"focaccia", r"pitas?",
        r"naans?", r"bagels?", r"buns?", r"rolls", r"english muffins?", r"muffins?", r"tortillas?",
        r"flatbreads?", r"lavash", r"matzo(?:h|s)?", r"matzah", r"toasts?", r"crostini", r"pumpernickel"],
         masks=[r"(?:corn|gluten[- ]free|rice|lettuce|collard) (?:tortillas?|wraps?|breads?)",
                r"tortilla chips", r"bread ?crumbs?", r"(?:sushi|cabbage|california|maki|hand) rolls?",
                r"muffin (?:tins?|pans?|cups?|liners?)", r"bread (?:pans?|machines?|knife)"]),
    Rule("breadcrumbs & croutons", ["wheat"], [r"bread ?crumbs?", r"panko", r"croutons?"]),
    Rule("pasta", ["wheat"], [
        r"pastas?", r"spaghetti(?:ni)?", r"linguine", r"fettuc+ine", r"tagliatelle", r"pappardelle",
        r"penne", r"rigatoni", r"ziti", r"fusilli", r"farfalle", r"macaroni", r"orecchiette", r"orzo",
        r"lasagn[ae]", r"ravioli", r"tortellini", r"cannelloni", r"manicotti", r"gnocchi", r"bucatini",
        r"capellini", r"angel hair", r"rotini", r"cavatappi", r"campanelle", r"gemelli", r"ditalini",
        r"acini di pepe", r"trofie", r"strozzapreti", r"vermicelli"],
         masks=[_NON_WHEAT_PASTA, r"spaghetti squash", r"pasta (?:cooking )?(?:water|liquid)",
                r"(?:pasta|spaghetti) sauce", *_NON_WHEAT_NOODLES]),
    Rule("noodles", ["wheat"], [r"noodles?", r"ramen", r"udon", r"soba", r"lo mein", r"chow mein"],
         masks=_NON_WHEAT_NOODLES),
    Rule("wheat grains & couscous", ["wheat"], [
        r"wheat", r"couscous", r"bulgh?ur", r"farro", r"spelt", r"semolina", r"durum", r"freekeh",
        r"seitan", r"wheat ?berries", r"wheat germ", r"bran", r"einkorn", r"emmer", r"kamut", r"triticale"],
         masks=[r"(?:oat|rice|corn) bran", r"cauliflower couscous"]),
    Rule("pastry & dough", ["wheat"], [
        r"pastry", r"pastries", r"phyllo", r"fillo", r"filo", r"(?:pie|tart|pizza) crusts?",
        r"(?:pie|tart) shells?", r"doughs?", r"wontons?", r"won ton", r"vol[- ]au[- ]vents?",
        r"(?:dumpling|gyoza|potsticker|egg ?roll|spring ?roll|empanada) (?:wrappers|skins|dough|discs)"],
         masks=[r"pastry (?:bag|brush|cutter|blender|tips?|cream)", r"gluten[- ]free (?:pie crust|dough)"]),
    Rule("crackers, cookies & cake", ["wheat"], [
        r"crackers?", r"graham", r"cookies?", r"biscuits?", r"biscotti", r"wafers?", r"gingersnaps?",
        r"pretzels?", r"cakes?", r"cupcakes?", r"doughnuts?", r"donuts?", r"brownies?", r"pancakes?",
        r"waffles?"],
         masks=[r"rice (?:crackers?|cakes?)", r"cakes? (?:of )?(?:fresh |compressed )?yeast",
                r"(?:fresh |compressed )?cake yeast", r"fish ?cakes?", *_BAKEWARE]),
    Rule("ladyfingers", ["wheat", "egg"], [r"ladyfingers?", r"savoiardi"]),
    Rule("brioche", ["wheat", "egg", "milk"], [r"brioche"]),
    Rule("challah", ["wheat", "egg"], [r"challah"]),
    Rule("croissant", ["wheat", "milk"], [r"croissants?"]),
    Rule("soy sauce & soy-wheat sauces", ["soy", "wheat"], [
        r"soy sauce", r"shoyu", r"teriyaki", r"ponzu", r"kecap manis", r"ketjap manis", r"hoisin",
        r"gochujang"]),
    # ---- soy
    Rule("soy foods", ["soy"], [
        r"soy", r"soya", r"soybeans?", r"tamari", r"tofu", r"tempeh", r"edamame", r"miso", r"natto",
        r"yuba", r"bean ?curd", r"textured vegetable protein", r"tvp", r"liquid aminos", r"doenjang",
        r"(?:fermented|salted) black beans", r"black bean (?:garlic )?sauce", r"douchi"],
         masks=[r"soy(?:a|bean)? oil", r"soy sauce"]),
    # ---- sesame
    Rule("sesame seeds & oil", ["sesame"], [r"sesame", r"benne", r"gomas?h?io", r"furikake", r"za'?atar",
                                            r"everything (?:bagel )?(?:seasoning|spice)"],
         masks=[r"(?:korean )?sesame leaves", r"perilla"]),
    Rule("tahini & hummus", ["sesame"], [r"tahin[ia]", r"halvah?", r"hummus", r"houmm?ous",
                                         r"baba gh?an(?:oush|ouj)"]),
]

GROUPS: tuple[str, ...] = tuple(r.group for r in RULES)
GROUP_ALLERGENS: dict[str, tuple[str, ...]] = {r.group: r.allergens for r in RULES}
assert len(set(GROUPS)) == len(GROUPS), "duplicate group names"

# Line-level cancellations: "vegan butter", "gluten-free flour", ...
SUPPRESSORS = [
    (_words([r"vegan", r"plant[- ]based"]), {"milk", "egg", "fish", "shellfish"}),
    (_words([r"dairy[- ]free", r"non[- ]?dairy"]), {"milk"}),
    (_words([r"gluten[- ]free", r"wheat[- ]free"]), {"wheat"}),
    (_words([r"egg[- ]free", r"eggless"]), {"egg"}),
    (_words([r"nut[- ]free"]), {"tree_nut", "peanut"}),
    (_words([r"peanut[- ]free"]), {"peanut"}),
    (_words([r"soy[- ]free"]), {"soy"}),
]
# "vegan or regular mayonnaise" still contains egg: suppressors do not apply.
_KEEP_ALTERNATIVE = _words([r"or (?:regular|conventional|traditional|dairy)"])
# Lines that are not ingredients at all.
_SKIP_LINE = re.compile(r"^\s*(?:special\s+)?equipment\b")


def normalize(text: object) -> str:
    """Lowercase, strip accents, unify apostrophes and whitespace (non-strings are stringified)."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text.lower()).strip()


def label_line(line: str) -> tuple[set[str], set[str]]:
    """Return (ingredient groups, allergens) found in one ingredient line."""
    text = normalize(line)
    if not text or _SKIP_LINE.match(text):
        return set(), set()
    groups = {rule.group for rule in RULES if rule.matches(text)}
    allergens = {a for g in groups for a in GROUP_ALLERGENS[g]}
    if _KEEP_ALTERNATIVE.search(text):
        return groups, allergens
    for pattern, cancelled in SUPPRESSORS:
        if pattern.search(text):
            allergens -= cancelled
            groups = {g for g in groups if not set(GROUP_ALLERGENS[g]) <= cancelled}
    return groups, allergens


@dataclass
class RecipeLabels:
    allergens: dict[str, int]                       # allergen -> 0/1
    groups: set[str]                                # canonical ingredient groups present
    evidence: dict[str, list[str]] = field(default_factory=dict)  # allergen -> triggering lines


def label_recipe(lines) -> RecipeLabels:
    """Label a whole recipe: union of its ingredient lines."""
    groups: set[str] = set()
    evidence: dict[str, list[str]] = {a: [] for a in ALLERGENS}
    for line in lines:
        line_groups, line_allergens = label_line(line)
        groups |= line_groups
        for a in line_allergens:
            evidence[a].append(line)
    return RecipeLabels(
        allergens={a: int(bool(evidence[a])) for a in ALLERGENS},
        groups=groups,
        evidence={a: v for a, v in evidence.items() if v},
    )
