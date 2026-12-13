# Allergen Spotter

**Take a photo of a meal and see which of nine common allergens it may contain.**

![The app on a photo of grilled salmon: it warns about fish and milk, and suggests a question for the kitchen](docs/app.jpg)

Many people with a food allergy have to guess what is in a restaurant dish. Allergen Spotter looks at one photo and checks it for milk, egg, fish, shellfish, tree nuts, peanuts, wheat, soy and sesame. It then suggests what to ask the kitchen.

## Results

Our question was whether CLIP, a ready-made model that links photos and text, gets better at this when we train a small classifier on top of it. It does. We tested three versions once, on 215 restaurant photos that none of them had seen:

| Version                               | Score (mAP) | Allergens found, of 754 | False alarms | Photos with all nine answers right |
| ------------------------------------- | ----------- | ----------------------- | ------------ | ---------------------------------- |
| Guessing                              | 0.390       |                         |              |                                    |
| 1. CLIP alone                         | 0.664       | 392                     | 150          | 11                                 |
| 2. CLIP + classifier                  | 0.783       | 473                     | 92           | 21                                 |
| **3. CLIP + classifier + dish names** | **0.803**   | 469                     | **77**       | **32**                             |

mAP runs from 0 to 1, and higher is better.

- **Training helps a lot.** The classifier adds 0.119 mAP over CLIP alone (p = 0.0004).
- **Dish names add a little more.** They add 0.020 mAP (p = 0.003), and the false alarms drop from 92 to 77.
- **Hidden allergens are the hard part.** The final version finds 299 of the 328 allergens you can see in the photo, but only 170 of the 426 hidden in the dish, such as soy in a burger bun.

The final version still misses 285 of 754 allergens. If it doesn't spot something, the dish can still contain it, so always ask the kitchen.

![Every allergen in the 215 test photos as a dot: found, missed or false alarm](docs/test-results.png)

The full tables are in [results/final_test.txt](results/final_test.txt).

## How it works

```mermaid
flowchart LR
    P["Meal photo"] --> C["CLIP turns it into<br/>1,024 numbers"]
    C --> A["CLIP alone<br/>compares them with food words"]
    C --> B["Classifier<br/>learned from 11,184 recipe photos"]
    C --> D["Dish names<br/>the 100 closest recipes vote"]
    B --> F["Final version<br/>yes or no for nine allergens"]
    D --> F
```

1. **CLIP alone** compares the photo with written food words, such as "cheese" or "shrimp". It learns nothing from our recipes.
2. **CLIP + classifier** trains one logistic regression per allergen on recipe photos. It learns which looks go with which allergens.
3. **CLIP + classifier + dish names** also finds the 100 recipe names that fit the photo best and lets their ingredients vote. This helps with things nobody can see: a photo that looks like pad thai probably has fish sauce in it.

The app shows what each version based its answer on:

![The food words, the classifier scores and the recipe votes for the salmon photo, and the answers of all three versions](docs/how-it-decides.png)

## Run the app

You need **Python 3.13**, about 6 GB of free disk space and 3 GB of free memory. You don't need a graphics card. We tested it on Windows 11.

1. Download this repository and open a terminal in its folder.
2. Set it up once:
   ```
   py -3.13 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
3. Double-click `run_app.bat`, or run:
   ```
   .venv\Scripts\python app\app.py
   ```

The app opens in your browser at http://127.0.0.1:8441. The first start downloads the CLIP model (3.9 GB). After that it starts in seconds, and a photo takes one to three seconds on a laptop.

Your photos stay on your computer and are not saved.

## What's in this repository

| Folder                            | What's inside                                                                 |
| --------------------------------- | ----------------------------------------------------------------------------- |
| [app/](app)                       | The web app: a small local server, one page and three example photos          |
| [src/](src)                       | The models, the experiments and the final test                                |
| [data/processed/](data/processed) | The labels for training and testing                                           |
| [data/test/](data/test)           | Our own test set: photo links, chart entries and labels                       |
| [models/](models)                 | The trained classifiers                                                       |
| [features/](features)             | CLIP's numbers for the recipe names and food words, so the app starts quickly |
| [notebooks/](notebooks)           | Colab notebooks for the two larger CLIP models                                |
| [results/](results)               | The scores of every experiment and all final test answers                     |

Good places to start in the code: [clip_alone.py](src/clip_alone.py), [clip_classifier.py](src/clip_classifier.py) and [clip_dish_names.py](src/clip_dish_names.py) are the three versions, and [predict.py](src/predict.py) runs them on one photo.

## The data

**Training: 13,158 recipes with photos**, from Epicurious and TheMealDB. They come with ingredient lists but no allergen labels, so [allergen_rules.py](src/allergen_rules.py) reads the ingredients and sets the labels. The rules know the look-alikes: coconut milk isn't milk, and soy sauce counts as both soy and wheat. We trained on 11,184 recipes and used the other 1,974 to compare versions.

**Testing: 215 photos of 194 dishes from 14 restaurants**, collected for this project. 161 are menu photos and 54 were taken by customers. The labels come from each restaurant's official allergen chart, not from looking at the photo. That lets us test allergens nobody can see.

| File in [data/test/](data/test) | What it holds                                                                                                                                                   |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `labels.csv`                    | The answers for each photo. **0** = not in the dish, **1** = in the dish and visible, **2** = in the dish but hidden. Also the links to the chart and the photo |
| `photos.csv`                    | Which chart items are on the plate, and which allergens you can see                                                                                             |
| `chart_rows.csv`                | The chart entries we used                                                                                                                                       |

Good to know:

- "May contain" and "shared fryer" notes don't count as containing the allergen. Coconut isn't a tree nut. Shellfish includes clams and squid.
- Tree nuts (21 photos) and peanuts (15) are rare in the test set, so their scores are less certain.
- The test photos aren't in this repository, because they belong to the restaurants and photographers. The links are in `labels.csv`.

## Repeat our experiments

The app works without any of this. To repeat the training, you also need the recipe photos:

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/pes12017000148/food-ingredients-and-recipe-dataset-with-images), then unpack it and fetch TheMealDB:

   ```
   .venv\Scripts\python src\build_training_set.py "path\to\the\kaggle.zip"
   ```

   This also writes a new `recipes.csv` with slightly more recipes than ours, because we removed 184 near-identical photos separately. Put our version of `data/processed/recipes.csv` back before you go on.

2. Turn the photos into CLIP numbers. The smallest model runs on a laptop:

   ```
   .venv\Scripts\python src\embed.py b32
   ```

   For the two larger ones, run the notebooks on a free Colab GPU and save the files they make in `features/`.

3. Run the experiments in order:

| Script                            | What it does                                                                        |
| --------------------------------- | ----------------------------------------------------------------------------------- |
| `src/experiment1_clip_alone.py`   | Tries nine ways of asking CLIP and keeps the best                                   |
| `src/experiment2_classifier.py`   | Trains the classifier and compares it with CLIP alone                               |
| `src/experiment3_ingredients.py`  | Tries predicting ingredients first. It did as well as the classifier, but no better |
| `src/experiment4_dish_names.py`   | Adds the dish names, which gave our final version                                   |
| `src/experiment5_strict_chain.py` | Feeds only the dish names to the classifier, not the photo. It did worse            |
| `src/final_test.py --split val`   | Checks the finished models on the 1,974 validation recipes                          |

The final test itself (`src/final_test.py`) also needs the test photos, saved under the names in `data/processed/test_set.csv` and turned into CLIP numbers with `src/embed.py`.

After it, `src/validation_vs_test.py` compares the scores on validation and on the final test.

## Team Members

Ganapathy Pemmadiyanda Madhu <br>
Saee Sandip Shendge <br>
Khadija Korasawala <br>
Atharva Sachin Rekhawar <br>

## Credits

Use of Claude, an AI assistant from Anthropic, was done throughout the project but the topic, the proposal and the decisions on direction are ours.

**Models and software:** [CLIP](https://arxiv.org/abs/2103.00020) (Radford et al., 2021), [DFN-5B](https://arxiv.org/abs/2309.17425) (Fang et al., 2023), [OpenCLIP](https://github.com/mlfoundations/open_clip), [PyTorch](https://pytorch.org) and [scikit-learn](https://scikit-learn.org).

**Recipes:** [Food Ingredients and Recipe Dataset with Images](https://www.kaggle.com/datasets/pes12017000148/food-ingredients-and-recipe-dataset-with-images) (from Epicurious) and [TheMealDB](https://www.themealdb.com).

**Example photos,** also shown in the screenshots:

- [Herb-Grilled Salmon](https://commons.wikimedia.org/w/index.php?curid=87370986) and [Chicken &amp; Gnocchi Soup](https://commons.wikimedia.org/w/index.php?curid=91436368) by Famartin, CC BY-SA
- [Bacon Cheeseburger](https://www.flickr.com/photos/37238219@N00/5287202797) by joo0ey, CC BY
