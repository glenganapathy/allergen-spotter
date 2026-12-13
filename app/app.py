"""Allergen Spotter: a small web app around our final model. It runs on your own computer.

Usage:  .venv\\Scripts\\python.exe app\\app.py      then open the address it prints (it also opens your browser)

Photos are only kept in memory while they are checked. They are not saved and do not leave this computer.
"""
import argparse
import io
import json
import os
import sys
import threading
import time
import traceback
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
warnings.filterwarnings("ignore", message="IProgress not found")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from allergen_rules import ALLERGENS  # noqa: E402
from metrics import average_precision  # noqa: E402

MAX_BYTES = 30 * 1024 * 1024
SAVED = {"clip": "zero-shot", "classifier": "classifier", "final": "clf+dish"}  # our names -> names in results/final_test_predictions.csv
# file in app/examples/ -> dish in data/test/labels.csv
EXAMPLES = {"salmon": "olive-garden-herb-grilled-salmon", "burger": "five-guys-bacon-cheeseburger",
            "gnocchi_soup": "olive-garden-chicken-and-gnocchi-soup"}


def facts() -> dict:
    """What the page needs besides the model: how each version did in our final test, and the example photos."""
    answers = pd.read_csv(ROOT / "results" / "final_test_predictions.csv")
    labels = pd.read_csv(ROOT / "data" / "test" / "labels.csv", encoding="utf-8-sig")
    label = answers[[f"true_{a}" for a in ALLERGENS]].to_numpy()
    visible, hidden, absent = label == "visible", label == "hidden", label == "no"

    def count(cells) -> list[int]:
        return [int(n) for n in cells.sum(axis=0)]

    record = {}
    for version, name in SAVED.items():
        said = (answers[[f"{name}_{a}" for a in ALLERGENS]] == 1).to_numpy()
        margin = answers[[f"{name}_{a}_margin" for a in ALLERGENS]].to_numpy()  # how far above its cut-off each score is
        record[version] = {"visible": count(said & visible), "hidden": count(said & hidden), "false_alarms": count(said & absent),
                           "all_right": int((said == ~absent).all(axis=1).sum()),
                           "mAP": round(float(np.mean([average_precision(~absent[:, j], margin[:, j])[0] for j in range(len(ALLERGENS))])), 3)}
    examples = []
    for file, dish in EXAMPLES.items():
        row = labels[(labels["dish_id"] == dish) & (labels["photo_type"] == "customer")].iloc[0]
        examples.append({"src": f"examples/{file}.jpg", "dish": row["dish_name"], "restaurant": row["restaurant"],
                         "truth": [int(row[a] > 0) for a in ALLERGENS]})
    return {"allergens": list(ALLERGENS), "photos": len(answers), "visible": count(visible), "hidden": count(hidden),
            "guessing": float((~absent).mean()), "record": record, "examples": examples}


class Model:
    """Loads the model in the background, so the page can open right away."""

    def __init__(self):
        self.spotter, self.error, self.lock = None, None, threading.Lock()

    def load(self) -> None:
        try:
            from predict import Spotter
            start = time.perf_counter()
            self.spotter = Spotter()
            print(f"Model ready after {time.perf_counter() - start:.0f} seconds.", flush=True)
        except Exception as e:
            traceback.print_exc()
            self.error = f"{type(e).__name__}: {e}"

    def check(self, data: bytes) -> dict:
        with Image.open(io.BytesIO(data)) as photo:
            photo.load()
            with self.lock:  # one photo at a time
                start = time.perf_counter()
                return {**self.spotter.check(photo), "seconds": round(time.perf_counter() - start, 1)}


class Handler(BaseHTTPRequestHandler):
    model: Model
    facts: dict

    def reply(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self, status: int, value: dict) -> None:
        self.reply(status, json.dumps(value).encode(), "application/json")

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/":
            self.reply(200, (APP / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/facts":
            self.json(200, self.facts)
        elif path == "/status":
            self.json(200, {"ready": self.model.spotter is not None, "error": self.model.error})
        elif path in {f"/{e['src']}" for e in self.facts["examples"]}:
            self.reply(200, (APP / path[1:]).read_bytes(), "image/jpeg")
        else:
            self.json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/check":
            return self.json(404, {"error": "Not found"})
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BYTES:
            self.close_connection = True
            return self.json(413, {"error": "That photo is too large. Please use one under 30 MB."})
        data = self.rfile.read(size)
        if self.model.spotter is None:
            return self.json(503, {"error": "The model is still loading. Please try again in a moment."})
        try:
            self.json(200, self.model.check(data))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            self.json(415, {"error": "We can't open this file. Please use a JPG, PNG or WebP photo. iPhone photos are often HEIC, so save them as JPG first."})
        except Exception:
            traceback.print_exc()
            self.json(500, {"error": "Something went wrong while checking this photo. The terminal shows the details."})

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8441)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    Handler.model, Handler.facts = Model(), facts()
    ThreadingHTTPServer.allow_reuse_address = False  # otherwise Windows lets two copies share the port
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit(f"Port {args.port} is in use. Is the app already running? Try http://127.0.0.1:{args.port} or add --port {args.port + 1}")
    threading.Thread(target=Handler.model.load, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"Allergen Spotter: {url}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
