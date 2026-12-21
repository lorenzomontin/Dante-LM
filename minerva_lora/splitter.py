"""Script for data loading, cleaning and splitting"""

import random
import re
import urllib.request
from pathlib import Path

URL = "https://dmf.unicatt.it/~della/pythoncourse18/commedia.txt"
CACHE_PATH = Path("./data/raw.txt")

CANTO_HEADER = re.compile(r"^(Inferno|Purgatorio|Paradiso):\s*Canto\s+\S+", re.IGNORECASE)
TITLE_LINES = {
    "LA DIVINA COMMEDIA",
    "di Dante Alighieri",
    "INFERNO",
    "PURGATORIO",
    "PARADISO",
}


def load_raw(url=URL, cache_path=CACHE_PATH):
    """Download the raw text (or read it from cache) and normalize line endings."""
    if cache_path.exists():
        raw_text = cache_path.read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(url) as response:
            raw_text = response.read().decode("utf-8")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(raw_text, encoding="utf-8")
    return raw_text.replace("\r\n", "\n")


def segment_cantos(text):
    """Split the raw text into a list of {name, lines} dicts, one per canto."""
    cantos = []
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped in TITLE_LINES:
            continue
        if CANTO_HEADER.match(stripped):
            current = {"name": stripped, "lines": []}
            cantos.append(current)
        elif current is not None:
            current["lines"].append(stripped)
    return cantos


def split_cantos(cantos, seed=42, train_frac=0.9):
    """Stratified split: shuffle cantos, then split 90% train / 5% val / 5% test."""
    shuffled = list(cantos)
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_frac)
    n_val = (n - n_train) // 2

    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:]
    return train, val, test


def write_split(cantos, path):
    """Write cantos to a file: lines joined by \\n, cantos separated by a blank line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = ["\n".join([c["name"]] + c["lines"]) for c in cantos]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def main():
    raw = load_raw()
    cantos = segment_cantos(raw)
    train, val, test = split_cantos(cantos, seed=42)

    write_split(train, "./data/train.txt")
    write_split(val, "./data/val.txt")
    write_split(test, "./data/test.txt")

    print(f"train: {len(train)} cantos")
    print(f"val:   {len(val)} cantos")
    print(f"test:  {len(test)} cantos")


if __name__ == "__main__":
    main()
