import csv
import random
import re
from typing import Dict, List, Tuple
from urllib.parse import unquote_plus

import torch
from torch.utils.data import Dataset

_WS = re.compile(r"\s+")

def normalize_text(s: str) -> str:
    # light normalization that helps SQLi robustness
    if s is None:
        return ""
    s = str(s)
    try:
        s = unquote_plus(s)  # decode %xx and +
    except Exception:
        pass
    s = s.lower()
    s = _WS.sub(" ", s).strip()
    return s

def build_ascii_vocab() -> Dict[str, int]:
    # Fixed vocab = stable deployment
    vocab = {"<PAD>": 0, "<UNK>": 1}
    idx = 2
    for code in range(32, 127):  # printable ASCII
        vocab[chr(code)] = idx
        idx += 1
    return vocab

def encode_chars(text: str, vocab: Dict[str, int], max_len: int) -> torch.LongTensor:
    pad = vocab["<PAD>"]
    unk = vocab["<UNK>"]
    out = [pad] * max_len
    t = text[:max_len]
    for i, ch in enumerate(t):
        out[i] = vocab.get(ch, unk)
    return torch.tensor(out, dtype=torch.long)

def load_dataset(csv_path: str) -> List[Tuple[str, int]]:
    # Hardcoded for your dataset: Query + Label
    rows: List[Tuple[str, int]] = []
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if "Query" not in reader.fieldnames or "Label" not in reader.fieldnames:
            raise ValueError(f"Expected columns Query/Label. Found: {reader.fieldnames}")

        for r in reader:
            q = normalize_text(r.get("Query", ""))
            raw = r.get("Label", "0")
            try:
                y = int(float(raw))
            except Exception:
                y = 0
            y = 1 if y != 0 else 0
            rows.append((q, y))

    # Deduplicate exact payloads; if conflict, keep Label=1
    merged: Dict[str, int] = {}
    for q, y in rows:
        merged[q] = max(y, merged.get(q, 0))
    return list(merged.items())

def split_rows(rows: List[Tuple[str, int]], seed: int, val_ratio: float, test_ratio: float):
    rnd = random.Random(seed)
    rows = rows[:]
    rnd.shuffle(rows)
    n = len(rows)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    test = rows[:n_test]
    val = rows[n_test:n_test + n_val]
    train = rows[n_test + n_val:]
    return train, val, test

class PayloadDataset(Dataset):
    def __init__(self, rows: List[Tuple[str, int]], vocab: Dict[str, int], max_len: int):
        self.rows = rows
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        text, label = self.rows[idx]
        x = encode_chars(text, self.vocab, self.max_len)
        y = torch.tensor(label, dtype=torch.float32)
        return x, y