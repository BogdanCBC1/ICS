import csv
import random
import re
from typing import Dict, List, Tuple
from urllib.parse import unquote_plus

import torch
from torch.utils.data import Dataset

_WS = re.compile(r"\s+")

def normalize_text(s: str) -> str:
    """
    Light normalization:
    - URL decode (%3Cscript%3E -> <script>)
    - lower
    - collapse whitespace
    """
    if s is None:
        return ""
    s = str(s)
    try:
        s = unquote_plus(s)
    except Exception:
        pass
    s = s.lower()
    s = _WS.sub(" ", s).strip()
    return s

def build_ascii_vocab() -> Dict[str, int]:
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
    """
    Hardcoded for your dataset:
      Sentence = payload string
      Label    = 0/1 (1 means XSS)
    Ignores: Unnamed: 0
    """
    rows: List[Tuple[str, int]] = []
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if "Sentence" not in reader.fieldnames or "Label" not in reader.fieldnames:
            raise ValueError(f"Expected columns Sentence/Label. Found: {reader.fieldnames}")

        for r in reader:
            text = normalize_text(r.get("Sentence", ""))
            raw = r.get("Label", "0")
            try:
                y = int(float(raw))
            except Exception:
                y = 0
            y = 1 if y != 0 else 0
            rows.append((text, y))

    # Deduplicate exact payloads; if conflicting, keep Label=1 (conservative)
    merged: Dict[str, int] = {}
    for t, y in rows:
        merged[t] = max(y, merged.get(t, 0))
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
