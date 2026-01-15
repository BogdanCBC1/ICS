# sql_inference.py
import json
import os
import torch

from model import CharCNN
from data_loader import encode_chars, normalize_text

class SQLiDetector:
    def __init__(self, artifacts_dir: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(os.path.join(artifacts_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)

        with open(os.path.join(artifacts_dir, "vocab.json"), "r", encoding="utf-8") as f:
            self.vocab = json.load(f)

        self.max_len = int(cfg["max_len"])
        self.threshold = float(cfg["threshold"])

        self.model = CharCNN(
            vocab_size=len(self.vocab),
            emb_dim=int(cfg["emb_dim"]),
            num_filters=int(cfg["num_filters"]),
            kernel_sizes=cfg["kernel_sizes"],
            dropout=float(cfg["dropout"]),
            pad_idx=int(self.vocab["<PAD>"]),
        ).to(self.device)

        state = torch.load(os.path.join(artifacts_dir, "model.pt"), map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def predict(self, text: str):
        text = normalize_text(text)
        x = encode_chars(text, self.vocab, self.max_len).unsqueeze(0).to(self.device)
        logits = self.model(x).squeeze(0)
        prob = torch.sigmoid(logits).item()
        return {"prob_sqli": prob, "is_sqli": prob >= self.threshold}

if __name__ == "__main__":
    det = SQLiDetector("artifacts/sqli_charcnn")
    print(det.predict("1 OR 1=1 --"))
