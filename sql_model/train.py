# train.py
import json
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config
from data_loader import load_dataset, split_rows, build_ascii_vocab, PayloadDataset
from model import CharCNN
from metrics import from_counts

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

@torch.no_grad()
def evaluate(model, loader, device, threshold: float):
    model.eval()
    total_loss = 0.0
    n = 0
    tp = fp = tn = fn = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = F.binary_cross_entropy_with_logits(logits, yb, reduction="sum")
        total_loss += loss.item()
        n += yb.numel()

        probs = torch.sigmoid(logits)
        pred = (probs >= threshold).long()
        true = (yb >= 0.5).long()

        tp += int(((pred == 1) & (true == 1)).sum().item())
        fp += int(((pred == 1) & (true == 0)).sum().item())
        tn += int(((pred == 0) & (true == 0)).sum().item())
        fn += int(((pred == 0) & (true == 1)).sum().item())

    avg_loss = total_loss / n if n else 0.0
    return from_counts(avg_loss, tp, fp, tn, fn)

def main():
    cfg = Config()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load + split
    rows = load_dataset(cfg.csv_path)
    train_rows, val_rows, test_rows = split_rows(rows, cfg.seed, cfg.val_ratio, cfg.test_ratio)

    print(f"Rows (deduped): {len(rows)}")
    print(f"Train/Val/Test: {len(train_rows)} / {len(val_rows)} / {len(test_rows)}")

    # Vocab + datasets
    vocab = build_ascii_vocab()
    train_ds = PayloadDataset(train_rows, vocab, cfg.max_len)
    val_ds = PayloadDataset(val_rows, vocab, cfg.max_len)
    test_ds = PayloadDataset(test_rows, vocab, cfg.max_len)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    # Model
    model = CharCNN(
        vocab_size=len(vocab),
        emb_dim=cfg.emb_dim,
        num_filters=cfg.num_filters,
        kernel_sizes=cfg.kernel_sizes,
        dropout=cfg.dropout,
        pad_idx=vocab["<PAD>"],
    ).to(device)

    # Optional class weight
    pos_weight = None
    if cfg.use_class_weight:
        pos = sum(y for _, y in train_rows)
        neg = len(train_rows) - pos
        if pos > 0:
            pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)
            print(f"Using pos_weight={pos_weight.item():.4f} (neg/pos)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_f1 = -1.0
    best_state = None
    no_improve = 0

    # Train
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        n = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)

            if pos_weight is not None:
                loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight, reduction="mean")
            else:
                loss = F.binary_cross_entropy_with_logits(logits, yb, reduction="mean")

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * yb.size(0)
            n += yb.size(0)

        train_loss = total_loss / n if n else 0.0
        val_m = evaluate(model, val_loader, device, cfg.threshold)

        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_m.loss:.4f} acc={val_m.acc:.4f} "
            f"prec={val_m.precision:.4f} rec={val_m.recall:.4f} f1={val_m.f1:.4f} "
            f"(tp={val_m.tp} fp={val_m.fp} tn={val_m.tn} fn={val_m.fn})"
        )

        if val_m.f1 > best_val_f1:
            best_val_f1 = val_m.f1
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                print("Early stopping.")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    # Test
    model.load_state_dict(best_state)
    test_m = evaluate(model, test_loader, device, cfg.threshold)
    print(
        f"TEST | loss={test_m.loss:.4f} acc={test_m.acc:.4f} "
        f"prec={test_m.precision:.4f} rec={test_m.recall:.4f} f1={test_m.f1:.4f} "
        f"(tp={test_m.tp} fp={test_m.fp} tn={test_m.tn} fn={test_m.fn})"
    )

    # Save artifacts
    ensure_dir(cfg.out_dir)
    torch.save(best_state, os.path.join(cfg.out_dir, "model.pt"))

    with open(os.path.join(cfg.out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)

    with open(os.path.join(cfg.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.__dict__, f, indent=2)

    with open(os.path.join(cfg.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test": test_m.__dict__, "best_val_f1": best_val_f1}, f, indent=2)

    print(f"Saved artifacts to: {cfg.out_dir}")

if __name__ == "__main__":
    main()
