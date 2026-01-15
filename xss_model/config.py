from dataclasses import dataclass
from typing import Tuple

@dataclass(frozen=True)
class Config:
    # dataset
    csv_path: str = "./XSS_dataset.csv"
    seed: int = 42
    val_ratio: float = 0.10
    test_ratio: float = 0.10

    # text encoding
    max_len: int = 512

    # model
    emb_dim: int = 64
    num_filters: int = 128
    kernel_sizes: Tuple[int, ...] = (2, 3, 4, 5, 6, 7)
    dropout: float = 0.30

    # training
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    epochs: int = 8
    patience: int = 3
    threshold: float = 0.5
    use_class_weight: bool = True

    # output
    out_dir: str = "artifacts/xss_charcnn"
