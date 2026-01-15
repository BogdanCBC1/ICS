from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class Config:
    # data
    csv_path: str = "Modified_SQL_Dataset.csv"
    seed: int = 42
    val_ratio: float = 0.10
    test_ratio: float = 0.10

    max_len: int = 512

    # model
    emb_dim: int = 64
    num_filters: int = 128
    kernel_sizes: List[int] = (2, 3, 4, 5, 6, 7)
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
    out_dir: str = "artifacts/sqli_charcnn"
