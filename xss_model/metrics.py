from dataclasses import dataclass

@dataclass
class Metrics:
    loss: float
    acc: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int

def from_counts(loss: float, tp: int, fp: int, tn: int, fn: int) -> Metrics:
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    return Metrics(loss, acc, precision, recall, f1, tp, fp, tn, fn)
