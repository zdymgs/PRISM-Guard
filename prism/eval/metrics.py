"""Accuracy and macro-F1 over a fixed class set. A class that never occurs scores zero."""
import numpy as np


def metrics(y, pred, classes):
    y, pred = np.asarray(y), np.asarray(pred)
    if y.ndim != 1 or y.shape != pred.shape or not len(y):
        raise ValueError("labels and predictions must be non-empty vectors of the same length")
    if min(y.min(), pred.min()) < 0 or max(y.max(), pred.max()) >= classes:
        raise ValueError("class out of range")
    cm = np.bincount(y.astype(int) * classes + pred.astype(int), minlength=classes**2).reshape(classes, classes)
    total = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * cm.diagonal(), total, out=np.zeros(classes), where=total > 0)
    return {
        "n": len(y),
        "correct": int((y == pred).sum()),
        "accuracy": float((y == pred).mean()),
        f"macro_f1_fixed{classes}": float(f1.mean()),
    }
