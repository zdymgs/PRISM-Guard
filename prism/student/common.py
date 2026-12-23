"""Helpers shared by the three student models."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def smoothed_cross_entropy(logits, labels):
    """Same minimizer as the KL loss of the paper, because the training targets are fixed."""
    return nn.functional.cross_entropy(logits, labels, label_smoothing=0.1)


@torch.no_grad()
def predict(net, inputs, rows, device, batch=1024):
    """Class probabilities of the given clip rows."""
    net.eval()
    out = []
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        out.append(torch.softmax(net(*(x[part].to(device) for x in inputs)), 1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)
