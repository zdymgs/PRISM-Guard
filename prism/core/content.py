"""Stacker, peer aggregator and the two gates that accept or reject a proposed label."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .sequence_thresholds import gate_features, select_gate
from .thresholds import choose_threshold

CLOSED = {"score_index": 0, "threshold": 2.0, "net": 0, "rescue": 0, "harm": 0, "changed": 0}


def stack_fit(x, y, weighted=False):
    """Logistic regression on standardized features. ``weighted`` doubles clips that have peers."""
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.03, solver="lbfgs", max_iter=1000, random_state=20260912),
    )
    weight = np.where(x[:, -1] > 0, 2.0, 1.0) if weighted else np.ones(len(x))
    return model.fit(x, y, logisticregression__sample_weight=weight)


def prob(model, x, classes=40):
    p = np.zeros((len(x), classes))
    p[:, model[-1].classes_.astype(int)] = model.predict_proba(x)
    return p


def crossfit(x, y, folds, weighted=False, classes=40):
    """Out-of-fold probabilities, so gates are chosen on clips the model did not see."""
    p = np.zeros((len(x), classes))
    for fit, held in folds:
        p[held] = prob(stack_fit(x[fit], y[fit], weighted), x[held], classes)
    return p


def features(bank, base, peers, classes=40):
    """Own experts, mean over the clip and its peers, label shares among them, number of peers."""
    root = np.sqrt(bank)
    own = root.reshape(len(bank), -1)
    mean = np.empty_like(own)
    votes = np.zeros((len(bank), classes))
    for i, others in enumerate(peers):
        members = [i, *others]
        mean[i] = root[members].mean(0).ravel()
        votes[i] = np.bincount(base[members], minlength=classes) / len(members)
    return np.c_[own, mean, votes, [len(p) for p in peers]].astype(np.float32)


def select_group(base, p, y):
    proposal = p.argmax(1)
    return dict(CLOSED) if np.array_equal(base, proposal) else choose_threshold(base, proposal, p, y)


def apply_group(base, p, gate):
    rows, proposal = np.arange(len(p)), p.argmax(1)
    accept = (proposal != base) & (p[rows, proposal] - p[rows, base] >= gate["threshold"])
    return np.where(accept, proposal, base)


def select_seq(base, p, proposal, y):
    if np.array_equal(base, proposal):
        return dict(CLOSED)
    return select_gate(base, proposal, gate_features(p, base, proposal), y)


def apply_seq(base, p, proposal, gate):
    score = gate_features(p, base, proposal)[:, gate["score_index"]]
    return np.where((proposal != base) & (score >= gate["threshold"]), proposal, base)
