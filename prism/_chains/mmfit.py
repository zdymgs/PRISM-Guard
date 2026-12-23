"""MM-Fit teacher: weighted expert average, set-aware decoding of each workout and a posterior gate."""
from __future__ import annotations

from itertools import product

import numpy as np

from ..core import set_aware
from ..eval.metrics import metrics

CLASSES = 11


def workouts(workout, center, rows):
    """Window rows of every workout in time order."""
    return [r[np.argsort(center[r])] for r in (rows[workout[rows] == w] for w in np.unique(workout[rows]))]


def _macro_f1(y, prediction):
    return metrics(y, prediction, CLASSES)[f"macro_f1_fixed{CLASSES}"]


def fusion_weights(bank, y):
    """Expert weights in quarter steps with the best macro-F1 on out-of-fold outputs."""
    best = None
    for steps in product(range(5), repeat=bank.shape[1]):
        if sum(steps) != 4:
            continue
        weights = np.array(steps) / 4
        score = metrics(y, np.einsum("k,nkc->nc", weights, bank).argmax(1), CLASSES)
        key = (score[f"macro_f1_fixed{CLASSES}"], score["accuracy"], tuple(weights))
        best = key if best is None or key > best else best
    return np.array(best[2])


def device_decoder(labels, labeled_workouts, smoothing=0.5):
    """State transitions and class prior from labeled workouts; also used on the device."""
    rows = np.concatenate(labeled_workouts)
    prior = np.bincount(labels[rows], minlength=CLASSES) / len(rows)
    return set_aware.fit_states([labels[r] for r in labeled_workouts], smoothing), prior


def teacher_labels(p, labels, labeled_workouts, pool_workouts, cfg):
    """DIRECT and PRISM-Guard labels of the pool. Prior power and gate come from labeled windows."""
    model, prior = device_decoder(labels, labeled_workouts, cfg["transition_smoothing"])
    rows = np.concatenate(labeled_workouts)
    score = {beta: _macro_f1(labels[rows], set_aware.decode(p, labeled_workouts, model, prior, beta)[rows])
             for beta in cfg["prior_powers"]}
    beta = max(score, key=score.get)

    direct = p.argmax(1)
    smooth = set_aware.class_posterior(p, [*labeled_workouts, *pool_workouts], model, prior, beta)
    gated = lambda threshold: np.where(smooth.max(1) > threshold, smooth.argmax(1), direct)
    threshold = max(cfg["gate_thresholds"], key=lambda t: (_macro_f1(labels[rows], gated(t)[rows]), t))
    return {"direct": direct, "selected": gated(threshold)}, beta, threshold
