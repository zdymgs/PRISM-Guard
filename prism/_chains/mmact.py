"""MMAct teacher: stacker, repeated sessions of the same participant and scene, first-order decoding."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..core import first_order
from ..core.alignment import align_probabilities

CLASSES = 37


def sessions(subject, scene, session, start, rows):
    """Clip rows of every (subject, scene, session) in time order."""
    out = {}
    for i in rows:
        out.setdefault((subject[i], scene[i], session[i]), []).append(i)
    return {key: np.array(sorted(value, key=lambda i: start[i])) for key, value in out.items()}


def average_peers(p, groups, weight, gap_cost):
    """Mix every clip with the mean of the clips aligned with it in the repeats of its session."""
    peers = {}
    for (subject, scene, session), rows in groups.items():
        for (subject2, scene2, session2), rows2 in groups.items():
            if (subject, scene) == (subject2, scene2) and session != session2:
                for i, j in align_probabilities(p[rows], p[rows2], gap_cost)[0]:
                    peers.setdefault(rows[i], []).append(rows2[j])
    out = p.copy()
    for i, others in peers.items():
        mixed = weight * p[i] + (1 - weight) * p[others].mean(0)
        out[i] = mixed / mixed.sum()
    return out


def device_decoder(labels, groups, smoothing=0.5):
    """Transitions and class prior from labeled sessions; also used on the device."""
    rows = np.concatenate(list(groups.values()))
    prior = np.bincount(labels[rows], minlength=CLASSES) / len(rows)
    return (*first_order.fit_transitions(labels, groups.values(), CLASSES, smoothing), prior)


def _stack(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=3000)).fit(x, y)


def fuse(bank, available, labels, labeled, targets, fold):
    """Stacker probabilities: out-of-fold for labeled clips, full fit for the target clips."""
    x = np.c_[np.sqrt(bank).reshape(len(bank), -1), available]
    p = np.zeros((len(bank), CLASSES))
    for k in np.unique(fold):
        fit, held = labeled[fold != k], labeled[fold == k]
        model = _stack(x[fit], labels[fit])
        p[held[:, None], model[-1].classes_] = model.predict_proba(x[held])
    model = _stack(x[labeled], labels[labeled])
    p[targets[:, None], model[-1].classes_] = model.predict_proba(x[targets])
    p = np.maximum(p, 1e-6)
    return p / p.sum(1, keepdims=True)


def teacher_labels(p, labels, labeled_groups, pool_groups, cfg):
    """DIRECT, plain Viterbi and PRISM-Guard labels of the pool, and the selected prior power."""
    transition, start, prior = device_decoder(labels, labeled_groups, cfg["transition_smoothing"])
    rows = np.concatenate(list(labeled_groups.values()))
    peers = lambda groups: average_peers(p, groups, cfg["own_weight"], cfg["alignment_gap_cost"])
    averaged = peers(labeled_groups)
    score = {
        beta: (first_order.decode(averaged, labeled_groups.values(), transition, start, prior, beta)[rows]
               == labels[rows]).mean()
        for beta in cfg["prior_powers"]
    }
    beta = max(score, key=score.get)
    decode = lambda q: first_order.decode(q, pool_groups.values(), transition, start, prior, beta)
    return {"direct": p.argmax(1), "viterbi": decode(p), "selected": decode(peers(pool_groups))}, beta
