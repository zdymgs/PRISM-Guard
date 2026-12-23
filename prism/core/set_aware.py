"""Set-aware workout decoder for MM-Fit.

A state records the exercise, the number of its set and whether the participant is
exercising or resting. With 10 exercises, 5 set numbers and the rest before the first
exercise this gives 101 states.
"""
from __future__ import annotations

import numpy as np

from .first_order import emission, state_posterior, viterbi

EXERCISES, REST, SETS = 10, 10, 5
STATES = [("start", REST, 0)] + [
    (kind, exercise, k)
    for kind in ("active", "rest")
    for exercise in range(EXERCISES)
    for k in range(1, SETS + 1)
]
INDEX = {state: i for i, state in enumerate(STATES)}
STATE_CLASS = np.array([exercise if kind == "active" else REST for kind, exercise, _ in STATES])


def to_states(labels):
    """Turn the window labels of one workout into states."""
    states, last, count, previous = [], None, 0, REST
    for label in map(int, labels):
        if label == REST:
            states.append(0 if last is None else INDEX["rest", last, count])
        else:
            if label != last:
                count = 1
            elif previous == REST:
                count = min(count + 1, SETS)
            last = label
            states.append(INDEX["active", label, count])
        previous = label
    return np.array(states)


def fit_states(sequences, smoothing=0.5):
    """Transitions counted on labeled workouts, plus smoothing on the moves a routine allows."""
    size = len(STATES)
    transition = np.zeros((size, size))
    for i, (kind, exercise, k) in enumerate(STATES):
        allowed = [i]
        if kind == "active":
            allowed.append(INDEX["rest", exercise, k])
        else:
            allowed += [INDEX["active", e, 1] for e in range(EXERCISES) if kind == "start" or e != exercise]
            if kind == "rest":
                allowed.append(INDEX["active", exercise, min(k + 1, SETS)])
        transition[i, allowed] = smoothing
    for labels in sequences:
        states = to_states(labels)
        np.add.at(transition, (states[:-1], states[1:]), 1)
    transition /= transition.sum(1, keepdims=True)
    start = np.full(size, 1e-6)
    start[0] = 1
    return np.log(transition + 1e-12), np.log(start / start.sum())


def decode(p, workouts, model, prior, beta):
    """Class of the most likely state sequence of each workout (used on the device)."""
    out = p.argmax(1)
    for rows in workouts:
        out[rows] = STATE_CLASS[viterbi(emission(p[rows], prior, beta)[:, STATE_CLASS], *model)]
    return out


def class_posterior(p, workouts, model, prior, beta):
    """State probabilities summed by class (used by the teacher)."""
    out = p.copy()
    for rows in workouts:
        states = state_posterior(emission(p[rows], prior, beta)[:, STATE_CLASS], *model)
        out[rows] = np.stack([states[:, STATE_CLASS == c].sum(1) for c in range(p.shape[1])], 1)
    return out
