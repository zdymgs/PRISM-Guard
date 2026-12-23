"""First-order session decoder. An activity may occur more than once in a session."""
from __future__ import annotations

import numpy as np


def fit_transitions(labels, sessions, classes, smoothing=0.5):
    """Log transition and start probabilities counted on labeled sessions (arrays of clip rows)."""
    transition = np.full((classes, classes), smoothing)
    start = np.full(classes, smoothing)
    for rows in sessions:
        y = labels[rows]
        start[y[0]] += 1
        np.add.at(transition, (y[:-1], y[1:]), 1)
    return np.log(transition / transition.sum(1, keepdims=True)), np.log(start / start.sum())


def emission(p, prior, beta):
    return np.log(np.maximum(p, 1e-9)) - beta * np.log(prior)


def viterbi(score, transition, start):
    """Most likely state sequence for per-step log scores of shape [time, state]."""
    best = start + score[0]
    back = np.zeros(score.shape, dtype=int)
    for t in range(1, len(score)):
        step = best[:, None] + transition
        back[t] = step.argmax(0)
        best = step.max(0) + score[t]
    path = [int(best.argmax())]
    for t in range(len(score) - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return np.array(path[::-1])


def state_posterior(score, transition, start):
    """Forward-backward state probabilities, rescaled at every step."""
    n, step = len(score), np.exp(transition)
    likelihood = np.exp(score - score.max(1, keepdims=True))
    forward, backward = np.zeros(score.shape), np.ones(score.shape)
    first = start + score[0]
    x = np.exp(first - first.max())
    forward[0] = x / x.sum()
    for t in range(1, n):
        x = (forward[t - 1] @ step) * likelihood[t]
        forward[t] = x / x.sum()
    for t in range(n - 2, -1, -1):
        x = step @ (backward[t + 1] * likelihood[t + 1])
        backward[t] = x / x.sum()
    posterior = forward * backward
    return posterior / posterior.sum(1, keepdims=True)


def decode(p, sessions, transition, start, prior, beta):
    """Decoded labels. Rows outside the given sessions keep their most probable class."""
    out = p.argmax(1)
    for rows in sessions:
        out[rows] = viterbi(emission(p[rows], prior, beta), transition, start)
    return out
