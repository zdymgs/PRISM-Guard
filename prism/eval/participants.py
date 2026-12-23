"""Paired bootstrap over test participants."""
from __future__ import annotations

import numpy as np


class ParticipantBootstrap:
    """Scores with 95% intervals. All methods and training seeds share the same participant draws.

    ``score`` returns [accuracy | macro-F1, 1 + draws] in percent. Column 0 is the score on the
    test set, the other columns resample whole participants. Every training seed is scored on
    its own and the scores are averaged, so subtract two results to compare two methods.
    """

    def __init__(self, labels, participants, classes, draws=2000, seed=0):
        self.y = np.asarray(labels).astype(int)
        names, self.person = np.unique(participants, return_inverse=True)
        self.classes, n, rng = classes, len(names), np.random.default_rng(seed)
        sampled = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]
        self.weight = np.stack([np.ones(n), *sampled]).astype(float)

    def _one(self, prediction):
        count = np.zeros((3, self.weight.shape[1], self.classes))
        np.add.at(count[0], (self.person, self.y), prediction == self.y)
        np.add.at(count[1], (self.person, self.y), 1)
        np.add.at(count[2], (self.person, prediction), 1)
        hit, true, predicted = (self.weight @ c for c in count)
        f1 = 2 * hit / np.maximum(true + predicted, 1)
        return 100 * np.stack([hit.sum(1) / true.sum(1), f1.mean(1)])

    def score(self, predictions):
        """predictions: one label vector per training seed."""
        return np.mean([self._one(np.asarray(p).astype(int)) for p in predictions], 0)


def interval(row):
    """Value on the test set and the 2.5 and 97.5 percentiles of the draws."""
    return float(row[0]), *map(float, np.percentile(row[1:], [2.5, 97.5]))


def report(bootstrap, methods, comparisons):
    """Print a table of scores and a table of paired differences."""
    scores = {name: bootstrap.score(p) for name, p in methods.items()}
    print(f"{'method':<34}{'accuracy':>10}{'macro-F1':>10}")
    for name, s in scores.items():
        print(f"{name:<34}{s[0, 0]:>10.2f}{s[1, 0]:>10.2f}")
    if comparisons:
        print(f"\n{'difference':<50}{'accuracy':>24}{'macro-F1':>24}")
    for a, b in comparisons:
        cells = ["{:+.2f} [{:.2f}, {:.2f}]".format(*interval(row)) for row in scores[a] - scores[b]]
        print(f"{a + ' - ' + b:<50}{cells[0]:>24}{cells[1]:>24}")
    return scores
