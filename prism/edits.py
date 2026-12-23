"""Simulated deviations from the routine on CUHK-X: edited copies of the recorded sessions.

True labels are used to build and score the edits only.
"""
from __future__ import annotations

import numpy as np

KINDS = ("delete", "insert", "swap", "repeat", "repeat_copy", "replace")


def edit_sessions(kind, sessions, labels, users, rate, seed):
    """Edit ``rate`` of all timed clips. Returns a list of sessions given as arrays of clip rows.

    delete       remove a clip, every session keeps at least one
    insert       add a clip of the same person whose activity is absent from the session
    swap         exchange disjoint pairs of neighbors
    repeat       do an activity again later: another recording of it by the same person
    repeat_copy  the same recording again
    replace      replace a clip by one of the same person whose activity is absent
    """
    rng = np.random.default_rng([20261222, KINDS.index(kind), seed])
    out = [[(int(c), True) for c in s] for s in sessions]  # (clip, is it an untouched original)
    home = {int(c): k for k, s in enumerate(sessions) for c in s}
    timed = np.array(sorted(home))
    target = round(rate * len(timed) / (2 if kind == "swap" else 1))
    order = rng.permutation(timed)
    done = 0

    if kind == "swap":
        pairs = [(k, i) for k, s in enumerate(sessions) for i in range(len(s) - 1)]
        for n in rng.permutation(len(pairs)):
            k, i = pairs[n]
            if done == target:
                break
            if out[k][i][1] and out[k][i + 1][1]:
                out[k][i], out[k][i + 1] = (out[k][i + 1][0], False), (out[k][i][0], False)
                done += 1
    else:
        for clip in map(int, order):
            if done == target:
                break
            k = home[clip]
            session = out[k]
            at = session.index((clip, True))
            present = {c for c, _ in session}
            activities = {labels[c] for c in present}
            others = [int(c) for c in timed[users[timed] == users[clip]] if home[int(c)] != k and int(c) not in present]
            if kind == "delete":
                if len(session) == 1:
                    continue
                session.pop(at)
            elif kind in ("insert", "replace"):
                choice = [c for c in others if labels[c] not in activities]
                if not choice:
                    continue
                new = (int(rng.choice(choice)), False)
                if kind == "insert":
                    session.insert(at + 1, new)
                else:
                    session[at] = new
            else:
                new = clip
                if kind == "repeat":
                    choice = [c for c in others if labels[c] == labels[clip]]
                    if not choice:
                        continue
                    new = int(rng.choice(choice))
                session.insert(int(rng.integers(at + 1, len(session) + 1)), (new, False))
            done += 1
    return [np.array([c for c, _ in s]) for s in out]
