"""On-device session decoding for CUHK-X. It needs the student output and the sequence prior only."""
from __future__ import annotations

import numpy as np

from ._chains.cuhkx import decoder_config, fit_score
from .core.sequence import decode_unique_beam_posterior


def decode_session(p, transitions, cfg):
    """Revise the student probabilities ``p`` [clips, classes] of one finished session.

    The labelings kept by the beam search give a second probability for every clip. It counts
    more when these labelings agree. Works for the hard and the soft no-repeat constraint.
    """
    decoder = decoder_config(cfg)
    m = decode_unique_beam_posterior(
        fit_score(p, p.argmax(1), cfg["emission_alpha"]), transitions, decoder.transition_weight,
        decoder.beam_width, repeat_penalty=decoder.repeat_penalty,
    ).marginals
    entropy = -(m * np.log(np.maximum(m, 1e-12))).sum(1)
    weight = ((1 - entropy / np.log(p.shape[1])) * (1 - 1 / decoder.beam_width))[:, None]
    revised = weight * m + (1 - weight) * p
    return revised / revised.sum(1, keepdims=True)


def decode_sessions(p, sessions, transitions, cfg):
    """Decode every session. Clips outside all sessions keep the student output."""
    out = p.copy()
    for rows in sessions:
        out[rows] = decode_session(p[rows], transitions, cfg)
    return out
