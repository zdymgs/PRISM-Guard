"""CUHK-X teacher: stacker, repeat peers, constrained session decoding, gates, path selection.

``fit`` learns everything from labeled clips. ``apply`` labels an unlabeled pool and takes no labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from ..core import content
from ..core.sequence import DecoderConfig, build_sessions, decode_sessions, fit_transition_model
from .repeats import graph

CLASSES = 40


@dataclass
class Chain:
    stacker: object
    aggregator: object
    group_gate: dict
    sequence_gate: dict
    direct_sequence_gate: dict
    transitions: object
    decoder: DecoderConfig
    alpha: float
    path: str
    path_records: list = field(default_factory=list)


def decoder_config(cfg):
    return DecoderConfig(cfg["session_gap_seconds"], cfg["transition_weight"], cfg["trigram_backoff"],
                         cfg["beam_width"], cfg.get("repeat_penalty", np.inf))


def fit_score(p, label, alpha):
    """Log fit of every activity: the probability mixed with the label the clip already has."""
    return np.log(np.maximum(alpha * p + (1 - alpha) * np.eye(p.shape[1])[label], 1e-9))


def online_filter(p, transitions, sessions):
    """Forward filtering: a clip is labeled without the later clips of its session."""
    out = p.argmax(1)
    alone = np.setdiff1d(np.arange(len(p)), np.concatenate(sessions) if sessions else [])
    for rows in [*sessions, *alone[:, None]]:
        state = transitions.start_log_probability
        for t, i in enumerate(rows):
            if t:
                state = logsumexp(state[:, None] + transitions.bigram_log_probability, axis=0)
            state = state + np.log(np.maximum(p[i], 1e-300))
            state = state - logsumexp(state)
            out[i] = state.argmax()
    return out


def _paths(p_direct, direct, p_group, group, sessions, transitions, decoder, alpha, gate_full, gate_direct):
    """All candidate label paths. The gates are callables so that fit and apply share this code."""
    decode = lambda p, label: decode_sessions(fit_score(p, label, alpha), sessions, transitions, decoder)
    full, decoded = decode(p_group, group), decode(p_direct, direct)
    return {
        "direct": direct,
        "group": group,
        "full_chain": gate_full(group, p_group, full),
        "direct_sequence": gate_direct(direct, p_direct, decoded),
        "direct_sequence_nogate": decoded,
        "online_filter": online_filter(p_direct, transitions, sessions),
    }


def fit(bank, labels, inner_fold, metadata, cfg):
    """bank: out-of-fold expert probabilities [clips, experts, 40]; inner_fold: 0, 1 or 2 per clip."""
    folds = [(np.flatnonzero(inner_fold != k), np.flatnonzero(inner_fold == k)) for k in range(3)]
    gap, alpha, decoder = cfg["session_gap_seconds"], cfg["emission_alpha"], decoder_config(cfg)
    x = np.sqrt(bank).reshape(len(bank), -1)
    p_direct = content.crossfit(x, labels, folds)
    direct = p_direct.argmax(1)
    peers = graph(metadata.sample_ids, direct, bank, metadata, gap)[0]
    xg = content.features(bank, direct, peers)
    p_group = content.crossfit(xg, labels, folds, weighted=True)
    group_gate = content.select_group(direct, p_group, labels)
    group = content.apply_group(direct, p_group, group_gate)
    sessions = build_sessions(np.arange(len(bank)), metadata, gap, "anonymous_date")
    transitions = fit_transition_model(labels, sessions, CLASSES, cfg["trigram_backoff"], cfg["transition_smoothing"])

    gates = {}

    def learn(name):
        def gate(base, p, proposal):
            gates[name] = content.select_seq(base, p, proposal, labels)
            return content.apply_seq(base, p, proposal, gates[name])
        return gate

    paths = _paths(p_direct, direct, p_group, group, sessions, transitions, decoder, alpha,
                   learn("full"), learn("direct"))
    records = []
    for name, prediction in paths.items():
        rescued = int(((direct != labels) & (prediction == labels)).sum())
        harmed = int(((direct == labels) & (prediction != labels)).sum())
        records.append({"path": name, "net": rescued - harmed, "rescued": rescued, "harmed": harmed,
                        "changed": int((prediction != direct).sum())})
    best = max(records, key=lambda r: (r["net"], r["rescued"], -r["harmed"], -r["changed"]))
    return Chain(content.stack_fit(x, labels), content.stack_fit(xg, labels, weighted=True), group_gate,
                 gates["full"], gates["direct"], transitions, decoder, alpha, best["path"], records)


def apply(chain, bank, metadata):
    """Labels of every path for unlabeled clips; ``selected`` is the PRISM-Guard label."""
    gap = chain.decoder.gap_seconds
    p_direct = content.prob(chain.stacker, np.sqrt(bank).reshape(len(bank), -1))
    direct = p_direct.argmax(1)
    peers = graph(metadata.sample_ids, direct, bank, metadata, gap)[0]
    p_group = content.prob(chain.aggregator, content.features(bank, direct, peers))
    group = content.apply_group(direct, p_group, chain.group_gate)
    sessions = build_sessions(np.arange(len(bank)), metadata, gap, "anonymous_date")
    use = lambda gate: lambda base, p, proposal: content.apply_seq(base, p, proposal, gate)
    out = _paths(p_direct, direct, p_group, group, sessions, chain.transitions, chain.decoder, chain.alpha,
                 use(chain.sequence_gate), use(chain.direct_sequence_gate))
    out["selected"] = out[chain.path]
    return out
