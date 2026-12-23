"""Decoders, label correction, simulated edits and scoring on small synthetic data."""
import numpy as np
import pytest

from prism import device
from prism._chains import cuhkx, mmact, mmfit
from prism.core import first_order, set_aware
from prism.core.alignment import align_probabilities
from prism.core.sequence import RecordingMetadata, decode_unique_beam, fit_transition_model
from prism.edits import edit_sessions
from prism.eval.metrics import metrics
from prism.eval.participants import ParticipantBootstrap

CFG = dict(session_gap_seconds=30.0, emission_alpha=0.65, transition_weight=0.45, trigram_backoff=1.0,
           transition_smoothing=0.25, beam_width=50)


def peaked(labels, classes, rng, noise=1.0):
    p = rng.random((len(labels), classes)) * noise
    p[np.arange(len(labels)), labels] += 1.0
    return p / p.sum(1, keepdims=True)


def test_hard_rule_forbids_a_repeat_and_soft_rule_can_keep_it():
    model = fit_transition_model(np.array([0, 1, 2, 3]), [np.arange(4)], 4, 1.0)
    p = np.full((3, 4), 0.01)
    p[[0, 1, 2], [0, 1, 0]] = 0.97
    hard = decode_unique_beam(np.log(p), model, 0.45, 50)
    soft = decode_unique_beam(np.log(p), model, 0.45, 50, repeat_penalty=0.5)
    large = decode_unique_beam(np.log(p), model, 0.45, 50, repeat_penalty=1e6)
    assert len(set(hard)) == 3
    assert soft.tolist() == [0, 1, 0]
    assert large.tolist() == hard.tolist()


def test_alignment_skips_the_missing_clip():
    p = np.eye(4) * 0.9 + 0.025
    pairs, _ = align_probabilities(p, p[[0, 2, 3]], 0.2)
    assert pairs == [(0, 0), (2, 1), (3, 2)]


def test_viterbi_matches_exhaustive_search():
    rng = np.random.default_rng(0)
    score, transition, start = rng.normal(size=(5, 3)), rng.normal(size=(3, 3)), rng.normal(size=3)
    paths = np.stack(np.meshgrid(*[range(3)] * 5, indexing="ij"), -1).reshape(-1, 5)
    total = start[paths[:, 0]] + score[np.arange(5), paths].sum(1) + transition[paths[:, :-1], paths[:, 1:]].sum(1)
    assert first_order.viterbi(score, transition, start).tolist() == paths[total.argmax()].tolist()


def test_set_aware_states_count_the_sets():
    states = set_aware.to_states([10, 0, 0, 10, 0, 10, 3])
    assert len(set_aware.STATES) == 101
    assert [set_aware.STATES[s] for s in states] == [
        ("start", 10, 0), ("active", 0, 1), ("active", 0, 1), ("rest", 0, 1), ("active", 0, 2), ("rest", 0, 2), ("active", 3, 1)]


def test_clip_without_time_keeps_the_student_output():
    rng = np.random.default_rng(1)
    p = peaked(np.arange(6), 40, rng)
    model = fit_transition_model(np.arange(6), [np.arange(6)], 40, 1.0)
    out = device.decode_sessions(p, [np.arange(5)], model, CFG)
    assert np.array_equal(out[5], p[5])
    assert np.allclose(out.sum(1), 1)


def test_cuhkx_teacher_corrects_unlabeled_clips():
    rng = np.random.default_rng(2)
    routine = np.array([3, 7, 11, 20, 31])

    def clips(sessions, prefix):
        y = np.tile(routine, sessions)
        day = np.repeat(np.arange(sessions) // 3, 5)
        start = np.tile(np.arange(5) * 10.0, sessions) + np.repeat(np.arange(sessions) % 3, 5) * 90.0
        meta = RecordingMetadata(np.array([f"{prefix}{i}" for i in range(len(y))]), np.full(len(y), "a"),
                                 np.array([f"day{d}" for d in day]), start)
        return y, np.stack([peaked(y, 40, rng, 0.8) for _ in range(3)], 1), meta

    y, bank, meta = clips(18, "s")
    chain = cuhkx.fit(bank, y, np.repeat(np.arange(18) % 3, 5), meta, CFG)
    y_pool, pool, meta_pool = clips(6, "p")
    pool[2, :] = peaked(np.full(3, 7), 40, rng, 0.1)  # every expert mistakes this clip for its neighbor
    out = cuhkx.apply(chain, pool, meta_pool)
    assert out["direct"][2] != y_pool[2]
    assert out["direct_sequence_nogate"][2] == y_pool[2]
    assert np.array_equal(out["selected"], out[chain.path])


def test_mmact_and_mmfit_teachers_never_read_pool_labels():
    rng = np.random.default_rng(3)
    y = np.tile([1, 2, 3, 4], 8)
    subject, session = np.repeat(np.arange(4), 8), np.tile(np.repeat([0, 1], 4), 4)
    groups = [mmact.sessions(subject, np.zeros(32), session, np.arange(32), r) for r in (np.arange(16), np.arange(16, 32))]
    cfg = dict(transition_smoothing=0.5, own_weight=0.5, alignment_gap_cost=0.3, prior_powers=[0, 1])
    hidden = np.where(np.arange(32) < 16, y, -1)
    prior_safe = peaked(y, 37, rng, 0.3)
    hidden_prior = np.arange(37)  # give every class a labeled interval so that the prior is positive
    p = np.r_[prior_safe, peaked(hidden_prior, 37, rng, 0.3)]
    labels = np.r_[hidden, hidden_prior]
    groups[0][("x", 0, 0)] = np.arange(32, 69)
    out, _ = mmact.teacher_labels(p, labels, *groups, cfg)
    assert (out["selected"][16:32] == y[16:]).all()

    y = np.tile(np.r_[np.repeat(10, 3), np.repeat(np.arange(10), 4)], 2)
    p, labels = peaked(y, 11, rng, 0.5), np.where(np.arange(86) < 43, y, -1)
    cfg = dict(transition_smoothing=0.5, prior_powers=[0, 0.25], gate_thresholds=[0.5, 0.9])
    out, *_ = mmfit.teacher_labels(p, labels, [np.arange(43)], [np.arange(43, 86)], cfg)
    assert (out["selected"][43:] == y[43:]).mean() >= (out["direct"][43:] == y[43:]).mean()


@pytest.mark.parametrize("kind", ["delete", "insert", "swap", "repeat", "repeat_copy", "replace"])
def test_edits_keep_the_person_and_change_the_requested_number(kind):
    sessions = [np.arange(i, i + 4) for i in range(0, 80, 4)]
    labels = np.concatenate([(np.arange(4) + k) % 8 for k in range(20)])
    users = np.repeat(["a", "b"], 40)
    edited = edit_sessions(kind, sessions, labels, users, 0.1, 0)
    size = {"delete": 72, "insert": 88, "repeat": 88, "repeat_copy": 88}.get(kind, 80)
    assert sum(map(len, edited)) == size
    assert all(len(set(users[s])) == 1 for s in edited)
    repeated = sum(len(set(labels[s])) < len(s) for s in edited)
    assert repeated > 0 if kind.startswith("repeat") else repeated == 0


def test_absent_class_scores_zero():
    m = metrics([0, 0, 1, 1], [0, 0, 1, 0], 3)
    assert m["accuracy"] == 0.75
    assert m["macro_f1_fixed3"] == pytest.approx((0.8 + 2 / 3 + 0) / 3)


def test_bootstrap_is_paired_and_agrees_with_the_metrics():
    rng = np.random.default_rng(4)
    y, person = rng.integers(0, 4, 200), rng.integers(0, 5, 200)
    a = np.where(rng.random(200) < 0.7, y, 0)
    boot = ParticipantBootstrap(y, person, 4, draws=50)
    assert np.allclose(boot.score([a, a]) - boot.score([a]), 0)
    m = metrics(y, a, 4)
    assert np.allclose(boot.score([a])[:, 0], [100 * m["accuracy"], 100 * m["macro_f1_fixed4"]])
