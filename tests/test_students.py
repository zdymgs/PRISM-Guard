"""The three student models train on synthetic inputs and return probabilities."""
import numpy as np
import pytest

pytest.importorskip("torch")

from prism.student import cuhkx, mmact, mmfit

ROWS, TEST = np.arange(24), np.arange(24, 32)


def check(p, classes):
    assert p.shape == (8, classes)
    assert np.allclose(p.sum(1), 1, atol=1e-5)


def test_cuhkx():
    rng = np.random.default_rng(0)
    video, motion = rng.normal(size=(32, 6, 768)), rng.normal(size=(32, 20)).astype(np.float32)
    check(cuhkx.train(video, motion, ROWS, ROWS % 40, TEST, 0, epochs=1, device="cpu")[1], 40)


def test_mmact():
    rng = np.random.default_rng(0)
    inputs = mmact.prepare(rng.normal(size=(32, 512)), rng.normal(size=(32, 2, 16, 17, 3)), np.ones((32, 2, 16, 17), bool),
                           rng.normal(size=(32, 2, 16, 4, 9)), np.ones((32, 2, 16, 4, 9), bool), ROWS)
    check(mmact.train(inputs, ROWS, ROWS % 37, TEST, 0, epochs=1, device="cpu")[1], 37)


def test_mmfit():
    rng = np.random.default_rng(0)
    inputs = mmfit.prepare(rng.normal(size=(32, 30, 17, 3)), np.ones((32, 30), bool), rng.normal(size=(32, 100, 24)),
                           np.ones((32, 4), bool), ROWS)
    check(mmfit.train(inputs, ROWS, ROWS % 11, TEST, 0, epochs=1, device="cpu")[1], 11)
