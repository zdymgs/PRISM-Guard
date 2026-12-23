"""Splits in the configs and the command line."""
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf-8"))


def test_participants_do_not_overlap():
    halves = [set(h) for fold in config("cuhkx")["folds"].values() for h in fold]
    assert len(set.union(*halves)) == sum(map(len, halves)) == 15
    for name, unit in (("mmact", "subjects"), ("mmfit", "workouts")):
        c = config(name)
        assert not set(c[f"pool_{unit}"]) & set(c[f"test_{unit}"])


@pytest.mark.parametrize("name", ["cuhkx", "mmact", "mmfit"])
def test_command_line(name):
    run = subprocess.run([sys.executable, str(ROOT / f"scripts/{name}.py"), "--help"], capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    assert "teacher" in run.stdout
