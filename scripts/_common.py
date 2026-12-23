"""Command line shared by the three dataset scripts."""
import argparse
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def arguments(dataset, description, steps, arms):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=steps)
    parser.add_argument("--data", type=Path, required=True, help="folder with the prepared inputs, see docs/DATA.md")
    parser.add_argument("--out", type=Path, required=True, help="folder for pool labels and predictions")
    parser.add_argument("--config", type=Path, default=ROOT / f"configs/{dataset}.yaml")
    parser.add_argument("--arms", nargs="+", choices=arms, default=arms, help="student models to train or score")
    parser.add_argument("--seeds", nargs="+", type=int, help="training seeds, default from the config")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.seeds = args.seeds or cfg["seeds"]
    args.out.mkdir(parents=True, exist_ok=True)
    return args, cfg


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def training_set(arm, labeled, pool, labels, pool_labels):
    """Rows and labels of one student model. Only ``true_pool`` reads true labels of the pool."""
    if arm == "label_only":
        return labeled, labels[labeled]
    y_pool = labels[pool] if arm == "true_pool" else pool_labels[arm][pool]
    return np.r_[labeled, pool], np.r_[labels[labeled], y_pool]


def standard_comparisons(arms):
    pairs = [(f"{a}, decoded", f"{a}, single clip") for a in arms]
    for a, b in (("selected", "label_only"), ("selected", "direct"), ("selected", "direct_sequence"), ("true_pool", "selected")):
        if a in arms and b in arms:
            pairs += [(f"{a}, {kind}", f"{b}, {kind}") for kind in ("single clip", "decoded")]
    if {"selected", "label_only"} <= set(arms):
        pairs.append(("selected, decoded", "label_only, single clip"))
    return pairs
