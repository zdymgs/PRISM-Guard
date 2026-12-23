"""MM-Fit, official split with the validation workouts as the unlabeled pool.

  teacher   fuse the experts and correct the labels of the pool workouts
  student   train the student models and predict the test workouts (single window and decoded)
  evaluate  score pool labels and students, with intervals over participants
"""
import numpy as np

from _common import arguments, load, standard_comparisons, training_set
from prism._chains import mmfit as chain
from prism.core import set_aware
from prism.eval.metrics import metrics
from prism.eval.participants import ParticipantBootstrap, report

ARMS = ["label_only", "direct", "selected", "true_pool"]


def prepare(args, cfg):
    z = load(args.data / "inputs.npz")
    test, pool = (np.flatnonzero(np.isin(z["workout"], cfg[k])) for k in ("test_workouts", "pool_workouts"))
    labeled = np.setdiff1d(np.arange(len(z["workout"])), np.r_[test, pool])
    groups = lambda rows: chain.workouts(z["workout"], z["center_frame"], rows)
    return z, np.load(args.data / "labels.npy"), labeled, pool, test, groups


def teacher(args, cfg):
    _, labels, labeled, pool, _, groups = prepare(args, cfg)
    bank = load(args.data / "experts.npz")["bank"]
    weights = chain.fusion_weights(bank[labeled], labels[labeled])
    p = np.einsum("k,nkc->nc", weights, bank)
    out, beta, threshold = chain.teacher_labels(p, labels, groups(labeled), groups(pool), cfg)
    keep = np.isin(np.arange(len(labels)), pool)
    np.savez_compressed(args.out / "pool_labels.npz", prior_power=beta, **{k: np.where(keep, v, -1) for k, v in out.items()})
    print("selected weights", weights.tolist(), "prior power", beta, "gate", threshold)


def student(args, cfg):
    from prism.student import mmfit as model
    z, labels, labeled, pool, test, groups = prepare(args, cfg)
    pool_labels = load(args.out / "pool_labels.npz")
    inputs = model.prepare(z["pose"], z["pose_mask"], z["imu"], z["imu_mask"], labeled)
    states, prior = chain.device_decoder(labels, groups(labeled), cfg["transition_smoothing"])
    for seed in args.seeds:
        for arm in args.arms:
            rows, y = training_set(arm, labeled, pool, labels, pool_labels)
            p = np.zeros((len(labels), chain.CLASSES))
            p[test] = model.train(inputs, rows, y, test, seed, device=args.device)[1]
            decoded = set_aware.decode(p, groups(test), states, prior, float(pool_labels["prior_power"]))
            np.savez_compressed(args.out / f"student_{arm}_{seed}.npz", single=p[test], decoded=decoded[test])
            print(f"saved {arm}, seed {seed}", flush=True)


def evaluate(args, cfg):
    z, labels, _, pool, test, _ = prepare(args, cfg)
    pool_labels = load(args.out / "pool_labels.npz")
    for name in ("direct", "selected"):
        m = metrics(labels[pool], pool_labels[name][pool], chain.CLASSES)
        print(f"pool labels, {name:<10} accuracy {100 * m['accuracy']:.2f}  macro-F1 {100 * m['macro_f1_fixed11']:.2f}")
    methods = {}
    for arm in args.arms:
        runs = [load(args.out / f"student_{arm}_{seed}.npz") for seed in args.seeds]
        methods[f"{arm}, single clip"] = [r["single"].argmax(1) for r in runs]
        methods[f"{arm}, decoded"] = [r["decoded"] for r in runs]
    print("\nStudents on new participants")
    bootstrap = ParticipantBootstrap(labels[test], z["person"][test], chain.CLASSES, seed=cfg["bootstrap_seed"])
    report(bootstrap, methods, standard_comparisons(args.arms))


if __name__ == "__main__":
    steps = {"teacher": teacher, "student": student, "evaluate": evaluate}
    arguments_, config = arguments("mmfit", __doc__, list(steps), ARMS)
    steps[arguments_.step](arguments_, config)
