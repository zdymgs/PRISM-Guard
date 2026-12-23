"""MMAct, official cross-subject split.

  teacher   fuse the experts and correct the labels of the pool subjects
  student   train the student models and predict the test subjects (single clip and decoded)
  evaluate  score pool labels and students, with intervals over subjects
"""
import numpy as np

from _common import arguments, load, standard_comparisons, training_set
from prism._chains import mmact as chain
from prism.core import first_order
from prism.eval.metrics import metrics
from prism.eval.participants import ParticipantBootstrap, report

ARMS = ["label_only", "direct", "selected", "true_pool"]


def prepare(args, cfg):
    z = load(args.data / "inputs.npz")
    subject = z["subject"]
    test, pool = (np.flatnonzero(np.isin(subject, cfg[k])) for k in ("test_subjects", "pool_subjects"))
    labeled = np.setdiff1d(np.arange(len(subject)), np.r_[test, pool])
    groups = lambda rows: chain.sessions(subject, z["scene"], z["session"], z["start_ms"], rows)
    return z, np.load(args.data / "labels.npy"), labeled, pool, test, groups


def teacher(args, cfg):
    z, labels, labeled, pool, _, groups = prepare(args, cfg)
    experts = load(args.data / "experts.npz")
    p = chain.fuse(experts["bank"], experts["available"], labels, labeled, pool, experts["inner_fold"][labeled])
    out, beta = chain.teacher_labels(p, labels, groups(labeled), groups(pool), cfg)
    keep = np.isin(np.arange(len(labels)), pool)
    np.savez_compressed(args.out / "pool_labels.npz", prior_power=beta, **{k: np.where(keep, v, -1) for k, v in out.items()})
    print("selected prior power", beta)


def student(args, cfg):
    from prism.student import mmact as model
    z, labels, labeled, pool, test, groups = prepare(args, cfg)
    pool_labels = load(args.out / "pool_labels.npz")
    inputs = model.prepare(z["video"], z["pose"], z["pose_mask"], z["imu"], z["imu_mask"], labeled)
    transition, start, prior = chain.device_decoder(labels, groups(labeled), cfg["transition_smoothing"])
    for seed in args.seeds:
        for arm in args.arms:
            rows, y = training_set(arm, labeled, pool, labels, pool_labels)
            order = np.argsort(rows)
            rows, y = rows[order], y[order]
            p = np.zeros((len(labels), chain.CLASSES))
            p[test] = model.train(inputs, rows, y, test, seed, device=args.device)[1]
            decoded = first_order.decode(p, groups(test).values(), transition, start, prior, float(pool_labels["prior_power"]))
            np.savez_compressed(args.out / f"student_{arm}_{seed}.npz", single=p[test], decoded=decoded[test])
            print(f"saved {arm}, seed {seed}", flush=True)


def evaluate(args, cfg):
    z, labels, _, pool, test, _ = prepare(args, cfg)
    pool_labels = load(args.out / "pool_labels.npz")
    for name in ("direct", "viterbi", "selected"):
        m = metrics(labels[pool], pool_labels[name][pool], chain.CLASSES)
        print(f"pool labels, {name:<10} accuracy {100 * m['accuracy']:.2f}  macro-F1 {100 * m['macro_f1_fixed37']:.2f}")
    methods = {}
    for arm in args.arms:
        runs = [load(args.out / f"student_{arm}_{seed}.npz") for seed in args.seeds]
        methods[f"{arm}, single clip"] = [r["single"].argmax(1) for r in runs]
        methods[f"{arm}, decoded"] = [r["decoded"] for r in runs]
    print("\nStudents on new participants")
    bootstrap = ParticipantBootstrap(labels[test], z["subject"][test], chain.CLASSES, seed=cfg["bootstrap_seed"])
    report(bootstrap, methods, standard_comparisons(args.arms))


if __name__ == "__main__":
    steps = {"teacher": teacher, "student": student, "evaluate": evaluate}
    arguments_, config = arguments("mmact", __doc__, list(steps), ARMS)
    steps[arguments_.step](arguments_, config)
