"""CUHK-X: pool labels, student models and evaluation on new participants.

  teacher   correct the expert labels of every pool, using labeled clips only
  student   train the student models and predict the test clips (single clip and decoded)
  evaluate  score pool labels and students, with intervals over participants
  edits     score session decoding on simulated deviations from the routine
"""
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from _common import arguments, load, standard_comparisons, training_set
from prism import device
from prism._chains import cuhkx as chain
from prism.core.sequence import RecordingMetadata, build_sessions, fit_transition_model
from prism.edits import KINDS, edit_sessions
from prism.eval.participants import ParticipantBootstrap, report

ARMS = ["label_only", "direct", "direct_sequence", "selected", "full_chain", "true_pool"]
PATHS = ["direct", "online_filter", "group", "direct_sequence", "selected", "full_chain"]


@dataclass
class Clips:
    ids: np.ndarray
    users: np.ndarray
    dates: np.ndarray
    starts: np.ndarray
    fold: np.ndarray
    half: np.ndarray

    def metadata(self, rows):
        return RecordingMetadata(self.ids[rows], self.users[rows], self.dates[rows], self.starts[rows])

    def split(self, fold, pool_half):
        inside = self.fold == fold
        return (np.flatnonzero(~inside), np.flatnonzero(inside & (self.half == pool_half)),
                np.flatnonzero(inside & (self.half != pool_half)))

    def sessions(self, rows, cfg):
        return [rows[s] for s in build_sessions(np.arange(len(rows)), self.metadata(rows), cfg["session_gap_seconds"], "known_user")]


def load_clips(folder, cfg):
    z = load(folder / "inputs.npz")
    place = {user: (f, h) for f, halves in cfg["folds"].items() for h, users in enumerate(halves) for user in users}
    fold, half = np.array([place[u] for u in z["user"]]).T
    return Clips(z["sample_id"], z["user"], z["date"], z["start_seconds"], fold, half), z


def transitions(clips, labels, labeled, cfg):
    sessions = build_sessions(np.arange(len(labeled)), clips.metadata(labeled), cfg["session_gap_seconds"], "anonymous_date")
    return fit_transition_model(labels[labeled], sessions, chain.CLASSES, cfg["trigram_backoff"], cfg["transition_smoothing"])


def teacher(args, cfg):
    clips, _ = load_clips(args.data, cfg)
    labels = np.load(args.data / "labels.npy")
    row = {s: i for i, s in enumerate(clips.ids)}
    out = {name: np.full(len(clips.ids), -1) for name in PATHS}
    for fold in cfg["folds"]:
        experts = load(args.data / f"experts_fold{fold}.npz")
        rows = np.array([row[s] for s in experts["sample_id"]])
        known = clips.fold[rows] != fold
        with threadpool_limits(2):
            fitted = chain.fit(experts["bank"][known], labels[rows[known]], experts["inner_fold"][known],
                               clips.metadata(rows[known]), cfg)
            for half in (0, 1):  # each half is labeled on its own, without the other participants
                pool = ~known & (clips.half[rows] == half)
                for name, value in chain.apply(fitted, experts["bank"][pool], clips.metadata(rows[pool])).items():
                    if name in out:
                        out[name][rows[pool]] = value
        print(f"fold {fold}: selected path {fitted.path}")
    np.savez_compressed(args.out / "pool_labels.npz", **out)


def student(args, cfg):
    from prism.student.cuhkx import train
    clips, z = load_clips(args.data, cfg)
    labels, pool_labels = np.load(args.data / "labels.npy"), load(args.out / "pool_labels.npz")
    for seed in args.seeds:
        for arm in args.arms:
            single, decoded = np.zeros((2, len(clips.ids), chain.CLASSES))
            for fold in cfg["folds"]:
                for half in (0, 1):
                    labeled, pool, test = clips.split(fold, half)
                    rows, y = training_set(arm, labeled, pool, labels, pool_labels)
                    single[test] = train(z["video"], z["motion"], rows, y, test, seed, device=args.device)[1]
                    decoded[test] = device.decode_sessions(
                        single, clips.sessions(test, cfg), transitions(clips, labels, labeled, cfg), cfg)[test]
            np.savez_compressed(args.out / f"student_{arm}_{seed}.npz", single=single, decoded=decoded)
            print(f"saved {arm}, seed {seed}", flush=True)


def evaluate(args, cfg):
    clips, _ = load_clips(args.data, cfg)
    labels, pool_labels = np.load(args.data / "labels.npy"), load(args.out / "pool_labels.npz")
    bootstrap = ParticipantBootstrap(labels, clips.users, chain.CLASSES, seed=cfg["bootstrap_seed"])
    print("Pool labels")
    report(bootstrap, {name: [pool_labels[name]] for name in PATHS}, [("selected", "direct"), ("selected", "direct_sequence")])
    methods = {}
    for arm in args.arms:
        runs = [load(args.out / f"student_{arm}_{seed}.npz") for seed in args.seeds]
        methods[f"{arm}, single clip"] = [r["single"].argmax(1) for r in runs]
        methods[f"{arm}, decoded"] = [r["decoded"].argmax(1) for r in runs]
    print("\nStudents on new participants")
    report(bootstrap, methods, standard_comparisons(args.arms))


def edits(args, cfg):
    """Accuracy gain of session decoding for PRISM-Guard-D, mean over three draws and all seeds."""
    clips, _ = load_clips(args.data, cfg)
    labels = np.load(args.data / "labels.npy")
    sessions = clips.sessions(np.arange(len(clips.ids)), cfg)
    prior = {f: transitions(clips, labels, np.flatnonzero(clips.fold != f), cfg) for f in cfg["folds"]}
    probability = [load(args.out / f"student_selected_{seed}.npz")["single"] for seed in args.seeds]
    rules = {"no repeats": np.inf, "soft": 2.0}
    print(f"{'edit':<14}{'rate':>6}" + "".join(f"{name:>14}" for name in rules))
    for kind in KINDS:
        for rate in (0.1, 0.3, 0.5):
            gain = {name: [] for name in rules}
            for draw in range(3):
                edited = edit_sessions(kind, sessions, labels, clips.users, rate, draw)
                y = labels[np.concatenate(edited)]
                for p in probability:
                    before = p[np.concatenate(edited)].argmax(1)
                    for name, penalty in rules.items():
                        rule = {**cfg, "repeat_penalty": penalty}
                        after = np.concatenate([
                            device.decode_session(p[s], prior[clips.fold[s[0]]], rule).argmax(1) for s in edited])
                        gain[name].append(100 * ((after == y).mean() - (before == y).mean()))
            print(f"{kind:<14}{rate:>6.0%}" + "".join(f"{np.mean(g):>+14.2f}" for g in gain.values()), flush=True)


if __name__ == "__main__":
    steps = {"teacher": teacher, "student": student, "evaluate": evaluate, "edits": edits}
    arguments_, config = arguments("cuhkx", __doc__, list(steps), ARMS)
    steps[arguments_.step](arguments_, config)
