# PRISM-Guard

Core code for **Offline Label Correction and On-Device Decoding with Cross-Clip Relations for Compact Multimodal Activity Recognition**.

One clip often does not contain enough evidence to recognize an activity. PRISM-Guard uses the relations between clips. Offline, a teacher corrects the labels of an unlabeled pool with two of them: repeats of the same routine and the order of activities in a session. A compact student model, PRISM-Guard-D, learns from the corrected labels and recognizes each clip from its own sensor data. When a session ends, the device decodes the student outputs of that session once more with the order of activities.

![PRISM-Guard workflow](docs/workflow.svg)

## What is in this repository

| Folder | Contents |
|---|---|
| `prism/_chains/` | Teacher label correction for CUHK-X, MMAct and MM-Fit |
| `prism/core/` | Alignment of repeated sessions, gates and session decoders |
| `prism/student/` | The three student models and their training |
| `prism/device.py` | On-device session decoding with the hard or the soft no-repeat rule |
| `prism/edits.py` | Simulated deviations from the routine |
| `prism/eval/` | Accuracy, macro-F1 and the paired bootstrap over participants |
| `scripts/`, `configs/` | One script and one configuration per dataset |
| `competition/` | Inference code of our CUHK-X Challenge entry, an earlier version of the method |

The code starts from expert probabilities and prepared sensor features. Training of the individual experts, feature extraction from raw recordings and the Android application are not part of this release. [docs/DATA.md](docs/DATA.md) describes the inputs.

## Installation

Python 3.12 is required.

```bash
python -m pip install -e ".[student,test]"
python -m pytest
```

The tests use synthetic data and run on a CPU.

## Usage

Request [CUHK-X](https://openaiotlab.github.io/CUHK-X/), [MMAct](https://mmact19.github.io/2019/) and [MM-Fit](https://mmfit.github.io/) from their providers and prepare the inputs as described in [docs/DATA.md](docs/DATA.md). Then run the three steps:

```bash
python scripts/cuhkx.py teacher  --data ../data/cuhkx --out ../output/cuhkx
python scripts/cuhkx.py student  --data ../data/cuhkx --out ../output/cuhkx
python scripts/cuhkx.py evaluate --data ../data/cuhkx --out ../output/cuhkx
```

1. `teacher` learns the correction steps on labeled clips and labels the pool.
2. `student` trains the student models and predicts the clips of new participants, on single clips and after session decoding.
3. `evaluate` scores the pool labels and the student models.

`scripts/mmact.py` and `scripts/mmfit.py` work in the same way. Use `--arms` and `--seeds` to train a part of the models, for example `--arms label_only selected --seeds 20261219`. The names of the models are:

| Name | Pool labels used for training |
|---|---|
| `label_only` | none |
| `direct` | experts, each clip on its own |
| `direct_sequence` | corrected by session decoding |
| `full_chain` | corrected by the peers and session decoding |
| `selected` | PRISM-Guard, this is PRISM-Guard-D |
| `true_pool` | true labels, for reference |

| Paper | Command |
|---|---|
| Label quality, recognition of new participants and paired differences | `evaluate` |
| Simulated deviations, student model | `python scripts/cuhkx.py edits` |

## Results

Accuracy on new participants (%), mean over three seeds:

| Student model | CUHK-X | MMAct | MM-Fit |
|---|---:|---:|---:|
| Label-only, single clip | 75.67 | 76.19 | 94.40 |
| PRISM-Guard-D, single clip | 76.41 | 78.70 | 95.19 |
| PRISM-Guard-D, decoded | **80.50** | **99.82** | **96.18** |

[RESULTS.md](RESULTS.md) lists the pool label quality and all student models.

## CUHK-X Challenge

An earlier version of PRISM-Guard ranked 11th of 326 teams on the private leaderboard of the small-model track, received the Finalist Award and passed the organizers' verification. Team: 砸锅卖铁去比赛. See [competition/](competition/README.md) for the inference code and the released weights.

## Citation

```bibtex
@misc{prismguard,
  author = {Chenyu Ning and Xi Xiong and Chengzong Peng and Haiquan Song},
  title  = {Offline Label Correction and On-Device Decoding with Cross-Clip Relations for Compact Multimodal Activity Recognition},
  year   = {2026},
  url    = {https://github.com/zdymgs/PRISM-Guard}
}
```

## License

Our code is released under the [MIT License](LICENSE). Datasets, pretrained models and libraries keep their own terms, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

We thank the AIoT Lab at The Chinese University of Hong Kong for CUHK-X and the challenge, and the authors of MMAct, MM-Fit and the open-source backbones.
