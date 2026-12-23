# Results

All values are percentages. Macro-F1 is computed over the fixed class set.

## Pool labels

| Dataset | Labels | Accuracy | Macro-F1 |
|---|---|---:|---:|
| CUHK-X | DIRECT | 80.73 | 74.97 |
| | Online filtering | 82.47 | 77.44 |
| | Learned peers | 81.82 | 75.57 |
| | Constrained decoding | 84.41 | 79.62 |
| | PRISM-Guard | 84.78 | 79.95 |
| | Full chain | 85.14 | 80.18 |
| MMAct | DIRECT | 88.07 | 86.81 |
| | Naive Viterbi | 99.81 | 99.85 |
| | PRISM-Guard | 99.81 | 99.85 |
| MM-Fit | DIRECT | 97.57 | 96.68 |
| | PRISM-Guard | 98.36 | 97.74 |

## Student models on new participants

Means over three training seeds.

| Dataset | Student model | Single clip, accuracy | Single clip, macro-F1 | Decoded, accuracy | Decoded, macro-F1 |
|---|---|---:|---:|---:|---:|
| CUHK-X | Label-only | 75.67 | 69.36 | 79.57 | 73.30 |
| | DIRECT | 76.36 | 69.69 | 80.05 | 73.86 |
| | Constrained decoding | 76.36 | 69.77 | 80.28 | 74.12 |
| | PRISM-Guard-D | 76.41 | 69.73 | 80.50 | 74.20 |
| | Full chain | 76.56 | 69.92 | 80.46 | 74.27 |
| | True pool labels | 77.61 | 71.65 | 81.48 | 76.04 |
| MMAct | Label-only | 76.19 | 77.66 | 99.82 | 99.85 |
| | DIRECT | 79.63 | 80.94 | 99.82 | 99.85 |
| | PRISM-Guard-D | 78.70 | 80.34 | 99.82 | 99.85 |
| | True pool labels | 78.58 | 80.20 | 99.82 | 99.85 |
| MM-Fit | Label-only | 94.40 | 83.60 | 95.64 | 87.41 |
| | DIRECT | 94.67 | 85.63 | 95.85 | 88.84 |
| | PRISM-Guard-D | 95.19 | 86.59 | 96.18 | 89.86 |
| | True pool labels | 95.56 | 87.78 | 96.66 | 91.41 |

## Simulated deviations on CUHK-X

Accuracy gain of session decoding for PRISM-Guard-D in percentage points.

| Edit | 10% | 30% | 50% |
|---|---:|---:|---:|
| Delete | 3.55 | 2.33 | 1.10 |
| Insert | 3.48 | 2.26 | 1.56 |
| Swap | 3.49 | 2.27 | 1.30 |
| Replace | 3.32 | 1.75 | 0.95 |
| Repeat | 2.07 | -2.47 | -6.69 |
| Repeat, soft constraint | 2.80 | 1.21 | 0.17 |
