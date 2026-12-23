# Input files

Request the datasets from their providers. Keep the files below outside the repository. Each dataset has its own folder and all arrays of a dataset use the same clip order.

`labels.npy` holds one integer label per clip. The scripts use the labels of the pool only for the `true_pool` student model and for scoring, and the labels of the test clips only for scoring.

`inner_fold` numbers three folds of the labeled participants. The expert probabilities of a labeled clip must come from experts trained without its fold. The experts for the pool and the test clips are trained on all labeled clips.

## CUHK-X

`inputs.npz`

| Array | Shape | Content |
|---|---|---|
| `sample_id`, `user`, `date` | `[N]` | clip name, participant such as `user4`, recording date |
| `start_seconds` | `[N]` | start time within the day, `nan` if unknown |
| `video` | `[N, 6, 768]` | features of a frozen VideoMAE V2-Base encoder on IR video: two temporal windows, each with a scene, person and workspace crop |
| `motion` | `[N, D]` | statistics of the skeleton and the IMU signals over the clip, `D` = 1,196 in the paper |

`experts_fold0.npz` to `experts_fold2.npz`, one file per outer fold

| Array | Shape | Content |
|---|---|---|
| `sample_id` | `[N]` | clip names |
| `bank` | `[N, K, 40]` | probabilities of `K` experts, 23 in the paper |
| `inner_fold` | `[N]` | 0, 1 or 2 for labeled clips, -1 for the outer fold |

## MMAct

One clip is one annotated interval.

`inputs.npz`

| Array | Shape | Content |
|---|---|---|
| `subject`, `scene`, `session`, `start_ms` | `[N]` | integers from the annotation files |
| `video` | `[N, 512]` | feature of a frozen MC3-18 encoder |
| `pose`, `pose_mask` | `[N, 2, 16, 17, 3]`, `[N, 2, 16, 17]` | 2D joints in two windows of 16 frames, the third value is not used |
| `imu`, `imu_mask` | `[N, 2, 16, 4, 9]` | phone and watch signals on the same time grid |

`experts.npz`: `bank` `[N, K, 37]` with 13 experts in the paper, `available` `[N, K]` marks experts with valid input, `inner_fold` `[N]`.

## MM-Fit

One clip is one 5 s window with a stride of 1 s.

`inputs.npz`

| Array | Shape | Content |
|---|---|---|
| `workout`, `person`, `center_frame` | `[N]` | workout such as `w14`, participant, center of the window |
| `pose`, `pose_mask` | `[N, 30, 17, 3]`, `[N, 30]` | centered and scaled 3D pose |
| `imu`, `imu_mask` | `[N, 100, 24]`, `[N, 4]` | accelerometer and gyroscope of four devices |

`experts.npz`: `bank` `[N, K, 11]` with 6 experts in the paper. Classes 0 to 9 are the exercises and class 10 is no exercise.

## Output

`teacher` writes `pool_labels.npz` with one label vector per method and -1 outside the pool. `student` writes `student_<model>_<seed>.npz` with the single-clip probabilities and the decoded output.
