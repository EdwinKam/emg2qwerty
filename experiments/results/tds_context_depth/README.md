# TDS context and depth sweep

**Completed November 26, 2026.** Reproduce with
[`tds_context_depth.yaml`](../../tds_context_depth.yaml). The run used
training commit `d4e5e0ce922476d248580c33954cb8db02e18a84`, seed 1501,
the `single_user` split, 40 epochs per case, and one Tesla T4.

| Case | Raw context | Validation CER | Test CER | Parameters | Median forward pass |
|---|---:|---:|---:|---:|---:|
| Four blocks, width 32 | 1,024 ms | **23.75%** | **25.07%** | 5,293,315 | 3.61 ms |
| Four blocks, width 16 | 512 ms | 43.27% | — | 5,256,451 | 3.34 ms |
| Two blocks, width 63 | 1,024 ms | 32.61% | — | 2,923,603 | 2.38 ms |
| Two blocks, width 31 | 512 ms | 51.13% | — | 2,886,739 | 2.15 ms |

Doubling context lowered validation CER by 18.52 points at two blocks and
19.52 points at four blocks. Increasing depth lowered it by 7.86–8.86
points at matched context. These observations come from one subject and
one seed. Timing covers one prepared 497-frame input. Only the validation
winner was evaluated on the test session.

The [Drive sweep folder](https://drive.google.com/drive/u/0/folders/18kfsMIYYFjkAOsMmGLukP8v64Mp3m4yH)
contains the raw report, manifest, logs, and checkpoints.
