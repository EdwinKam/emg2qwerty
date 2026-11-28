# TDS baseline

Reproduce the reference with [`tds_baseline.yaml`](../../tds_baseline.yaml).
The encoder uses four width-32 TDS blocks. Each output covers 125
spectrogram frames, or 1.024 seconds of raw signal.

| Run | Validation CER | Test CER | Provenance |
|---|---:|---:|---|
| November 21 baseline | 23.90% | 25.18% | Implementation `78837e4`. Exact training checkout unverified. |
| November 25–26 sweep rerun | 23.75% | 25.07% | Training commit `d4e5e0ce922476d248580c33954cb8db02e18a84`. |

Both completed on the `single_user` split at seed 1501 for 40 epochs with
greedy CTC decoding. The original logs and checkpoint are in the workspace
archive `baslineResults_20261121-165141.zip`. The rerun’s artifacts and all
four cases are listed in the [sweep record](../tds_context_depth/).
