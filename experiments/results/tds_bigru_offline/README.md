# TDS + bidirectional GRU

The [reproduction manifest](../../tds_bigru_offline.yaml) uses four width-32
TDS blocks followed by two bidirectional GRU layers, 128 units per direction,
and dropout 0.1. The backward GRU uses future frames, so this measures offline
accuracy. The convolutional frontend sees 1.024 seconds.

| Status | Validation CER | Held-out test CER |
|---|---:|---:|
| Completed November 24, 2026 | 21.93% | **22.50%** |

The resolved archive config records the `single_user` split, seed 1501,
40 epochs, batch size 32, and greedy CTC decoding. Implementation commit
`9687b95` identifies the corresponding code. The exact Colab training
checkout is unverified. Logs, resolved configs, and checkpoints are in
`old/TDS-biGRU_20261124-214853.zip` beside the repository.
