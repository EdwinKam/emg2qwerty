# Compact CNN + bidirectional GRU

The [reproduction manifest](../../cnn_bigru.yaml) uses a width-five
convolution with 128 channels and two bidirectional GRU layers with 128
hidden units per direction. The wrist feature size is 128 per wrist.

| Status | Validation CER | Held-out test CER |
|---|---:|---:|
| Completed November 24, 2026 | 71.29% | 76.72% |

The archived configuration records the `single_user` split, seed 1501,
40 epochs, batch size 32, GRU dropout 0.1, and greedy CTC decoding. The
corresponding model implementation is `03f6bc7`. The exact training
checkout is unverified. Logs, resolved configs, and checkpoints are in
`old/CNN1-biGRU_20261124-184038.zip` beside the repository.

This compact configuration had higher CER than the TDS baseline and the
TDS + BiGRU run on the same held-out session.
