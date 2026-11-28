# Width-48 TDS

The [manifest](../../tds_longer_context.yaml) tests four width-48 blocks
with a 1.536-second receptive field. The loader adds 1,024 past raw
samples to preserve the target and emission alignment. The original
implementation is `b345f9c`. The reference is the four-block, width-32
[sweep winner](../tds_context_depth/).

A verified training result has yet to be recorded here. Add a dated
record with the training commit, seed, split, accuracy, hardware, and
artifact location once the summary is available.
