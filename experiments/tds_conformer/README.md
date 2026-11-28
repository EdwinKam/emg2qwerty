# TDS + chunked Conformer

This experiment preserves the baseline's log-spectrogram preprocessing,
384-feature-per-wrist MLPs, four width-32 TDS blocks, CTC loss, single-user
split and greedy decoding. It projects the 768 TDS features to 256 dimensions,
then applies two torchaudio Conformer blocks with four attention heads.
Sinusoidal positional encodings reset at each chunk. The original manifest
uses 128 frames; `experiment_256.yaml` uses 256 frames (approximately 2.05
seconds at 125 frames per second) and otherwise retains the 40-epoch setup.
The 256-frame manifest has its own experiment ID and output directory.

Attention and convolution are restricted to disjoint chunks in both training
and inference. This keeps attention bounded on long recordings, but prevents
Conformer layers from connecting frames across chunk boundaries; it is not
full-session self-attention or the published sEMG paper's exact architecture.
The TDS front end retains its ordinary receptive field. This is an offline
model: chunks can use future frames. TDS shortens inputs by 124 frames, and
CTC and attention use the resulting unpadded lengths.

Run the shared launcher with `experiments/tds_conformer/experiment.yaml` (128
frames) or `experiments/tds_conformer/experiment_256.yaml` (256 frames) and
`--plan` before using `--smoke`. A GPU smoke test must include a representative
full-session evaluation before a 40-epoch run; the shared smoke mode skips
full-session testing. Do not treat truncated sessions as comparable to the
baseline. Full-session TDS and spectrogram memory still grows with recording
length even though attention is chunked. See the [run record](../results/tds_conformer/)
for the saved archive and verification status. Save checkpoints before
releasing a Colab runtime.
