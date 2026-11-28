# Leping’s sEMG experiments

Use the `leping` branch for these experiments. Pick a YAML in
[`experiments/`](experiments/) and run it with the same
[Colab notebook](Colab_setup.ipynb) or [command-line launcher](scripts/run_experiment.py).

## What to run

| Goal | Select this YAML | Recorded result |
|---|---|---|
| Verify setup or reproduce the reference | [TDS baseline](experiments/tds_baseline.yaml) | Four width-32 TDS blocks, 1.024 s. **25.07% test CER** in the sweep rerun. |
| Try the best recorded offline model | [TDS + BiGRU](experiments/tds_bigru_offline.yaml) | **22.50% test CER** on the same held-out session. The backward GRU uses future frames. |
| Repeat the compact recurrent run | [CNN + BiGRU](experiments/cnn_bigru.yaml) | **76.72% test CER**. |
| Compare context length and depth | [Four-case TDS sweep](experiments/tds_context_depth.yaml) | The width-32, four-block baseline won on validation. |
| Test longer TDS context | [Width-48 TDS](experiments/tds_longer_context.yaml) | 1.536 s. A verified result has yet to be recorded here. |
| Test chunked attention | [128-frame Conformer](experiments/tds_conformer/experiment.yaml) or [256-frame Conformer](experiments/tds_conformer/experiment_256.yaml) | The Drive archive is listed in the run record. Its scores and variant have yet to be verified. |

CER is character error rate. These results use one subject. The
[run records](experiments/results/) retain the settings, metrics, training
commit when verified, limitations, and artifact location.

## Data and environment

The checked-in [single-user split](config/user/single_user.yaml) lists the
exact 18 HDF5 sessions for subject 89335547. There are 16 train sessions, one
validation session, and one held-out test session. Obtain the recordings
either way:

- Use the shared `89335547.zip` in `My Drive/ECE247A_final_project`.
  For command-line runs, extract the HDF5 files into one directory.
- Obtain the same recordings from [Meta’s emg2qwerty release](https://github.com/facebookresearch/emg2qwerty#data).
  Keep the 18 filenames in the split. For Colab, ZIP those HDF5 files and
  point `DRIVE_ZIP` to the archive in Drive.

Each new run saves the session filenames and SHA-256 hashes in
`manifest.json`. Compare them with the recorded run to verify the input
files. Colab installs the project’s [requirements](requirements.txt) in a
Python 3.10 environment. For a separate GPU machine, see the
[environment setup](README.md#setup).

The reference protocol uses seed 1501, 40 epochs, batch size 32, Adam with
10 warm-up epochs and cosine decay, and greedy CTC decoding. The launcher
compares cases by validation CER and evaluates the validation winner on the
full held-out session. Individual manifests record departures from this
protocol.

## Run in Colab

1. Import [`Colab_setup.ipynb`](Colab_setup.ipynb) from the `leping` branch
   and select a hosted GPU. Put the dataset ZIP in Drive and mount Drive
   when prompted.
2. The notebook defaults to fetching `refs/heads/leping` from Edwin’s GitHub
   repository. Leave `PROJECT_BUNDLE = None`. Set `EXPERIMENT` to a YAML
   path from the table. The TDS baseline is the default.
3. Run the settings and launch cells. Set `SMOKE_TEST = True` first if you
   want to verify setup with two training batches and one validation batch
   per case. Smoke mode skips held-out testing. Set it back to `False` for
   a full run.
4. Open the run’s `summary.md` in Drive under
   `ECE247A_final_project/experiments/manifest-runs/`. The runner prints the
   exact report path. Each default folder names the experiment ID, seed,
   and commit. A successful full run flushes Drive and releases the GPU.
   Release an idle runtime after a failed or interrupted run.

To repeat a recorded run, set `PROJECT_REF` to its full training SHA and
use the YAML path from that revision. The notebook also prints the SHA it
actually checked out. To resume, use the same code, configuration, data,
package versions, and output directory. Use `RUN_OUTPUT` to specify an
exact directory. For an older bundle-backed run, use its original
notebook, bundle and output path. The current notebook retains the
optional bundle setting for compatible snapshots.

## Run from a terminal

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --branch leping https://github.com/EdwinKam/emg2qwerty.git
cd emg2qwerty
python scripts/run_experiment.py \
  --experiment experiments/tds_baseline.yaml \
  --data /path/to/hdf5-sessions \
  --output-root /path/to/results
```

Use `--plan` to print exact launch commands, `--check-data` to verify
filenames, or `--smoke` for a short training check. Repeating the same
commit and seed at the same output root reuses progress. Give a deliberate
rerun with identical settings its own `--output` directory. Use only one
process per output directory.

## Add an experiment or record a result

- Use a YAML file for a new configuration of an existing model. Keep code
  for a new architecture with its related manifests, as in
  [`experiments/tds_conformer/`](experiments/tds_conformer/). The launcher
  dispatches through Hydra. A new manifest needs no central registry edit.
- Shared Python implementations live in `emg2qwerty/`. The shared
  `config/model/` files select those implementations and their settings.
  Root `models/` holds the original pretrained weights and decoder
  assets. The Conformer’s local `model/` directory is a Hydra config group,
  and its `model.py` implements the architecture.
- Keep concise run records in `experiments/results/<experiment>/`. Record
  the exact commit or the provenance limitation, manifest, split, seed,
  metrics, status, hardware, and artifact location. Keep full logs,
  checkpoints, and recordings on Drive or in the original archives.
- Open personal integration PRs into `leping`. Keep separate experiment
  changes in their own files and test shared changes against the reference
  manifests. The [agent guide](AGENTS.md) describes how to handle overlap.

The [earlier TDS write-up](docs/tds-context-sweep.md) preserves the original
comparison and its historical launch instructions.
