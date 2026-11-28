# TDS + Conformer

| Manifest | Configuration | Implementation |
|---|---|---|
| [`experiment.yaml`](../../tds_conformer/experiment.yaml) | 128-frame chunks | `6aef5b2` |
| [`experiment_256.yaml`](../../tds_conformer/experiment_256.yaml) | 256-frame chunks | `79432b1` |

Both variants use the same [model code](../../tds_conformer/model.py)
and the `single_user` split. The architecture uses future frames within
a chunk and measures offline accuracy.

The file `tds-conformer-40-epoch-results.zip` is in the Drive project
folder `ECE247A_final_project`. The archive remains in Drive. Its
configuration, exact training commit, completion status, and metrics
have yet to be verified from its contents. Add a dated record once the
summary and resolved configuration are available.
