# Independent Cube Domain Expansion experiments

The two Waypoint baselines remain in their separate completed archives. This
study trains one shared expanded policy independently for each of the three
remaining target tasks, in two data-access conditions.

| Released target | Original training demonstrations | Matched updates | Batch | Seed |
|---|---:|---:|---:|---:|
| Keepout | 3,034 | 4,500 | 8 | 43 |
| T-shape | 7,244 | 24,000 | 8 | 43 |
| PushBox | 1,822 | 24,000 | 8 | 43 |

All six runs initialize the same released 16-dimensional Base policy. Each
uses the same dormant W direction, centered projection, +20 displacement,
mapping freeze, shared synthesis, recurrent RGB encoder, and target
BicycleGAN objective as the Waypoint experiment. The target objective uses
the common released skill recipe (the published Waypoint coefficient
configuration). The full variant performs the original Base task loss and
alignment on a separate batch of Base replay. The source-data-free variant
computes the identical target objective and action-space alignment only on
the current target batch's unmarked RGB histories with shared projected
latent samples. For the two object skills the native unmarked and skill
images are identical and contain the object itself.

The frozen target inputs on WD are the released recipes and model weights.
The recipes preserve original selected scenes and recorded actions. For the
three target tasks, the original historical *full RGB files* are not all
available, so the native renderer reconstructs their observation histories
and verifies every original action sequence and split membership. Receipts
record the exact rendered shard hashes and the historical fingerprint match
counts. Historical fingerprints cover the entire action sequence and the
first marked and unmarked RGB frame. Both variants per skill use the exact
same reconstructed target bytes. The full variant additionally restores the
exact 2,000 rendered Base HDF5 shards from the completed Waypoint full
baseline's lossless archive, using its original frozen receipt.

## Reproduction

Use Linux NVIDIA EGL and the dependencies in the repository README. Each
task has a separate configuration under `baselines/domain_expansion`.

```bash
TASK=keepout
CFG=baselines/domain_expansion/cube_$TASK.json
BASE=/path/to/base.pt
TARGET=/path/to/reconstructed/$TASK
RECIPE=/path/to/$TASK-replay.tar.gz
REFERENCE=/path/to/$TASK.pt
OUT=/path/to/independent-study/$TASK

python -m rgb_cube.data --task "$TASK" --recipe "$RECIPE" --out "$TARGET" --workers 6
python -m baselines.domain_expansion.verify_remaining target \
  --config "$CFG" --base "$BASE" --released-skill "$REFERENCE" \
  --target "$TARGET" --target-recipe "$RECIPE" --out "$OUT/source_data_free/input_receipt.json"
python -m baselines.domain_expansion.train --source-data-free \
  --config "$CFG" --base "$BASE" --receipt "$OUT/source_data_free/input_receipt.json" \
  --out "$OUT/source_data_free/primary"

# Restore the archived exact Base replay using the included decoder first.
python -m baselines.domain_expansion.verify_remaining source \
  --config "$CFG" --source /path/to/restored/base_data \
  --source-recipe /path/to/base-replay.tar.gz --prior-receipt /path/to/original/input_receipt.json \
  --out "$OUT/source_receipt.json"
python -m baselines.domain_expansion.verify_remaining combine --config "$CFG" \
  --target-receipt "$OUT/source_data_free/input_receipt.json" --source-receipt "$OUT/source_receipt.json" \
  --target "$TARGET" --out "$OUT/full/input_receipt.json"
python -m baselines.domain_expansion.train --config "$CFG" --base "$BASE" \
  --receipt "$OUT/full/input_receipt.json" --out "$OUT/full/primary"
```

The automated runner performs the source-data-free verification and training
inside an isolated filesystem containing only the current target corpus,
released weights, code and necessary libraries. It runs a 40-update smoke
test, then the complete training budget and the unchanged public 256-case
benchmark. Each variant's Base and skill evaluations load the same final
checkpoint. Reference Base and released adapter scores are evaluated on
the respective GPU and frozen cases. Training jobs share the GPUs, so
measured training times reflect contention.

The archive monitor incrementally saves policy milestones, periodic complete
optimizer snapshots, receipts, training logs, evaluated records and
checkpoint provenance to WD. The target reconstruction recipes and their
verified rendered manifests are retained for regeneration on GPU storage.

The full variants reuse the frozen teacher’s causal visual features after the first occurrence of each verified Base replay episode. The source-data-free variants perform both visual passes on current target histories and have no access to the Base replay or its cache. The full alignment still evaluates the frozen generator on the current projected latent. Cache use is recorded in the training provenance and timings.
