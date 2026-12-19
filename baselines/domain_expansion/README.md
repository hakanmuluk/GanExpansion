# Domain Expansion baselines for RGB Cube and TwoRoom

These experiments compare independent extensions of the released Base policy
to each of the six skills. Each expansion has one shared RGB policy with a
Base subspace and one new skill subspace. Full and source-data-free training
start from the same frozen Base, use the same target corpus and number of
updates as the released adapter, and evaluate exactly the same held-out
scenes and latent draws as the Base + adapter comparator.

## Method

We adapt [Domain Expansion of Image Generators (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/papers/Nitzan_Domain_Expansion_of_Image_Generators_CVPR_2023_paper.pdf)
to the released RGB BicycleGAN action generator. Concatenate its style affine
weights and use the right singular vector with the smallest singular value,
$v$, as the dormant direction. The frozen mapping network maps $z\in\mathbb R^{16}$
to $w\in\mathbb R^{128}$. With the estimated pretrained style mean $\mu$,

$$P_{\rm base}(w) = w - ((w-\mu)^\top v)v,\qquad P_{\rm skill}(w) = P_{\rm base}(w)+20v.$$

The RGB CNN and recurrent encoder, shared synthesis network, action chunk
shape and execution horizon follow the released Base. The trainable encoder
and critics use the same masked BicycleGAN reconstruction, KL, adversarial
and latent-cycle terms, with the latent-cycle term applied in the projected style
space. The mapping stays frozen and the shared visual encoder and synthesis
network are trained. Each target uses the published common skill recipe.

Let $\mathcal L_T$ and $\mathcal L_S$ be the target and source BicycleGAN
objectives, and let $\mathcal L_A$ be masked MSE between the frozen Base and
current policy predictions on common Base-subspace latent draws.

- **Full Domain Expansion** uses $\mathcal L_T+\mathcal L_S+10\mathcal L_A$
  with a separate Base replay batch and source critic.
- **Source-data-free Domain Expansion** uses $\mathcal L_T+10\mathcal L_A$.
  The alignment input is the target episode's paired unmarked RGB history.
  For object tasks the unmarked view contains the new object and matches the
  skill view. No source replay, source critic update or cached Base replay
  features enter this variant.

Both methods have 3,850,768 inference parameters per expanded shared checkpoint
(including frozen mapping parameters and visual and action synthesis weights).
The configurations record the actual training objectives, seeds, exposure and
memory settings. All use batch size 8, one reserved direction, and one fixed
Gaussian draw per episode at inference. See [FIDELITY.md](FIDELITY.md) for
the relationship to the image-generator method.

## Results

Each table entry is **Base success / skill success**, each over 256 cases.
The original policy column uses the released Base and corresponding adapter,
re-evaluated on the same frozen panels. In Cube, the re-evaluated Base scores
can vary with simulator/renderer runtime; the original README's release
results are retained separately.

| Task | Updates per variant | Our Base + adapter | Full expansion | Source-data-free expansion |
|---|---:|---:|---:|---:|
| Cube Waypoint | 3,000 | 84.0% / 76.6% | 86.7% / 64.5% | 39.8% / 55.9% |
| Cube Keepout | 4,500 | 84.0% / 73.8% | 87.5% / 90.6% | 33.2% / 78.5% |
| Cube T-shape | 24,000 | 82.8% / 58.6% | 87.9% / 56.2% | 11.3% / 44.9% |
| Cube PushBox | 24,000 | 82.8% / 70.3% | 91.0% / 82.0% | 0.0% / 77.0% |
| TwoRoom Keepout | 16,500 | 100.0% / 76.6% | 100.0% / 70.3% | 100.0% / 91.0% |
| TwoRoom Waypoint | 7,500 | 100.0% / 70.7% | 100.0% / 78.5% | 100.0% / 86.3% |

TwoRoom also reports strict success (no wall or border contact) and its
128 same-room / 128 cross-room subsets. The published panels were held out
from training and final checkpoint selection.

- [Cube Waypoint full report](results/cube_waypoint_full.md) and [source-data-free report](results/cube_waypoint_source_data_free.md)
- [Cube Keepout, T-shape and PushBox report](results/cube_other_skills.md)
- [TwoRoom report](results/tworoom.md)
- [Machine-readable comparison counts](results/comparison.json)

## Download and evaluation

From the repository root, follow the original [CUDA / EGL environment setup](../../README.md#set-up-and-download-assets),
including the pinned stable-worldmodel dependency for TwoRoom.
The [Domain Expansion release](https://github.com/hakanmuluk/GanExpansion/releases/tag/v2.2.0-domain-expansion)
contains the twelve evaluated shared checkpoints and a compressed evidence archive.
Each download is verified by SHA-256. The original compact replay recipes remain
public. The exact rendered Cube archives are stored separately by the project
owner; you can regenerate data from the public recipes or use a local archive
mirror. For restoring lossless local archives, install `zstandard` with
`uv pip install zstandard`.

```bash
python -m rgb_cube.fetch models
python -m tworoom_rgb.fetch models
python -m tworoom_rgb.fetch cases
python -m baselines.domain_expansion.fetch models
# Or download just one variant:
python -m baselines.domain_expansion.fetch models --domain cube --skill keepout --variant source_data_free
python -m baselines.domain_expansion.fetch evidence
```

Run either domain of one checkpoint on the official native benchmarks. The
following commands cover **all four Cube skills and both variants**. Set
`task` and `variant` to one pair to run a single experiment.

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for task in waypoint keepout tshape pushbox; do
  cfg="baselines/domain_expansion/cube_$task.json"
  for variant in full source-data-free; do
    ckpt="models/domain_expansion/cube-$task-$variant.pt"
    for role in expanded-base expanded-skill; do
      python -m baselines.domain_expansion.evaluate_skill --config "$cfg" --role "$role" \
        --base models/base.pt --checkpoint "$ckpt" \
        --out "runs/domain_expansion/cube/$task/$variant/$role"
    done
  done
done
```

For **both TwoRoom skills and both variants**:

```bash
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
for task in keepout waypoint; do
  cfg="baselines/domain_expansion/tworoom_$task.json"
  for variant in full source-data-free; do
    ckpt="models/domain_expansion/tworoom-$task-$variant.pt"
    for role in expanded-base expanded-skill; do
      python -m baselines.domain_expansion.evaluate_tworoom --config "$cfg" --role "$role" \
        --base models/tworoom/base.pt --protocol cases/tworoom-256-confirmation.json \
        --checkpoint "$ckpt" \
        --out "runs/domain_expansion/tworoom/$task/$variant/$role.json"
    done
  done
done
```

Both evaluators also accept `--role original-base`, `unadapted-skill`, and
`released-skill`. Supply the matching released adapter as `--checkpoint`
only for `released-skill`; omit the checkpoint for the two original Base roles.
The two expanded evaluation roles use the same expanded model weights.

## Train either variant

The commands below start from the original Base and original selected
skill's update budget. For a true source-data-free experiment, use a clean GPU
workspace containing only the released weights, target recipe and generated
target data. Run the source-data-free commands before downloading or
generating any Base replay. Our recorded source-data-free runs were isolated
from Base data at the filesystem level; the evidence archive contains each
isolation receipt. Full training requires a separate verified Base corpus.

Optional smoke run: add `--smoke-steps 40 --smoke-episodes 8` to a training
command, with a new output directory. Omit those flags for the matched budget.
The high-memory configs disable activation checkpointing in the shared CNN;
on smaller GPUs, a copy of the corresponding configuration with
`"activation_checkpointing": true` enables recomputation without changing
the loss or architecture. Record this configuration with the new run.

### Cube training with freshly regenerated RGB (public recipes)

This path works for each of the four Cube tasks using the compact recipes
already in the original public release. It verifies the original selected
episode membership, original action sequences and supervision intervals, and
hashes the new RGB shards. The original benchmark configs remain available
for exact archived-input runs below. Reconstructed receipts explicitly
identify fresh replay; renderer differences can change the pixel bytes.

```bash
task=waypoint  # waypoint, keepout, tshape, pushbox
cfg="baselines/domain_expansion/cube_$task.json"
root="$PWD/data/domain_expansion/fresh_cube"
target="$root/$task"
out="$PWD/runs/domain_expansion/fresh_cube/$task"
mkdir -p recipes "$root" "$out/source_data_free" "$out/full"
python -m rgb_cube.fetch models
base="$PWD/models/base.pt"
skill="$PWD/models/$task.pt"
curl -fL "https://github.com/hakanmuluk/GanExpansion/releases/download/v2.0.0-rgb-cube/$task-replay.tar.gz" \
  -o "recipes/$task-replay.tar.gz"
python -m rgb_cube.data --task "$task" --recipe "recipes/$task-replay.tar.gz" \
  --out "$target" --workers 6
python -m baselines.domain_expansion.verify_reconstructed --config "$cfg" \
  --base "$base" --released-skill "$skill" --target "$target" \
  --target-recipe "recipes/$task-replay.tar.gz" \
  --config-out "$out/source_data_free/config.json" --out "$out/source_data_free/input_receipt.json"
python -m baselines.domain_expansion.train --source-data-free \
  --config "$out/source_data_free/config.json" --base "$base" \
  --receipt "$out/source_data_free/input_receipt.json" --out "$out/source_data_free/primary"
```

For the full variant, generate Base replay with its public recipe after the
source-data-free run finishes or in a separate workspace. Use the identical
target render.

```bash
curl -fL "https://github.com/hakanmuluk/GanExpansion/releases/download/v2.0.0-rgb-cube/base-replay.tar.gz" \
  -o recipes/base-replay.tar.gz
python -m rgb_cube.data --task base --recipe recipes/base-replay.tar.gz \
  --out "$root/source" --workers 6
python -m baselines.domain_expansion.verify_reconstructed --config "$cfg" \
  --base "$base" --released-skill "$skill" --target "$target" \
  --target-recipe "recipes/$task-replay.tar.gz" --source-recipe recipes/base-replay.tar.gz \
  --source-data "$root/source/data" --config-out "$out/full/config.json" \
  --out "$out/full/input_receipt.json"
python -m baselines.domain_expansion.train --config "$out/full/config.json" \
  --base "$base" --receipt "$out/full/input_receipt.json" --out "$out/full/primary"
```

This path recomputes the frozen teacher's source features when necessary.
The training objective, selected update count and held-out case protocol
stay the same. Evaluate with the resulting `config.json` and final checkpoint.

### Cube target data for the archived-input protocol

```bash
# Set one task at a time:
task=waypoint  # waypoint, keepout, tshape, pushbox
cfg="baselines/domain_expansion/cube_$task.json"
root="$PWD/data/domain_expansion"
target="$root/$task"
out="$PWD/runs/domain_expansion/cube/$task"
mkdir -p "$out/source_data_free" "$out/full" recipes "$root"
python -m rgb_cube.fetch models
base="$PWD/models/base.pt"
skill="$PWD/models/$task.pt"
```

For **Waypoint**, use the exact original 451 RGB shards (the strict verifier
requires the original target hashes). Ask the project archive owner for the
local release-asset mirror and set `REPLAY_MIRROR=/path/to/mirror`.

```bash
python -m baselines.domain_expansion.fetch cube-waypoint --from-dir "$REPLAY_MIRROR"
tar -xf "$root/downloads/waypoint_replay_frozen_rgb.tar" -C "$root"
```

For **Keepout or T-shape**, reconstruct the original selected demonstrations
with the released recipe and native renderer:

```bash
curl -fL "https://github.com/hakanmuluk/GanExpansion/releases/download/v2.0.0-rgb-cube/$task-replay.tar.gz" \
  -o "recipes/$task-replay.tar.gz"
python -m rgb_cube.data --task "$task" --recipe "recipes/$task-replay.tar.gz" \
  --out "$target" --workers 6
```

For **PushBox**, copy the verified lossless archive of the actual 470
HDF5 shards shared by our two runs, restore them and fetch the compact recipe:

```bash
task=pushbox
# Re-run the common variable assignments above for PushBox.
python -m baselines.domain_expansion.fetch cube-pushbox --from-dir "$REPLAY_MIRROR"
python -m baselines.domain_expansion.archive_tools.restore_pushbox_exact \
  --archive "$root/pushbox_archive" --out "$target/teacher"
curl -fL "https://github.com/hakanmuluk/GanExpansion/releases/download/v2.0.0-rgb-cube/pushbox-replay.tar.gz" \
  -o recipes/pushbox-replay.tar.gz
```

You may alternatively reconstruct PushBox with the same `rgb_cube.data`
command used for Keepout/T-shape. Native renderer differences can change
the pixels; the training verifier checks the original action sequences,
membership and supervision intervals.

### Cube source-data-free training

```bash
if [ "$task" = waypoint ]; then
  python -m baselines.domain_expansion.verify --config "$cfg" --source-data-free \
    --base "$base" --released-skill "$skill" --target-manifest "$target/MANIFEST.json" \
    --target-data "$target/teacher" --out "$out/source_data_free/input_receipt.json"
else
  python -m baselines.domain_expansion.verify_remaining target --config "$cfg" \
    --base "$base" --released-skill "$skill" --target "$target" \
    --target-recipe "recipes/$task-replay.tar.gz" --out "$out/source_data_free/input_receipt.json"
fi
python -m baselines.domain_expansion.train --config "$cfg" --source-data-free \
  --base "$base" --receipt "$out/source_data_free/input_receipt.json" \
  --out "$out/source_data_free/primary"
```

### Cube full training

Restore the exact 2,000 Base replay shards consumed by the original full
Waypoint experiment. The verified decoder restores the exact archived HDF5
bytes, which the three other full variants reuse. Do this outside the
source-data-free workspace.

```bash
python -m baselines.domain_expansion.fetch cube-base --from-dir "$REPLAY_MIRROR"
curl -fL "https://github.com/hakanmuluk/GanExpansion/releases/download/v2.0.0-rgb-cube/base-replay.tar.gz" \
  -o recipes/base-replay.tar.gz
mkdir -p "$root/base_encoded"
tar -xf "$root/downloads/base_replay_vcb.tar" -C "$root/base_encoded"
python -m baselines.domain_expansion.archive_tools.restore_source \
  --unpacked "$root/base_encoded" --out "$root/cube_source" --workers 4
```

Reuse the same target corpus already prepared for the corresponding
source-data-free variant. Its receipt may also be generated fresh with the
target verification command above, without running source-data-free training.

```bash
if [ "$task" = waypoint ]; then
  python -m baselines.domain_expansion.verify --config "$cfg" \
    --base "$base" --released-skill "$skill" --target-manifest "$target/MANIFEST.json" \
    --target-data "$target/teacher" --source-recipe recipes/base-replay.tar.gz \
    --source-data "$root/cube_source" --out "$out/full/input_receipt.json"
else
  python -m baselines.domain_expansion.verify_remaining source --config "$cfg" \
    --source "$root/cube_source" --source-recipe recipes/base-replay.tar.gz \
    --prior-receipt baselines/domain_expansion/inputs/cube_waypoint_full_receipt.json \
    --out "$out/source_receipt.json"
  python -m baselines.domain_expansion.verify_remaining combine --config "$cfg" \
    --target-receipt "$out/source_data_free/input_receipt.json" \
    --source-receipt "$out/source_receipt.json" --target "$target" \
    --out "$out/full/input_receipt.json"
fi
python -m baselines.domain_expansion.train --config "$cfg" \
  --base "$base" --receipt "$out/full/input_receipt.json" --out "$out/full/primary"
```

### TwoRoom target data and source-data-free training

The released reconstruction commands reproduce the original historical
shard hashes. Use the version-pinned simulator and the released teacher
weights. Set `task=keepout` or `task=waypoint`:

```bash
task=keepout
cfg="baselines/domain_expansion/tworoom_$task.json"
root="$PWD/data/domain_expansion/tworoom"
target="$root/$task"
out="$PWD/runs/domain_expansion/tworoom/$task"
historical="$PWD/baselines/domain_expansion/inputs/tworoom"
recipe="$historical/reconstruction_recipe.json"
base="$PWD/models/tworoom/base.pt"
skill="$PWD/models/tworoom/$task.pt"
protocol="$PWD/cases/tworoom-256-confirmation.json"
mkdir -p "$out/source_data_free" "$out/full" "$root"
python -m tworoom_rgb.fetch all
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [ "$task" = keepout ]; then
  python -m tworoom_rgb.data --task keepout --profile contrast_same_room \
    --out "$target" --episodes 16384 --workers 8
else
  python -m tworoom_rgb.data --task waypoint --out "$root/waypoint-scripted" \
    --episodes 4096 --workers 8
  python -m tworoom_rgb.waypoint_demonstrations --existing "$root/waypoint-scripted" \
    --base models/tworoom/teacher/base.pt --policy models/tworoom/teacher/waypoint.pt \
    --out "$target" --episodes 4096
fi

python -m baselines.domain_expansion.verify_tworoom target --config "$cfg" \
  --data "$target" --historical "$historical/$task.json" --recipe "$recipe" \
  --protocol "$protocol" --base "$base" --released-skill "$skill" \
  --out "$out/source_data_free/input_receipt.json"
python -m baselines.domain_expansion.train --config "$cfg" --source-data-free \
  --base "$base" --receipt "$out/source_data_free/input_receipt.json" \
  --out "$out/source_data_free/primary"
```

### TwoRoom full training

Generate and verify the original 8,192 Base demonstrations in a separate
workspace or after the source-data-free run finishes. Reuse the same
reconstructed target corpus and its target-only receipt.

```bash
python -m tworoom_rgb.data --task base --profile diverse_base --out "$root/source" \
  --episodes 8192 --workers 8
python -m baselines.domain_expansion.verify_tworoom source --config "$cfg" \
  --data "$root/source" --historical "$historical/base.json" --recipe "$recipe" \
  --protocol "$protocol" --out "$out/source_receipt.json"
python -m baselines.domain_expansion.verify_tworoom combine --config "$cfg" \
  --data "$target" --target-receipt "$out/source_data_free/input_receipt.json" \
  --source-receipt "$out/source_receipt.json" --out "$out/full/input_receipt.json"
python -m baselines.domain_expansion.train --config "$cfg" \
  --base "$base" --receipt "$out/full/input_receipt.json" --out "$out/full/primary"
```

### Evaluate your newly trained model

After training, set `variant=full` or `variant=source_data_free` and select
the matched final update named in the results table. The config supplies
that step automatically:

```bash
variant=full
step=$(python -c 'import json,sys; print("%06d" % json.load(open(sys.argv[1]))["steps"])' "$cfg")
ckpt="$out/$variant/primary/step_$step.pt"
```

Use `ckpt` in the two evaluation commands in the [download and evaluation](#download-and-evaluation)
section, with a fresh evaluation output location. Both tasks must evaluate
the same final checkpoint. The optional smoke checkpoint is for training
checks only. Use the separate source-data-free or full output directory
when switching variants.

## Provenance and limitations

The archived evidence contains the exact per-case records, model hashes,
training config, logs and receipts for all twelve runs. Both methods for a
skill share the original selected training membership and recorded controls.
The exact Base (rendered during the Waypoint full experiment), original Cube
Waypoint, and actual PushBox HDF5 shards are available in the retained project archive. A local mirror of those
files can be verified using the asset catalog. Keepout and T-shape can be replayed locally; their original action
and initial-image fingerprints matched in the recorded experiments, while
the complete historical HDF5 bytes were unavailable. PushBox matched all
original actions, while the historical initial-image fingerprints differed;
the optional lossless archive preserves the exact reconstructed input
used by these two variants. In TwoRoom, all historical source and target
HDF5 hashes matched. Fresh renders on other systems may differ; the
verifier records the actual shard hashes and historical match counts.

The full T-shape and source-data-free PushBox runs resumed exact optimizer,
random-number generator and stream state following GPU transfer; final
update budgets exclude discarded continuations. See the detailed reports.
No result uses held-out checkpoint selection. Each expansion is independent
and evaluated on Base and one skill.

Run the baseline correctness checks with
`python -m unittest baselines.domain_expansion.test_baseline`.
