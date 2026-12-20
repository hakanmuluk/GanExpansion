# Classical full-policy baselines

The two policies have the released Base architecture, including the native
fine-wide RGB encoder, GRU, style-modulated action generator, 16D trajectory
posterior and discriminator. Fine-tuning loads the selected Base EMA vision
and generator and the saved posterior/discriminator. Scratch constructs the
original random narrow initialization and applies the original deterministic
wide-encoder initialization. Adam state and the 500-update adversarial warmup
reset for both. The data-order generator is independent of model initialization.

All models use the published Base BicycleGAN loss:
reconstruction 10, latent-cycle 1, KL 0.01, adversarial generator 0.05 after
warmup and a 300-update ramp. The Base recipe has its 1,000-update posterior
noise ramp, first-action repetition in the latent cycle, masked reconstruction,
hinge discriminator and action R1 every 16 updates. The final selected weights
are the original trainer's EMA vision and action generator. No Base
demonstrations, alignment, preservation, teacher or adapter terms enter
training. The spatial tasks supply the marked native RGB stream; object tasks
supply the native object RGB stream. The same trained checkpoint is used for
both Base and target evaluations.

| Domain | Skill | Demonstrations | Updates | Seed |
|---|---|---:|---:|---:|
| Cube | Waypoint | 1,021 | 3,000 | 44 |
| Cube | Keepout | 3,034 | 4,500 | 43 |
| Cube | T-shape | 7,244 | 24,000 | 43 |
| Cube | PushBox | 1,822 | 24,000 | 43 |
| TwoRoom | Keepout | 16,384 | 16,500 | 43 |
| TwoRoom | Waypoint | 8,192 | 7,500 | 44 |

## Published results and evaluated checkpoints

The [complete comparison](results/README.md) contains all six methods on the
same held-out Base and skill panels (256 cases each), Wilson intervals, paired
bootstrap contrasts, resource measurements and training curves. The
[machine-readable results](results/results.json) and [per-case CSV](results/per_case.csv)
are included in the repository.

Figures (PNG and PDF versions are available in [results/](results/)):
[skill acquisition](results/skill_acquisition.png),
[Base retention](results/base_retention.png),
[transfer gain](results/transfer_gain.png),
[catastrophic forgetting](results/catastrophic_forgetting.png),
[additional inference parameters](results/additional_inference_parameters.png),
[cumulative storage](results/cumulative_storage.png) and
[training convergence](results/training_convergence.png).

The [classical baselines release](https://github.com/hakanmuluk/GanExpansion/releases/tag/v2.3.0-classical-baselines)
contains all twelve final evaluated full-policy checkpoints, structured training
and evaluation evidence, and the new exact input repair archives. All assets
are verified against [the SHA-256 catalog](assets.json). The original optimizer
and deployment files remain in the retained project archive, with their verification
records included in the public evidence.

After completing the [pinned environment setup](../../README.md#set-up-and-download-assets):

```bash
python -m baselines.classical.fetch models
python -m tworoom_rgb.fetch cases
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Evaluate one trained classical policy on Base and its target skill.
python -m baselines.classical.evaluate --domain cube --task keepout \
  --checkpoint models/classical/cube-keepout-finetune.pt \
  --out runs/classical-evaluation/cube/keepout/finetune

# Evaluate all twelve checkpoints.
for domain in cube tworoom; do
  skills=(waypoint keepout)
  if [ "$domain" = cube ]; then skills+=(tshape pushbox); fi
  for task in "${skills[@]}"; do
    for mode in finetune scratch; do
      python -m baselines.classical.evaluate --domain "$domain" --task "$task" \
        --checkpoint "models/classical/$domain-$task-$mode.pt" \
        --out "runs/classical-evaluation/$domain/$task/$mode"
    done
  done
done
```

For a quick evaluation check, add `--limit 2` and use a fresh output directory.
To download one checkpoint, use
`python -m baselines.classical.fetch models --domain cube --skill keepout --mode finetune`.

### Audit the published results

```bash
python -m baselines.classical.fetch evidence
mkdir -p data/classical/study
tar -xzf data/classical/downloads/classical-baselines-evidence.tar.gz -C data/classical/study
python -m baselines.classical.report --archive data/classical/study \
  --published-models models/classical --out runs/classical-published-report
```

This checks all twelve evaluated checkpoint hashes, the archived optimizer
and deployment audit receipts, complete training logs, input receipts and
matched case records. It regenerates the comparisons, statistics and plots.
Omit `--published-models` when auditing a complete retained archive containing
the actual optimizer and deployment files.

## Environment and verified target inputs

Use the pinned NVIDIA Linux setup in the repository README. Fetch the released
models and replay recipes with the existing downloaders.

```bash
python -m rgb_cube.fetch all
python -m tworoom_rgb.fetch all
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBE_BASE="$PWD/models/base.pt"
export TWOROOM_BASE="$PWD/models/tworoom/base.pt"
python -m baselines.classical.test_correctness
```

For Cube Waypoint, restore the exact original archive described in the
Domain Expansion and Waypoint ablation guides. For Cube PushBox, restore the
verified lossless archived corpus with the Domain Expansion decoder. For Cube
Keepout and T-shape, run the released RGB replay generator.

```bash
python -m rgb_cube.data --task keepout --recipe recipes/keepout-replay.tar.gz --out data/classical/cube/keepout --workers 6
python -m rgb_cube.data --task tshape --recipe recipes/tshape-replay.tar.gz --out data/classical/cube/tshape --workers 6
python -m tworoom_rgb.data --task keepout --profile contrast_same_room --episodes 16384 --out data/classical/tworoom/keepout --workers 8
python -m tworoom_rgb.data --task waypoint --episodes 4096 --out data/classical/tworoom/waypoint-scripted --workers 6
python -m tworoom_rgb.waypoint_demonstrations --existing data/classical/tworoom/waypoint-scripted \
  --base models/tworoom/teacher/base.pt --policy models/tworoom/teacher/waypoint.pt \
  --out data/classical/tworoom/waypoint --episodes 4096
```

The public evidence contains the prior and classical target-only receipts.
Verify each corpus against these receipts. The verifier compares every
reconstructed shard digest with the previously evaluated corpus.

### Restore the exact study inputs

Download and extract the evidence as shown above. The release includes the
two exact recovered Cube Keepout HDF5 shards and the 128 losslessly archived
TwoRoom Waypoint policy-teacher shards. The larger original Cube Waypoint
and PushBox RGB archives use the same owner-provided mirror as the
[Domain Expansion study](../domain_expansion/README.md#download-and-evaluation).
The public replay recipes also allow regeneration of the training observations,
subject to the recorded byte-level checks.

```bash
archive="$PWD/data/classical/study"
python -m baselines.classical.fetch input-repairs
uv pip install zstandard

# Point REPLAY_MIRROR to the exact Domain Expansion archive assets.
REPLAY_MIRROR=/path/to/domain-expansion-replay-mirror
python -m baselines.domain_expansion.fetch cube-waypoint --from-dir "$REPLAY_MIRROR"
python -m baselines.domain_expansion.fetch cube-pushbox --from-dir "$REPLAY_MIRROR"

mkdir -p data/classical/cube
tar -xf data/domain_expansion/downloads/waypoint_replay_frozen_rgb.tar \
    -C data/classical/cube

mkdir -p data/classical/cube/pushbox
python -m baselines.domain_expansion.archive_tools.restore_pushbox_exact \
    --archive data/domain_expansion/pushbox_archive \
    --out data/classical/cube/pushbox/teacher
cp "$archive/inputs/prior/cube/pushbox_MANIFEST.json" data/classical/cube/pushbox/MANIFEST.json
cp "$archive/inputs/prior/cube/pushbox_REPLAY_REPORT.json" data/classical/cube/pushbox/REPLAY_REPORT.json

# After the Keepout RGB replay command above, restore the two exact
# historical shards and their original metadata.
cp "$archive/inputs/keepout_recovered_shards/keepout/train/"*.h5 \
    data/classical/cube/keepout/teacher/keepout/train/
cp "$archive/inputs/prior/cube/keepout_MANIFEST.json" data/classical/cube/keepout/MANIFEST.json
cp "$archive/inputs/prior/cube/keepout_REPLAY_REPORT.json" data/classical/cube/keepout/REPLAY_REPORT.json

# Run the scripted Waypoint generation above, then restore the exact
# policy-teacher shards used by the two classical runs in a fresh directory.
# This replaces the combined Waypoint teacher-generation command above.
mkdir -p data/classical/tworoom/waypoint/waypoint/train
cp data/classical/tworoom/waypoint-scripted/waypoint/train/*.h5 \
    data/classical/tworoom/waypoint/waypoint/train/
python -m baselines.classical.restore_teacher \
    --archive "$archive/inputs/tworoom_waypoint_teacher_compact.tar" \
    --out data/classical/tworoom/waypoint --workers 4
```

For the restored TwoRoom Waypoint corpus, compare the ordered training
episodes and full list of target shard hashes against
`receipts/colab3/tworoom/waypoint.json` in the classical study archive.
All 256 hashes must match this fixed reconstructed corpus.

```bash
# Set domain=cube or tworoom and task=waypoint, keepout, tshape or pushbox.
domain=cube
task=keepout
target="$PWD/data/classical/$domain/$task"
base="$PWD/models/base.pt"
skill="$PWD/models/$task.pt"
previous="$archive/inputs/prior"
receipt="$PWD/data/classical/$domain/$task-receipt.json"
extra=(--recipe "$PWD/recipes/$task-replay.tar.gz")
# Cube Waypoint requires no --recipe flag:
if [ "$domain" = cube ] && [ "$task" = waypoint ]; then extra=(); fi
# TwoRoom uses the archived historical manifest and reconstruction recipe.
if [ "$domain" = tworoom ]; then
  base="$PWD/models/tworoom/base.pt"
  skill="$PWD/models/tworoom/$task.pt"
  extra=(--recipe "$previous/tworoom/reconstruction_recipe.json" --historical "$previous/tworoom/historical_$task.json" --protocol cases/tworoom-256-confirmation.json)
fi
python -m baselines.classical.verify_inputs --domain "$domain" --task "$task" \
  --base "$base" --released-skill "$skill" --target "$target" \
  --prior-receipt "$previous/$domain/$task.json" --out "$receipt" "${extra[@]}"
if [ "$domain" = tworoom ] && [ "$task" = waypoint ]; then
  python - "$receipt" "$archive/receipts/colab3/tworoom/waypoint.json" <<'PY'
import json
import sys
from pathlib import Path

current, archived = [
    json.loads(Path(path).read_text())["target"] for path in sys.argv[1:]
]
assert current["ordered_training_episodes"] == archived["ordered_training_episodes"]
assert current["shards"] == archived["shards"]
print("All 256 fixed reconstruction shards match")
PY
fi
```

The exact prior target hashes are enforced by default. The fixed
TwoRoom Waypoint reconstruction uses the same teacher checkpoints, training
indices, control counts and rejection counts, with byte differences in the
128 teacher-policy shards. Those reconstructed teacher files are preserved
for reuse and both classical runs use the exact same receipt. Use
`--allow-reconstruction-difference` only for such a recorded deviation.

## Train, evaluate and resume

```bash
for mode in finetune scratch; do
  out="runs/classical/$domain/$task/$mode"
  init=()
  if [ "$mode" = finetune ]; then init=(--base "$base"); fi
  runtime=()
  if [ "$domain" = tworoom ] && [ "$task" = waypoint ]; then
    runtime+=(--allow-reconstruction-difference)
  fi
  # Match the original GPU allocation and the recorded setting.
  # Only Cube Waypoint and Cube T-shape scratch used checkpointing.
  if [ "$domain" = tworoom ] || [ "$task" = keepout ] || [ "$task" = pushbox ] ||
     { [ "$task" = tshape ] && [ "$mode" = finetune ]; }; then
    runtime+=(--no-activation-checkpointing)
  fi
  python -m baselines.classical.train --domain "$domain" --task "$task" \
      --mode "$mode" "${init[@]}" "${runtime[@]}" --receipt "$receipt" --out "$out/primary"
  steps=$(python -c "from baselines.classical.inputs import configuration;print(configuration('$domain','$task')['steps'])")
  python -m baselines.classical.verify_checkpoint --run "$out/primary" --step "$steps" --out "$out/checkpoint_verified.json"
  checkpoint="$out/primary/step_$(printf '%06d' "$steps").pt"
  python -m baselines.classical.evaluate --domain "$domain" --task "$task" --checkpoint "$checkpoint" --out "$out/eval"
  python -m baselines.classical.latency --checkpoint "$checkpoint" --out "$out/latency.json"
done
```

Repeat the commands with the six task configurations above. For a disposable
preflight, use a fresh directory and add `--smoke-steps 4`. Resume that smoke
with `--smoke-steps 8 --resume /path/to/smoke/latest.pt` and evaluate with
`--limit 2`. The smoke uses the adversarial phase to exercise all components.
For an interrupted full run, repeat its command with `--resume` pointing to
the saved primary latest.pt. Adam and RNG states, the next batch permutation,
the update counter, elapsed duration and EMA state are restored.

The A100 can disable activation checkpointing using
`--no-activation-checkpointing` when measured memory permits. It preserves
the original FP32 loss and the effective batch. Final-budget evaluation
always loads the trained full-policy checkpoint, even for the Base panel.

The study archive report consumes the retained run directories, prior
comparator records, current-hardware reference runs and the exact input
receipts.

```bash
python -m baselines.classical.report --archive /path/to/study_archive --out /path/to/study_archive/report
```
