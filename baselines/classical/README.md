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

The exact input mirror and prior input receipts are preserved in the study
archive. Verify each corpus against the earlier target-only receipt. The
command reuses the existing verifiers and compares every reconstructed
shard digest with the previously evaluated corpus.

```bash
# Set domain=cube or tworoom and task=waypoint, keepout, tshape or pushbox.
domain=cube
task=keepout
target="$PWD/data/classical/$domain/$task"
base="$PWD/models/base.pt"
skill="$PWD/models/$task.pt"
previous=/path/to/archive/inputs/prior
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
```

The exact prior target hashes are enforced by default. The user-authorized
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
  python -m baselines.classical.train --domain "$domain" --task "$task" \
      --mode "$mode" "${init[@]}" --receipt "$receipt" --out "$out/primary"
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
