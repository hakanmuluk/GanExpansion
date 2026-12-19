# Cube Waypoint matched architecture study

This independent study begins with the frozen released RGB Cube Base and the
exact original 1,021 Waypoint training demonstrations. It records both the
LoRA rank sweep and the architectural comparisons defined in [plan.json](plan.json).
The existing released policies remain compatible. See the [completed results](results/README.md), [CSV](results/results.csv) and [per-case outcomes](results/results.json) for the 18 evaluated runs.

## Setup and original inputs

Use the repository's original NVIDIA/Linux CUDA setup and pinned Cube
simulator dependencies. From the repository root:

```bash
uv venv --system-site-packages --python python3 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --no-deps 'dm-control==1.0.44' 'ogbench==1.2.2'
uv pip install --no-deps 'stable-worldmodel @ git+https://github.com/galilai-group/stable-worldmodel.git@21446f1ede6d5284e981bd7b47f432b994e6d812'
uv pip install -e . --no-deps
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m rgb_cube.fetch models
```

Use the verified original `waypoint_replay_frozen_rgb.tar` (2.10 GB) from the project
archive (SHA-256 `80c3e5975f1f8d036ba9084cfc1ea8043bcc05f4597d772aee54e15cfd2abc4b`).
The tar contains the original 451 HDF5 files, with the original successful
episode membership, actions, marked and unmarked RGB, and training manifest.
The compact public recipe can reconstruct similar image histories, but this
matched study requires exact original observation hashes. The project archive
owner can provide the exact replay mirror. The existing Domain Expansion
downloader verifies and assembles its four parts. Set `REPLAY_MIRROR` to
the directory containing those files.

```bash
REPLAY_MIRROR=/path/to/mirror
python -m baselines.domain_expansion.fetch cube-waypoint --from-dir "$REPLAY_MIRROR"
mkdir -p data/waypoint_ablation
tar -xf data/domain_expansion/downloads/waypoint_replay_frozen_rgb.tar -C data/waypoint_ablation
target="$PWD/data/waypoint_ablation/waypoint"
base="$PWD/models/base.pt"
reference="$PWD/models/waypoint.pt"
receipt="$PWD/data/waypoint_ablation/input_receipt.json"
study="$PWD/runs/ablations/cube/waypoint"
python -m waypoint_ablations.verify_inputs --base "$base" --reference "$reference" \
  --target "$target" --out "$receipt"
export WAYPOINT_ABLATION_BASE="$base" WAYPOINT_ABLATION_REFERENCE="$reference"
python -m waypoint_ablations.test_correctness
```

The verification requires the frozen weights, exact original target shard
hashes, held-out protocol and actual released configuration. It checks the
1,021 selected training demonstrations and their disjointness from held-out
cases. No source-domain training corpus is used.

## Training and evaluation

The runner performs an eight-update real-data smoke test, verifies the
checkpoint and frozen Base gate, and trains the actual model for exactly
3,000 updates. It saves the full optimizer and RNG state every 500 updates.
Rerun the same command after an interruption to continue from the latest
compatible full checkpoint. Evaluation uses the released native benchmark,
all 256 frozen Waypoint scenes, execution horizon eight, and its exact
16D per-episode draws.

All ranks hold hidden conditional modulation rank 8, output modulation rank
64, the 16D learned skill replacement latent and the RGB encoder fixed.
Raw LoRA uses the original zero-up and random-down initialization with no
explicit scaling factor. Rank zero instantiates **no** input, hidden or output
LoRA modules. The input-conditioned rank-32 variant replaces all learned
conditional modulations with one zero-initialized additive input projection.
The deterministic rank-32 variant uses only visual context and a fixed zero
latent in the native generator; it removes the posterior, private mapping,
KL and latent-cycle loss.

```bash
for variant in rank_0 input_conditioning deterministic rank_1 rank_4 rank_8 rank_16 rank_64; do
  python -m waypoint_ablations.run --variant "$variant" --seed 44 \
    --base "$base" --reference "$reference" --target "$target" --receipt "$receipt" \
    --out "$study/runs/seed44/$variant"
done
```

The reference is the original released raw rank-32 checkpoint at update 3,000.
The checked-in [reference metadata](reference/) provides the original rank-32 configuration, training log through update 3,000, and historical training time. Use those to reuse the reference.

```bash
python -m waypoint_ablations.run --variant rank_32 --seed 44 --reuse-reference \
  --historical-reference waypoint_ablations/reference \
  --base "$base" --reference "$reference" --target "$target" --receipt "$receipt" \
  --out "$study/runs/seed44/rank_32"
```

A separate same-seed reproduction measures peak GPU memory when the original
reference log lacks it. The reproduction has a distinct output folder and
does not replace the primary reference:

```bash
python -m waypoint_ablations.run --variant rank_32 --seed 44 \
  --base "$base" --reference "$reference" --target "$target" --receipt "$receipt" \
  --out "$study/runs/seed44/rank_32_reproduction"
```

Additional matched seed comparisons, when sufficient compute is available:

```bash
for seed in 45 46; do
  for variant in rank_32 rank_0 input_conditioning deterministic; do
    python -m waypoint_ablations.run --seed "$seed" --variant "$variant" \
      --base "$base" --reference "$reference" --target "$target" --receipt "$receipt" \
      --out "$study/runs/seed$seed/$variant"
  done
done
```

To evaluate an already trained checkpoint independently:

```bash
python -m rgb_cube.benchmark evaluate --task waypoint --base "$base" \
  --checkpoint "$study/runs/seed44/rank_0/primary/step_003000.pt" \
  --out "$study/runs/seed44/rank_0/reevaluation" --workers 3
```

The evaluator uses the ordinary `visual_latent16.policy.Agent` and checkpoint
loader; all variants bypass to the exact frozen Base when the skill switch is
disabled. The runner's checkpoint audit verifies parameter fingerprints,
bitwise-disabled output equality, the actual training RGB cue response,
latent invariance where applicable, and parameter counts.

## Reproduce the analysis

After all 18 runs finish, regenerate the tables and figures from your local
run directory with the same verified receipt supplied to the runner.

```bash
python -m waypoint_ablations.report --archive "$study" --receipt "$receipt" \
  --out "$study/report"
python -m waypoint_ablations.final_audit --archive "$study" --receipt "$receipt" \
  --out "$study/report/FINAL_AUDIT.json"
```

Add `--primary-only` to both commands to report the nine seed-44
configurations without the reproduction or the eight additional runs.
The original two-GPU archive can be audited with the same commands, omitting
`--receipt` and passing its archive root.

The report audits frozen seeds and latent draws against the released
protocol, computes Wilson and paired bootstrap intervals, and produces
machine-readable tables, rank/convergence/parameter figures, and matched
qualitative paths for the four prespecified case indices. Its report uses
the selected raw 3,000-update checkpoint for every primary comparison.
The independent audit checks that each final optimizer checkpoint contains the
same raw model tensors used in evaluation, and checks saved recovery step IDs.
