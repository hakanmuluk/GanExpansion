# GanExpansion · RGB Cube

A BicycleGAN policy for simulated Cube manipulation, with independently trained adapters for four new skills. This release includes the frozen RGB base, the evaluated adapters, and replay recipes for generating the training observations locally. Researchers can reuse the same base and episode controls to compare different domain-expansion methods.

## Model and tasks

The policy observes two RGB cameras, each at 256 × 256 resolution. A convolutional encoder and recurrent memory produce a 128-dimensional visual embedding. The style-modulated generator takes that embedding and a learned 16-dimensional latent code and predicts 16 controls. Each control contains relative end-effector XYZ, yaw, and gripper opening or closing. The rollout executes eight controls, then observes and predicts a new chunk. The released base has 5,180,081 parameters as counted in its checkpoint, including the training modules.

Base training uses action reconstruction, a Gaussian KL term, adversarial training, and latent-cycle reconstruction. The encoder infers a posterior from visual features and recorded actions during training. During rollout the latent is drawn from a standard Gaussian once per episode. The four skills share the RGB adapter and training objective. Each adapter adds a skill encoder, low-rank changes to the frozen generator, and conditioning-dependent style modulation. Its own learned 16-dimensional code is used when the skill is active. There are no manually assigned latent coordinates.

| Task | What the robot must do | Recorded training demos | Frozen base | Our adapter |
|---|---|---:|---:|---:|
| Pick-and-place | Grasp, carry, and release the ordinary cube at the visible goal | 7,860 | 212/256 (82.8%) | — |
| Waypoint | Carry the cube through the marked waypoint before delivery | 1,021 | 0/256 | 196/256 (76.6%) |
| Keepout | Deliver the cube while avoiding the visible keepout region | 3,034 | 103/256 (40.2%) | 188/256 (73.4%) |
| T-shape | Grasp the T-shape at its stem, lift and carry it, then release it at the goal | 7,244 | 5/256 (2.0%) | 150/256 (58.6%) |
| PushBox | Push the larger box to the goal while it remains supported by the table | 1,822 | 0/256 | 180/256 (70.3%) |

Each row uses 256 distinct held-out resets and one fixed Gaussian draw per reset. Inside a row, the base and the adapter use the same resets and base draws. Waypoint and Keepout display task cues in the adapter's RGB stream. The base receives the unmarked camera views even when evaluated in those scenes. T-shape and PushBox use the object and visible goal cues in the same two RGB views. The 15,000-update T-shape reference scored 131/256 (51.2%) on the same split.

## Set up and download assets

Use Linux with an NVIDIA GPU, headless EGL, and Python 3.13. The reported runs used PyTorch 2.14.1 with CUDA 13.0 and the simulator versions pinned below. Start with CUDA PyTorch, its matching torchvision build, and the `uv` installer. Colab already provides `uv`. In the prepared environment, `python -c 'import torch, torchvision; print(torch.cuda.is_available())'` should print `True`.

```bash
git clone https://github.com/hakanmuluk/GanExpansion.git
cd GanExpansion
uv venv --system-site-packages --python python3 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --no-deps 'dm-control==1.0.44' 'ogbench==1.2.2'
uv pip install --no-deps 'stable-worldmodel @ git+https://github.com/galilai-group/stable-worldmodel.git@21446f1ede6d5284e981bd7b47f432b994e6d812'
uv pip install -e . --no-deps
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m rgb_cube.fetch all
```

The fetch command verifies each file against the checked-in SHA-256 catalog. Use `fetch models` if you only need weights, or `fetch recipes` if you only need to regenerate data. The recipes contain simulator resets, recorded training controls, and available simulator snapshots. Full RGB is generated on your machine.

## Generate training data

```bash
python -m rgb_cube.data --task base     --out data/base     --workers 6
python -m rgb_cube.data --task waypoint --out data/waypoint --workers 6
python -m rgb_cube.data --task keepout  --out data/keepout  --workers 6
python -m rgb_cube.data --task tshape   --out data/tshape   --workers 6
python -m rgb_cube.data --task pushbox  --out data/pushbox  --workers 6
```

Add `--limit 1` and use a separate output directory for a quick rendering check. To retry a PushBox export after rendering has finished, repeat its command with `--resume`. Each task produces HDF5 shards with episode groups. `images` and `own_images` are uint8 arrays shaped `[frames, 2, 3, 256, 256]`. `actions` is float32 with shape `[control_steps, 5]`. Frame `i` is observed immediately before control `8*i`. `own_images` contains the spatial instruction view for Waypoint and Keepout and points at the same image stream for T-shape and PushBox. Base shards are under `data/base/data/base/train`. Skill shards are under `data/<skill>/teacher/<skill>/train`.

The replay assets preserve the training scene membership, action targets, and supervised intervals. EGL drivers can change rendered pixels. For the skill datasets, `REPLAY_REPORT.json` reports how many archived fingerprints (the action sequence, supervised interval, and initial camera images) were reproduced, plus exact HDF5 byte matches where available. Some early T-shape trajectories only have their reset seeds and controls, so their frames are rebuilt with the seeded native reset. Use `--require-original-rgb` to stop if a skill fingerprint differs. The frozen test draws and released checkpoints are independent of the renderer used to regenerate training data.

In the clean GitHub-to-Colab L4 verification, replay matched the archived initial-image and action fingerprints for **1,021/1,021 Waypoint**, **3,032/3,034 Keepout**, and **7,244/7,244 T-shape** demonstrations. All **1,822 PushBox action sequences** matched exactly, while the initial-image fingerprints differed from the original A100 render. Use the same regenerated corpus for methods you compare, and record the renderer and replay report with your results.

## Train the base or one adapter

```bash
python -m rgb_cube.train --task base     --data data/base     --out runs/base
python -m rgb_cube.train --task waypoint --data data/waypoint --out runs/waypoint
python -m rgb_cube.train --task keepout  --data data/keepout  --out runs/keepout
python -m rgb_cube.train --task tshape   --data data/tshape   --out runs/tshape
python -m rgb_cube.train --task pushbox  --data data/pushbox  --out runs/pushbox
```

The adapter commands start from `models/base.pt`. To use a newly trained base, supply `--base runs/base/step_004000.pt` when training the adapter and keep that base for its evaluation. The released checkpoints use 4,000 base updates, 3,000 Waypoint updates (LoRA rank 32), 4,500 Keepout updates, and 24,000 T-shape and PushBox updates (LoRA rank 64 for those three). The released T-shape adapter resumed its own optimizer at 15,000 updates on the same training set. Add `--steps 1 --batch 1` with a small generated dataset and a fresh output directory for a training smoke test.

## Regenerate the 256-case test sets and run a policy

```bash
python -m rgb_cube.benchmark cases --out cases/cube-256.json
python -m rgb_cube.benchmark evaluate --task base --out runs/base-test
for skill in waypoint keepout tshape pushbox; do
  python -m rgb_cube.benchmark evaluate --task "$skill" \
    --out "runs/$skill-base-test"
  python -m rgb_cube.benchmark evaluate --task "$skill" \
    --checkpoint "models/$skill.pt" --out "runs/$skill-adapter-test"
done
```

The test-case file contains five disjoint lists of 256 reset seeds and the fixed latent seeds. The benchmark creates each corresponding scene with the native simulator generator and writes the individual results and aggregate score to JSON. It uses the exact frozen cases by default. Add `--limit 2` for a smoke run.

### Evaluate another domain-expansion baseline

Reuse the released training episodes and compare on the same held-out task.

```bash
python -m rgb_cube.benchmark evaluate --task keepout \
  --policy my_baseline:build --checkpoint runs/my_baseline.pt \
  --out runs/my-baseline-keepout-test
```

Implement `build(*, task, base, checkpoint, device, base_z, skill_z)` in a module importable from the checkout. The factory is called once per episode. Return an object with `predict(base_rgb, own_rgb)` that takes two uint8 camera arrays and returns a finite float array of shape `[16, 5]`. The evaluator supplies the native task cues and checks success externally. It supplies no simulator state to the policy. The base and skill checkpoint paths point to the files you specify.

To call the frozen base directly in your implementation, use `base, metadata = visual_latent16.models.load_base("models/base.pt", device)`. The `vision` module consumes `[batch, observed_time, 2, 3, 256, 256]` RGB and returns visual features and the next recurrent state. Its `generator` consumes the 128-dimensional feature and a 16-dimensional latent code. Use `visual_latent16.policy.Agent` if you want the released spatial wrappers and gripper conversion.
