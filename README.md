# GanExpansion · RGB Cube and TwoRoom

A BicycleGAN policy for simulated Cube manipulation, with independently trained adapters for four new skills. This release includes the frozen RGB base, the evaluated adapters, and replay recipes for generating the training observations locally. Researchers can reuse the same base and episode controls to compare different domain-expansion methods.

The [TwoRoom benchmark](#tworoom) uses the same policy architecture and training recipe for visual navigation, with its own base and two adapters. The [latent sensitivity study](#latent-sensitivity-and-successful-trajectory-diversity) evaluates how the learned skill codes affect behavior in both domains.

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

## TwoRoom

The agent navigates two rooms connected by two doorways in stable-worldmodel. It sees the agent and goal in an overhead RGB frame, which fills both 256 × 256 camera slots. The unchanged Cube model predicts a `16 × 5` action chunk. TwoRoom executes the horizontal and vertical movement entries and uses fixed training targets `(0, 0, -1)` for the remaining entries. It re-observes every eight actions. Keepout adds a red region that the agent's body must avoid. Waypoint adds a green region that the agent must enter before reaching the goal. The skill cue goes into the marked RGB stream. Both adapters use the same frozen TwoRoom base, the original Cube loss recipe, and their own learned 16-dimensional latent codes.

| Task | Training demonstrations | Updates | LoRA rank | Confirmation success | Same room | Different rooms | Frozen base on skill cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base navigation | 8,192 | 5,000 | — | 256/256 (100%) | 128/128 | 128/128 | — |
| Keepout | 16,384 | 16,500 | 64 | 196/256 (76.6%) | 98/128 | 98/128 | 104/256 (40.6%) |
| Waypoint | 8,192 | 7,500 | 64 | 181/256 (70.7%) | 100/128 | 81/128 | 25/256 (9.8%) |

Each panel has 256 distinct held-out scenes per task, half with the start and goal in different rooms. A case uses one seeded Gaussian draw and one rollout. The original panel scored 256/256 for the base, 196/256 for Keepout, and 184/256 for Waypoint. The stricter metric also requires zero wall or border contacts. On the confirmation panel it scored 213/256, 169/256, and 155/256 respectively. The base comparison sees the unmarked views and uses the same cases as the adapter.

### Download and run the TwoRoom checkpoints

Use the [Python and CUDA setup above](#set-up-and-download-assets) through `uv pip install -e . --no-deps`, including the pinned stable-worldmodel revision. TwoRoom uses SDL in headless mode. Its checkpoints, the Waypoint demonstration teacher, and both frozen test panels are in the [TwoRoom release](https://github.com/hakanmuluk/GanExpansion/releases/tag/v2.1.0-rgb-tworoom). The downloader verifies each file by SHA-256.

```bash
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tworoom_rgb.fetch all

base=models/tworoom/base.pt
cases=cases/tworoom-256-confirmation.json
python -m tworoom_rgb.benchmark --task base --protocol "$cases" \
  --split heldout --base "$base" --out runs/tworoom/confirmation/base.json
for skill in keepout waypoint; do
  python -m tworoom_rgb.benchmark --task "$skill" --protocol "$cases" \
    --split heldout --base "$base" --checkpoint "models/tworoom/$skill.pt" \
    --out "runs/tworoom/confirmation/$skill.json"
  python -m tworoom_rgb.benchmark --task "$skill" --protocol "$cases" \
    --split heldout --base "$base" --out "runs/tworoom/confirmation/${skill}_base.json"
done
```

Set `cases=cases/tworoom-256-original.json` and use a separate output folder to evaluate the original panel. For inference only, download `models` and `cases` instead of `all`.

### Generate the TwoRoom test cases

```bash
python -m tworoom_rgb.protocol --out cases/tworoom-256-original.json
python -m tworoom_rgb.protocol --confirmation --out cases/tworoom-256-confirmation.json
```

Each manifest stores start and goal coordinates, skill geometry, and latent seeds. It includes the same 96 development cases per task for checkpoint selection and its own independent 256 held-out cases per task.

### Generate the TwoRoom training data

```bash
python -m tworoom_rgb.data --task base --profile diverse_base \
  --out data/tworoom/base --episodes 8192 --workers 8
python -m tworoom_rgb.data --task keepout --profile contrast_same_room \
  --out data/tworoom/keepout --episodes 16384 --workers 8
python -m tworoom_rgb.data --task waypoint \
  --out data/tworoom/waypoint-scripted --episodes 4096 --workers 8
python -m tworoom_rgb.waypoint_demonstrations --existing data/tworoom/waypoint-scripted \
  --base models/tworoom/teacher/base.pt --policy models/tworoom/teacher/waypoint.pt \
  --out data/tworoom/waypoint --episodes 4096
```

The base and Keepout use a scripted geometric teacher in the native simulator. The base learns from direct routes and detours. The Keepout corpus puts more training examples in the same-room setting. The Waypoint corpus merges 4,096 scripted episodes with 4,096 successful policy-teacher demonstrations on separate training scenes. Each adapter uses one fixed training corpus. The learner reads the RGB frames and actions from HDF5, and `dataset.json` records the episode counts and shard checksums. The policy teacher requires a CUDA GPU. For a quick check, use `--episodes 8 --workers 2` for the scripted data, `--episodes 8` for the teacher, and fresh output directories.

### Train a TwoRoom base or adapter

```bash
python -m visual_cube16.train_base_width --task base --action-width 768 \
  --wide-base-vision --data data/tworoom/base --run runs/tworoom/base \
  --steps 5000 --save-every 1000 --batch 8 --seed 42

base=runs/tworoom/base/step_005000.pt
python -m visual_cube16.train_posterior_sample --task keepout \
  --base "$base" --data data/tworoom/keepout --run runs/tworoom/keepout \
  --replace-base-latent --cache-frozen-visual --shared-skill-recipe \
  --batch 8 --adapter-rank 64 --seed 43 --steps 16500 --save-every 1500
python -m visual_cube16.train_posterior_sample --task waypoint \
  --base "$base" --data data/tworoom/waypoint --run runs/tworoom/waypoint \
  --replace-base-latent --cache-frozen-visual --shared-skill-recipe \
  --batch 8 --adapter-rank 64 --seed 44 --steps 7500 --save-every 1500
```

Set `base=models/tworoom/base.pt` to train on the released base, and use the same base checkpoint for the corresponding adapter at evaluation time. The released Keepout run resumed its own optimizer at 12,000 updates with the same dataset. For a training smoke test, use small generated datasets, `--steps 1 --batch 1`, and fresh run directories.

## Domain Expansion baseline comparisons

The independent Full Domain Expansion and Source-Data-Free Domain Expansion experiments cover all four Cube skills and both TwoRoom skills, using the same frozen 256-case test panels and selected update budgets as the released adapters. The [baseline guide](baselines/domain_expansion/README.md) includes the method, complete success-rate table, training and evaluation commands, checkpoint downloads and detailed results. The twelve evaluated shared checkpoints and evaluation evidence are in the [Domain Expansion release](https://github.com/hakanmuluk/GanExpansion/releases/tag/v2.2.0-domain-expansion).

Each cell reports Base success / skill success over 256 held-out cases per task. The original comparator is re-evaluated on the same panel.

| Task | Updates per variant | Our Base + adapter | Full expansion | Source-data-free expansion |
|---|---:|---:|---:|---:|
| Cube Waypoint | 3,000 | 84.0% / 76.6% | 86.7% / 64.5% | 39.8% / 55.9% |
| Cube Keepout | 4,500 | 84.0% / 73.8% | 87.5% / 90.6% | 33.2% / 78.5% |
| Cube T-shape | 24,000 | 82.8% / 58.6% | 87.9% / 56.2% | 11.3% / 44.9% |
| Cube PushBox | 24,000 | 82.8% / 70.3% | 91.0% / 82.0% | 0.0% / 77.0% |
| TwoRoom Keepout | 16,500 | 100.0% / 76.6% | 100.0% / 70.3% | 100.0% / 91.0% |
| TwoRoom Waypoint | 7,500 | 100.0% / 70.7% | 100.0% / 78.5% | 100.0% / 86.3% |

```bash
python -m baselines.domain_expansion.fetch models
```

## Classical full-policy baseline comparisons

We trained twelve independent RGB policies across the same six skills to
compare **full fine-tuning of the released Base** with **training the same
architecture from scratch**. Both use the target demonstrations, the
original Base BicycleGAN objective, a 16-dimensional latent, batch size 8
and the released skill's update budget and seed. All policy parameters are
trainable. The training objective uses action reconstruction, latent-cycle
reconstruction, KL regularization and adversarial training. The spatial
instructions are visible in the marked RGB views. Each policy is evaluated
on both the Base and target task using the same final EMA checkpoint.

The 12 runs total 159,000 training updates. The following table reports
**Base success / target skill success**, each measured on 256 held-out cases.
The published reference methods were re-evaluated on the fine-tuning
run's GPU for each skill. Prior release results above are preserved.

| Task | Original Base | Scratch | Fine-tuning | Full expansion | Source-data-free expansion | Our Base + adapter |
|---|---:|---:|---:|---:|---:|---:|
| Cube Waypoint | 84.8% / 0.0% | 1.6% / 23.0% | 31.2% / 68.0% | 87.9% / 62.9% | 39.5% / 55.9% | 84.8% / 76.6% |
| Cube Keepout | 82.8% / 40.2% | 18.8% / 62.5% | 38.7% / 67.6% | 87.5% / 89.8% | 32.4% / 78.9% | 82.8% / 71.1% |
| Cube T-shape | 82.8% / 2.0% | 7.8% / 42.6% | 54.3% / 54.3% | 87.9% / 55.1% | 11.3% / 44.9% | 82.8% / 57.8% |
| Cube PushBox | 82.8% / 0.0% | 0.0% / 78.9% | 0.0% / 84.0% | 91.0% / 85.2% | 0.0% / 74.6% | 82.8% / 74.2% |
| TwoRoom Keepout | 100.0% / 40.6% | 97.3% / 91.8% | 100.0% / 73.4% | 100.0% / 70.3% | 100.0% / 91.0% | 100.0% / 76.6% |
| TwoRoom Waypoint | 100.0% / 9.8% | 100.0% / 84.0% | 100.0% / 87.1% | 100.0% / 78.5% | 100.0% / 86.3% | 100.0% / 70.7% |

![Target skill success across the six methods](baselines/classical/results/skill_acquisition.png)

![Base performance after skill acquisition](baselines/classical/results/base_retention.png)

Fine-tuning achieved higher observed target success on five of six skills.
Cube Waypoint had the largest transfer gain (+44.9 percentage points), and
TwoRoom Keepout showed negative transfer (−18.4 points). Fine-tuning reduced
Cube Base success by 28.5–82.8 points, while both TwoRoom runs retained 100%
standard Base success. Scratch Base scores measure generalization. The
adapter exceeded fine-tuning on four skills, with a mean target difference
of −1.2 points across the six skill comparisons. When Base and all skills
must remain available, the adapters reduce additional inference parameters
by 71.7% for Cube and 70.1% for TwoRoom versus independent full policies.

Five of the six target corpora matched the archived prior study byte for
byte. TwoRoom Waypoint used the original episode membership and demonstration
teachers, with a fixed reconstruction of 128 policy-teacher shards whose
historical bytes could not be reproduced. Both classical modes used the exact
same reconstructed dataset. The T-shape modes ran on different GPU models.
The detailed report includes these limitations, the matched per-case
intervals, strict TwoRoom results, model sizes and resource measurements.

- [Complete results and figures](baselines/classical/results/README.md)
- [Training, evaluation and reproducibility guide](baselines/classical/README.md)
- [Twelve checkpoints and evidence release](https://github.com/hakanmuluk/GanExpansion/releases/tag/v2.3.0-classical-baselines)

```bash
python -m baselines.classical.fetch models
python -m baselines.classical.evaluate --domain cube --task waypoint \
  --checkpoint models/classical/cube-waypoint-finetune.pt \
  --out runs/classical-evaluation/cube/waypoint/finetune
```

## Cube Waypoint ablations

We studied how low-rank adaptation, conditional style modulation, and the learned 16D skill latent contribute to Waypoint acquisition. Each variant uses the released frozen RGB Cube base and the same 1,021 original Waypoint demonstrations, with batch size 8, learning rate $5 \times 10^{-5}$, and 3,000 optimizer updates. Each is evaluated on the same 256 distinct held-out resets with the same episode latent draws. Training uses target demonstrations only. The full recipe retains reconstruction (10), latent-cycle (0.5), KL (0.005), adversarial (0.03), and frozen-policy preservation (0.1) weights, including the original warmup and adversarial ramp.

### LoRA rank sweep

The skill RGB encoder, private mapping, context network, and conditional modulation ranks (hidden 8, output 64) are held fixed. LoRA is applied at the generator input, four hidden blocks, and output. Rank 0 removes all LoRA matrices while retaining conditional modulation. The primary run uses seed 44 and the released rank-32 Waypoint checkpoint as its reference.

| LoRA rank | Success | Wilson 95% CI | Additional inference parameters |
|---:|---:|---:|---:|
| 0 | 169/256 (66.0%) | 60.0–71.5% | 647,168 |
| 1 | 157/256 (61.3%) | 55.2–67.1% | 655,056 |
| 4 | 158/256 (61.7%) | 55.6–67.5% | 678,720 |
| 8 | 167/256 (65.2%) | 59.2–70.8% | 710,272 |
| 16 | 185/256 (72.3%) | 66.5–77.4% | 773,376 |
| 32 (released) | 196/256 (76.6%) | 71.0–81.3% | 899,584 |
| 64 | **203/256 (79.3%)** | 73.9–83.8% | 1,152,000 |

![Waypoint success vs LoRA rank](waypoint_ablations/results/success_vs_rank.png)

Rank 64 achieved the highest observed success, adding 28.1% more adapter parameters than rank 32. The matched improvement was 2.7 percentage points (95% paired bootstrap CI −0.8 to +6.2), so the advantage remains uncertain. Rank 16 reached 72.3% with 14.0% fewer adapter parameters than rank 32. The sweep uses one training seed.

### Architecture comparison

- **Full (rank 32)** uses the marked RGB skill encoder, learned 16D replacement latent and LoRA together with conditional hidden and output scale/shift modulation.
- **Modulation only (rank 0)** retains the skill encoder, latent and conditional modulation while removing every LoRA update.
- **Input-conditioned LoRA (rank 32)** replaces conditional hidden/output modulation with a zero-initialized additive projection of the 128D skill context into the 768D input hidden representation. This retains access to the marked RGB cue and 16D skill latent.
- **Deterministic (rank 32)** uses a fixed zero native generator code and visual-only skill context. The private mapping, posterior encoder, KL and latent-cycle terms are removed. Reconstruction, adversarial and preservation losses remain active.

These four architectures were evaluated using three matched training seeds.

| Architecture | Seed 44 | Seed 45 | Seed 46 | Mean ± sample SD | Additional inference parameters |
|---|---:|---:|---:|---:|---:|
| Full (rank 32) | 196/256 (76.6%) | 186/256 (72.7%) | 199/256 (77.7%) | **75.7 ± 2.7%** | 899,584 |
| Modulation only | 169/256 (66.0%) | 178/256 (69.5%) | 174/256 (68.0%) | 67.8 ± 1.8% | 647,168 |
| Input-conditioned LoRA | 182/256 (71.1%) | 189/256 (73.8%) | 183/256 (71.5%) | 72.1 ± 1.5% | 920,576 |
| Deterministic | 183/256 (71.5%) | 172/256 (67.2%) | 179/256 (69.9%) | 69.5 ± 2.2% | 879,936 |

The full architecture averaged 7.8 percentage points more success than modulation only, 3.5 points more than input-conditioned LoRA, and 6.1 points more than the deterministic variant. Full beat modulation only and deterministic on all three seeds, and input-conditioned LoRA on two. These results support the combined adaptation and latent-training recipe for Cube Waypoint. The deterministic comparison measures the combined effect of the latent pathway and its associated training losses. The three training seeds give a limited estimate of training variability.

A separate seed-44 rank-32 reproduction reached 195/256 (76.2%) in 43.5 minutes with 1.09 GiB peak allocated CUDA tensor memory on an L4. All 18 evaluated checkpoints passed the frozen-base fingerprint and disabled-skill output equality checks.

See the [ablation guide](waypoint_ablations/README.md) for the exact input archive, commands to train and evaluate every variant, and the report generator. The [detailed results](waypoint_ablations/results/README.md) include confidence intervals, parameter breakdowns, training resources and matched trajectories. The [CSV](waypoint_ablations/results/results.csv), [JSON with matched outcomes](waypoint_ablations/results/results.json), and [checkpoint audit](waypoint_ablations/results/FINAL_AUDIT.json) cover all 18 runs.


## Latent sensitivity and successful trajectory diversity

We performed an inference-only study of the released 16D skill latents using the existing checkpoints. The three deterministic Waypoint checkpoints from the architectural ablation serve as trained references. The experiment includes **6,900 rollouts** (6,256 initial interventions and diversity rollouts, 132 interpolation rollouts, and 512 independent native-reference rollouts). The original Cube and TwoRoom success scores reproduce exactly. All 112 identical-code repeats reproduced their outcomes and trajectories.

### Cube Waypoint latent interventions

All conditions use the same 256 held-out Waypoint scenes. Gaussian scaling multiplies each original code by $\sigma$. Each fixed nonzero code is shared across all 256 scenes. Confidence intervals for individual conditions are Wilson intervals, and differences use paired scene-bootstrap intervals.

| Inference condition | Success | 95% CI | Paired change vs standard (percentage points) |
|---|---:|---:|---:|
| Standard Gaussian, σ = 1 | **196/256 (76.6%)** | 71.0–81.3% | 0.0 |
| Zero code | 184/256 (71.9%) | 66.1–77.0% | −4.7 [−9.0, −0.8] |
| Shared fixed codes (3 pooled) | 585/768 (76.2%) | 71.2–81.1% | −0.4 [−3.0, +2.2] |
| Gaussian, σ = 0.25 | 188/256 (73.4%) | 67.7–78.5% | −3.1 [−7.0, +0.4] |
| Gaussian, σ = 0.5 | 200/256 (78.1%) | 72.7–82.8% | +1.6 [−1.2, +4.3] |
| Gaussian, σ = 1.5 | 196/256 (76.6%) | 71.0–81.3% | 0.0 [−3.1, +3.1] |
| Gaussian, σ = 2 | 183/256 (71.5%) | 65.7–76.7% | −5.1 [−9.4, −0.8] |
| Trained deterministic (3 seeds pooled) | 534/768 (69.5%) | 64.6–74.3% | −7.0 [−11.2, −3.0] |

Pooled intervals use a scene bootstrap. Fixed RGB and recurrent-feature probes show that the active private skill code changes the generated action chunks, while the original Base code has zero influence with the skill enabled. Across 64 fixed Cube scenes, 17 had both successful and unsuccessful draws among 16 codes. Successful cube paths differed by a mean of 0.62 cm after arc-length alignment. The zero-code intervention reduced success, while Gaussian and fixed nonzero inference were statistically compatible. The trained deterministic reference changes both architecture and training objectives, so its results quantify their combined effect.

![Cube Waypoint latent scale experiment](latent_analysis/results/figures/figure1_cube_latent_sensitivity.png)

### TwoRoom successful navigation modes

We selected 64 evaluation scenes per task (32 same-room and 32 cross-room) before evaluating 16 Gaussian codes per scene. The route analysis focuses on cross-room scenes where both doorways are geometrically feasible under the task constraint, independently of the policy outcomes. Strict success requires zero native wall or border contacts.

| Task | Both-door eligible cross-room scenes | Both successful single-crossing routes | Both strictly successful single-crossing routes | Mean successful route entropy (bits) |
|---|---:|---:|---:|---:|
| Waypoint | 32 | 5/32 (15.6%) | 1/32 (3.1%) | 0.147 [0.038, 0.276] |
| Keepout | 22 | 12/22 (54.5%) | 6/22 (27.3%) | 0.389 [0.235, 0.553] |

Entropy uses scenes with observed successful crossings (26 Waypoint, 22 Keepout). Both tasks exhibit distinct successful doorway choices within some identical initial scenes. In two illustrative outcome-selected scenes, all 11 sampled interpolation coefficients reached task success for both linear and spherical paths, with switches between the two successful doorways. Strict success varied at intermediate coefficients. The interpolation samples are qualitative evidence, and 16 draws may miss rare modes.

![TwoRoom predefined and illustrative route diversity](latent_analysis/results/figures/figure3_tworoom_routes.png)

### Reproduce the latent study

The [experiment guide](latent_analysis/README.md) describes the exact design, CPU-only analysis, frozen plans, and GPU inference commands. The [detailed report](latent_analysis/results/REPORT.md), [paper subsection](latent_analysis/results/PAPER_SUBSECTION.md), [summary JSON](latent_analysis/results/summary.json), [per-episode CSV](latent_analysis/results/episodes.csv), [scene results](latent_analysis/results/scenes.csv), and [all figures (PDF)](latent_analysis/results/figures/ALL_FIGURES.pdf) contain the complete findings. The [GitHub release](https://github.com/hakanmuluk/GanExpansion/releases/tag/v2.4.0-latent-sensitivity) contains the exact three deterministic checkpoints and frozen plans with checksums. The full raw traces are retained in the project archive and can be supplied as an asset mirror. The original per-episode and per-scene results are included in the repository.

```bash
python -m latent_analysis.fetch all  # frozen plans and deterministic ablation weights
python -m latent_analysis.check_analysis
# With the verified raw-trace asset mirror, reproduce the CPU analysis:
python -m latent_analysis.fetch evidence --from-dir /path/to/asset-mirror
python -m latent_analysis.analyze --archive data/latent_sensitivity \
  --out data/latent_sensitivity/report
```

The CPU analysis and figure generation use the original raw rollout archive. The GPU replay instructions in the experiment guide keep independent results in a separate directory and use the original pinned native benchmark implementation.
