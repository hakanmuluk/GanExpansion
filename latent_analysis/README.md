# Latent sensitivity and successful trajectory diversity

This inference-only experiment uses the released RGB Cube Waypoint and both TwoRoom adapters. It also evaluates the three rank-32 deterministic Cube Waypoint checkpoints from the [architecture ablation](../waypoint_ablations/README.md). All models keep their existing training weights. The study contains 6,256 initial rollouts, 132 latent interpolations, and 512 independent native-reference rollouts across frozen held-out scenes. The reference success outcomes reproduced the published benchmarks exactly.

Read the [detailed results](results/REPORT.md), [paper-ready subsection](results/PAPER_SUBSECTION.md), [combined figures PDF](results/figures/ALL_FIGURES.pdf), and [verification record](results/FINAL_VERIFICATION.json). The [summary JSON](results/summary.json), [intervention metrics](results/cube_interventions.csv), [per-scene metrics](results/scenes.csv), [episode outcomes](results/episodes.csv), [fixed context probes](results/fixed_context_probes.csv), [identical-code controls](results/repeat_controls.csv), and [interpolation outcomes](results/interpolation_episodes.csv) are included in the repository.

## Design

- Cube evaluates each of the 256 held-out Waypoint scenes with the original Gaussian, zero, three shared nonzero codes, four scaled Gaussian variants, and three separately trained deterministic checkpoints. The scaled variants reuse the original latent direction. An independently fixed subset of 64 scenes receives 16 private-code draws each.
- TwoRoom evaluates 64 independently selected scenes per task (32 same-room and 32 cross-room), with 16 draws per scene. Both-door feasibility is computed from native map geometry independently of policy success. Routes use completed room crossings, and strict success additionally requires zero native wall/border contacts.
- Both visual encoders' actual recurrent features are held fixed for direct action sensitivity probes. The active private 16D code replaces the original Base code. A disabled skill returns the original Base policy. The deterministic comparison removes the private mapping and associated training objectives, while the zero/fixed/scaled interventions change only inference inputs.
- Identical-latent rollouts, matched input fingerprints, scene-level bootstrap intervals, and paired case outcomes distinguish direct sensitivity from simulator variability. Linear and spherical interpolations at eleven coefficients explore predefined and explicitly outcome-selected examples.

## Download the frozen study

The [latent sensitivity release](https://github.com/hakanmuluk/GanExpansion/releases/tag/v2.4.0-latent-sensitivity) contains the exact frozen plans and verification metadata and deterministic checkpoint seeds 44, 45, and 46. The original raw native trajectory/action records are retained in the project archive and available through a verified local asset mirror. The original stochastic checkpoints remain available from the [RGB Cube](../README.md#set-up-and-download-assets) and [TwoRoom](../README.md#download-and-run-the-tworoom-checkpoints) downloaders. Every released file and archive member has a byte count and SHA-256 in [assets.json](assets.json).

From the repository root, use Python 3.12 or newer. The downloader uses the standard library and the existing release fetch utilities.

```bash
# Frozen inputs (approximately 1.1 MB download)
python -m latent_analysis.fetch inputs
# Deterministic ablation weights (approximately 75 MB download)
python -m latent_analysis.fetch checkpoints
# Or fetch all public assets together
python -m latent_analysis.fetch all
# With the project archive mirror (inputs and raw traces)
python -m latent_analysis.fetch evidence --from-dir /path/to/asset-mirror
```

Files are verified and extracted into `data/latent_sensitivity/`. A repeated request validates the existing bytes. `--root PATH` selects a different writable study directory. `--from-dir PATH` uses an existing release asset mirror with the same SHA-256 checks.

## Reproduce the analysis on CPU

```bash
python -m pip install numpy scipy shapely matplotlib pillow
python -m latent_analysis.fetch evidence --from-dir /path/to/asset-mirror
python -m latent_analysis.check_analysis
study="$PWD/data/latent_sensitivity"
python -m latent_analysis.analyze --archive "$study" --out "$study/report"
python -m latent_analysis.figures --archive "$study" --report "$study/report" \
  --out "$study/report/figures"
python -m latent_analysis.report --archive "$study" --report "$study/report"
# Combine the six standalone vector figures (Poppler).
pdfunite "$study"/report/figures/figure*.pdf "$study/report/figures/ALL_FIGURES.pdf"
python -m latent_analysis.verify_delivery --archive "$study" --report "$study/report" \
  --out "$study/FINAL_VERIFICATION.json"
```

We generated the archived analysis using NumPy 2.x, SciPy 1.17.1, Shapely 2.2.0, and Matplotlib 3.11.2. Rendering backends and numeric library versions can change derived file bytes. The archived raw files are preserved exactly. The local mirror includes `latent-sensitivity-inputs.tar.gz` and `latent-sensitivity-raw-traces.tar.gz` with their original checksums. This CPU workflow requires neither the model checkpoints nor a simulator. All reported uncertainty uses a scene-level bootstrap, with Wilson intervals for individual 256-scene benchmark rates.

## Replay the inference experiments on GPU

The original experiment used a Linux NVIDIA L4, CUDA PyTorch 2.14.1+cu130, the repository commit `083c322e833ec4c952e9838be0eca592faf46c55`, and the stable-worldmodel commit `21446f1ede6d5284e981bd7b47f432b994e6d812`. [The released asset catalog](assets.json) identifies every deterministic checkpoint. The fetched `inputs/preflight.json` records the original runtime, checkpoint identities, and verified policy configurations.

Install CUDA PyTorch, Git, `uv`, and EGL as in the main README. The bootstrap keeps a separate checkout of the exact original evaluation implementation and fetches the original stochastic policies. The new inference wrappers use that pinned native implementation. Use a fresh output root to reproduce the rollouts independently of the published raw traces.

```bash
export GANEXPANSION_LATENT_ROOT="$PWD/data/latent_sensitivity/replay"
python -m latent_analysis.fetch inputs --root "$GANEXPANSION_LATENT_ROOT"
python -m latent_analysis.fetch checkpoints --root "$GANEXPANSION_LATENT_ROOT"
bash latent_analysis/bootstrap.sh
bash latent_analysis/run_study.sh cube 1 preflight
# Optional smoke test, one frozen scene batch
bash latent_analysis/run_study.sh cube 1 initial --limit-batches 1
# Full initial interventions and within-scene draws
bash latent_analysis/run_study.sh cube 6 initial
bash latent_analysis/run_study.sh tworoom 3 initial
# Frozen interpolation plans use the original selected endpoint codes
bash latent_analysis/run_study.sh cube 4 interpolation
bash latent_analysis/run_study.sh tworoom 3 interpolation
```

Change the worker count according to RAM and GPU capacity. Each worker runs a native simulator instance. Repeated commands resume complete verified scene batches and recalculate incomplete batches. Each scene writes a JSON record and one compressed NPZ, paired by plan hash and array hash. The Cube smoke run above is a resumable subset of the full run. The initial and interpolation batches preserve the original per-episode latent draws, RGB observations, simulation resets, eight-control execution horizon, and scoring. The analysis can be rerun on the replay directory once the independent TwoRoom native references have also been collected.

```bash
cd "$GANEXPANSION_LATENT_ROOT/repo"
source .venv/bin/activate
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=1
for task in waypoint keepout; do
  python -m tworoom_rgb.benchmark --task "$task" \
    --protocol cases/tworoom-256-confirmation.json --split heldout \
    --base models/tworoom/base.pt --checkpoint "models/tworoom/$task.pt" \
    --out "$GANEXPANSION_LATENT_ROOT/runs/reference/tworoom/$task.json"
done
```

The frozen interpolation endpoints are selected using successful examples in the original run. To regenerate the selection from the raw outcomes, return to the publication checkout first and run the following commands using a separate output directory for regenerated plans.

```bash
study="$PWD/data/latent_sensitivity"
mkdir -p "$study/regenerated"
python -m latent_analysis.plan --cube-protocol "$study/inputs/cube_test_protocol.json" \
  --tworoom-protocol "$study/inputs/tworoom_confirmation.json" \
  --out "$study/regenerated/plan.json"
python -m latent_analysis.geometry --protocol "$study/inputs/tworoom_confirmation.json" \
  --out "$study/regenerated/geometry_feasibility.json"
python -m latent_analysis.interpolate --archive "$study" --domain cube \
  --out "$study/regenerated/interpolation_cube_plan.json"
python -m latent_analysis.interpolate --archive "$study" --domain tworoom \
  --out "$study/regenerated/interpolation_tworoom_plan.json"
```

Use the original downloaded plans for the reference replay. A hardware-dependent outcome change can also change the outcome-selected interpolation endpoints.

## Raw record format

The downloaded `runs/initial/` contains 384 scene batches, `runs/interpolation/` contains six batches, and `runs/reference/` contains the native TwoRoom evaluations. JSON records preserve the private and Base latent values, seed, initial observation hashes, outcomes, geometry, and fixed-observation action probes. NPZ arrays are in the same row order, padded with NaN after the final valid step. `cube`, `ee`, and `positions` contain `steps + 1` positions including the initial state. `chunks` contains `ceil(steps/8)` generated `16 × 5` action chunks. The first eight actions are executed per chunk, truncated on termination. TwoRoom uses only the first two action coordinates. The Cube path length and minimum waypoint distance include all native MuJoCo substeps. The recorded position arrays contain control-step samples. Task geometry is used in simulator checks and post-hoc analysis, keeping policy inference confined to RGB and latent codes.

The original raw hashes live in `inputs/raw_remote_SHA256SUMS`. `verify_delivery` verifies all 782 raw files, the outcome counts, repeated-latent controls, reference reproductions, and figure dimensions. The input release includes the exact frozen geometry classification and historical ablation results for the comparisons.
