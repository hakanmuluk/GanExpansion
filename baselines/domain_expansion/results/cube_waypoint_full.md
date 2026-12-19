# Cube Base → Waypoint Domain Expansion

Both expanded tasks use the same shared checkpoint. The published test protocol supplies 256 held-out cases per task.

| Arm | Success | Wilson 95% interval | Eval seconds |
|---|---:|---:|---:|
| Original Base | 215/256 (84.0%) | 79.0–88.0% | 109.4 |
| Original Base on Waypoint | 0/256 (0.0%) | 0.0–1.5% | 117.3 |
| Pretrained policy with base projection | 211/256 (82.4%) | 77.3–86.6% | 102.3 |
| Pretrained policy with Waypoint projection | 0/256 (0.0%) | 0.0–1.5% | 167.2 |
| Expanded policy on Base | 222/256 (86.7%) | 82.0–90.3% | 99.4 |
| Expanded policy on Waypoint | 165/256 (64.5%) | 58.4–70.1% | 123.6 |
| Released Waypoint adapter | 196/256 (76.6%) | 71.0–81.3% | 162.6 |

The Waypoint benchmark requires a waypoint visit and a stable placement at the goal.

| Waypoint arm | Visited | Placed | Visited only | Placed only | Neither |
|---|---:|---:|---:|---:|---:|
| Original Base on Waypoint | 0 | 227 | 0 | 227 | 29 |
| Pretrained policy with Waypoint projection | 0 | 2 | 0 | 2 | 254 |
| Expanded policy on Waypoint | 166 | 207 | 1 | 42 | 48 |
| Released Waypoint adapter | 199 | 225 | 3 | 29 | 28 |

Absolute Base forgetting was -2.73 percentage points. Base retention was 103.3% of the original success rate. The mean success across the two tasks was 75.6%.

| Paired contrast | Delta, pp | Paired bootstrap 95%, pp | Exact McNemar p |
|---|---:|---:|---:|
| projection change | -1.56 | -4.69 to +1.56 | 0.4545 |
| additional training change | +4.30 | +0.00 to +8.59 | 0.080143 |
| overall base change | +2.73 | -1.56 to +7.03 | 0.28104 |
| waypoint gain vs original | +64.45 | +58.59 to +70.31 | 4.2764e-50 |
| waypoint gain vs untrained | +64.45 | +58.59 to +70.31 | 4.2764e-50 |
| waypoint delta vs released | -12.11 | -18.36 to -5.86 | 0.00030316 |

The run used 3,000 joint updates on NVIDIA L4, processed 24,000 target and 24,000 source episode draws, at batch 8 per domain with target seed 44, and took 76.8 training minutes. Peak allocated GPU memory was 1.04 GiB. Source replay occupied 6.63 GiB.

Deployment uses 3,850,768 parameters and a 14.7 MiB checkpoint. Training updates 4,085,808 shared vision, synthesis, and posterior parameters and 2,118,146 critic parameters. It temporarily retains a frozen teacher of 14.7 MiB. Each reserved direction stores 512 bytes plus its skill assignment and shift.

The smallest singular value was 1.34086. Before training, the median normalized action RMSE from Base projection was 0.00017, and the median RMSE from the original +20 shift was 0.09682.

The target data are the 1,021 byte-verified archived Waypoint demonstrations. Source replay used the 7,860 original Base demonstrations.
Reported confidence intervals quantify scene sampling for this fixed training run. The compute budget includes extra source training and replay alignment.

The exact per-reset outcomes and evaluated weight identities are kept beside the evaluation summaries.

The Base RGB was reconstructed by replaying the original scenes and recorded controls. The historical rendered Base files were unavailable for a byte-level comparison.

| Batch-one GPU policy | Median RGB-to-action latency | P95 |
|---|---:|---:|
| original base | 3.03 ms | 3.08 ms |
| expanded base | 3.03 ms | 3.15 ms |
| expanded waypoint | 3.08 ms | 3.16 ms |
This timing excludes rendering and simulator steps.

The archived released Waypoint adapter log recorded 133.6 minutes at update 3,000. That run used the original frozen-base visual cache and no source replay. The wall-clock times come from separate training sessions.
