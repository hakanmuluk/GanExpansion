# Cube Waypoint — matched LoRA and architectural ablations

All primary runs used the exact released frozen Cube Base and 1,021 original training demonstrations, batch 8, seed 44, and the raw policy at update 3,000. No Base demonstrations or held-out checkpoint selection were used. Each score uses the same 256 held-out resets and latent draws. The reference is the original released rank-32 checkpoint, re-evaluated with the same protocol.

Wilson intervals quantify evaluation-case uncertainty. Paired differences use 20,000 resamples of matched scenes.

## Rank sweep and all variants

| Variant | Waypoint success | Wilson 95% CI (%) | Difference vs full (pp), paired 95% CI | Additional inference parameters |
|---|---:|---:|---:|---:|
| Modulation only (r=0) | 169/256 (66.0%) | 60.0–71.5 | -10.5 [-16.0, -5.1] | 647,168 |
| Rank 1 | 157/256 (61.3%) | 55.2–67.1 | -15.2 [-21.1, -9.4] | 655,056 |
| Rank 4 | 158/256 (61.7%) | 55.6–67.5 | -14.8 [-20.7, -9.0] | 678,720 |
| Rank 8 | 167/256 (65.2%) | 59.2–70.8 | -11.3 [-16.4, -6.2] | 710,272 |
| Rank 16 | 185/256 (72.3%) | 66.5–77.4 | -4.3 [-8.6, +0.0] | 773,376 |
| Full (r=32) | 196/256 (76.6%) | 71.0–81.3 | +0.0 [+0.0, +0.0] | 899,584 |
| Rank 64 | 203/256 (79.3%) | 73.9–83.8 | +2.7 [-0.8, +6.2] | 1,152,000 |
| Deterministic | 183/256 (71.5%) | 65.7–76.7 | -5.1 [-10.2, +0.0] | 879,936 |
| Input-conditioned LoRA | 182/256 (71.1%) | 65.3–76.3 | -5.5 [-10.5, -0.8] | 920,576 |

![Success vs rank](success_vs_rank.png)

![Success vs deployed parameters](success_vs_inference_parameters.png)

![Training convergence](training_convergence_ranks.png)

## Architectural comparison

| Variant | Waypoint success | Wilson 95% CI (%) | Difference vs full (pp), paired 95% CI | Additional inference parameters |
|---|---:|---:|---:|---:|
| Full (r=32) | 196/256 (76.6%) | 71.0–81.3 | +0.0 [+0.0, +0.0] | 899,584 |
| Modulation only (r=0) | 169/256 (66.0%) | 60.0–71.5 | -10.5 [-16.0, -5.1] | 647,168 |
| Input-conditioned LoRA | 182/256 (71.1%) | 65.3–76.3 | -5.5 [-10.5, -0.8] | 920,576 |
| Deterministic | 183/256 (71.5%) | 65.7–76.7 | -5.1 [-10.2, +0.0] | 879,936 |

## Architecture and parameter accounting

The released model uses rank-32 LoRA at the generator input, all four hidden blocks and output. Raw LowRank updates are W_up W_down x, without rank-dependent alpha/r scaling. Down matrices use PyTorch Linear initialization and the up matrices start at zero. Conditional modulation rank remains 8 and output modulation rank remains 64 throughout the sweep. The skill encoder, style/context dimensions and frozen native 128D W mapping stay fixed. Input-conditioned LoRA uses a zero-initialized additive projection from 128D context to the 768D initial hidden representation, preserving marked visual and 16D skill-latent access. It removes all additional hidden and output scale/shift modules. Deterministic mode fixes the frozen generator input code to zero, removes the private mapping and posterior encoder, and removes latent inputs from the context network. Its reconstruction, adversarial and neutral-latent preservation terms remain active. KL and latent-cycle terms are zero.

| Variant | Visual encoder | Private mapping | Context | LoRA | Hidden modulation | Output modulation | Input projection | Extra inference | Posterior encoder | Discriminator | Total trainable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Modulation only (r=0) | 500,032 | 9,408 | 59,648 | 0 | 59,424 | 18,656 | 0 | 647,168 | 368,288 | 1,169,665 | 2,185,121 |
| Rank 1 | 500,032 | 9,408 | 59,648 | 7,888 | 59,424 | 18,656 | 0 | 655,056 | 368,288 | 1,169,665 | 2,193,009 |
| Rank 4 | 500,032 | 9,408 | 59,648 | 31,552 | 59,424 | 18,656 | 0 | 678,720 | 368,288 | 1,169,665 | 2,216,673 |
| Rank 8 | 500,032 | 9,408 | 59,648 | 63,104 | 59,424 | 18,656 | 0 | 710,272 | 368,288 | 1,169,665 | 2,248,225 |
| Rank 16 | 500,032 | 9,408 | 59,648 | 126,208 | 59,424 | 18,656 | 0 | 773,376 | 368,288 | 1,169,665 | 2,311,329 |
| Full (r=32) | 500,032 | 9,408 | 59,648 | 252,416 | 59,424 | 18,656 | 0 | 899,584 | 368,288 | 1,169,665 | 2,437,537 |
| Rank 64 | 500,032 | 9,408 | 59,648 | 504,832 | 59,424 | 18,656 | 0 | 1,152,000 | 368,288 | 1,169,665 | 2,689,953 |
| Deterministic | 500,032 | 0 | 49,408 | 252,416 | 59,424 | 18,656 | 0 | 879,936 | 0 | 1,169,665 | 2,049,601 |
| Input-conditioned LoRA | 500,032 | 9,408 | 59,648 | 252,416 | 0 | 0 | 99,072 | 920,576 | 368,288 | 1,169,665 | 2,458,529 |

![Parameter breakdown](parameter_breakdown.png)

## Training resources

| Variant | Training minutes | Peak allocated GPU memory (GiB) | Checkpoint size (MiB) | Base fingerprint and gate-off |
|---|---:|---:|---:|---|
| Modulation only (r=0) | 43.0 | 1.08 | 24.13 | verified, bitwise equal |
| Rank 1 | 43.7 | 1.08 | 24.17 | verified, bitwise equal |
| Rank 4 | 43.3 | 1.08 | 24.26 | verified, bitwise equal |
| Rank 8 | 43.5 | 1.08 | 24.38 | verified, bitwise equal |
| Rank 16 | 43.2 | 1.09 | 24.62 | verified, bitwise equal |
| Full (r=32) | 133.6 | 1.09 (reproduction) | 25.10 | verified, bitwise equal |
| Rank 64 | 43.5 | 1.09 | 26.06 | verified, bitwise equal |
| Deterministic | 42.5 | 1.08 | 23.61 | verified, bitwise equal |
| Input-conditioned LoRA | 43.3 | 1.09 | 25.17 | verified, bitwise equal |

The separate same-seed rank-32 reproduction reached 195/256 (76.2%). Its duration was 43.5 minutes and peak allocated GPU memory 1.09 GiB. It supplies a measured resource comparison; the primary reference remains the released checkpoint.

## Matched qualitative trajectories

Case indices 0, 64, 128, and 192 and the six representative variants were fixed in the experiment plan before training. The plots use cube positions only for reporting; policies see RGB and their allowed latent inputs. Circles mark the waypoint projection, dots mark starts, stars mark goals, and crosses mark final positions.

![Matched trajectories](matched_trajectories.png)

## Scientific interpretation

The highest observed success among tested ranks was rank 64 (203/256, 79.3%). Rank 16 used 773,376 additional inference parameters (14.0% fewer than rank 32) and reached 72.3%. Rank 64 added 252,416 parameters (28.1% more) for a paired change of +2.7 points, with a 95% interval of -0.8 to +6.2. The gain at the top of the tested range is uncertain on this panel. The single-seed rank sweep cannot establish a universal saturation threshold.

Removing LoRA while retaining modulation changed success by -10.5 percentage points. The simpler input-conditioned LoRA changed success by -5.5 points while adding 20,992 deployed parameters relative to full. These comparisons preserve the observed skill cue and explicitly count the replacement projection.

The combined policy outperformed both individual architectural variants in this seed, consistent with complementary contributions. The confidence intervals and any additional seed comparisons determine how robust that observation is.

The deterministic ablation changed success by -5.1 points while removing 19,648 deployed parameters and the 368,288-parameter training posterior. The measured effect combines the latent pathway and its associated training losses.

## Additional matched training seeds

| Architecture | Seed 44 | Seed 45 | Seed 46 | Mean (%) | Sample SD across training seeds (pp) | Mean paired difference vs full (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Full (r=32) | 76.6% | 72.7% | 77.7% | 75.7 | 2.7 | +0.0 |
| Modulation only (r=0) | 66.0% | 69.5% | 68.0% | 67.8 | 1.8 | -7.8 |
| Input-conditioned LoRA | 71.1% | 73.8% | 71.5% | 72.1 | 1.5 | -3.5 |
| Deterministic | 71.5% | 67.2% | 69.9% | 69.5 | 2.2 | -6.1 |

The training-seed sample SD is separate from the Wilson and paired bootstrap intervals over evaluation episodes. Three seeds provide limited estimates of training variability.

Modulation only (r=0) had paired changes of -10.5, -3.1, -9.8 points for seeds 44–46, with a mean of -7.8 points and a training-seed sample SD of 4.1 points. The full model had higher success in 3 of the three matched seeds.

Input-conditioned LoRA had paired changes of -5.5, +1.2, -6.2 points for seeds 44–46, with a mean of -3.5 points and a training-seed sample SD of 4.1 points. The full model had higher success in 2 of the three matched seeds.

Deterministic had paired changes of -5.1, -5.5, -7.8 points for seeds 44–46, with a mean of -6.1 points and a training-seed sample SD of 1.5 points. The full model had higher success in 3 of the three matched seeds.

## Reproducibility and deviations

Both GPUs verified all 451 original HDF5 hashes and the same frozen Base, reference, target membership, and benchmark protocol. The released rank-32 training log is truncated at its originally selected raw 3,000-update checkpoint. New runs save periodic optimizer snapshots for recovery. The frozen Base fingerprint and numerical equality with the skill disabled were checked for every checkpoint. All other domains and skill composition are outside this study.

Training time includes the original data-loading and frozen feature cache behavior. CUDA peak records are allocated tensor bytes, measured within training; they exclude external renderer memory. No full-run historical peak was available for the original released rank-32 checkpoint. The new training variants use the same optimizer, learning rate, and target exposure as the original reference. Initialization follows the original low-rank convention, so the number of sampled initialization values varies with rank.
