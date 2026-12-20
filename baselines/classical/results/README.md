# Classical full-policy baselines

Both classical modes use the original published Base BicycleGAN recipe, the same target corpus per skill, released seed, batch eight and final update budget. Fine-tuning initializes the complete released Base including its training posterior and discriminator. Scratch uses the original random initialization and deterministic visual widening. Adam and schedule/RNG state start fresh. Both use the marked target RGB history, native style modulation and 16D latent, with no additional architecture or preservation losses. EMA visual and generator weights are evaluated at the fixed budget.

## Fixed-panel results

The reference columns use current-hardware re-evaluations on the fine-tuning GPU for each skill (or the scratch GPU if that is the only completed run). Prior reference scores remain available in results.json. Each cell reports Base / target success. Forgetting and adapter-gain contrasts use the corresponding classical run’s GPU. Scratch Base performance is a generalization diagnostic.

| Domain and skill | Original Base | Scratch | Fine-tuning | Full Domain Expansion | Source-data-free Domain Expansion | Our adapter |
|---|---:|---:|---:|---:|---:|---:|
| Cube waypoint | 217/256 (84.8%) / 0/256 (0.0%) | 4/256 (1.6%) / 59/256 (23.0%) | 80/256 (31.2%) / 174/256 (68.0%) | 225/256 (87.9%) / 161/256 (62.9%) | 101/256 (39.5%) / 143/256 (55.9%) | 217/256 (84.8%) / 196/256 (76.6%) |
| Cube keepout | 212/256 (82.8%) / 103/256 (40.2%) | 48/256 (18.8%) / 160/256 (62.5%) | 99/256 (38.7%) / 173/256 (67.6%) | 224/256 (87.5%) / 230/256 (89.8%) | 83/256 (32.4%) / 202/256 (78.9%) | 212/256 (82.8%) / 182/256 (71.1%) |
| Cube tshape | 212/256 (82.8%) / 5/256 (2.0%) | 20/256 (7.8%) / 109/256 (42.6%) | 139/256 (54.3%) / 139/256 (54.3%) | 225/256 (87.9%) / 141/256 (55.1%) | 29/256 (11.3%) / 115/256 (44.9%) | 212/256 (82.8%) / 148/256 (57.8%) |
| Cube pushbox | 212/256 (82.8%) / 0/256 (0.0%) | 0/256 (0.0%) / 202/256 (78.9%) | 0/256 (0.0%) / 215/256 (84.0%) | 233/256 (91.0%) / 218/256 (85.2%) | 0/256 (0.0%) / 191/256 (74.6%) | 212/256 (82.8%) / 190/256 (74.2%) |
| TwoRoom keepout | 256/256 (100.0%) / 104/256 (40.6%) | 249/256 (97.3%) / 235/256 (91.8%) | 256/256 (100.0%) / 188/256 (73.4%) | 256/256 (100.0%) / 180/256 (70.3%) | 256/256 (100.0%) / 233/256 (91.0%) | 256/256 (100.0%) / 196/256 (76.6%) |
| TwoRoom waypoint | 256/256 (100.0%) / 25/256 (9.8%) | 256/256 (100.0%) / 215/256 (84.0%) | 256/256 (100.0%) / 223/256 (87.1%) | 256/256 (100.0%) / 201/256 (78.5%) | 256/256 (100.0%) / 221/256 (86.3%) | 256/256 (100.0%) / 181/256 (70.7%) |

## TwoRoom strict and room-specific success

| Skill | Method | Base strict /256 | Skill strict /256 | Skill same room /128 | Skill cross room /128 |
|---|---|---:|---:|---:|---:|
| keepout | Original Base | 213 | 74 | 34 | 70 |
| keepout | Full Domain Expansion | 221 | 156 | 100 | 80 |
| keepout | Source-data-free Domain Expansion | 210 | 218 | 113 | 120 |
| keepout | Our adapter | 213 | 169 | 98 | 98 |
| keepout | Fine-tuning | 238 | 160 | 96 | 92 |
| keepout | Scratch | 191 | 215 | 120 | 115 |
| waypoint | Original Base | 213 | 21 | 14 | 11 |
| waypoint | Full Domain Expansion | 217 | 174 | 104 | 97 |
| waypoint | Source-data-free Domain Expansion | 210 | 190 | 112 | 109 |
| waypoint | Our adapter | 213 | 155 | 100 | 81 |
| waypoint | Fine-tuning | 228 | 196 | 112 | 111 |
| waypoint | Scratch | 218 | 183 | 108 | 107 |

## Matched effects

| Skill | Contrast | Change (pp) | 95% paired bootstrap interval (pp) |
|---|---|---:|---:|
| cube waypoint | Forgetting (current Base − fine-tuned Base) | +53.52 | +46.88 to +60.16 |
| cube waypoint | Adapter gain over finetune | +8.59 | +2.73 to +14.45 |
| cube waypoint | Adapter gain over scratch | +53.52 | +46.88 to +60.16 |
| cube waypoint | Transfer gain (fine-tuned − scratch target) | +44.92 | +37.89 to +51.56 |
| cube keepout | Forgetting (current Base − fine-tuned Base) | +44.14 | +37.50 to +51.17 |
| cube keepout | Adapter gain over finetune | +3.52 | -2.73 to +10.16 |
| cube keepout | Adapter gain over scratch | +8.59 | +1.56 to +15.62 |
| cube keepout | Transfer gain (fine-tuned − scratch target) | +5.08 | -1.56 to +11.72 |
| cube tshape | Forgetting (current Base − fine-tuned Base) | +28.52 | +21.09 to +35.94 |
| cube tshape | Adapter gain over finetune | +3.52 | -5.08 to +12.11 |
| cube tshape | Adapter gain over scratch | +14.84 | +6.64 to +22.66 |
| cube tshape | Transfer gain (fine-tuned − scratch target) | +11.72 | +2.73 to +20.70 |
| cube pushbox | Forgetting (current Base − fine-tuned Base) | +82.81 | +78.12 to +87.11 |
| cube pushbox | Adapter gain over finetune | -9.77 | -15.62 to -3.91 |
| cube pushbox | Adapter gain over scratch | -4.69 | -10.94 to +1.56 |
| cube pushbox | Transfer gain (fine-tuned − scratch target) | +5.08 | -0.39 to +10.55 |
| tworoom keepout | Forgetting (current Base − fine-tuned Base) | +0.00 | +0.00 to +0.00 |
| tworoom keepout | Adapter gain over finetune | +3.12 | -3.91 to +10.16 |
| tworoom keepout | Adapter gain over scratch | -15.23 | -21.48 to -8.98 |
| tworoom keepout | Transfer gain (fine-tuned − scratch target) | -18.36 | -24.61 to -12.11 |
| tworoom waypoint | Forgetting (current Base − fine-tuned Base) | +0.00 | +0.00 to +0.00 |
| tworoom waypoint | Adapter gain over finetune | -16.41 | -21.48 to -11.72 |
| tworoom waypoint | Adapter gain over scratch | -13.28 | -17.97 to -8.59 |
| tworoom waypoint | Transfer gain (fine-tuned − scratch target) | +3.12 | +0.00 to +6.25 |

The comparison CSV contains Wilson 95% intervals and TwoRoom strict, same-room and cross-room success counts. Per-case results are in per_case.csv. Paired intervals use 20,000 resamples of matched reset cases.

## Training and deployment resources

| Skill | Mode | GPU | Updates | Minutes | Peak allocated GiB | Full trainable | Deployed | Inference checkpoint MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cube waypoint | finetune | NVIDIA L4 | 3,000 | 81.0 | 0.79 | 5,180,081 | 3,850,768 | 14.71 |
| cube waypoint | scratch | NVIDIA L4 | 3,000 | 60.2 | 0.79 | 5,180,081 | 3,850,768 | 14.71 |
| cube keepout | finetune | NVIDIA A100-SXM4-80GB | 4,500 | 109.0 | 11.58 | 5,180,081 | 3,850,768 | 14.71 |
| cube keepout | scratch | NVIDIA A100-SXM4-80GB | 4,500 | 103.4 | 11.58 | 5,180,081 | 3,850,768 | 14.71 |
| cube tshape | finetune | NVIDIA A100-SXM4-80GB | 24,000 | 458.6 | 8.90 | 5,180,081 | 3,850,768 | 14.71 |
| cube tshape | scratch | NVIDIA L4 | 24,000 | 371.2 | 0.80 | 5,180,081 | 3,850,768 | 14.71 |
| cube pushbox | finetune | NVIDIA A100-SXM4-80GB | 24,000 | 581.5 | 13.44 | 5,180,081 | 3,850,768 | 14.71 |
| cube pushbox | scratch | NVIDIA A100-SXM4-80GB | 24,000 | 464.6 | 13.44 | 5,180,081 | 3,850,768 | 14.71 |
| tworoom keepout | finetune | NVIDIA L4 | 16,500 | 103.9 | 2.83 | 5,180,081 | 3,850,768 | 14.71 |
| tworoom keepout | scratch | NVIDIA L4 | 16,500 | 105.8 | 2.83 | 5,180,081 | 3,850,768 | 14.71 |
| tworoom waypoint | finetune | NVIDIA L4 | 7,500 | 68.3 | 3.86 | 5,180,081 | 3,850,768 | 14.72 |
| tworoom waypoint | scratch | NVIDIA L4 | 7,500 | 78.3 | 3.86 | 5,180,081 | 3,850,768 | 14.72 |

Full fine-tuning can overwrite the Base with no added persistent parameters. Retaining Base and each skill through independent checkpoints requires one full deployed policy per skill in both classical modes. Adapters share the Base and retain only additional inference tensors. The efficiency CSV records serialized storage, measured inference latency and training hardware. Inference latency was measured during the experiments on the listed devices, with possible concurrent GPU load.

| Domain | Retained skills | Added independent-policy parameters | Added adapter parameters | Reduction in added parameters |
|---|---:|---:|---:|---:|
| Cube | 4 | 15,403,072 | 4,355,584 | 71.7% |
| TwoRoom | 2 | 7,701,536 | 2,304,000 | 70.1% |

## Dataset and renderer audit

- cube waypoint finetune (Colab 3) used 451/451 byte-identical prior Domain Expansion shards. The current Base reference reached 217/256 and current released adapter reached 196/256.
- cube waypoint scratch (Colab 3) used 451/451 byte-identical prior Domain Expansion shards. The current Base reference reached 217/256 and current released adapter reached 196/256.
- cube keepout finetune (Colab 4) used 865/865 byte-identical prior Domain Expansion shards. The current Base reference reached 212/256 and current released adapter reached 182/256.
- cube keepout scratch (Colab 4) used 865/865 byte-identical prior Domain Expansion shards. The current Base reference reached 212/256 and current released adapter reached 182/256.
- cube tshape finetune (Colab 4) used 3116/3116 byte-identical prior Domain Expansion shards. The current Base reference reached 212/256 and current released adapter reached 148/256.
- cube tshape scratch (Colab 3) used 3116/3116 byte-identical prior Domain Expansion shards. The current Base reference reached 217/256 and current released adapter reached 147/256.
- cube pushbox finetune (Colab 4) used 470/470 byte-identical prior Domain Expansion shards. The current Base reference reached 212/256 and current released adapter reached 190/256.
- cube pushbox scratch (Colab 4) used 470/470 byte-identical prior Domain Expansion shards. The current Base reference reached 212/256 and current released adapter reached 190/256.
- tworoom keepout finetune (Colab 3) used 512/512 byte-identical prior Domain Expansion shards. The current Base reference reached 256/256 and current released adapter reached 196/256.
- tworoom keepout scratch (Colab 3) used 512/512 byte-identical prior Domain Expansion shards. The current Base reference reached 256/256 and current released adapter reached 196/256.
- tworoom waypoint finetune (Colab 3) used 128/256 byte-identical prior Domain Expansion shards. The current Base reference reached 256/256 and current released adapter reached 181/256.
- tworoom waypoint scratch (Colab 3) used 128/256 byte-identical prior Domain Expansion shards. The current Base reference reached 256/256 and current released adapter reached 181/256.

The TwoRoom Waypoint corpus was reconstructed with the released data generators and original teacher. Its 128 scripted shards matched the historic corpus byte for byte. The remaining 128 policy-teacher shards retained the original episode indices, action counts and rejection counts, but their historical HDF5 hashes could not be reproduced across hardware and dependency probes. Both classical modes used the same fixed reconstructed corpus, and the exact newly generated teacher bytes were preserved losslessly. The corresponding historical Domain Expansion and adapter comparisons therefore have a documented data-reconstruction limitation.

## Scientific findings

Transfer gain ranged from -18.4 pp (tworoom keepout) to +44.9 pp (cube waypoint).
Forgetting ranged from +0.0 pp (tworoom keepout) to +82.8 pp (cube pushbox).
Fine-tuning had higher target success on 5/6 skills. Negative observed transfer: tworoom keepout.
The adapter had higher success on 4/6 matched finetune comparisons, with mean change -1.2 pp.
The adapter had higher success on 3/6 matched scratch comparisons, with mean change +7.3 pp.
The fine-tuning and scratch runs for cube tshape used different GPU models. Their transfer contrast uses matched case seeds and target data, and hardware-dependent numerical and rendering differences may contribute. The per-run reference comparisons use the same evaluation hardware as each classical policy.

The conclusions concern six particular skills and one training seed per skill. Scene-level intervals measure evaluation uncertainty, and training-seed variability is unmeasured. Differences in renderer execution and exact corpus reconstruction are disclosed above.
