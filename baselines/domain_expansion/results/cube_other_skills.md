# Independent Cube Domain Expansion comparisons

Each expansion starts from the same released Base, uses a single skill and a single shared checkpoint, and evaluates the frozen 256-case Base and skill panels. The data-free adaptation removes the Base training objective and aligns the frozen and trainable policies on the paired unmarked target RGB history, with the same projected latent and valid-action mask. All runs use the released adapter’s training-update budget and batch size 8. The full runs reuse the exact Base replay bytes from the completed Waypoint baseline.

## keepout

Verified 3,034 original training demonstrations and action sequences, with 3,034 matching historical action/initial RGB fingerprints and 0 byte-identical historical HDF5 shards. The complete RGB trajectories were reconstructed from the released replay recipes and both variants used the identical reconstructed files.

| Method | Base | Skill | Base forgetting, pp | Skill acquisition, pp | Mean success |
|---|---:|---:|---:|---:|---:|
| Our frozen Base + adapter | 215/256 (84.0%) | 189/256 (73.8%) | +0.00 | +34.38 | 78.9% |
| Full Domain Expansion | 224/256 (87.5%) | 232/256 (90.6%) | -3.52 | +51.17 | 89.1% |
| Source-data-free Domain Expansion | 85/256 (33.2%) | 201/256 (78.5%) | +50.78 | +39.06 | 55.9% |

| Variant | Updates | Target draws | Base draws | Elapsed training minutes | GPU |
|---|---:|---:|---:|---:|---|
| full | 4,500 | 36,000 | 36,000 | 213.6 | NVIDIA L4 |
| source_data_free | 4,500 | 36,000 | 0 | 237.5 | NVIDIA L4 |

| Paired contrast | Change, pp | 95% paired bootstrap interval, pp |
|---|---:|---:|
| full base vs original | +3.52 | -0.78 to +7.81 |
| free base vs original | -50.78 | -57.42 to -44.14 |
| free base vs full | -54.30 | -60.94 to -47.66 |
| full skill vs unadapted | +51.17 | +44.14 to +57.81 |
| free skill vs unadapted | +39.06 | +32.03 to +46.48 |
| full skill vs adapter | +16.80 | +10.94 to +23.05 |
| free skill vs adapter | +4.69 | -1.17 to +10.94 |
| free skill vs full | -12.11 | -17.19 to -7.03 |

## tshape

Verified 7,244 original training demonstrations and action sequences, with 7,244 matching historical action/initial RGB fingerprints and 0 byte-identical historical HDF5 shards. The complete RGB trajectories were reconstructed from the released replay recipes and both variants used the identical reconstructed files.

| Method | Base | Skill | Base forgetting, pp | Skill acquisition, pp | Mean success |
|---|---:|---:|---:|---:|---:|
| Our frozen Base + adapter | 212/256 (82.8%) | 150/256 (58.6%) | +0.00 | +56.64 | 70.7% |
| Full Domain Expansion | 225/256 (87.9%) | 144/256 (56.2%) | -5.08 | +54.30 | 72.1% |
| Source-data-free Domain Expansion | 29/256 (11.3%) | 115/256 (44.9%) | +71.48 | +42.97 | 28.1% |

| Variant | Updates | Target draws | Base draws | Elapsed training minutes | GPU |
|---|---:|---:|---:|---:|---|
| full | 24,000 | 192,000 | 192,000 | 569.0 | NVIDIA L4 |
| source_data_free | 24,000 | 192,000 | 0 | 646.7 | NVIDIA A100-SXM4-80GB |

| Paired contrast | Change, pp | 95% paired bootstrap interval, pp |
|---|---:|---:|
| full base vs original | +5.08 | +0.39 to +9.77 |
| free base vs original | -71.48 | -77.34 to -65.23 |
| free base vs full | -76.56 | -81.64 to -71.09 |
| full skill vs unadapted | +54.30 | +48.05 to +60.55 |
| free skill vs unadapted | +42.97 | +37.11 to +49.22 |
| full skill vs adapter | -2.34 | -10.16 to +5.47 |
| free skill vs adapter | -13.67 | -21.09 to -6.25 |
| free skill vs full | -11.33 | -19.14 to -3.52 |

In this object task the paired target RGB streams contain the same native object and goal cues. The alignment pass uses the recorded unmarked view, with the object geometry present. The identical current-batch trainable RGB representation is reused for both loss terms.

The full T-shape run completed 3,000 updates on the A100 and 21,000 on NVIDIA L4, resuming the original optimizer, random-number generator and data-stream state. All 3,116 target and 2,000 source shards matched the original training receipt byte for byte. Both final evaluations used the original A100. The discarded A100 continuation comprised 975 logged updates (46.9 minutes). The reported primary training time and exposure budget exclude that discontinued branch.

## pushbox

Verified 1,822 original training demonstrations and action sequences, with 0 matching historical action/initial RGB fingerprints and 0 byte-identical historical HDF5 shards. The complete RGB trajectories were reconstructed from the released replay recipes and both variants used the identical reconstructed files.

| Method | Base | Skill | Base forgetting, pp | Skill acquisition, pp | Mean success |
|---|---:|---:|---:|---:|---:|
| Our frozen Base + adapter | 212/256 (82.8%) | 180/256 (70.3%) | +0.00 | +70.31 | 76.6% |
| Full Domain Expansion | 233/256 (91.0%) | 210/256 (82.0%) | -8.20 | +82.03 | 86.5% |
| Source-data-free Domain Expansion | 0/256 (0.0%) | 197/256 (77.0%) | +82.81 | +76.95 | 38.5% |

| Variant | Updates | Target draws | Base draws | Elapsed training minutes | GPU |
|---|---:|---:|---:|---:|---|
| full | 24,000 | 192,000 | 192,000 | 895.8 | NVIDIA A100-SXM4-80GB |
| source_data_free | 24,000 | 192,000 | 0 | 813.6 | NVIDIA L4 |

| Paired contrast | Change, pp | 95% paired bootstrap interval, pp |
|---|---:|---:|
| full base vs original | +8.20 | +3.52 to +12.89 |
| free base vs original | -82.81 | -87.11 to -78.12 |
| free base vs full | -91.02 | -94.53 to -87.11 |
| full skill vs unadapted | +82.03 | +77.34 to +86.72 |
| free skill vs unadapted | +76.95 | +71.88 to +82.03 |
| full skill vs adapter | +11.72 | +5.47 to +17.97 |
| free skill vs adapter | +6.64 | +0.39 to +12.89 |
| free skill vs full | -5.08 | -11.33 to +1.17 |

In this object task the paired target RGB streams contain the same native object and goal cues. The alignment pass uses the recorded unmarked view, with the object geometry present. The identical current-batch trainable RGB representation is reused for both loss terms.

The source-data-free PushBox run completed 18,000 updates on the A100 and 6,000 on NVIDIA L4. All 470 target shards matched byte for byte. The optimizer, RNG and target stream were restored, and a separate source-data-free isolation check passed on the destination. Both evaluations used the original A100. The discarded A100 continuation comprised 575 logged updates (15.3 minutes).

An early execution-timing attempt was discarded after the last logged update 300 (11.4 minutes). The final run reinitialized the released Base with its original seed and the complete matched update budget; the timing attempt used no held-out evaluation.

The full variants reuse frozen teacher visual features of verified Base replay episodes after their first draw. Source-data-free training performs the visual alignment passes on current target histories with no source cache.

The historical fingerprints cover the complete action sequence and the first observed frame in both RGB streams. They do not establish byte identity of every historical pixel. Training times include contention from concurrent jobs. The intervals quantify scene sampling for these fixed training runs.
