# Independent TwoRoom Domain Expansion comparisons

Each variant starts from the same released 5,000-update TwoRoom Base. The style-space projection, losses and alignment weight follow the matched Cube Domain Expansion baseline. Each task has its own single learned shared checkpoint and uses its released adapter’s selected update count, original batch size and frozen balanced 256-case confirmation panel.

## keepout

Target data: 16,384 demonstrations, 512/512 historical HDF5 hashes. Base replay: 8,192 demonstrations, 256/256 historical HDF5 hashes. Both variants used the same exact reconstructed target bytes. The archived historical shard counts, control counts and rejected-attempt counts were verified.

| Method | Base | Skill | Base strict | Skill strict | Mean success |
|---|---:|---:|---:|---:|---:|
| Our frozen Base + adapter | 256/256 (100.0%) | 196/256 (76.6%) | 213/256 | 169/256 | 88.3% |
| Full Domain Expansion | 256/256 (100.0%) | 180/256 (70.3%) | 221/256 | 156/256 | 85.2% |
| Source-data-free Domain Expansion | 256/256 (100.0%) | 233/256 (91.0%) | 210/256 | 218/256 | 95.5% |

| Variant | Updates | Target draws | Base draws | Training minutes | GPU |
|---|---:|---:|---:|---:|---|
| full | 16,500 | 132,000 | 132,000 | 175.3 | NVIDIA A100-SXM4-80GB |
| source_data_free | 16,500 | 132,000 | 0 | 158.0 | NVIDIA A100-SXM4-80GB |

| Paired contrast | Change (percentage points) | 95% paired bootstrap interval |
|---|---:|---:|
| full base vs original | +0.00 | +0.00 to +0.00 |
| free base vs original | +0.00 | +0.00 to +0.00 |
| full skill vs adapter | -6.25 | -12.89 to +0.01 |
| free skill vs adapter | +14.45 | +8.59 to +20.70 |
| free base vs full | +0.00 | +0.00 to +0.00 |
| free skill vs full | +20.70 | +14.84 to +26.56 |
| full skill vs unadapted | +29.69 | +23.44 to +35.94 |
| free skill vs unadapted | +50.39 | +43.75 to +56.64 |

## waypoint

Target data: 8,192 demonstrations, 256/256 historical HDF5 hashes. Base replay: 8,192 demonstrations, 256/256 historical HDF5 hashes. Both variants used the same exact reconstructed target bytes. The archived historical shard counts, control counts and rejected-attempt counts were verified.

| Method | Base | Skill | Base strict | Skill strict | Mean success |
|---|---:|---:|---:|---:|---:|
| Our frozen Base + adapter | 256/256 (100.0%) | 181/256 (70.7%) | 213/256 | 155/256 | 85.4% |
| Full Domain Expansion | 256/256 (100.0%) | 201/256 (78.5%) | 217/256 | 174/256 | 89.3% |
| Source-data-free Domain Expansion | 256/256 (100.0%) | 221/256 (86.3%) | 210/256 | 190/256 | 93.2% |

| Variant | Updates | Target draws | Base draws | Training minutes | GPU |
|---|---:|---:|---:|---:|---|
| full | 7,500 | 60,000 | 60,000 | 108.6 | NVIDIA L4 |
| source_data_free | 7,500 | 60,000 | 0 | 108.4 | NVIDIA L4 |

| Paired contrast | Change (percentage points) | 95% paired bootstrap interval |
|---|---:|---:|
| full base vs original | +0.00 | +0.00 to +0.00 |
| free base vs original | +0.00 | +0.00 to +0.00 |
| full skill vs adapter | +7.81 | +2.73 to +13.28 |
| free skill vs adapter | +15.62 | +10.94 to +20.70 |
| free base vs full | +0.00 | +0.00 to +0.00 |
| free skill vs full | +7.81 | +3.52 to +12.11 |
| full skill vs unadapted | +68.75 | +62.89 to +74.61 |
| free skill vs unadapted | +76.56 | +71.09 to +81.64 |
