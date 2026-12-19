# Cube Base → Waypoint source-data-free Domain Expansion

This source-data-free adaptation uses paired RGB views from the original 1,021 Waypoint training demonstrations. The original Base checkpoint, target split, protocol, and initial projected policy match the full baseline.

The shared RGB encoder and generator adapt with the original Waypoint BicycleGAN objective on marked observations. The alignment pass compares the frozen and trainable policies on the corresponding unmarked observation history with a shared latent draw, the Base subspace, and a mask for valid action coordinates.

$$L_{\mathrm{total}}=L_{\mathrm{Waypoint}}+10\,\mathrm{MSE}_{\mathrm{masked}}(G_{\theta}(I_{\mathrm{unmarked}},P_{\mathrm{Base}}(M(z))),G_{\theta_0}(I_{\mathrm{unmarked}},P_{\mathrm{Base}}(M(z)))).$$

The original Domain Expansion formulation also uses a source-domain training objective. This adaptation removes it. Expansion training used zero Base demonstrations, zero cached Base features and zero previous-task replay buffers.

| Frozen evaluation arm | Success | Wilson 95% interval |
|---|---:|---:|
| Original Base | 215/256 (84.0%) | 79.0–88.0% |
| Original Base on Waypoint | 0/256 (0.0%) | 0.0–1.5% |
| Pretrained policy with base projection | 211/256 (82.4%) | 77.3–86.6% |
| Pretrained policy with Waypoint projection | 0/256 (0.0%) | 0.0–1.5% |
| Expanded policy on Base | 222/256 (86.7%) | 82.0–90.3% |
| Expanded policy on Waypoint | 165/256 (64.5%) | 58.4–70.1% |
| Released Waypoint adapter | 196/256 (76.6%) | 71.0–81.3% |
| Source-data-free expansion on Base | 102/256 (39.8%) | 34.0–45.9% |
| Source-data-free expansion on Waypoint | 143/256 (55.9%) | 49.7–61.8% |

| Method | Base | Waypoint | Base forgetting, pp | Mean success |
|---|---:|---:|---:|---:|
| Released frozen Base + Waypoint adapter | 215/256 (84.0%) | 196/256 (76.6%) | +0.00 | 80.3% |
| Full Domain Expansion | 222/256 (86.7%) | 165/256 (64.5%) | -2.73 | 75.6% |
| Source-data-free Domain Expansion | 102/256 (39.8%) | 143/256 (55.9%) | +44.14 | 47.9% |

Absolute Base forgetting was +44.14 percentage points, with 47.4% relative Base retention and 47.9% mean success across tasks. Positive forgetting denotes a decrease.

| Paired comparison | Change, pp | Paired bootstrap 95% interval, pp |
|---|---:|---:|
| Base vs original policy | -44.14 | -50.78 to -37.50 |
| Base vs pretrained projection | -42.58 | -49.22 to -35.94 |
| Base vs full Domain Expansion | -46.88 | -53.52 to -40.23 |
| Waypoint acquisition vs pretrained projection | +55.86 | +49.61 to +62.11 |
| Waypoint vs full Domain Expansion | -8.59 | -14.06 to -3.12 |
| Waypoint vs released adapter | -20.70 | -26.95 to -14.45 |

Both new scores use one checkpoint and 256 held-out cases per task. Intervals quantify scene sampling for this fixed run.

| Training setup | Waypoint updates | Target draws | Separate Base draws | Training minutes |
|---|---:|---:|---:|---:|
| Source-data-free expansion | 3,000 | 24,000 | 0 | 81.7 |
| Full Domain Expansion | 3,000 | 24,000 | 24,000 | 76.8 |
| Released Waypoint adapter | 3,000 | 24,000 | 0 | 133.6 |

The variant used 24,000 aligned histories from the same target draws. Peak allocated memory was 1.09 GiB on NVIDIA L4. The shared deployment checkpoint contains 3,850,768 parameters and occupies 14.7 MiB. Timings come from separate training sessions.

The full baseline used the original Base scenes and exact recorded actions with rerendered RGB. The historical Base render bytes were unavailable for comparison. Both expansion runs use the original Waypoint RGB bytes, action labels, and episode selections.
