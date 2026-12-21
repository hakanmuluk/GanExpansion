# Latent sensitivity and successful trajectory diversity

Inference-only study of the released GanExpansion checkpoints. All experiments used the same held-out protocols, native simulator scoring, frozen weights, and episode-level latents. No checkpoint was retrained or selected using these results.

## 1. Policy and experimental design

The policy receives two 256×256 RGB camera slots. Cube uses two camera views. TwoRoom duplicates its single top-down image across the slots. The frozen Base visual encoder and the skill visual encoder separately create 128D causal recurrent features from unmarked and marked RGB. Each uses its own GRU hidden state, reset at episode start. The Base action generator has a 16D latent, 128D style mapping, four 768-wide residual blocks, and a 16×5 action output. The generator executes eight actions, then observes again. Cube uses five action coordinates. TwoRoom executes only the first two. The skill marker is an RGB overlay, with geometry isolated to the simulator and analysis.

With a skill active, the 16D private code $z_s$ replaces the Base code $z_b$ in the frozen style mapping, $w=M_b(z_s)$. The skill mapping $M_s(z_s)$ produces a 64D feature. A context MLP conditions on the Base visual feature, skill visual feature, $z_s$, and $M_s(z_s)$. LoRA updates (rank 32 for Cube Waypoint, rank 64 for TwoRoom) act on the input, hidden blocks, and output. Conditional scale/shift updates modify the original style-modulated blocks and output. Thus the active output is $G_{b+s}(v_b,v_s,z_s)$. The disabled skill returns $G_b(v_b,z_b)$ exactly. There is no state-conditioned posterior sampling at deployment. The training posterior encodes demonstration trajectories, and standard inference draws the Base code and the private skill code independently from a unit Gaussian once per episode. The active skill uses the private code throughout. The deterministic architecture fixes the generator code to zero, uses visual-only skill context, removes the private mapping/posterior and its KL/cycle losses, and is separately trained. LoRA, modulation, reconstruction, adversarial and preservation terms remain.

**Frozen design.** All 256 released Cube Waypoint scenes receive the original Gaussian draw, zero, three independently fixed shared codes, four scaled draws, and three deterministic seed checkpoints. The 64 Cube scenes use indices 0, 4, …, 252. Each TwoRoom task uses 32 fixed same-room and 32 cross-room scenes sampled before outcomes. Sixteen independently seeded private codes are used per scene, with the Base code fixed. Standard deviations rescale the exact same original draw. Cube resets use the original scene seed. TwoRoom uses the released native seed-zero reset with manifest-defined start, goal and task geometry. The recorded case seed identifies that manifest scene. All initial fingerprints match within each scene. Each intervention preserves the released inference cadence and simulator success rules.

We report 95% Wilson intervals for individual 256-scene benchmark rates. All paired differences and multi-draw aggregates use 10,000 scene-level bootstrap samples. Multiple codes in a scene are correlated, so we resample scenes as units. Path distances are RMS Euclidean distances after 101-point normalized arc-length resampling, in meters or native pixels. Actions are aligned over 30 normalized replanning times, then compared by per-component RMS. Approach diversity covers the last 6 cm of traveled cube path before its closest control-step approach. The exact swept-substep minimum waypoint distance is measured separately. Duration is simulator seconds for Cube and control steps for TwoRoom.

## 2. Cube Waypoint latent interventions

| Condition | Success | 95% CI (%) | Paired Δ (pp) [95% CI] | Visited | Final stable placement | Min. waypoint (cm) | Cube path (m) | Sim. duration (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard Gaussian σ=1 | 196/256 (76.6%) | 71.0 to 81.3 | 0.0 [0.0 to 0.0] | 77.7% | 87.5% | 3.95 | 0.672 | 6.26 |
| Zero code | 184/256 (71.9%) | 66.1 to 77.0 | -4.7 [-9.0 to -0.8] | 72.3% | 85.9% | 4.68 | 0.648 | 6.37 |
| Fixed 0 | 192/256 (75.0%) | 69.4 to 79.9 | -1.6 [-4.7 to 1.6] | 76.6% | 87.1% | 3.99 | 0.674 | 6.27 |
| Fixed 1 | 197/256 (77.0%) | 71.4 to 81.7 | 0.4 [-3.1 to 3.9] | 77.7% | 85.9% | 4.60 | 0.652 | 6.37 |
| Fixed 2 | 196/256 (76.6%) | 71.0 to 81.3 | 0.0 [-3.1 to 3.1] | 77.3% | 87.1% | 4.33 | 0.662 | 6.29 |
| Fixed codes (pooled) | 585/768 (76.2%) | 71.2 to 81.1 | -0.4 [-3.0 to 2.2] | 77.2% | 86.7% | 4.31 | 0.663 | 6.31 |
| σ=0.25 | 188/256 (73.4%) | 67.7 to 78.5 | -3.1 [-7.0 to 0.4] | 73.8% | 87.5% | 4.33 | 0.657 | 6.27 |
| σ=0.5 | 200/256 (78.1%) | 72.7 to 82.8 | 1.6 [-1.2 to 4.3] | 78.5% | 87.5% | 4.27 | 0.660 | 6.27 |
| σ=1.5 | 196/256 (76.6%) | 71.0 to 81.3 | 0.0 [-3.1 to 3.1] | 77.7% | 87.5% | 4.09 | 0.673 | 6.25 |
| σ=2 | 183/256 (71.5%) | 65.7 to 76.7 | -5.1 [-9.4 to -0.8] | 73.4% | 82.4% | 5.12 | 0.649 | 6.60 |
| Deterministic 44 | 183/256 (71.5%) | 65.7 to 76.7 | -5.1 [-10.5 to 0.0] | 72.7% | 84.8% | 4.57 | 0.660 | 6.40 |
| Deterministic 45 | 172/256 (67.2%) | 61.2 to 72.6 | -9.4 [-14.5 to -4.3] | 69.5% | 85.9% | 4.21 | 0.676 | 6.35 |
| Deterministic 46 | 179/256 (69.9%) | 64.0 to 75.2 | -6.6 [-11.3 to -2.3] | 71.5% | 87.9% | 3.91 | 0.682 | 6.24 |
| Deterministic architecture (pooled) | 534/768 (69.5%) | 64.6 to 74.3 | -7.0 [-11.2 to -3.0] | 71.2% | 86.2% | 4.23 | 0.673 | 6.33 |

Final placement uses the released ten-step settled-goal criterion. Task success also requires held, elevated waypoint visitation, lift, at least three held mid-transport samples, at least 80% supported transport length, and avoidance of a mid-transport table violation. The geometric minimum distance includes all substeps regardless of grasp. The CSV includes native placement, end-effector length, control-step duration, and intervals for all metrics. Pooled fixed codes and deterministic checkpoints average over their prespecified three variants within each scene. The official benchmark remains the standard Gaussian.

![Cube sensitivity](figures/figure1_cube_latent_sensitivity.png)

### Reference reproduction

| Policy | Historical | Current | Matched success labels |
|---|---:|---:|---:|
| Standard Gaussian σ=1 | 196/256 | 196/256 | 256/256 |
| Deterministic 44 | 183/256 | 183/256 | 256/256 |
| Deterministic 45 | 172/256 | 172/256 | 256/256 |
| Deterministic 46 | 179/256 | 179/256 | 256/256 |

The prior matched three-training-seed ablation reached 75.7 ± 2.7% for the full architecture and 69.5 ± 2.2% for the deterministic architecture (mean ± sample SD). That comparison changes the architecture and latent training objectives jointly. Here the zero, scaled and fixed-code interventions preserve every learned parameter.

## 3. Within-scene behavior

| Metric | Cube Waypoint | TwoRoom Waypoint | TwoRoom Keepout |
|---|---:|---:|---:|
| Successful latent rollouts | 789/1024 (77.1%) | 678/1024 (66.2%) | 800/1024 (78.1%) |
| Scene-bootstrap success (%, 95% CI) | 77.1 [67.5 to 85.7] | 66.2 [56.1 to 75.8] | 78.1 [73.0 to 82.9] |
| Scenes with mixed successes/failures (%) | 26.6 [17.2 to 37.5] | 42.2 [29.7 to 54.7] | 67.2 [56.2 to 78.1] |
| Scenes with 16/16 successes (%) | 60.9 [48.4 to 71.9] | 40.6 [28.1 to 53.1] | 32.8 [21.9 to 43.8] |
| Scenes with 0/16 successes (%) | 12.5 [4.7 to 21.9] | 17.2 [7.8 to 26.6] | 0.0 [0.0 to 0.0] |
| All action chunk RMS | 0.143 [0.121 to 0.168] | 0.077 [0.066 to 0.089] | 0.137 [0.120 to 0.153] |
| Successful action chunk RMS | 0.096 [0.088 to 0.105] | 0.066 [0.055 to 0.079] | 0.084 [0.071 to 0.097] |
| All executed-prefix RMS | 0.136 [0.114 to 0.160] | 0.115 [0.096 to 0.135] | 0.210 [0.184 to 0.236] |
| Successful executed-prefix RMS | 0.091 [0.082 to 0.100] | 0.099 [0.081 to 0.120] | 0.130 [0.110 to 0.151] |
| All completion-step SD | 10.3 [5.7 to 15.5] | 6.6 [3.7 to 10.2] | 4.9 [3.6 to 6.4] |
| Successful completion-step SD | 1.0 [0.9 to 1.2] | 2.6 [2.0 to 3.3] | 3.0 [2.0 to 4.3] |

All entries with brackets contain scene-level 95% bootstrap intervals. Per-scene success probabilities and Wilson intervals, as well as the number of trajectories used for each successful-only metric, are in `scenes.csv`.

| Physical trajectory RMS | All draws | Successful draws only | Scenes with ≥2 successes |
|---|---:|---:|---:|
| Cube position (cm) | 1.33 [0.77 to 2.07] | 0.62 [0.58 to 0.67] | 56/64 |
| Gripper position (cm) | 1.58 [1.09 to 2.17] | 0.53 [0.49 to 0.58] | 56/64 |
| Cube waypoint approach (cm) | 1.20 [0.64 to 1.92] | 0.56 [0.51 to 0.63] | 56/64 |
| TwoRoom Waypoint (px) | 9.10 [7.17 to 11.17] | 6.64 [4.99 to 8.64] | 50/64 |
| TwoRoom Keepout (px) | 18.81 [16.12 to 21.47] | 10.55 [8.62 to 12.63] | 64/64 |

The four predefined Cube examples appear alongside the successful-path variation example and a mixed-outcome illustrative scene selected by maximum all-draw physical diversity among the remaining mixed scenes.

![Cube trajectory examples](figures/figure2_cube_trajectory_diversity.png)

### Fixed RGB and recurrent context

The probe intercepts the native actor inputs after both visual encoders, retains their actual recurrent features exactly, and varies one input code across 16 Gaussian draws. It compares the generated chunk in that frozen observation context. The raw output is continuous normalized action; deployed output includes gripper thresholding. Executed-prefix RMS uses steps 1–8 and only executed action coordinates.

| Policy | Probed contexts | Private raw RMS | Private executed-prefix RMS | Original Base raw RMS (skill active) | Original Base raw RMS (gate off) |
|---|---:|---:|---:|---:|---:|
| Cube Waypoint | 251 | 0.0052 [0.0049 to 0.0055] | 0.0045 [0.0042 to 0.0048] | 0.0000 [0.0000 to 0.0000] | 0.0056 [0.0054 to 0.0059] |
| TwoRoom Waypoint | 128 | 0.0488 [0.0424 to 0.0554] | 0.0608 [0.0519 to 0.0702] | 0.0000 [0.0000 to 0.0000] | 0.0354 [0.0317 to 0.0392] |
| TwoRoom Keepout | 91 | 0.1056 [0.0947 to 0.1167] | 0.1783 [0.1557 to 0.2017] | 0.0000 [0.0000 to 0.0000] | 0.0345 [0.0298 to 0.0393] |

The deterministic architecture had maximum active private-code difference 0 and active Base-code difference 0 across 64 fixed observations. The unchanged gate-off Base response had maximum variation 0.207.

| Identical-code reruns | Matching outcomes | Max step difference | Mean action RMS | Mean physical path RMS |
|---|---:|---:|---:|---:|
| Cube Waypoint | 80/80 | 0 | 0.00000 [0.00000 to 0.00000] | 0.00000 [0.00000 to 0.00000] cm |
| TwoRoom Waypoint | 16/16 | 0 | 0.00000 [0.00000 to 0.00000] | 0.00000 [0.00000 to 0.00000] px |
| TwoRoom Keepout | 16/16 | 0 | 0.00000 [0.00000 to 0.00000] | 0.00000 [0.00000 to 0.00000] px |

These repeated rollouts quantify the numerical and simulator variability under identical latents. Fixed-context variation establishes a direct action dependence even when closed-loop trajectories diverge.

## 4. Successful navigation modes in TwoRoom

The native 224×224 map has a center wall at x=112, doors centered at y=56 and 168, 42-pixel openings, and agent radius 7. We use an outcome-independent four-connected one-pixel center grid, inflated by the disk radius and a 0.75-pixel margin. Each doorway is tested independently with the other closed. Keepout removes the inflated red disk. Waypoint requires reachability to the waypoint before entering the goal region and then reachability to the goal. This conservative geometric classification is primary. A second classification using the simulator’s more permissive doorway tolerance is also archived. A completed room transition is counted only when the agent reaches the opposite side of the wall slab with clearance for its center. The interpolated wall-center crossing locates the chosen door. Multiple completed transitions and incomplete crossings remain separate route records.

Primary route analysis restricts to cross-room cases with both geometrically feasible doors. First-door entropy is calculated for successful paths having at least one completed crossing; it is undefined when no such successful samples exist. A scene counts as two successful single-crossing routes only if at least one success uses each doorway exactly once. Strict success additionally requires zero native wall/border contacts. Same-room cases requiring a waypoint excursion are counted separately in JSON and CSV.

| Task | Reference reproduced | Both-door eligible (cross-room) | Both successful routes | Both strict single-cross routes | Successful upper/lower | Entropy [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Waypoint | 181/256 | 32/32 | 5/32 | 1/32 | 83/188 | 0.147 [0.038 to 0.276] (26 scenes) |
| Keepout | 196/256 | 22/32 | 12/22 | 6/22 | 128/157 | 0.389 [0.235 to 0.553] (22 scenes) |

| Task | Same-room success | Cross-room success | Strict (all 1,024 draws) | Mean path length (px) | Mean duration (steps) | Successful minimum wall clearance (px) |
|---|---:|---:|---:|---:|---:|---:|
| Waypoint | 79.5% | 52.9% | 593/1024 | 169.0 [154.3 to 184.0] | 50.0 [42.6 to 58.3] | 7.96 [5.36 to 10.53] |
| Keepout | 77.0% | 79.3% | 708/1024 | 129.3 [118.9 to 140.1] | 32.1 [29.5 to 34.8] | 8.85 [7.21 to 10.58] |

For Keepout, the mean minimum signed clearance from the inflated keepout region is 18.22 [13.70 to 23.23] px across all draws and 23.70 [19.49 to 28.37] px among successful draws. Signed physical wall clearance may be negative even for native success because the simulator uses permissive doorway collisions. The archive preserves every individual crossing location, route sequence, strict outcome, path length and clearance.

The following scene-bootstrap intervals use every eligible scene in the denominator, including scenes with no success. Entropy uses only scenes with an observed successful crossing.

- **Waypoint** — multiple successful single-crossing routes 15.6 [3.1 to 28.1]%; both strict routes 3.1 [0.0 to 9.4]%. Entropy uses 271 successful crossing rollouts; 0 successful paths crossed more than once. Across the full panel 155/155 crossing-required cases have both conservative routes available. Native reference strict success is 155/256.
- **Keepout** — multiple successful single-crossing routes 54.5 [31.8 to 77.3]%; both strict routes 27.3 [9.1 to 45.5]%. Entropy uses 285 successful crossing rollouts; 0 successful paths crossed more than once. Across the full panel 77/128 crossing-required cases have both conservative routes available. Native reference strict success is 169/256.

![TwoRoom routes](figures/figure3_tworoom_routes.png)

Figure 5 shows scene-wise empirical distributions, with counts ordered as all draws / successful draws. Outliers are displayed and the Cube distance axis uses symmetric logarithmic scaling to retain both typical distances and rare large divergences.

![Quantitative diversity](figures/figure5_diversity_and_entropy.png)

## 5. Qualitative latent interpolation

For each domain/task we used a prespecified example with at least two successful draws where available and one explicitly outcome-selected example. The endpoint pair within each scene maximizes aligned physical path distance, prioritizing different successful single-door routes in TwoRoom. Linear interpolation uses $(1-\alpha)z_1+\alpha z_2$; spherical interpolation follows the angular arc while linearly interpolating the endpoint norms. All eleven coefficients use the original scene and Base code.

| Domain / scene | Example | Method | Endpoint route(s) | Successes (intermediate) | Strict successes (Room) | Endpoint repetitions | Adjacent path RMS range |
|---|---|---|---|---:|---:|---:|---:|
| Cube waypoint 0 | predefined | linear | — | 11/11 (9/9) | — | 2/2 | 0.18–0.67 cm |
| Cube waypoint 0 | predefined | spherical | — | 11/11 (9/9) | — | 2/2 | 0.16–0.50 cm |
| Cube waypoint 40 | outcome selected | linear | — | 11/11 (9/9) | — | 2/2 | 0.41–2.49 cm |
| Cube waypoint 40 | outcome selected | spherical | — | 11/11 (9/9) | — | 2/2 | 0.61–2.25 cm |
| TwoRoom waypoint 15 | predefined | linear | lower → lower | 11/11 (9/9) | 11/11 | 2/2 | 1.42–3.13 px |
| TwoRoom waypoint 15 | predefined | spherical | lower → lower | 11/11 (9/9) | 11/11 | 2/2 | 1.30–2.99 px |
| TwoRoom waypoint 251 | outcome selected | linear | lower → upper | 11/11 (9/9) | 8/11 | 2/2 | 1.21–28.99 px |
| TwoRoom waypoint 251 | outcome selected | spherical | lower → upper | 11/11 (9/9) | 9/11 | 2/2 | 1.53–30.08 px |
| TwoRoom keepout 3 | predefined | linear | lower → lower | 11/11 (9/9) | 8/11 | 2/2 | 1.82–7.84 px |
| TwoRoom keepout 3 | predefined | spherical | lower → lower | 11/11 (9/9) | 9/11 | 2/2 | 1.13–10.73 px |
| TwoRoom keepout 127 | outcome selected | linear | upper → lower | 11/11 (9/9) | 9/11 | 2/2 | 1.41–38.51 px |
| TwoRoom keepout 127 | outcome selected | spherical | upper → lower | 11/11 (9/9) | 8/11 | 2/2 | 1.41–40.41 px |

Observed doorway switches between adjacent coefficients:
- Waypoint 251, linear: lower → upper at α=0.6–0.7. 11/11 task successes and 8/11 strict successes.
- Waypoint 251, spherical: lower → upper at α=0.6–0.7. 11/11 task successes and 9/11 strict successes.
- Keepout 127, linear: upper → lower at α=0.7–0.8. 11/11 task successes and 9/11 strict successes.
- Keepout 127, spherical: upper → lower at α=0.5–0.6. 11/11 task successes and 8/11 strict successes.

Interpolation is qualitative. Alternate successful endpoints establish observed modes in a scene. Intermediate outcomes, route switches and adjacent trajectory jumps characterize the sampled path through latent space. Eleven samples cannot establish connectivity of the continuous successful set. Full coefficient-level routes and outcomes are archived.

![Cube interpolation](figures/figure4_interpolation_cube.png)

![TwoRoom interpolation](figures/figure4_interpolation_tworoom.png)

## 6. Interpretation and limitations

1. **Network sensitivity.** Private-code variation changes outputs with both recurrent RGB contexts held constant, while the inactive Base code has zero or numerical-floor effect.
2. **Physical behavior.** The aligned trajectory distributions and repeated-code controls quantify the effect of changing private codes in a fixed scene.
3. **Successful diversity.** Successful-only physical path distances remain measurable. Cube path variability supports alternative successful executions. Distinct categorical behaviors are established for navigation.
4. **Distinct navigation modes.** TwoRoom has observed successful single-crossing alternate doorway routes under identical starts, with the strict counts providing a more conservative robustness measure. Many eligible scenes use only one successful route or never succeed.
5. **Inference success.** Compared with standard sampling, zero-code inference changes success by -4.7 pp and the three-code fixed average by -0.4 pp. The paired intervals for zero and fixed minus standard are [-9.0 to -0.8] and [-3.0 to 2.2] pp respectively. The standard and pooled fixed-code success rates are statistically compatible on the evaluated panel. The zero-code and σ=2 intervals exclude zero for their paired decreases. σ=0.5 reaches 78.1% with a paired change of 1.6 [-1.2 to 4.3] pp. The inference interventions measure a specific released model and fixed held-out panel. The benchmark uses the original sampling.
6. **Training effects.** The three-seed architectural comparison favors the complete latent-training recipe by 6.1 pp on average. Because both private latent pathways and latent losses were removed together, this is evidence for the combined recipe. It cannot isolate a representation-learning effect of the KL or cycle term. Only three training seeds were tested, and the current inference interventions cannot disentangle their training effect.

TwoRoom feasibility is a conservative geometric approximation, independent of the policy. Entropy estimates are conditional on successful sampled crossings and 16 draws per scene. Rare routes may be missed. Distinct successful routes establish empirical modes of the learned closed-loop policy. Individual latent coordinates remain uninterpreted. The stratified 64-scene samples are descriptive of their own scene panels. The interpolation endpoint pairs are selected for successful variation, so these examples are illustrative.

## Artifacts

- `summary.json`, `cube_interventions.csv`, `episodes.csv`, `scenes.csv`, `fixed_context_probes.csv`, `repeat_controls.csv`, `interpolation_episodes.csv`, `interpolation_summary.csv` contain all aggregate and case-level data.
- `../runs/` contains original simulator results and complete trajectory/action arrays, including all private and Base latent values, scene fingerprints, and fixed-context probe chunks.
- `figures/` contains vector PDFs and 350-DPI PNGs. `PAPER_SUBSECTION.md` contains proposed academic results text. `../REPRODUCE.md` provides runnable instructions.
