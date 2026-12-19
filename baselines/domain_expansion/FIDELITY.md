# Cube Domain Expansion baseline

The first experiment adapts the published RGB Cube base to Waypoint. The
expanded policy must retain base navigation and manipulation with the same
shared synthesis network used for Waypoint. This experiment measures skill
acquisition and forgetting.

The implementation follows Nitzan et al., CVPR 2023 and the authors' repository at
`cd1aca717ecef6520b71f12033fc495e68ac45e5`. The paper, supplement, and official
source are archived separately. [Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Nitzan_Domain_Expansion_of_Image_Generators_CVPR_2023_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Nitzan_Domain_Expansion_of_CVPR_2023_supplemental.pdf) · [Official implementation](https://github.com/adobe-research/domain-expansion/tree/cd1aca717ecef6520b71f12033fc495e68ac45e5)

| Original paper component | Original equation or section | Our implementation | Necessary modification | Justification |
|---|---|---|---|---|
| Dormant directions | §3.1, §4.1, App. C.1–C.3 | Concatenate raw W-input style affine weight matrices and perform a thin SVD. Reserve the right singular vectors in ascending singular-value order. | Four RGB Cube modulation affines replace StyleGAN synthesis affines. A deterministic sign convention fixes the interpretation of positive shift. | The official `closed_form_factrorization.py` uses raw concatenated weight rows without normalization. Cube has no ToRGB layers to exclude. |
| Centered affine subspaces | Eqs. 1–3 | Estimate the mean of 65,536 pretrained `mapping(N(0,I))` draws. Apply `w - ((w - mean) @ V.T) @ V`, with orthonormal rows of `V`. Add `s * V[i]` on domain `i`. | Cube lacks the tracked StyleGAN `w_avg` buffer. Map 16-dimensional codes into its existing 128-dimensional W. | Monte Carlo estimates the same population quantity without moving the latent coordinates. |
| Displacement | §4.1, App. C.4 | Use `s=20` for the reference. Audit style and action norms, saturation, and validation rollouts before choosing any calibrated comparison. | A separately recorded calibrated displacement is available if the absolute StyleGAN step proves unsuitable. | Cube uses LayerNorm followed by style-dependent scale and shift. Its W scale is architecture dependent. |
| Shared synthesis and target loss | Eq. 4, App. D.2 | Freeze the original mapping as the official optimizer does. Adapt the full shared synthesis, shared visual CNN/GRU, and one shared training posterior. Apply the Cube Waypoint BicycleGAN loss family to projected posterior and prior draws. | Action chunks replace images, and the adapter-specific preservation term is replaced by the paper's two source terms. | The released policy is conditional and predicts bounded action sequences. This preserves the original generator weights and dimensions at initialization. |
| Observation conditioning | Conditional robotics adaptation | A single pretrained trainable visual encoder receives unmarked RGB for Base and the recorded full marked RGB for Waypoint. Its GRU state is causal and resets per episode. | StyleGAN image training has no observation history. Waypoint's recorded marked views retain the scene and goal with the additional marker. | The policy has the same task cue and needs one shared encoder. Both renders are curated by the existing evaluator. |
| Source objective | Eqs. 6–7 | Run the original Base BicycleGAN terms on the original source demonstrations with the base projection, weight 1. | Use a separate training-only hinge action discriminator for each data domain, each initialized from the released Base discriminator. Keep source R1 and the original per-domain schedules. | The source discriminator remains a Base distribution critic. The Waypoint critic takes the shared visual embedding without adapter-specific inputs. |
| Replay alignment | Eqs. 5–7 | Compare student and frozen source on the same unmarked RGB sequence, the same prior draw, the same base W projection, and the same mask. Use `10 * masked MSE` on bounded continuous actions. | Omit image LPIPS. | The authors use mean squared pixel error in code. A continuous action MSE is its direct analogue and uses no extra labels. |
| Latent cycle | Robotics adaptation to Eq. 4 and Eq. 6 | Keep the original synthetic action construction, batch subset, schedule, and L1 cycle. Compare projected frozen-mapping styles and standardize by their mean absolute pairwise difference relative to unit Gaussians. Keep KL in 16-D Z. | The projected generator can lose distinctions between original codes. Cycle supervision concerns only distinctions the generator can see. | Identical projected styles must have identical cycle targets. The scalar normalization retains the meaning of the released cycle weights. |
| Sequential capacity | Extension outside this run | Reserve a fixed number of directions at initialization and serialize the mean, basis, ordering, assignments, and shifts. Keep one shared deployed checkpoint. | Later training needs an explicit prior-domain replay objective and frozen previous policy. | A fixed reserved subspace avoids moving already assigned affine domains. This experiment only trains Base → Waypoint. |

## Fair comparison gate

Initialize from the exact released Base file, SHA-256
`43f1911510a2e4e34a508723f511b0979b9210f51212709b1aa457147594614c`.
The released Waypoint reference is SHA-256
`abcf9466b8eda46e2cc10ae143aeff1f0050ceb760f8158f28d67089fdf17fc1`.
Its selected checkpoint is update 3,000 from a 6,000-update run at batch 8,
seed 44, and Adam `5e-5` with a `2.5e-5` discriminator rate. The baseline uses
24,000 target episode draws through the same seeded native sampler and the same
1,021 demonstration split. The original Waypoint HDF5 archive contains 451 shards
and hashes each shard in manifest `c8d82c3fee0872ba40f3f2d1f72e77914ebad29e2ad6f579f243a32d1e1585ba`.
No new target data enter training. Source replay uses the original 7,860 Base
training episodes. Verification must record source provenance, target shard hashes,
demonstration IDs, training-only membership, and disjointness from the held-out
reset ranges before the full experiment starts.

The unmodified `rgb_cube.benchmark` supplies the RGB and one fixed Gaussian draw
per reset and applies its existing gripper and rollout convention. The baseline
factory consumes the Base draw only. Both trained tasks use a single checkpoint
containing the shared model and projection buffers. The source teacher and the
training posterior and discriminators are omitted from deployment. Model selection
and scale diagnostics use development resets disjoint from the held-out 256-case
panels. The final comparisons keep the exact published held-out panels.

## Pretraining scale decision

On Colab 3, the mean pretrained W vector norm across 8,192 Gaussian draws was
3.021. The reserved direction had singular value 1.341 and standard deviation
0.0493 along that direction. Base projection changed actions by median RMSE
0.000172 on the replayed source observation histories. The three-standard-
deviation traversal of the dormant direction changed actions by mean RMSE
0.000754, versus 0.010963 along the largest-singular-value direction.

The paper's displacement of +20 had median action RMSE 0.09682 relative to the
projected base. Translation and yaw stayed below the 0.98 saturation threshold
for all sampled outputs. Base development success was 22/24 before and after
projection. Waypoint was 0/24 before training with the displacement. We retain
the original +20 shift for the primary run, since it produced finite, nonsaturated
actions and Base projection preserved the measured success count. The single
candidate scale `RMS(A(w - E[w])) / RMS(A v)` was 0.930. We record it without
using it to select the final run. All eight local projected map Jacobians had
rank 16. The projected cycle still defines the output-relevant reconstruction
metric without assuming global invertibility of the mapping.

## Source-data-free Cube Waypoint adaptation

The optional source-data-free mode retains the released initialization,
dormant SeFA direction, fixed mapping and affine subspaces, shared synthesis,
and target BicycleGAN objective. It removes the original source task objective.
It uses the unmarked companion view of each verified Waypoint RGB history for
replay alignment. The same sampled latent goes through the same fixed mapping
and reduced Base subspace for the frozen and trainable policies. Their action
chunks are compared with the existing padding mask. No expert action values
are used by the alignment loss.

Only the 1,021 original Waypoint demonstrations enter expansion training.
The target batch, episode ordering, batch seed, update count, and alignment
weight match the full baseline. The per-update Base demonstration batch and
its critic are absent. The frozen teacher is initialized from the same
pretrained policy and is discarded at deployment. This is a data-access
adaptation for a matched comparison with the released Waypoint adapter.
