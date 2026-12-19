"""v2 posterior-sampled base codes for independent frozen-base skills.

Only the main skill base-code distribution changes. Base-branch mathematics
and grid posterior means remain identical to the archived v1 trainer.

Learn latent coordinates from RGB/action data; independent frozen-base skills.

The published reconstruction/KL/GAN/cycle/preservation family is retained.
Teacher-code regression, code-label reconstruction and the labelled-pair loss
are removed because demonstrations do not supervise latent coordinates.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
import os
import random
import time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.nn import functional as F
from visual_latent16.models import (BasePolicy, SkillPolicy, load_base,
    published_adapter_config, checkpoint_info, BASE_FORMAT, SKILL_FORMAT)
from visual_latent16.core import kl_loss
from cube_addons.losses import reconstruction
from visual_cube.recipes import recipe_for
from visual_cube.objectives import preserve, prefix_mse
from .batchstream import BatchStream
from .dataset import Episodes, FeedbackEpisodes, SkillGridEpisodes, chunks
from .extend_adapters import sha256
from .rgb_localization import DenseLocalizationLoss, ObjectLocalizationLoss, blue_object_strength, keepout_outline_strength


def logits(generator, visual, latent):
    config = generator.config
    leading = visual.shape[:-1]
    hidden = F.leaky_relu(generator.state_input(generator.normalize(visual).reshape(-1, config.obs_dim)), .2)
    code = latent.reshape(-1, config.z_dim)
    assert not config.route_feature
    style = generator.mapping(code)
    for block in generator.blocks:
        hidden = block(hidden, style)
    return generator.to_actions(hidden).reshape(*leading, config.horizon, config.action_dim)


def has_skill_observation(path, alternate_camera, goal_marker_only):
    import h5py

    with h5py.File(path) as stored:
        return (
            tuple(stored.attrs.get("alternate_skill_camera", ())) == tuple(alternate_camera or ())
            and bool(stored.attrs.get("goal_marker_only", False)) == goal_marker_only
        )


def recovery_motion_error(predicted, target, mask, task):
    """Penalize accumulated control error over the executed part of a chunk."""
    selected = slice(3, 4) if task == 'tshape' else slice(0, 3)
    valid = mask[..., :8, None]
    difference = predicted[..., :8, selected] - target[..., :8, selected]
    accumulated = (difference * valid).cumsum(dim=-2)
    if task == 'pushbox':
        accumulated = accumulated * accumulated.new_tensor((1., 1., 2.))
    duration = torch.arange(1, accumulated.shape[-2] + 1, device=accumulated.device).sqrt()
    accumulated = accumulated / duration[:, None]
    return (accumulated.abs() * valid).sum() / (valid.sum() * accumulated.shape[-1]).clamp_min(1)


def equal_episode_weight(mask):
    """Give each corrective episode equal mass regardless of its supervised length."""
    supervised = mask.sum(dim=(1, 2), keepdim=True)
    return mask * (supervised.mean() / supervised.clamp_min(1.))


def recovery_lift_error(predicted, logits_corrective, target, mask, correction):
    """Preserve closing and vertical motion until a verified stem-supported lift."""
    offsets = torch.arange(8, device=target.device)
    time = 8 * torch.arange(target.shape[1], device=target.device)[:, None] + offsets
    during_lift = time < correction['recovered_lift'][:, None, None]
    closed = target[..., :8, 4] > 0.
    active = mask[..., :8] * during_lift * closed
    height_delta = (predicted[..., :8, 2] - target[..., :8, 2]) * active
    accumulated = height_delta.cumsum(-1) / (offsets + 1).sqrt()
    grip = F.softplus(-logits_corrective[..., :8, 4])
    return ((accumulated.abs() + .25 * grip) * active).sum() / active.sum().clamp_min(1)


def avoidance_preference(predicted, targets, correction):
    """Prefer the successful teacher translation to the verified unsafe prefix."""
    examples = torch.arange(len(predicted), device=predicted.device)
    positions = correction['supervise_from'] // 8
    valid = correction['unsafe_mask']
    prediction = predicted[examples, positions, :8, :3]
    safe = targets[examples, positions, :8, :3]
    unsafe = correction['unsafe_translation']

    def distance(left, right):
        accumulated = ((left - right) * valid[..., None]).cumsum(dim=-2)
        return (accumulated.abs().mean(-1) * valid).sum(-1) / valid.sum(-1).clamp_min(1)

    margin = .25 * distance(safe, unsafe)
    difference = distance(prediction, safe) - distance(prediction, unsafe) + margin
    return difference.clamp_min(0).sum() / valid.any(-1).sum().clamp_min(1)


def keepout_clearance(predicted, targets, correction):
    """Discourage approaching the region on short, measured carrying segments."""
    reference = correction['clearance']
    phase = torch.arange(1, 9, device=predicted.device)
    translation_error = predicted[..., :8, :3] - targets[..., :8, :3]
    offset = (translation_error.cumsum(-2) / phase[:, None]).clamp(-.25, .25)
    estimate = reference + (correction['clearance_derivative'] * offset).sum(-1)
    margin = reference.clamp(max=.012)
    shortfall = ((margin - estimate) / .02).clamp_min(0)
    active = correction['clearance_mask']
    penalty = F.smooth_l1_loss(shortfall, torch.zeros_like(shortfall), reduction='none')
    return (penalty * active).sum() / active.sum().clamp_min(1)


def contact_trust_penalty(delta, radius, jacobian, valid):
    """Pull out-of-range actions back without extrapolating the physics labels."""
    sensitivity = jacobian.square().sum(dim=-2).sqrt()
    sensitivity = sensitivity / sensitivity.sum(dim=-1, keepdim=True).clamp_min(1.e-6)
    penalty = ((delta.abs() - radius).clamp_min(0.) * sensitivity).sum(dim=-1)
    return (penalty * valid).sum() / valid.sum().clamp_min(1)


def push_contact_outcome(predicted, targets, correction, trust_weight=0.):
    """Penalize local increases in box-to-goal distance and lift during a push."""
    reference = correction['push_contact_outcome']
    delta = predicted[..., :8, :3] - targets[..., :8, :3]
    delta = delta.mean(-2)
    radius = .18
    derivative = correction['push_contact_derivative']
    estimate = reference + torch.einsum('...mc,...c->...m', derivative, delta.clamp(-radius, radius))
    allowed = reference + reference.new_tensor((.0005, .00025))
    scale = reference.new_tensor((.008, .0015))
    excess = ((estimate - allowed) / scale).clamp_min(0)
    active = correction['push_contact_mask']
    penalty = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction='none')
    loss = (penalty * active).sum() / active.sum().clamp_min(1)
    if trust_weight:
        reliable = derivative * (active / scale)[..., None]
        loss = loss + trust_weight * contact_trust_penalty(delta, radius, reliable, active.any(-1))
    return loss


def grasp_motion_error(predicted, targets, correction, trust_weight=0.):
    """Weight near-grasp action error by measured effects on stem-relative pose."""
    action_delta = (predicted[..., :8, :4] - targets[..., :8, :4]).mean(-2)
    radius = .20
    jacobian = correction['grasp_motion_jacobian']
    pose_delta = torch.einsum('...pc,...c->...p', jacobian, action_delta.clamp(-radius, radius))
    penalty = F.smooth_l1_loss(pose_delta, torch.zeros_like(pose_delta), reduction='none', beta=.15).mean(-1)
    valid = correction['grasp_motion_mask']
    loss = (penalty * valid).sum() / valid.sum().clamp_min(1)
    if trust_weight:
        loss = loss + trust_weight * contact_trust_penalty(action_delta, radius, jacobian, valid)
    return loss


class FrozenVisualCache:
    """Reuse each static RGB episode's frozen, causal base features during a fit."""

    def __init__(self, vision, dataset, device):
        self.vision = vision
        self.present = torch.zeros(len(dataset), dtype=torch.bool)
        self.features = torch.empty(len(dataset), 30, vision.memory.hidden_size,
                                    device=device, dtype=next(vision.parameters()).dtype)

    @torch.no_grad()
    def encode(self, images, lengths, indices):
        missing = ~self.present[indices]
        if missing.any():
            rows_by_id = dict(zip(indices[missing].tolist(), missing.nonzero().flatten().tolist()))
            rows = torch.tensor(list(rows_by_id.values()), device=images.device)
            ids = torch.tensor(list(rows_by_id), device=images.device)
            result, _ = self.vision(images.index_select(0, rows), valid_steps=lengths.index_select(0, rows))
            self.features.index_copy_(0, ids, result)
            self.present[indices[missing]] = True
        return self.features.index_select(0, indices.to(images.device))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--task', choices=['base', 'keepout', 'waypoint', 'tshape', 'pushbox'], required=True)
    parser.add_argument('--base')
    parser.add_argument('--resume')
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--grid-batch', type=int, default=2)
    parser.add_argument('--grid-loss-scale', type=float, default=1.)
    parser.add_argument('--latent-cycle-scale', type=float, default=1.,
                        help='Scale the existing code-reconstruction loss for a full-latent skill')
    parser.add_argument('--shared-skill-recipe', action='store_true',
                        help='Train a fresh RGB adapter with the common Waypoint encoder and objective')
    parser.add_argument('--waypoint-ablation', choices=('rank', 'input_conditioning', 'deterministic'),
                        help='Matched standalone Cube Waypoint architecture experiment')
    parser.add_argument('--lr', type=float, default=.00005)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--skill-grid')
    parser.add_argument('--grid-approach-only', action='store_true')
    parser.add_argument('--grid-rollout-latents', type=Path)
    parser.add_argument('--feedback')
    parser.add_argument('--transport-labels')
    parser.add_argument('--route-pair-corpus', type=Path)
    parser.add_argument('--route-pair-weight', type=float, default=0.)
    parser.add_argument('--nontransport-anchor', type=float, default=0.)
    parser.add_argument('--nontransport-skill-reference', type=Path)
    parser.add_argument('--corrective-data', type=Path)
    parser.add_argument('--corrective-weight', type=float, default=0.)
    parser.add_argument('--corrective-recovery-history', action='store_true')
    parser.add_argument('--recovery-latent-source', choices=('rollout', 'posterior'), default='rollout',
                        help='Use the recorded skill draw or infer a new code from the verified teacher suffix')
    parser.add_argument('--recovery-balance-episodes', action='store_true',
                        help='Set equal reconstruction weight for short interventions and full successful rollouts')
    parser.add_argument('--recovery-continuation-weight', type=float, default=0.,
                        help='Imitate recorded actor controls after a verified offline intervention')
    parser.add_argument('--recovery-preserve-prefix', action='store_true',
                        help='Imitate the original actor before the intervention as well')
    parser.add_argument('--recovery-motion-weight', type=float, default=0.)
    parser.add_argument('--recovery-yaw-weight', type=float, default=0.)
    parser.add_argument('--recovery-lift-weight', type=float, default=0.)
    parser.add_argument('--rgb-localization-weight', type=float, default=0.)
    parser.add_argument('--rgb-layout-weight', type=float, default=0.)
    parser.add_argument('--rgb-goal-marker', action='store_true')
    parser.add_argument('--corrective-replay-weights', type=Path)
    parser.add_argument('--avoidance-preferences', type=Path)
    parser.add_argument('--avoidance-preference-weight', type=float, default=0.)
    parser.add_argument('--clearance-labels', type=Path)
    parser.add_argument('--clearance-weight', type=float, default=0.)
    parser.add_argument('--keepout-geometry-labels', type=Path)
    parser.add_argument('--keepout-geometry-weight', type=float, default=0.)
    parser.add_argument('--push-contact-labels', type=Path)
    parser.add_argument('--push-contact-weight', type=float, default=0.)
    parser.add_argument('--push-pose-labels', type=Path)
    parser.add_argument('--push-pose-weight', type=float, default=0.)
    parser.add_argument('--grasp-motion-labels', type=Path)
    parser.add_argument('--grasp-motion-weight', type=float, default=0.)
    parser.add_argument('--contact-trust-weight', type=float, default=0.)
    parser.add_argument('--grasp-mask-labels', type=Path)
    parser.add_argument('--grasp-mask-weight', type=float, default=0.)
    parser.add_argument('--grasp-mask-layout-weight', type=float, default=0.)
    parser.add_argument('--grasp-heading-labels', type=Path)
    parser.add_argument('--grasp-heading-weight', type=float, default=0.)
    parser.add_argument('--keepout-mask-weight', type=float, default=0.)
    parser.add_argument('--cache-frozen-visual', action='store_true')
    parser.add_argument('--turn-pairs', type=Path)
    parser.add_argument('--turn-pair-weight', type=float, default=0.)
    parser.add_argument('--turn-pose-labels', type=Path)
    parser.add_argument('--turn-pose-weight', type=float, default=0.)
    parser.add_argument('--alignment-prefix-data', type=Path)
    parser.add_argument('--alignment-prefix-weight', type=float, default=0.)
    parser.add_argument('--alignment-prefix-chunks', type=int, default=1)
    parser.add_argument('--alignment-pose-labels', type=Path)
    parser.add_argument('--alignment-pose-weight', type=float, default=0.)
    parser.add_argument('--corrective-anchor', type=Path)
    parser.add_argument('--corrective-base-anchor', action='store_true')
    parser.add_argument('--approach-reference', type=Path)
    parser.add_argument('--approach-chunks', type=int, default=5)
    parser.add_argument('--approach-yaw-only', action='store_true')
    parser.add_argument('--replace-base-latent', action='store_true')
    parser.add_argument('--adapter-rank', type=int)
    parser.add_argument('--adapter-modulation-rank', type=int)
    parser.add_argument('--skill-spatial-grid', type=int, default=0)
    parser.add_argument('--skill-wide-encoder', action='store_true')
    parser.add_argument('--skill-spatial-context-dilation', type=int, default=0)
    parser.add_argument('--skill-orientation-moments', action='store_true')
    parser.add_argument('--skill-grasp-heading', action='store_true',
                        help='Keep the existing RGB heading projection in the T-shape skill')
    parser.add_argument('--marker-contrast', action='store_true')
    parser.add_argument('--initial-skill', type=Path)
    parser.add_argument('--finetune-skill', type=Path,
                        help='Start a new optimizer and data stream from a compatible skill checkpoint')
    parser.add_argument('--alternate-skill-camera', nargs=2, type=float)
    parser.add_argument('--goal-marker-only', action='store_true')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    deterministic = args.waypoint_ablation == 'deterministic'
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    task = args.task
    if (not 0. <= args.route_pair_weight < float('inf')
            or bool(args.route_pair_corpus) != bool(args.route_pair_weight)
            or (args.route_pair_corpus and (task not in ('keepout', 'waypoint')
                or not args.replace_base_latent or args.marker_contrast))):
        parser.error('Paired route supervision needs the standard RGB adapter and its unified corpus')
    if args.skill_grasp_heading and (task != 'tshape' or not args.replace_base_latent
                                     or not args.skill_spatial_grid or args.skill_orientation_moments):
        parser.error('The T-shape RGB heading projection needs the 16D skill and a spatial grid')
    if args.recovery_latent_source == 'posterior' and not args.corrective_recovery_history:
        parser.error('A teacher-suffix posterior requires supervised recovery intervals')
    if (not 0. <= args.grasp_mask_weight < float('inf') or
            bool(args.grasp_mask_labels) != bool(args.grasp_mask_weight) or
            (args.grasp_mask_labels and (task != 'tshape' or not args.corrective_recovery_history or
             not args.replace_base_latent or not args.corrective_data or args.alternate_skill_camera or
             args.goal_marker_only))):
        parser.error('Grasp masks need a two-camera 16D T-shape recovery corpus')
    if (not 0. <= args.grasp_mask_layout_weight < float('inf') or
            (args.grasp_mask_layout_weight and not args.grasp_mask_labels)):
        parser.error('Grasp layout supervision needs native per-part training masks')
    if (not 0. <= args.grasp_heading_weight < float('inf')
            or bool(args.grasp_heading_labels) != bool(args.grasp_heading_weight)
            or (args.grasp_heading_labels and (not args.grasp_mask_labels or not args.skill_spatial_grid
                                               or args.skill_orientation_moments
                                               or not (args.finetune_skill or args.resume)))):
        parser.error('Grasp-heading supervision needs a compatible skill, spatial grid, and native labels')
    if (not 0. <= args.keepout_mask_weight < float('inf') or
            (args.keepout_mask_weight and (task != 'keepout' or not args.corrective_recovery_history or
              not args.replace_base_latent or not args.corrective_data or args.marker_contrast))):
        parser.error('Keepout masks require paired marked and clean RGB recovery histories')
    if args.adapter_modulation_rank is not None and (task == 'base' or not 1 <= args.adapter_modulation_rank <= 128):
        parser.error('Choose a valid modulation rank for a skill adapter')
    if args.cache_frozen_visual and task == 'base':
        parser.error('Only an adapter fit has frozen base visual features')
    if (not 0. <= args.turn_pair_weight < float('inf') or bool(args.turn_pairs) != bool(args.turn_pair_weight)
            or (args.turn_pairs and (task != 'tshape' or not args.replace_base_latent
                                    or args.goal_marker_only or args.alternate_skill_camera))):
        parser.error('Use matched turn supervision with the standard two-view T-shape adapter')
    if (not 0. <= args.turn_pose_weight < float('inf')
            or bool(args.turn_pose_labels) != bool(args.turn_pose_weight)
            or (args.turn_pose_labels and not args.turn_pairs)):
        parser.error('T-shape pose supervision needs paired RGB training histories')
    if (not 0. <= args.alignment_prefix_weight < float('inf') or
            bool(args.alignment_prefix_data) != bool(args.alignment_prefix_weight) or
            not 1 <= args.alignment_prefix_chunks <= 6 or
            (args.alignment_prefix_chunks != 1 and not args.alignment_prefix_data) or
            (args.alignment_prefix_data and (task != 'tshape' or not args.replace_base_latent or
                                            args.goal_marker_only or args.alternate_skill_camera))):
        parser.error('Alignment coverage needs the standard two-camera 16D T-shape skill')
    if (not 0. <= args.alignment_pose_weight < float('inf') or
            bool(args.alignment_pose_labels) != bool(args.alignment_pose_weight) or
            (args.alignment_pose_labels and (not args.alignment_prefix_data or args.alignment_prefix_chunks < 2))):
        parser.error('Alignment pose supervision requires verified multi-replan training histories')
    if args.approach_reference and (task not in ('tshape', 'pushbox') or not args.replace_base_latent
                                    or not args.resume or not 1 <= args.approach_chunks < 30):
        parser.error('Approach supervision requires an object skill, its learned latent, and a resume checkpoint')
    if args.approach_yaw_only and not args.approach_reference:
        parser.error('Yaw-only approach supervision requires a retained adapter reference')
    if args.skill_spatial_grid and (task == 'base' or not args.replace_base_latent or args.initial_skill):
        parser.error('The spatial grid needs a full-latent skill and an optional --resume checkpoint')
    if args.skill_wide_encoder and (task == 'base' or not args.replace_base_latent or
            not (args.finetune_skill or args.resume) or args.skill_orientation_moments or args.skill_spatial_context_dilation):
        parser.error('Widening needs a compatible full-latent skill checkpoint and its original spatial features')
    if args.skill_spatial_context_dilation and (task == 'base' or not args.replace_base_latent or
            not 2 <= args.skill_spatial_context_dilation <= 12 or not (args.finetune_skill or args.resume)):
        parser.error('Expanded spatial context requires a compatible full-latent skill checkpoint')
    if args.skill_orientation_moments and (task == 'base' or not args.replace_base_latent or not args.resume or
                                            args.skill_spatial_grid):
        parser.error('The orientation readout needs a full-latent skill resume without a spatial grid')
    if args.marker_contrast and (task not in ('keepout', 'waypoint') or not args.replace_base_latent):
        parser.error('Marker contrast applies to the spatial adapters with full skill latents')
    if args.marker_contrast:
        from visual_latent16.marker_observation import marker_difference
    if args.initial_skill and (not args.replace_base_latent or args.resume):
        parser.error('Initialize a fresh 16D skill with --initial-skill, or continue training with --resume')
    if args.finetune_skill and (task == 'base' or not args.replace_base_latent or args.initial_skill or args.resume):
        parser.error('Fine-tuning starts a new run from a compatible 16D skill checkpoint')
    if not 0. < args.latent_cycle_scale < float('inf') or (args.latent_cycle_scale!=1. and not args.replace_base_latent):
        parser.error('A custom latent cycle scale must be finite, positive, and used with a full-latent skill')
    if args.alternate_skill_camera and (task != 'tshape' or not args.replace_base_latent):
        parser.error('The calibrated alternate view is defined for the full-latent T-shape adapter')
    if args.goal_marker_only and (task != 'tshape' or not args.replace_base_latent or args.alternate_skill_camera):
        parser.error('Use the circular target for a 16D T-shape skill with the standard views')
    if not 0. <= args.nontransport_anchor < float('inf'):
        parser.error('The non-transport anchor weight must be finite and nonnegative')
    if args.nontransport_anchor and (task != 'keepout' or not args.replace_base_latent or not args.transport_labels):
        parser.error('The non-transport anchor requires the 16D keepout demonstrations and their loss masks')
    if args.nontransport_skill_reference and not args.nontransport_anchor:
        parser.error('A skill reference requires a positive non-transport anchor weight')
    if (args.corrective_data is None) != (args.corrective_weight == 0.) or not 0. <= args.corrective_weight < float('inf'):
        parser.error('Provide both a corrective corpus and a finite positive loss weight')
    if args.corrective_data and (task == 'base' or not args.replace_base_latent):
        parser.error('Corrective episodes apply to a full-latent skill adapter')
    if (args.corrective_recovery_history or args.corrective_anchor) and not args.corrective_data:
        parser.error('Recovery training needs a corrective corpus')
    if args.recovery_balance_episodes and not args.corrective_recovery_history:
        parser.error('Episode balancing requires verified native correction histories')
    if (not 0. <= args.recovery_continuation_weight < float('inf') or
            (args.recovery_continuation_weight and not args.corrective_recovery_history)):
        parser.error('Continuation supervision needs verified native recovery histories')
    if args.recovery_preserve_prefix and not args.recovery_continuation_weight:
        parser.error('Prefix preservation needs an actor preservation weight')
    if args.corrective_base_anchor and (task != 'keepout' or not args.corrective_recovery_history or args.corrective_anchor):
        parser.error('Frozen-base anchoring applies to Keepout recovery training with one anchor')
    if (not 0. <= args.recovery_motion_weight < float('inf') or
            (args.recovery_motion_weight and (task not in ('tshape', 'pushbox') or not args.corrective_recovery_history))):
        parser.error('Accumulated motion supervision applies to object-skill recovery clips')
    if (not 0. <= args.recovery_yaw_weight < float('inf') or
            (args.recovery_yaw_weight and (task != 'tshape' or not args.corrective_recovery_history))):
        parser.error('Yaw direction supervision applies to T-shape recovery clips')
    if (not 0. <= args.recovery_lift_weight < float('inf') or
            (args.recovery_lift_weight and (task != 'tshape' or not args.corrective_recovery_history))):
        parser.error('Contact-to-lift supervision requires native T-shape recovery clips')
    if (not 0. <= args.rgb_localization_weight < float('inf') or
            (args.rgb_localization_weight and (task not in ('keepout', 'tshape', 'pushbox')
                                               or not args.replace_base_latent))):
        parser.error('RGB localization supervision requires a full-latent Keepout or object adapter')
    if (not 0. <= args.rgb_layout_weight < float('inf') or
            (args.rgb_layout_weight and not args.rgb_localization_weight)):
        parser.error('RGB layout supervision requires the corresponding localization targets')
    if args.rgb_goal_marker and (task != 'pushbox' or not args.rgb_localization_weight):
        parser.error('Use the visible goal marker with PushBox localization supervision')
    if args.corrective_replay_weights and (task != 'pushbox' or not args.corrective_recovery_history):
        parser.error('Replay weights require PushBox corrective histories')
    if (not 0. <= args.avoidance_preference_weight < float('inf') or
            bool(args.avoidance_preferences) != bool(args.avoidance_preference_weight) or
            (args.avoidance_preferences and (task not in ('keepout', 'pushbox') or
                                               not args.corrective_recovery_history))):
        parser.error('An avoidance preference needs verified Keepout or PushBox recovery histories')
    if (not 0. <= args.clearance_weight < float('inf') or bool(args.clearance_labels) != bool(args.clearance_weight)
            or (args.clearance_labels and (task != 'keepout' or not args.corrective_recovery_history))):
        parser.error('Measured clearance supervision requires Keepout recovery histories')
    if (not 0. <= args.keepout_geometry_weight < float('inf')
            or bool(args.keepout_geometry_labels) != bool(args.keepout_geometry_weight)
            or (args.keepout_geometry_labels and (task != 'keepout' or not args.corrective_recovery_history))):
        parser.error('Keepout geometry supervision requires verified corrective histories')
    if (not 0. <= args.push_contact_weight < float('inf')
            or bool(args.push_contact_labels) != bool(args.push_contact_weight)
            or (args.push_contact_labels and (task != 'pushbox' or not args.corrective_recovery_history))):
        parser.error('Measured contact supervision requires PushBox recovery histories')
    if (not 0. <= args.push_pose_weight < float('inf') or bool(args.push_pose_labels) != bool(args.push_pose_weight)
            or (args.push_pose_labels and (task != 'pushbox' or not args.corrective_recovery_history))):
        parser.error('Contact pose supervision requires verified PushBox recovery histories')
    if (not 0. <= args.grasp_motion_weight < float('inf') or
            bool(args.grasp_motion_labels) != bool(args.grasp_motion_weight) or
            (args.grasp_motion_labels and (task != 'tshape' or not args.corrective_recovery_history))):
        parser.error('Measured grasp-motion supervision requires T-shape recovery histories')
    if (not 0. <= args.contact_trust_weight < float('inf') or
            (args.contact_trust_weight and not (args.grasp_motion_labels or args.push_contact_labels))):
        parser.error('A contact trust penalty requires measured action effects')
    if not 0. < args.grid_loss_scale < float('inf') or (args.grid_loss_scale != 1. and not args.skill_grid):
        parser.error('Use a finite positive grid loss scale with a skill grid')
    if (args.grid_approach_only or args.grid_rollout_latents) and (
            not args.skill_grid or not args.replace_base_latent or task not in ('tshape', 'pushbox')):
        parser.error('Approach correction requires an object skill with a full latent and corrective RGB queries')
    if args.grid_rollout_latents and not args.grid_approach_only:
        parser.error('Use logged rollout latents for the approach-only correction comparison')
    if args.shared_skill_recipe:
        permitted = {'shared_skill_recipe', 'task', 'data', 'run', 'base', 'steps', 'save_every', 'seed',
                     'batch', 'device', 'cache_frozen_visual', 'replace_base_latent', 'adapter_rank',
                     'waypoint_ablation'}
        if args.waypoint_ablation:
            permitted.add('resume')
        changed = [name for name, value in vars(args).items()
                   if name not in permitted and value != parser.get_default(name)]
        if task == 'base' or not args.replace_base_latent or (args.adapter_rank or 8) > 64 or changed:
            parser.error('Shared skill training requires a fresh full-latent RGB skill and the common objective '
                         f'with LoRA rank at most 64. Unsupported overrides: {", ".join(changed)}')
    if args.waypoint_ablation:
        from visual_latent16.waypoint_ablation import RANKS
        if (task != 'waypoint' or not args.shared_skill_recipe or not args.replace_base_latent
                or not args.cache_frozen_visual or args.adapter_rank not in RANKS
                or args.batch != 8 or args.steps > 3000
                or (args.waypoint_ablation != 'rank' and args.adapter_rank != 32)):
            parser.error('Use the matched Waypoint ablation recipe with batch 8, cached frozen RGB, '
                         'a full skill latent configuration, at most 3000 updates and a supported rank')
    recipe_task = 'waypoint' if args.shared_skill_recipe or task in ('tshape', 'pushbox') else task
    cfg = recipe_for(recipe_task, 'published')
    if deterministic:
        cfg = replace(cfg, latent=0., kl=0.)
    if args.latent_cycle_scale!=1.:
        cfg=replace(cfg,latent=cfg.latent*args.latent_cycle_scale)
    device = args.device
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'latest.pt').exists() and not args.resume:
        parser.error('Existing run requires an explicit full resume checkpoint')
    if task == 'base':
        if args.base or args.skill_grid or args.transport_labels or args.replace_base_latent or args.adapter_rank:
            parser.error('Base training uses unmarked RGB/action demonstrations only')
        model = BasePolicy('fine', True, action_dim=5, view_count=2, z_dim=16).to(device)
    else:
        if not args.base:
            parser.error('An independent skill requires its exact frozen 16D base')
        base, base_checkpoint = load_base(args.base, device)
        assert base_checkpoint['info']['live_discriminator_saved']
        assert base.config.z_dim == 16 and not base.config.route_feature
        adapter = published_adapter_config(recipe_task)
        if args.adapter_rank is not None:
            if args.adapter_rank < 1 and not (args.waypoint_ablation == 'rank' and args.adapter_rank == 0):
                parser.error('Adapter rank must be positive')
            adapter = replace(adapter, rank=args.adapter_rank)
        if args.adapter_modulation_rank is not None:
            adapter = replace(adapter, modulation_rank=args.adapter_modulation_rank)
        if args.replace_base_latent:
            adapter = replace(adapter, new_z_dim=base.config.z_dim, replace_base_latent=True)
        if args.waypoint_ablation:
            from visual_latent16.waypoint_ablation import build_policy
            model = build_policy(base, adapter, args.waypoint_ablation, True).to(device)
        else:
            model = SkillPolicy(base, adapter, True, initialize_discriminator=True,
                                spatial_grid_size=args.skill_spatial_grid,
                                orientation_moments=args.skill_orientation_moments).to(device)
        if args.skill_wide_encoder:
            from visual_object_diagnostic16.train_wide_skill_vision import widen

            model.vision = widen(model.vision.cpu()).to(device)
        if args.skill_spatial_context_dilation:
            model.vision.enable_spatial_context(args.skill_spatial_context_dilation)
        if args.grasp_heading_labels or args.skill_grasp_heading:
            model.vision.enable_grasp_heading()
        assert not model.actor.config.sign_feature
    nontransport_skill = None
    nontransport_skill_sha = None
    if args.nontransport_skill_reference:
        from visual_latent16.models import load_skill

        nontransport_skill_sha = sha256(args.nontransport_skill_reference)
        nontransport_skill, reference = load_skill(args.nontransport_skill_reference, base, device)
        assert reference['task'] == task
        assert nontransport_skill.actor.config.replace_base_latent
        assert reference['info'].get('rgb_skill_marker_delta', False) == args.marker_contrast
        nontransport_skill.eval().requires_grad_(False)
        del reference
    approach_reference = None
    approach_protocol = None
    if args.approach_reference:
        from visual_latent16.models import load_skill

        approach_reference, saved_reference = load_skill(args.approach_reference, base, device)
        if saved_reference['task'] != task or not approach_reference.actor.config.replace_base_latent:
            raise ValueError('Approach preservation needs the retained adapter for the same task')
        approach_reference.eval().requires_grad_(False)
        approach_protocol = dict(reference_sha256=sha256(args.approach_reference),
                                 reference_step=saved_reference['step'], approach_chunks=args.approach_chunks,
                                 executed_actions=8, imitation_weight=1., later_preservation_weight=.5)
        if args.approach_yaw_only:
            approach_protocol.update(imitated_channels=['yaw'], other_approach_preservation_weight=.5)
        del saved_reference
    corrective_reference = None
    if args.corrective_anchor:
        from visual_latent16.models import load_skill

        corrective_reference, saved_reference = load_skill(args.corrective_anchor, base, device)
        if (saved_reference['task'] != task or corrective_reference.actor.config != model.actor.config or
                saved_reference['info'].get('rgb_skill_marker_delta', False) != args.marker_contrast):
            raise ValueError('Corrective anchoring requires the retained adapter for the same task and RGB input')
        corrective_reference.eval().requires_grad_(False)
        del saved_reference
    transfer = None
    if args.initial_skill:
        from .initialize_skill_latent import initialize_from_adapter

        training_device = torch.device(device)
        index = training_device.index
        devices = [index if index is not None else torch.cuda.current_device()] if training_device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            transfer = initialize_from_adapter(model, base, args.initial_skill, task, device)
    finetune = None
    if args.finetune_skill:
        from visual_latent16.models import load_skill

        previous, saved = load_skill(args.finetune_skill, base, device)
        previous_info = saved['info']
        if (saved['task'] != task or previous.actor.config != model.actor.config or
                previous_info.get('rgb_skill_marker_delta', False) != args.marker_contrast or
                previous_info.get('goal_marker_only', False) != args.goal_marker_only or
                (previous_info.get('alternate_skill_camera') or []) != (args.alternate_skill_camera or [])):
            raise ValueError('Fine-tuning needs the same task, adapter configuration, and RGB presentation')
        add_grid = args.skill_spatial_grid and not previous.vision.spatial_grid_size
        allowed_missing = {'vision.spatial_projection.weight'} if add_grid else set()
        if args.skill_wide_encoder and previous.vision.precision == base.visual_precision:
            previous.vision = widen(previous.vision.cpu()).to(device)
        previous_dilation = previous.vision.spatial_context_dilation
        if args.skill_spatial_context_dilation and not previous_dilation:
            allowed_missing.update(name for name in model.state_dict() if name.startswith('vision.spatial_context.'))
        elif args.skill_spatial_context_dilation != previous_dilation:
            raise ValueError('Fine-tune with the original spatial context dilation or expand an existing encoder')
        if args.grasp_heading_labels and previous.vision.grasp_heading is None:
            allowed_missing.update(name for name in model.state_dict()
                                   if name.startswith(('vision.grasp_heading.', 'vision.grasp_heading_projection.')))
        compatibility = model.load_state_dict(previous.state_dict(), strict=not allowed_missing)
        if set(compatibility.missing_keys) != allowed_missing or compatibility.unexpected_keys:
            raise ValueError('Fine-tuning checkpoint does not match the retained parameters of the skill')
        finetune = {'checkpoint_sha256': sha256(args.finetune_skill), 'checkpoint_step': saved['step'],
                    'optimizer_and_data_stream_reinitialized': True}
        del previous, saved
    dataset = Episodes(args.data, task, args.transport_labels)
    route_pairs = None
    if args.route_pair_corpus:
        from .route_pair_supervision import RoutePairs, route_pair_loss

        route_pairs = RoutePairs(args.route_pair_corpus, task, args.data)
    if args.alternate_skill_camera or args.goal_marker_only:
        if not all(has_skill_observation(path, args.alternate_skill_camera, args.goal_marker_only)
                   for path in {p for p, _ in dataset.items}):
            raise ValueError('The T-shape corpus uses a different observation presentation')
    if task != 'base':
        assert dataset.image_size == base_checkpoint['info']['image_size']
    batches = BatchStream(dataset, args.batch, args.seed + 202)
    preferences = None
    if args.avoidance_preferences:
        preference_source = json.loads(args.avoidance_preferences.read_text())
        if (not preference_source['complete'] or not preference_source['training_only'] or
                preference_source['held_test_used'] or preference_source['task'] != task or
                preference_source['source_sha256'] != sha256(args.corrective_data.parent / 'CORPUS.json')):
            raise ValueError('Avoidance preferences do not match the corrective training corpus')
        preferences = preference_source['labels']
    clearance_labels = None
    if args.clearance_labels:
        clearance_source = json.loads(args.clearance_labels.read_text())
        if (not clearance_source['complete'] or not clearance_source['training_only']
                or clearance_source['held_test_used'] or clearance_source['task'] != task
                or clearance_source['source_sha256'] != sha256(args.corrective_data.parent / 'CORPUS.json')):
            raise ValueError('Clearance labels do not match the corrective training corpus')
        clearance_labels = clearance_source['labels']
    push_contact_labels = None
    if args.push_contact_labels:
        push_contact_source = json.loads(args.push_contact_labels.read_text())
        if (not push_contact_source['complete'] or not push_contact_source['training_only']
                or push_contact_source['held_test_used'] or push_contact_source['task'] != task):
            raise ValueError('Use only verified offline PushBox contact labels')
        push_contact_labels = push_contact_source['labels']
    push_pose_labels = None
    if args.push_pose_labels:
        push_pose_source = json.loads(args.push_pose_labels.read_text())
        if (not push_pose_source['complete'] or not push_pose_source['training_only'] or
                push_pose_source['held_test_used'] or push_pose_source['task'] != task or
                push_pose_source['maximum_rgb_error'] > 1 or
                push_pose_source['source_sha256'] != sha256(args.corrective_data.parent / 'CORPUS.json')):
            raise ValueError('Contact poses do not match the verified PushBox RGB recovery corpus')
        push_pose_labels = push_pose_source['labels']
    keepout_geometry = None
    if args.keepout_geometry_labels:
        geometry_source = json.loads(args.keepout_geometry_labels.read_text())
        if (not geometry_source['complete'] or not geometry_source['training_only']
                or geometry_source['held_test_used'] or geometry_source['task'] != task
                or geometry_source['source_sha256'] != sha256(args.corrective_data.parent / 'CORPUS.json')):
            raise ValueError('Keepout relative geometry labels must come from this corrective corpus')
        keepout_geometry = geometry_source['labels']
    grasp_motion_labels = None
    if args.grasp_motion_labels:
        grasp_source = json.loads(args.grasp_motion_labels.read_text())
        if (not grasp_source['complete'] or not grasp_source['training_only'] or grasp_source['held_test_used'] or
                grasp_source['task'] != task or
                grasp_source['corpus_sha256'] != sha256(args.corrective_data.parent / 'CORPUS.json')):
            raise ValueError('Grasp motion labels must refer to the exact corrective RGB histories')
        grasp_motion_labels = grasp_source['labels']
    corrections = (Episodes(args.corrective_data, task, recovery_history=args.corrective_recovery_history,
                            avoidance_preferences=preferences, clearance_labels=clearance_labels,
                            push_contact_labels=push_contact_labels, keepout_geometry=keepout_geometry,
                            grasp_motion_labels=grasp_motion_labels, push_pose_labels=push_pose_labels)
                   if args.corrective_data else None)
    if corrections is not None:
        if corrections.image_size != dataset.image_size or not all(
            has_skill_observation(path, args.alternate_skill_camera, args.goal_marker_only)
            for path in {path for path, _ in corrections.items}
        ):
            raise ValueError('Corrective episodes must use the main corpus RGB presentation')
        if push_contact_labels is not None and not set(push_contact_labels) <= {p.stem for p, _ in corrections.items}:
            raise ValueError('PushBox contact labels must refer to episodes in the corrective corpus')
    replay_weights = None
    if args.corrective_replay_weights:
        replay_info = json.loads(args.corrective_replay_weights.read_text())
        names = {path.stem for path, _ in corrections.items}
        replay_priority = 'terminal' if 'terminal_training_seeds' in replay_info else 'priority'
        priority = set(replay_info[f'{replay_priority}_training_seeds'])
        fraction = float(replay_info[f'{replay_priority}_fraction'])
        if (not replay_info['training_only'] or replay_info['held_test_used'] or not 0 < fraction < 1
                or not priority or not priority < names or len(names) != len(corrections)):
            raise ValueError('Replay weighting must identify a subset of the training histories')
        priority_weight = fraction * (len(names) - len(priority)) / ((1 - fraction) * len(priority))
        replay_weights = torch.tensor([priority_weight if path.stem in priority else 1.
                                       for path, _ in corrections.items], dtype=torch.float64)
    corrective_batches = (BatchStream(corrections, min(args.batch, 2), args.seed + 205, weights=replay_weights)
                          if corrections else None)
    corrective_rng = torch.Generator(device=device).manual_seed(args.seed + 206) if corrections else None
    turn_batches = turn_rng = pose_readout = pose_optimizer = None
    if args.turn_pairs:
        from .turn_pairs import TurnPairs

        turn_dataset = TurnPairs(args.turn_pairs, pose_root=args.turn_pose_labels)
        turn_batches = BatchStream(turn_dataset, 2, args.seed + 207)
        turn_rng = torch.Generator(device=device).manual_seed(args.seed + 208)
        if turn_dataset.pose_manifest is not None:
            with torch.random.fork_rng(devices=[]):
                pose_readout = torch.nn.Linear(model.vision.memory.hidden_size, 7).to(device)
            pose_optimizer = torch.optim.Adam(pose_readout.parameters(), lr=.001)
    if keepout_geometry is not None:
        with torch.random.fork_rng(devices=[]):
            pose_readout = torch.nn.Linear(model.vision.memory.hidden_size, 4).to(device)
        pose_optimizer = torch.optim.Adam(pose_readout.parameters(), lr=.001)
    if push_pose_labels is not None:
        with torch.random.fork_rng(devices=[]):
            pose_readout = torch.nn.Linear(model.vision.memory.hidden_size, 7).to(device)
        pose_optimizer = torch.optim.Adam(pose_readout.parameters(), lr=.001)
    alignment_batches = alignment_rng = None
    if args.alignment_prefix_data:
        from .alignment_prefix import AlignmentPrefixes, prior_alignment_history_loss, prior_alignment_loss

        alignment_data = AlignmentPrefixes(args.alignment_prefix_data, chunks=args.alignment_prefix_chunks,
                                           pose_labels=args.alignment_pose_labels)
        alignment_batches = BatchStream(alignment_data, min(2, len(alignment_data)), args.seed + 215)
        alignment_rng = torch.Generator(device=device).manual_seed(args.seed + 216)
        alignment_objective = prior_alignment_loss if args.alignment_prefix_chunks == 1 else prior_alignment_history_loss
        if args.alignment_pose_labels and pose_readout is None:
            with torch.random.fork_rng(devices=[]):
                pose_readout = torch.nn.Linear(model.vision.memory.hidden_size, 7).to(device)
            pose_optimizer = torch.optim.Adam(pose_readout.parameters(), lr=.001)
    visual_cache = corrective_cache = None
    if args.cache_frozen_visual:
        visual_cache = FrozenVisualCache(model.base_vision, dataset, device)
        if corrections:
            corrective_cache = FrozenVisualCache(model.base_vision, corrections, device)
    feedback = FeedbackEpisodes(args.feedback) if args.feedback else None
    if feedback is not None:
        assert task == 'base' and feedback.image_size == dataset.image_size
    feedback_batches = BatchStream(feedback, args.batch, args.seed + 204) if feedback else None
    grid_options = None
    rollout_latents = None
    if args.grid_approach_only:
        grid_options = {'max_query_control': 32, 'target_executed_actions': 8,
                        'code_source': 'training posterior mean'}
    if args.grid_rollout_latents:
        source = json.loads(args.grid_rollout_latents.read_text())
        if (not source['complete'] or source['task'] != task or
                source['query_manifest_sha256'] != sha256(Path(args.skill_grid) / 'DONE.json')):
            raise ValueError('Logged rollout latent manifest does not match the corrective RGB queries')
        rollout_latents = source['rollout_skill_latents']
        grid_options.update(code_source='Gaussian latent used to generate the visited RGB history',
                            rollout_manifest_sha256=sha256(args.grid_rollout_latents))
    grid = SkillGridEpisodes(args.skill_grid, task, approach_only=args.grid_approach_only,
                             rollout_latents=rollout_latents) if args.skill_grid else None
    if grid is not None:
        assert task != 'base' and grid.image_size == dataset.image_size
    grid_batches = BatchStream(grid, args.grid_batch, args.seed + 203) if grid else None
    discriminator = model.discriminator
    ge = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('discriminator.')]
    visual_readout_parameters = list(model.vision.orientation_readout.parameters()) if args.skill_orientation_moments else []
    if args.grasp_heading_labels:
        visual_readout_parameters = [*model.vision.grasp_heading.parameters(), *model.vision.grasp_heading_projection.parameters()]
    readout_parameter_ids = {id(p) for p in visual_readout_parameters}
    optimizer = torch.optim.Adam([p for p in ge if id(p) not in readout_parameter_ids], lr=args.lr, betas=(.5, .99))
    if visual_readout_parameters:
        optimizer.add_param_group({'params': visual_readout_parameters, 'lr': .0001})
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr * .5, betas=(.5, .99))
    ema = deepcopy(model).eval().requires_grad_(False)
    localization = localization_optimizer = None
    if args.rgb_localization_weight:
        vision = model.vision
        localization = ObjectLocalizationLoss(
            vision.memory.hidden_size, vision.view_count, crossbar=task == 'tshape',
            keepout=task == 'keepout', goal_marker=args.rgb_goal_marker, layout_weight=args.rgb_layout_weight
        ).to(device)
        localization_optimizer = torch.optim.Adam(localization.parameters(), lr=.001)
    grasp_mask_batches = grasp_mask_loss = grasp_mask_optimizer = None
    if args.grasp_mask_labels:
        from .grasp_masks import GraspMaskFrames

        grasp_mask_frames = GraspMaskFrames(args.grasp_mask_labels, args.grasp_heading_labels)
        source = args.corrective_data.parent / 'CORPUS.json'
        manifest = json.loads(grasp_mask_frames.manifest.read_text())
        if manifest['corpus_sha256'] != sha256(source):
            raise ValueError('The grasp masks must match the corrective replay corpus')
        grasp_mask_batches = BatchStream(grasp_mask_frames, 6, args.seed + 217)
        with torch.random.fork_rng(devices=[]):
            feature_channels = model.vision.pooled_size // (3 * model.vision.view_count)
            grasp_mask_loss = DenseLocalizationLoss(feature_channels, len(grasp_mask_frames.parts),
                                                     args.grasp_mask_layout_weight).to(device)
        grasp_mask_optimizer = torch.optim.Adam(grasp_mask_loss.parameters(), lr=.001)
    keepout_mask_readout = keepout_mask_optimizer = None
    if args.keepout_mask_weight:
        with torch.random.fork_rng(devices=[]):
            keepout_mask_readout = DenseLocalizationLoss(model.vision.pooled_size // (3 * model.vision.view_count), 2).to(device)
        keepout_mask_optimizer = torch.optim.Adam(keepout_mask_readout.parameters(), lr=.001)
    recorded_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                     if key not in ('replace_base_latent', 'adapter_rank', 'adapter_modulation_rank', 'marker_contrast', 'initial_skill',
                                    'alternate_skill_camera', 'goal_marker_only', 'nontransport_anchor',
                                    'nontransport_skill_reference',
                                    'corrective_data', 'corrective_weight', 'finetune_skill',
                                     'corrective_recovery_history', 'corrective_anchor',
                                     'corrective_base_anchor', 'recovery_balance_episodes', 'recovery_continuation_weight',
                                     'recovery_preserve_prefix',
                                     'recovery_motion_weight', 'recovery_yaw_weight',
                                     'recovery_lift_weight',
                                     'rgb_localization_weight', 'rgb_layout_weight', 'rgb_goal_marker',
                                     'corrective_replay_weights',
                                     'avoidance_preferences', 'avoidance_preference_weight', 'cache_frozen_visual',
                                     'turn_pairs', 'turn_pair_weight', 'route_pair_corpus', 'route_pair_weight',
                                     'turn_pose_labels', 'turn_pose_weight',
                                     'alignment_prefix_data', 'alignment_prefix_weight',
                                     'alignment_pose_labels', 'alignment_pose_weight',
                                     'clearance_labels', 'clearance_weight',
                                     'keepout_geometry_labels', 'keepout_geometry_weight',
                                     'push_contact_labels', 'push_contact_weight', 'push_pose_labels', 'push_pose_weight',
                                     'grasp_motion_labels', 'grasp_motion_weight', 'contact_trust_weight',
                                     'grasp_mask_labels', 'grasp_mask_weight', 'grasp_mask_layout_weight',
                                     'grasp_heading_labels', 'grasp_heading_weight', 'keepout_mask_weight',
                                     'skill_spatial_context_dilation', 'skill_wide_encoder',
                                    'grid_approach_only', 'grid_rollout_latents') or value}
    if args.grid_loss_scale == 1.:
        del recorded_args['grid_loss_scale']
    if args.latent_cycle_scale == 1.:
        del recorded_args['latent_cycle_scale']
    if not args.skill_grasp_heading:
        del recorded_args['skill_grasp_heading']
    if args.recovery_latent_source == 'rollout':
        del recorded_args['recovery_latent_source']
    if args.alignment_prefix_chunks == 1:
        del recorded_args['alignment_prefix_chunks']
    if args.waypoint_ablation is None:
        del recorded_args['waypoint_ablation']
    info = checkpoint_info(model, dict(
        image_size=dataset.image_size, args=recorded_args, episodes=len(dataset),
        parameters=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in ge),
        training_recipe='unlabelled16_published_family_v2_posterior_sample', source_recipe=recipe_task,
        retained_loss_recipe={key: value for key, value in cfg.dictionary().items() if key not in ['known', 'label', 'counterfactual']},
        removed_supervised_terms=dict(known_code_reconstruction=cfg.known, teacher_code_label=cfg.label, labelled_counterfactual=cfg.counterfactual),
        teacher_code_fields_read=False, latent_semantics='Learned jointly from RGB/actions; no assigned coordinates',
        base_code_for_skill='Detached sample mu+exp(.5*logvar)*randn from exact frozen base posterior on unmarked RGB and demonstration actions; training only',
        skill_grid_base_code='Unchanged frozen posterior mean for grid windows',
        posterior_sample_correction='v2: main skill base-code distribution only; base training math, grid means, losses, data, architecture and optimizer unchanged',
        parent_v1_trainer_sha256='ff1a7d4901d64df8fae31973be83353b1255ff9236a10b0309a3dac56f008c9c',
        pixel_inputs_only=True, full_fp32=True, visual_precision='fine', live_discriminator_saved=True,
        selection_weights='raw skill' if cfg.raw_skill_inference else 'EMA visual/action generator',
        encoder_layer_masks=task != 'base', adapter_config=None if task == 'base' else asdict(model.actor.config),
        freeze_skill_vision=False, frozen_reference=getattr(model, 'frozen_reference', None),
        skill_grid_queries=len(grid) if grid else 0, feedback_episodes=len(feedback) if feedback else 0))
    if args.replace_base_latent:
        info.update(training_recipe='unlabelled16_skill_latent_replacement_v1', skill_z_dim=base.config.z_dim,
                    base_code_for_skill='Active branch uses the learned skill code through the frozen base mapping',
                    skill_grid_base_code='Skill posterior mean supplies the entire active latent',
                    preservation_reference='Frozen generator separately evaluated at the posterior and prior skill codes',
                    discriminator_conditioning='RGB base and skill features')
    if args.waypoint_ablation:
        from visual_latent16.waypoint_ablation import parameter_breakdown
        info['parameter_breakdown'] = parameter_breakdown(model)
        info['waypoint_ablation_mode'] = args.waypoint_ablation
        if deterministic:
            info.update(base_code_for_skill='Fixed zero latent in the active frozen generator',
                        preservation_reference='Frozen generator evaluated at the same neutral zero latent',
                        latent_semantics='Deterministic visual-only skill context; no private mapping or posterior encoder',
                        disabled_objectives=['KL', 'latent cycle', 'stochastic posterior reconstruction'])
    if args.marker_contrast:
        info["rgb_skill_marker_delta"] = True
    if args.alternate_skill_camera:
        info["alternate_skill_camera"] = args.alternate_skill_camera
    if args.goal_marker_only:
        info["goal_marker_only"] = True
    if args.nontransport_anchor:
        info['nontransport_anchor'] = args.nontransport_anchor
    if nontransport_skill_sha:
        info['nontransport_skill_reference_sha256'] = nontransport_skill_sha
    if args.grid_loss_scale != 1.:
        info['grid_loss_scale'] = args.grid_loss_scale
    if grid_options:
        info['corrective_grid_selection'] = grid_options
    if corrective_batches:
        info['corrective_training'] = {'episodes': len(corrections), 'weight': args.corrective_weight}
        if args.corrective_recovery_history:
            if args.recovery_latent_source == 'rollout':
                info['corrective_training']['replay_actual_skill_code_and_mask_learner_prefix'] = True
            else:
                info['corrective_training']['infer_skill_code_from_teacher_suffix_and_mask_learner_prefix'] = True
        if args.recovery_balance_episodes:
            info['corrective_training']['equal_episode_reconstruction_weight'] = True
        if args.recovery_continuation_weight:
            info['corrective_training']['verified_continuation_weight'] = args.recovery_continuation_weight
            if args.recovery_preserve_prefix:
                info['corrective_training']['preserve_actor_prefix_before_intervention'] = True
        if args.recovery_motion_weight:
            info['corrective_training']['executed_motion_error_weight'] = args.recovery_motion_weight
            if args.recovery_yaw_weight:
                info['corrective_training']['yaw_direction_weight'] = args.recovery_yaw_weight
            if args.recovery_lift_weight:
                info['corrective_training']['recovered_lift_weight'] = args.recovery_lift_weight
            if replay_weights is not None:
                info['corrective_training']['replay_weights'] = dict(
                    sha256=sha256(args.corrective_replay_weights), **{
                        f'{replay_priority}_fraction': fraction, f'{replay_priority}_episodes': len(priority)})
            if clearance_labels is not None:
                info['corrective_training']['keepout_clearance'] = dict(
                    sha256=sha256(args.clearance_labels), weight=args.clearance_weight,
                    windows=clearance_source['windows'], training_only=True)
        if corrective_reference:
            info['corrective_training']['anchor_sha256'] = sha256(args.corrective_anchor)
            info['corrective_training']['anchor_weight'] = .25
        if args.corrective_base_anchor:
            info['corrective_training']['anchor'] = 'frozen base on open-gripper controls'
            info['corrective_training']['anchor_weight'] = .4
        if push_contact_labels is not None:
            info['corrective_training']['push_contact_effects'] = dict(
                sha256=sha256(args.push_contact_labels), weight=args.push_contact_weight,
                windows=push_contact_source['windows'], training_only=True,
                distance_slack_m=.0005, lift_slack_m=.00025)
        if push_pose_labels is not None:
            info['corrective_training']['push_contact_pose'] = dict(weight=args.push_pose_weight,
                sha256=sha256(args.push_pose_labels), windows=push_pose_source['windows'], training_only=True)
        if grasp_motion_labels is not None:
            info['corrective_training']['grasp_motion'] = dict(sha256=sha256(args.grasp_motion_labels),
                weight=args.grasp_motion_weight, scenes=grasp_source['scenes'], windows=grasp_source['windows'],
                training_only=True)
        if args.contact_trust_weight:
            info['corrective_training']['contact_trust_weight'] = args.contact_trust_weight
        if keepout_geometry is not None:
            info['corrective_training']['keepout_geometry'] = dict(
                sha256=sha256(args.keepout_geometry_labels), weight=args.keepout_geometry_weight,
                episodes=geometry_source['episodes'], near_held_frames=geometry_source['near_held_frames'],
                training_only=True)
    if approach_protocol:
        info['approach_supervision'] = approach_protocol
    if finetune:
        info['finetune_initialization'] = finetune
    if args.skill_orientation_moments:
        info['orientation_readout_learning_rate'] = .0001
    if args.grasp_heading_labels:
        info['grasp_heading_learning_rate'] = .0001
    if localization is not None:
        target_source = ('marked versus unmarked RGB difference and object chroma'
                         if task == 'keepout' else 'chroma in each training RGB view')
        info['rgb_localization'] = dict(weight=args.rgb_localization_weight, grid_size=localization.grid_size,
                                        target_parts=localization.parts, target=target_source,
                                        training_only=True)
        if args.rgb_layout_weight:
            info['rgb_localization']['relative_center_weight'] = args.rgb_layout_weight
    if preferences is not None:
        info['avoidance_preference'] = dict(weight=args.avoidance_preference_weight,
                                            sha256=sha256(args.avoidance_preferences), episodes=len(preferences),
                                            training_only=True)
    if route_pairs is not None:
        info['route_pair_supervision'] = dict(weight=args.route_pair_weight, pairs=len(route_pairs),
                                             manifest_sha256=route_pairs.manifest_sha256,
                                             every=4, same_prior_draw=True, training_only=True)
    if turn_batches is not None:
        info['turn_pair_supervision'] = dict(weight=args.turn_pair_weight, pairs=len(turn_dataset),
                                             manifest_sha256=sha256(turn_dataset.manifest),
                                             same_latent_in_both_images=True, training_only=True)
        if turn_dataset.history_chunks:
            info['turn_pair_supervision']['history_chunks'] = turn_dataset.history_chunks
        if turn_dataset.pose_manifest is not None:
            info['turn_pair_supervision']['rgb_pose'] = dict(weight=args.turn_pose_weight, training_only=True,
                                                             sha256=sha256(turn_dataset.pose_manifest))
    if alignment_batches is not None:
        info['alignment_prefix_supervision'] = dict(weight=args.alignment_prefix_weight, draws=8,
                                                    scenes=len(alignment_data), training_only=True,
                                                    sha256=sha256(alignment_data.manifest))
        if args.alignment_prefix_chunks > 1:
            info['alignment_prefix_supervision']['history_chunks'] = args.alignment_prefix_chunks
        if args.alignment_pose_labels:
            info['alignment_prefix_supervision']['pose'] = dict(weight=args.alignment_pose_weight,
                sha256=sha256(args.alignment_pose_labels), training_only=True)
    if grasp_mask_batches is not None:
        info['grasp_mask_supervision'] = dict(training_only=True, weight=args.grasp_mask_weight,
            frames=len(grasp_mask_frames), sha256=sha256(grasp_mask_frames.manifest))
        if args.grasp_mask_layout_weight:
            info['grasp_mask_supervision']['layout_weight'] = args.grasp_mask_layout_weight
        if args.grasp_heading_labels:
            info['grasp_mask_supervision']['heading_labels_sha256'] = sha256(args.grasp_heading_labels)
            info['grasp_mask_supervision']['heading_weight'] = args.grasp_heading_weight
    if args.keepout_mask_weight:
        info['keepout_mask_supervision'] = dict(training_only=True, weight=args.keepout_mask_weight,
            frames='marked and clean RGB at verified recovery queries')
    start = 0
    previous_seconds = 0.
    previous_peak = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        assert checkpoint['format'] == (BASE_FORMAT if task == 'base' else SKILL_FORMAT)
        assert checkpoint['task'] == task and checkpoint['info']['z_dim'] == 16
        assert checkpoint['info']['training_recipe'] == info['training_recipe']
        assert checkpoint['info']['episodes'] == len(dataset)
        if args.waypoint_ablation:
            if (checkpoint['info'].get('waypoint_ablation_mode') != args.waypoint_ablation
                    or checkpoint['info']['adapter_config'] != info['adapter_config']
                    or checkpoint['info']['retained_loss_recipe'] != info['retained_loss_recipe']
                    or checkpoint['info']['args']['seed'] != args.seed
                    or checkpoint['info']['args']['batch'] != args.batch):
                raise ValueError('Resume with the identical ablation, seed, architecture and objective')
            previous_seconds = checkpoint.get('ablation_elapsed_seconds', 0.)
            previous_peak = checkpoint.get('ablation_peak_allocated_bytes', 0)
        if checkpoint['info']['args'].get('latent_cycle_scale',1.)!=args.latent_cycle_scale:
            raise ValueError('Resume with the same latent cycle scale')
        if checkpoint['info'].get('skill_spatial_context_dilation', 0) != args.skill_spatial_context_dilation:
            raise ValueError('Resume with the same spatial context dilation')
        if initialization := checkpoint['info'].get('finetune_initialization'):
            info['finetune_initialization'] = initialization
        saved_approach = checkpoint['info'].get('approach_supervision')
        if saved_approach and saved_approach != approach_protocol:
            raise ValueError('Resume with the same approach supervision settings')
        if approach_protocol and not saved_approach and checkpoint['step'] != approach_protocol['reference_step']:
            raise ValueError('Approach supervision must start from its retained reference milestone')
        if task != 'base':
            assert checkpoint['info']['frozen_reference'] == model.frozen_reference
        if checkpoint['info'].get('nontransport_skill_reference_sha256'):
            assert checkpoint['info']['nontransport_skill_reference_sha256'] == nontransport_skill_sha
        transfer = checkpoint['info'].get('latent_transfer')
        previous_grid = checkpoint['info'].get('skill_spatial_grid_size', 0)
        add_grid = args.skill_spatial_grid and not previous_grid
        if previous_grid != args.skill_spatial_grid and not add_grid:
            raise ValueError('Resume with the same skill spatial grid')
        previous_moments = checkpoint['info'].get('skill_orientation_moments', False)
        if previous_moments and not args.skill_orientation_moments:
            raise ValueError('Resume with the same skill orientation readout')
        add_moments = args.skill_orientation_moments and not previous_moments
        new_readout_keys = set()
        if add_grid:
            new_readout_keys.add('vision.spatial_projection.weight')
        if add_moments:
            new_readout_keys.update('vision.orientation_readout.' + name
                                    for name in model.vision.orientation_readout.state_dict())
        for module, key in ((model, 'raw_model'), (ema, 'ema_model')):
            compatibility = module.load_state_dict(checkpoint[key], strict=not new_readout_keys)
            if set(compatibility.missing_keys) != new_readout_keys or compatibility.unexpected_keys:
                raise ValueError('The old checkpoint does not match the retained parameters of the skill')
        optimizer_state = checkpoint['optimizer']
        if add_grid:
            (group,) = optimizer_state['param_groups']
            ids = group['params']
            if len(ids) != len(ge) - 1:
                raise ValueError('The saved optimizer does not match the original skill')
            new_weight = model.vision.spatial_projection.weight
            new_position = next(index for index, param in enumerate(ge) if param is new_weight)
            ids.insert(new_position, max(ids) + 1)
        if add_moments:
            old_groups = optimizer_state['param_groups']
            baseline_group, readout_group = optimizer.state_dict()['param_groups']
            if len(old_groups) != 1 or old_groups[0]['params'] != baseline_group['params']:
                raise ValueError('The saved optimizer does not match the retained parameters of the skill')
            old_groups.append(readout_group)
        optimizer.load_state_dict(optimizer_state)
        optimizer_d.load_state_dict(checkpoint['optimizer_d'])
        if 'localization' in checkpoint:
            if localization is None or checkpoint['info']['rgb_localization'] != info['rgb_localization']:
                raise ValueError('Resume with the same RGB localization settings')
            localization.load_state_dict(checkpoint['localization'])
            localization_optimizer.load_state_dict(checkpoint['localization_optimizer'])
        if checkpoint['info'].get('route_pair_supervision') != info.get('route_pair_supervision'):
            raise ValueError('Resume with the same matched route supervision')
        if checkpoint.get('turn_batches') is not None:
            if turn_batches is None or checkpoint['info']['turn_pair_supervision'] != info['turn_pair_supervision']:
                raise ValueError('Resume with the same paired turn supervision')
            turn_batches.load_state_dict(checkpoint['turn_batches'])
            turn_rng.set_state(checkpoint['turn_rng'].cpu())
        if checkpoint['info'].get('alignment_prefix_supervision') != info.get('alignment_prefix_supervision'):
            raise ValueError('Resume with the same reset alignment coverage settings')
        if alignment_batches is not None:
            alignment_batches.load_state_dict(checkpoint['alignment_batches'])
            alignment_rng.set_state(checkpoint['alignment_rng'].cpu())
        if pose_readout is not None:
            pose_readout.load_state_dict(checkpoint['pose_readout'])
            pose_optimizer.load_state_dict(checkpoint['pose_optimizer'])
        if checkpoint['info'].get('grasp_mask_supervision') != info.get('grasp_mask_supervision'):
            raise ValueError('Resume with the same grasp mask supervision')
        if grasp_mask_batches is not None:
            grasp_mask_batches.load_state_dict(checkpoint['grasp_mask_batches'])
            grasp_mask_loss.load_state_dict(checkpoint['grasp_mask_loss'])
            grasp_mask_optimizer.load_state_dict(checkpoint['grasp_mask_optimizer'])
        if checkpoint['info'].get('keepout_mask_supervision') != info.get('keepout_mask_supervision'):
            raise ValueError('Resume with the same Keepout mask supervision')
        if keepout_mask_readout is not None:
            keepout_mask_readout.load_state_dict(checkpoint['keepout_mask_readout'])
            keepout_mask_optimizer.load_state_dict(checkpoint['keepout_mask_optimizer'])
        batches.load_state_dict(checkpoint['batches'])
        if grid_batches is not None and checkpoint['grid_batches'] is not None:
            if checkpoint['info'].get('corrective_grid_selection') != grid_options:
                raise ValueError('Resume with the same corrective-grid query and latent settings')
            grid_batches.load_state_dict(checkpoint['grid_batches'])
        if feedback_batches is not None:
            feedback_batches.load_state_dict(checkpoint['feedback_batches'])
        if checkpoint.get('corrective_batches') is not None:
            if corrective_batches is None or checkpoint['info'].get('corrective_training') != info['corrective_training'] or (
                checkpoint['info']['args']['corrective_data'] != recorded_args['corrective_data']
            ):
                raise ValueError('Resume with the same corrective corpus and weight')
            if checkpoint['info'].get('avoidance_preference') != info.get('avoidance_preference'):
                raise ValueError('Resume with the same avoidance preference labels and weight')
            corrective_batches.load_state_dict(checkpoint['corrective_batches'])
            corrective_rng.set_state(checkpoint['corrective_rng'].cpu())
        random.setstate(checkpoint['python_rng'])
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng']])
        start = checkpoint['step']
    if transfer:
        info['latent_transfer'] = transfer
    (run / 'config.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)

    def save(step):
        ema.discriminator.load_state_dict(model.discriminator.state_dict())
        if model.encoder is not None:
            ema.encoder.load_state_dict(model.encoder.state_dict())
        if task != 'base':
            model.assert_frozen()
            ema.assert_frozen()
        selected = model if cfg.raw_skill_inference else ema
        checkpoint = dict(format=BASE_FORMAT if task == 'base' else SKILL_FORMAT,
            task=task, step=step, model=selected.state_dict(), raw_model=model.state_dict(),
            ema_model=ema.state_dict(), optimizer=optimizer.state_dict(), optimizer_d=optimizer_d.state_dict(),
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            python_rng=random.getstate(), batches=batches.state_dict(),
            grid_batches=grid_batches.state_dict() if grid_batches else None,
            feedback_batches=feedback_batches.state_dict() if feedback_batches else None, info=info)
        if args.waypoint_ablation:
            checkpoint['ablation_elapsed_seconds'] = previous_seconds + time.time() - started
            checkpoint['ablation_peak_allocated_bytes'] = peak_allocated()
        if corrective_batches:
            checkpoint['corrective_batches'] = corrective_batches.state_dict()
            checkpoint['corrective_rng'] = corrective_rng.get_state()
        if localization is not None:
            checkpoint['localization'] = localization.state_dict()
            checkpoint['localization_optimizer'] = localization_optimizer.state_dict()
        if turn_batches is not None:
            checkpoint['turn_batches'] = turn_batches.state_dict()
            checkpoint['turn_rng'] = turn_rng.get_state()
        if alignment_batches is not None:
            checkpoint['alignment_batches'] = alignment_batches.state_dict()
            checkpoint['alignment_rng'] = alignment_rng.get_state()
        if pose_readout is not None:
            checkpoint['pose_readout'] = pose_readout.state_dict()
            checkpoint['pose_optimizer'] = pose_optimizer.state_dict()
        if grasp_mask_batches is not None:
            checkpoint['grasp_mask_batches'] = grasp_mask_batches.state_dict()
            checkpoint['grasp_mask_loss'] = grasp_mask_loss.state_dict()
            checkpoint['grasp_mask_optimizer'] = grasp_mask_optimizer.state_dict()
        if keepout_mask_readout is not None:
            checkpoint['keepout_mask_readout'] = keepout_mask_readout.state_dict()
            checkpoint['keepout_mask_optimizer'] = keepout_mask_optimizer.state_dict()
        temporary = run / 'latest.tmp.pt'
        torch.save(checkpoint, temporary)
        temporary.replace(run / 'latest.pt')
        inference = {key: checkpoint[key] for key in ['format', 'task', 'step', 'model', 'info']}
        temporary = run / 'inference.tmp.pt'
        torch.save(inference, temporary)
        temporary.replace(run / 'inference.pt')
        milestone = run / f'step_{step:06d}.pt'
        temporary = milestone.with_suffix(".tmp.pt")
        torch.save(inference, temporary)
        temporary.replace(milestone)

    def peak_allocated():
        current_peak = torch.cuda.max_memory_allocated(device) if torch.device(device).type == 'cuda' else 0
        return max(previous_peak, current_peak)

    if args.waypoint_ablation and torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    last_route_pair_loss = None
    with (run / 'train.jsonl').open('a', buffering=1) as log:
        for step in range(start + 1, args.steps + 1):
            batch = {key: value.to(device) for key, value in next(batches).items()}
            assert not {'base_z', 'private_z'} & set(batch)
            model.train()
            discriminator.requires_grad_(True)
            actions, lengths = batch['actions'], batch['lengths']
            target, mask = chunks(actions, lengths)
            expand = lambda code: code[:, None].expand(-1, 30, -1)
            if task == 'base':
                visual, _ = model.vision(batch['images'], valid_steps=batch['observations'])
                context = None
                base_code = visual.new_zeros((len(visual), 16))  # Not a model input in the base branch.
            else:
                with torch.no_grad():
                    if visual_cache is None:
                        visual, _ = model.base_vision(batch['images'], valid_steps=batch['observations'])
                    else:
                        visual = visual_cache.encode(batch['images'], batch['observations'], batches.current_indices())
                    if args.replace_base_latent:
                        base_code = visual.new_zeros((len(actions), base.config.z_dim))
                    else:
                        base_mu, base_logvar = model.actor.original_encoder(visual.repeat_interleave(8, 1), actions, lengths)
                        base_code = (base_mu + (.5 * base_logvar).exp() * torch.randn_like(base_mu)).detach()
                own_images = (marker_difference(batch['images'], batch['own_images'])
                              if args.marker_contrast else batch['own_images'])
                context, _ = model.vision(own_images, valid_steps=batch['observations'])
            repeated = visual.repeat_interleave(8, 1)
            repeated_context = context.repeat_interleave(8, 1) if context is not None else None

            def encode(sequence, count=None):
                count = len(actions) if count is None else count
                if context is None:
                    return model.encoder(repeated[:count], sequence, lengths[:count])
                return model.encoder(repeated[:count], sequence, repeated_context[:count], base_code[:count], lengths[:count])

            def generate(code, count=None):
                count = len(actions) if count is None else count
                if context is None:
                    output = logits(model.generator, visual[:count], expand(code))
                    return output.tanh(), output
                return model.actor(visual[:count], expand(base_code[:count]), expand(code), context[:count], return_logits=True)

            if deterministic:
                mu = visual.new_zeros((len(actions), base.config.z_dim))
                logvar = torch.zeros_like(mu)
                posterior = prior = mu
                rec, rec_logits = generate(posterior)
                generated_prior = rec
            else:
                mu, logvar = encode(actions)
                noise_scale = min(1., step / cfg.posterior_warmup) if cfg.posterior_noise_ramp else 1.
                posterior = mu + torch.randn_like(mu) * (.5 * logvar).exp() * noise_scale
                rec, rec_logits = generate(posterior)
                prior = torch.randn_like(mu)
                generated_prior, _ = generate(prior)
            flat = lambda value: value.flatten(0, 1)
            discriminate = lambda v, a, c, z, m: discriminator(v, a, m) if c is None else discriminator(v, a, c, z, m)
            valid = flat(mask).sum(-1) > 0
            value = flat(visual).detach()[valid]
            own = flat(context).detach()[valid] if context is not None else None
            bz = flat(expand(base_code))[valid]
            valid_mask = flat(mask)[valid]
            adv_scale = cfg.adv * min(1., max(0., (step - args.warmup) / cfg.adversarial_ramp))
            d_loss = visual.new_zeros(())
            if adv_scale:
                optimizer_d.zero_grad(set_to_none=True)
                real = flat(target).detach()[valid].requires_grad_(cfg.action_r1 and step % 16 == 0)
                fake = torch.cat([flat(rec.detach())[valid], flat(generated_prior.detach())[valid]])
                d_loss = F.relu(1 - discriminate(value, real, own, bz, valid_mask)).mean()
                d_loss = d_loss + F.relu(1 + discriminate(value.repeat(2, 1), fake, None if own is None else own.repeat(2, 1), bz.repeat(2, 1), valid_mask.repeat(2, 1))).mean()
                if cfg.action_r1 and step % 16 == 0:
                    gradient = torch.autograd.grad(discriminate(value, real, own, bz, valid_mask).sum(), real, create_graph=True)[0]
                    d_loss = d_loss + 8 * gradient.square().flatten(1).sum(1).mean()
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 5)
                optimizer_d.step()
            discriminator.requires_grad_(False)
            optimizer.zero_grad(set_to_none=True)
            rec_loss = reconstruction(rec, target, mask * batch['loss_weights'][..., None], rec_logits, legacy=cfg.legacy_gripper)
            cycle = visual.new_zeros(())
            if not deterministic and step % cfg.cycle_every == 0:
                count = min(cfg.cycle_batch, len(actions))
                code = torch.randn_like(mu[:count])
                generated = generate(code, count)[0]
                synthetic = (generated[:, :, :1].expand(-1, -1, 8, -1) if cfg.cycle_execute == 1 else generated[:, :, :8]).reshape(count, 240, 5)
                if cfg.binary_cycle_gripper:
                    synthetic = torch.cat([synthetic[..., :4], torch.where(synthetic[..., 4:] >= 0, 1., -1.)], -1)
                recovered, _ = encode(synthetic, count)
                cycle = F.l1_loss(recovered, code)
            kl = visual.new_zeros(()) if deterministic else kl_loss(mu, logvar)
            adversarial = -discriminate(flat(visual)[valid].repeat(2, 1), torch.cat([flat(rec)[valid], flat(generated_prior)[valid]]), None if context is None else flat(context)[valid].repeat(2, 1), bz.repeat(2, 1), valid_mask.repeat(2, 1)).mean() if adv_scale else visual.new_zeros(())
            preservation = visual.new_zeros(())
            if task != 'base':
                if args.replace_base_latent:
                    with torch.no_grad():
                        posterior_reference = model.actor.base(visual, expand(posterior))
                        prior_reference = model.actor.base(visual, expand(prior))
                    preservation = .5 * (preserve(rec, rec, posterior_reference, mask)
                                         + preserve(generated_prior, generated_prior, prior_reference, mask))
                else:
                    with torch.no_grad():
                        reference = model.actor.base(visual, expand(base_code))
                    preservation = preserve(rec, generated_prior, reference, mask)
            loss = cfg.rec * rec_loss + cfg.latent * cycle + cfg.kl * kl + adv_scale * adversarial + cfg.keep * preservation
            if route_pairs is not None and step % 4 == 0:
                paired_loss = route_pair_loss(model, route_pairs, args.seed, step, device, base.config.z_dim)
                loss = loss + args.route_pair_weight * paired_loss
                last_route_pair_loss = float(paired_loss.detach())
            if alignment_batches is not None:
                paired_alignment = next(alignment_batches)
                alignment_inputs = paired_alignment['images'].to(device), paired_alignment['actions'].to(device)
                if args.alignment_pose_labels:
                    alignment_loss, alignment_context = alignment_objective(model, *alignment_inputs, alignment_rng,
                                                                             return_context=True)
                    pose_optimizer.zero_grad(set_to_none=True)
                    alignment_pose_loss = F.smooth_l1_loss(pose_readout(alignment_context),
                                                          paired_alignment['pose'].to(device), beta=.20)
                    loss = loss + args.alignment_pose_weight * alignment_pose_loss
                else:
                    alignment_loss = alignment_objective(model, *alignment_inputs, alignment_rng)
                loss = loss + args.alignment_prefix_weight * alignment_loss
            if approach_reference is not None:
                # Supervise the executed controls under the deployment prior during expert approach.
                # Preserve the retained policy's later responses to the same images and code.
                approach = args.approach_chunks
                channels = slice(3, 4) if args.approach_yaw_only else slice(None)
                approach_imitation = prefix_mse(generated_prior[:, :approach, :, channels],
                                                target[:, :approach, :, channels], mask[:, :approach])
                reference_start = 0 if args.approach_yaw_only else approach
                with torch.no_grad():
                    reference_context, _ = approach_reference.vision(own_images, valid_steps=batch['observations'])
                    reference_output = approach_reference.actor(visual[:, reference_start:], expand(base_code)[:, reference_start:],
                                                                expand(prior)[:, reference_start:], reference_context[:, reference_start:])
                later_reference = reference_output[:, approach - reference_start:]
                later_preservation = prefix_mse(generated_prior[:, approach:], later_reference, mask[:, approach:])
                loss = loss + approach_imitation + .5 * later_preservation
                if args.approach_yaw_only:
                    other = [0, 1, 2, 4]
                    early_preservation = prefix_mse(generated_prior[:, :approach, :, other],
                                                   reference_output[:, :approach, :, other], mask[:, :approach])
                    loss = loss + .5 * early_preservation
            anchor_loss = visual.new_zeros(())
            if args.nontransport_anchor:
                # Only penalize the controls that would be executed before the next RGB observation.
                outside = mask[..., :8] * (batch['loss_weights'] == 1)[..., None]
                anchor_posterior, anchor_prior = posterior_reference, prior_reference
                if nontransport_skill is not None:
                    with torch.no_grad():
                        anchor_context, _ = nontransport_skill.vision(own_images, valid_steps=batch['observations'])
                        anchor_posterior = nontransport_skill.actor(visual, expand(base_code), expand(posterior), anchor_context)
                        anchor_prior = nontransport_skill.actor(visual, expand(base_code), expand(prior), anchor_context)
                anchor_loss = .5 * (
                    preserve(rec[..., :8, :], rec[..., :8, :], anchor_posterior[..., :8, :], outside)
                    + preserve(generated_prior[..., :8, :], generated_prior[..., :8, :],
                               anchor_prior[..., :8, :], outside)
                )
                loss = loss + args.nontransport_anchor * anchor_loss
            if localization is not None:
                localization_optimizer.zero_grad(set_to_none=True)
                localization_loss = localization(context, batch['own_images'], batch['observations'],
                                                 clean_images=batch['images'])
                loss = loss + args.rgb_localization_weight * localization_loss
            if grasp_mask_batches is not None:
                labelled = next(grasp_mask_batches)
                grasp_mask_optimizer.zero_grad(set_to_none=True)
                labelled_rgb = labelled['rgb'].to(device)
                dense_loss = grasp_mask_loss(model.vision, labelled_rgb, labelled['masks'].to(device))
                loss = loss + args.grasp_mask_weight * dense_loss
                if args.grasp_heading_labels:
                    estimated_heading = model.vision.predict_grasp_headings(labelled_rgb)
                    heading_loss = F.mse_loss(estimated_heading, labelled['headings'].to(device))
                    loss = loss + args.grasp_heading_weight * heading_loss
            if turn_batches is not None:
                pair = next(turn_batches)
                pair_rgb = pair['rgb'].to(device).flatten(0, 1)
                if 'actions' not in pair:
                    pair_rgb = pair_rgb[:, None]
                    pair_target = pair['yaw'].to(device)[:, :, None]
                else:
                    pair_target = pair['actions'].to(device)
                pair_yaw = pair_target[..., 3] if 'actions' in pair else pair_target
                with torch.no_grad():
                    pair_visual, _ = model.base_vision(pair_rgb)
                pair_context, _ = model.vision(pair_rgb)
                pair_code = torch.randn((len(pair_yaw), base.config.z_dim), generator=turn_rng, device=device)
                pair_code = pair_code.repeat_interleave(2, 0)[:, None].expand(-1, pair_rgb.shape[1], -1)
                pair_actions, pair_logits = model.actor(pair_visual, torch.zeros_like(pair_code),
                                                       pair_code, pair_context, return_logits=True)
                reconstructed_yaw = pair_actions[..., :8, 3].reshape_as(pair_yaw)
                yaw_logits = pair_logits[..., :8, 3].reshape_as(pair_yaw)
                strong = pair_yaw.abs() >= .5
                sign_error = (F.softplus(-pair_yaw.sign() * yaw_logits) * strong).sum() / strong.sum().clamp_min(1)
                delta_error = F.smooth_l1_loss(reconstructed_yaw.diff(dim=1), pair_yaw.diff(dim=1))
                turn_loss = sign_error + delta_error
                if 'actions' in pair:
                    pair_actions = pair_actions[..., :8, :].reshape_as(pair_target)
                    pair_logits = pair_logits[..., :8, :].reshape_as(pair_target)
                    valid = torch.ones_like(pair_yaw)
                    turn_loss = turn_loss + reconstruction(pair_actions, pair_target, valid, pair_logits,
                                                           legacy=cfg.legacy_gripper)
                loss = loss + args.turn_pair_weight * turn_loss
                if args.turn_pose_labels:
                    pose_optimizer.zero_grad(set_to_none=True)
                    pose_target = pair['pose'].to(device).flatten(0, 1)
                    pose_loss = F.smooth_l1_loss(pose_readout(pair_context), pose_target, beta=.20)
                    loss = loss + args.turn_pose_weight * pose_loss
            corrective_loss = visual.new_zeros(())
            if corrective_batches:
                correction = {key: value.to(device) for key, value in next(corrective_batches).items()}
                lengths_corrective = correction['lengths']
                steps_corrective = correction['observations']
                if args.corrective_recovery_history:
                    lengths_corrective = correction['supervise_until']
                    steps_corrective = (lengths_corrective + 7) // 8
                    if args.recovery_continuation_weight:
                        steps_corrective = correction['observations']
                targets_corrective, mask_corrective = chunks(correction['actions'], lengths_corrective)
                if args.corrective_recovery_history:
                    starts = 8 * torch.arange(mask_corrective.shape[1], device=device)
                    mask_corrective *= (starts[None, :] >= correction['supervise_from'][:, None])[..., None]
                with torch.no_grad():
                    if corrective_cache is None:
                        visual_corrective, _ = model.base_vision(correction['images'], valid_steps=steps_corrective)
                    else:
                        visual_corrective = corrective_cache.encode(correction['images'], steps_corrective,
                                                                     corrective_batches.current_indices())
                own_corrective = (marker_difference(correction['images'], correction['own_images'])
                                  if args.marker_contrast else correction['own_images'])
                context_corrective, _ = model.vision(own_corrective, valid_steps=steps_corrective)
                if keepout_mask_readout is not None:
                    index = torch.arange(len(own_corrective), device=device)
                    query = correction['supervise_from'] // 8
                    marked, clean = own_corrective[index, query], correction['images'][index, query]
                    red, green, blue = marked.to(torch.float32).unbind(dim=2)
                    strength = torch.stack((blue_object_strength(red, green, blue),
                                            keepout_outline_strength(red, green, clean)), dim=2)
                    maps = F.adaptive_avg_pool2d(strength.flatten(0, 1), 32).reshape(*strength.shape[:3], 32, 32)
                    keepout_mask_optimizer.zero_grad(set_to_none=True)
                    keepout_mask_loss = keepout_mask_readout(model.vision, marked, maps)
                    loss = loss + args.keepout_mask_weight * keepout_mask_loss
                if keepout_geometry is not None:
                    pose_optimizer.zero_grad(set_to_none=True)
                    geo_weights = correction['keepout_geometry_weights']
                    geo_weights = geo_weights * (torch.arange(geo_weights.shape[1], device=device)[None]
                                                 < steps_corrective[:, None])
                    pose_error = F.smooth_l1_loss(pose_readout(context_corrective),
                                                  correction['keepout_geometry'], beta=.20, reduction='none')
                    pose_loss = (pose_error.mean(-1) * geo_weights).sum() / geo_weights.sum().clamp_min(1)
                    loss = loss + args.keepout_geometry_weight * pose_loss
                if push_pose_labels is not None:
                    pose_optimizer.zero_grad(set_to_none=True)
                    contact_frames = correction['push_pose_mask']
                    pose_error = F.smooth_l1_loss(pose_readout(context_corrective), correction['push_contact_pose'],
                                                  beta=.20, reduction='none').mean(-1)
                    pose_loss = (pose_error * contact_frames).sum() / contact_frames.sum().clamp_min(1)
                    loss = loss + args.push_pose_weight * pose_loss
                no_base_code = visual_corrective.new_zeros((len(lengths_corrective), base.config.z_dim))
                replay_code = args.corrective_recovery_history and args.recovery_latent_source == 'rollout'
                if replay_code:
                    code_corrective = correction['rollout_latent']
                else:
                    posterior_visual = visual_corrective.repeat_interleave(8, 1)
                    posterior_context = context_corrective.repeat_interleave(8, 1)
                    posterior_actions = correction['actions']
                    posterior_lengths = lengths_corrective
                    if args.corrective_recovery_history:
                        start = correction['supervise_from']
                        posterior_lengths = lengths_corrective - start
                        positions = (torch.arange(posterior_actions.size(1), device=device)[None, :]
                                     + start[:, None]).clamp_max(posterior_actions.size(1) - 1)
                        indices = torch.arange(len(start), device=device)[:, None]
                        posterior_visual = posterior_visual[indices, positions]
                        posterior_context = posterior_context[indices, positions]
                        posterior_actions = posterior_actions[indices, positions]
                    mu_corrective, logvar_corrective = model.encoder(
                        posterior_visual, posterior_actions, posterior_context, no_base_code, posterior_lengths,
                    )
                    corrective_noise = torch.randn(mu_corrective.shape, generator=corrective_rng,
                                                   device=mu_corrective.device, dtype=mu_corrective.dtype)
                    code_corrective = mu_corrective + corrective_noise * (.5 * logvar_corrective).exp() * noise_scale
                    corrective_kl = kl_loss(mu_corrective, logvar_corrective)
                predicted_corrective, logits_corrective = model.actor(
                    visual_corrective, expand(no_base_code), expand(code_corrective),
                    context_corrective, return_logits=True,
                )
                reconstruction_mask = mask_corrective
                if args.recovery_balance_episodes:
                    reconstruction_mask = equal_episode_weight(mask_corrective)
                corrective_loss = reconstruction(predicted_corrective, targets_corrective, reconstruction_mask,
                                                 logits_corrective, legacy=cfg.legacy_gripper)
                if args.recovery_continuation_weight:
                    continuation_targets, continuation_mask = chunks(correction['actions'], correction['lengths'])
                    executed = starts[:, None] + torch.arange(8, device=device)
                    outside_intervention = executed[None] >= correction['supervise_until'][:, None, None]
                    if args.recovery_preserve_prefix:
                        outside_intervention |= executed[None] < correction['supervise_from'][:, None, None]
                    continuation_mask = continuation_mask[..., :8] * outside_intervention
                    continuation_loss = reconstruction(
                        predicted_corrective[..., :8, :], continuation_targets[..., :8, :], continuation_mask,
                        logits_corrective[..., :8, :], legacy=cfg.legacy_gripper)
                    corrective_loss = corrective_loss + args.recovery_continuation_weight * continuation_loss
                if args.recovery_motion_weight:
                    motion_loss = recovery_motion_error(predicted_corrective, targets_corrective, mask_corrective, task)
                    corrective_loss = corrective_loss + args.recovery_motion_weight * motion_loss
                if args.recovery_yaw_weight:
                    yaw_target = targets_corrective[..., :8, 3]
                    yaw_mask = mask_corrective[..., :8] * (yaw_target.abs() >= .5)
                    yaw_error = F.softplus(-yaw_target.sign() * logits_corrective[..., :8, 3])
                    yaw_loss = (yaw_error * yaw_mask).sum() / yaw_mask.sum().clamp_min(1)
                    corrective_loss = corrective_loss + args.recovery_yaw_weight * yaw_loss
                if args.recovery_lift_weight:
                    lift_loss = recovery_lift_error(predicted_corrective, logits_corrective, targets_corrective,
                                                    mask_corrective, correction)
                    corrective_loss = corrective_loss + args.recovery_lift_weight * lift_loss
                if preferences is not None:
                    preference_loss = avoidance_preference(predicted_corrective, targets_corrective, correction)
                    corrective_loss = corrective_loss + args.avoidance_preference_weight * preference_loss
                if clearance_labels is not None:
                    clearance_loss = keepout_clearance(predicted_corrective, targets_corrective, correction)
                    corrective_loss = corrective_loss + args.clearance_weight * clearance_loss
                if push_contact_labels is not None:
                    push_contact_loss = push_contact_outcome(predicted_corrective, targets_corrective, correction,
                                                             args.contact_trust_weight)
                    corrective_loss = corrective_loss + args.push_contact_weight * push_contact_loss
                if grasp_motion_labels is not None:
                    grasp_motion_loss = grasp_motion_error(predicted_corrective, targets_corrective, correction,
                                                          args.contact_trust_weight)
                    corrective_loss = corrective_loss + args.grasp_motion_weight * grasp_motion_loss
                loss = loss + args.corrective_weight * corrective_loss
                if not replay_code:
                    loss = loss + cfg.kl * corrective_kl
            if corrective_reference:
                with torch.no_grad():
                    anchor_context, _ = corrective_reference.vision(own_images, valid_steps=batch['observations'])
                    anchor_actions = corrective_reference.actor(visual, expand(base_code), expand(prior), anchor_context)
                corrective_anchor_loss = preserve(generated_prior[..., :8, :], generated_prior[..., :8, :],
                                                   anchor_actions[..., :8, :], mask[..., :8])
                loss = loss + .25 * corrective_anchor_loss
            elif args.corrective_base_anchor:
                open_gripper = mask[..., :8] * (target[..., :8, 4] < 0)
                corrective_anchor_loss = preserve(generated_prior[..., :8, :], generated_prior[..., :8, :],
                                                   prior_reference[..., :8, :], open_gripper)
                loss = loss + .4 * corrective_anchor_loss
            feedback_loss = visual.new_zeros(())
            prefix = visual.new_zeros(())
            # Feedback remains action supervision with either an inferred code
            # or the Gaussian skill code that produced a corrective RGB history.
            feedback_batch = next(grid_batches) if grid_batches else (next(feedback_batches) if feedback_batches else None)
            if feedback_batch is not None:
                fb = {key: value.to(device) for key, value in feedback_batch.items()}
                n = fb['observations']
                indices = torch.arange(len(n), device=device)
                if context is None:
                    fv, _ = model.vision(fb['images'], valid_steps=n)
                    windows, fm = fb['targets'], fb['mask']
                    valid_rows = fm.sum(-1) > 0
                    fvis = fv[valid_rows]
                    targets, fmask = windows[valid_rows], fm[valid_rows]
                    posterior_mu, _ = model.encoder(fvis[:, None].expand(-1, 16, -1), targets, fmask.sum(-1).long())
                    output = logits(model.generator, fvis, posterior_mu)
                    feedback_loss = reconstruction(output.tanh(), targets, fmask, output, legacy=cfg.legacy_gripper)
                else:
                    with torch.no_grad():
                        fv, _ = model.base_vision(fb['images'], valid_steps=n)
                    own_images = marker_difference(fb['images'], fb['own_images']) if args.marker_contrast else fb['own_images']
                    fc, _ = model.vision(own_images, valid_steps=n)
                    fvis = fv[indices, n - 1][:, None].expand(-1, 18, -1).reshape(-1, 128)
                    fown = fc[indices, n - 1][:, None].expand(-1, 18, -1).reshape(-1, 128)
                    targets, fmask = fb['targets'].reshape(-1, 16, 5), fb['mask'].reshape(-1, 16)
                    keep = fmask.sum(-1) > 0
                    fvis, fown, targets, fmask = fvis[keep], fown[keep], targets[keep], fmask[keep]
                    flength = fmask.sum(-1).long()
                    if args.replace_base_latent:
                        fbase = fvis.new_zeros((len(fvis), base.config.z_dim))
                    else:
                        with torch.no_grad():
                            fbase, _ = model.actor.original_encoder(fvis[:, None].expand(-1, 16, -1), targets, flength)
                    if 'rollout_latent' in fb:
                        fprivate = fb['rollout_latent'][:, None].expand(-1, 18, -1).reshape(-1, 16)[keep]
                    else:
                        fprivate, _ = model.encoder(fvis[:, None].expand(-1, 16, -1), targets,
                                                   fown[:, None].expand(-1, 16, -1), fbase, flength)
                    predicted, output = model.actor(fvis, fbase, fprivate, fown, return_logits=True)
                    feedback_loss = reconstruction(predicted, targets, fmask, output, legacy=cfg.legacy_gripper)
                    prefix = prefix_mse(predicted, targets, fmask, 8)
                scale = args.grid_loss_scale if grid_batches else 1.
                loss = loss + (cfg.feedback * scale) * feedback_loss + (cfg.prefix * scale) * prefix
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            loss.backward()
            if args.waypoint_ablation and step in (2, args.warmup + 1, args.steps):
                gradients = {}
                for name, parameter in model.named_parameters():
                    intended = parameter.requires_grad or (adv_scale and name.startswith('discriminator.'))
                    if intended:
                        gradients[name] = None if parameter.grad is None else float(parameter.grad.detach().abs().max())
                missing = [name for name, value in gradients.items() if value is None]
                if missing:
                    raise RuntimeError(f'Disconnected trainable parameters: {missing}')
                audit = dict(step=step, gradients=gradients,
                             zero_gradient_tensors=[name for name, value in gradients.items() if value == 0.])
                with (run / 'gradient_audit.jsonl').open('a') as journal:
                    journal.write(json.dumps(audit) + '\n')
            if cfg.separate_clip:
                torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 5)
                torch.nn.utils.clip_grad_norm_([p for name, p in model.named_parameters() if p.requires_grad and not name.startswith(('encoder.', 'discriminator.'))], 5)
            else:
                torch.nn.utils.clip_grad_norm_(ge, 5)
            optimizer.step()
            if localization is not None:
                localization_optimizer.step()
            if pose_optimizer is not None:
                pose_optimizer.step()
            if grasp_mask_optimizer is not None:
                grasp_mask_optimizer.step()
            if keepout_mask_optimizer is not None:
                keepout_mask_optimizer.step()
            with torch.no_grad():
                live = dict(model.named_parameters())
                for name, parameter in ema.named_parameters():
                    if live[name].requires_grad:
                        parameter.lerp_(live[name], .01 if step > 200 else .1)
            if step % 25 == 0 or step == args.steps:
                row = dict(step=step, seconds=previous_seconds+time.time() - started, episodes=len(dataset),
                    loss=float(loss.detach()), rec=float(rec_loss.detach()), latent=float(cycle.detach()),
                    kl=float(kl.detach()), adv=float(adversarial.detach()), D=float(d_loss.detach()),
                    preservation=float(preservation.detach()), feedback=float(feedback_loss.detach()), prefix=float(prefix.detach()),
                    posterior_mean_abs=float(mu.detach().abs().mean()), posterior_logvar_mean=float(logvar.detach().mean()))
                if args.waypoint_ablation:
                    row['peak_allocated_bytes'] = peak_allocated()
                if args.nontransport_anchor:
                    row['nontransport_anchor'] = float(anchor_loss.detach())
                if corrective_batches:
                    row['corrective_reconstruction'] = float(corrective_loss.detach())
                if args.recovery_continuation_weight:
                    row['recovery_continuation'] = float(continuation_loss.detach())
                if args.recovery_motion_weight:
                    row['recovery_motion'] = float(motion_loss.detach())
                if args.recovery_yaw_weight:
                    row['recovery_yaw_direction'] = float(yaw_loss.detach())
                if args.recovery_lift_weight:
                    row['recovery_lift_loss'] = float(lift_loss.detach())
                if localization is not None:
                    row['rgb_localization'] = float(localization_loss.detach())
                if grasp_mask_batches is not None:
                    row['grasp_mask_loss'] = float(dense_loss.detach())
                if args.grasp_heading_labels:
                    row['grasp_heading_loss'] = float(heading_loss.detach())
                if keepout_mask_readout is not None:
                    row['keepout_mask_loss'] = float(keepout_mask_loss.detach())
                if last_route_pair_loss is not None:
                    row['last_route_pair_loss'] = last_route_pair_loss
                if turn_batches is not None:
                    row['turn_pair_loss'] = float(turn_loss.detach())
                if alignment_batches is not None:
                    row['alignment_prefix_loss'] = float(alignment_loss.detach())
                if args.alignment_pose_labels:
                    row['alignment_pose_loss'] = float(alignment_pose_loss.detach())
                if args.turn_pose_labels or keepout_geometry is not None or push_pose_labels is not None:
                    row['rgb_pose_loss'] = float(pose_loss.detach())
                if preferences is not None:
                    row['avoidance_preference'] = float(preference_loss.detach())
                if clearance_labels is not None:
                    row['keepout_clearance'] = float(clearance_loss.detach())
                if push_contact_labels is not None:
                    row['push_contact_outcome'] = float(push_contact_loss.detach())
                if grasp_motion_labels is not None:
                    row['grasp_motion_loss'] = float(grasp_motion_loss.detach())
                if corrective_reference or args.corrective_base_anchor:
                    row['corrective_anchor'] = float(corrective_anchor_loss.detach())
                if approach_reference is not None:
                    row.update(approach_imitation=float(approach_imitation.detach()),
                               later_preservation=float(later_preservation.detach()))
                    if args.approach_yaw_only:
                        row['early_preservation'] = float(early_preservation.detach())
                log.write(json.dumps(row) + '\n')
                (run / 'PROGRESS.json').write_text(json.dumps(row, indent=2))
                print(json.dumps(row), flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save(step)
    done = dict(complete=True, step=args.steps, seconds=previous_seconds+time.time() - started,
                training_complete_not_evaluation_pass=True)
    if args.waypoint_ablation:
        done['peak_allocated_bytes'] = peak_allocated()
        done['waypoint_ablation_mode'] = args.waypoint_ablation
    (run / 'DONE.json').write_text(json.dumps(done))


if __name__ == '__main__':
    main()
