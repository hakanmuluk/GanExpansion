"""Training-only localization targets derived from color in the observed RGB views."""

import torch
from torch import nn
from torch.nn import functional as F


def blue_object_strength(red, green, blue):
    return (blue - green - 23).clamp_min(0) * ((green - red) > 28) * (red < 88) * (blue > 65)


def keepout_outline_strength(red, green, clean):
    unmarked_red, unmarked_green, _ = clean.to(torch.float32).unbind(dim=2)
    difference = (red - unmarked_red).clamp_min(0) + (unmarked_green - green).clamp_min(0)
    return (difference - 12).clamp_min(0)


class DenseLocalizationLoss(nn.Module):
    def __init__(self, feature_channels, parts, layout_weight=0.):
        super().__init__()
        if layout_weight and parts != 4:
            raise ValueError('Grasp layout supervision requires the two object parts and two finger masks')
        self.readout = nn.Conv2d(feature_channels, parts, kernel_size=1)
        self.layout_weight = layout_weight

    def forward(self, vision, rgb, masks):
        frames = rgb.flatten(0, 1).float() / 255.
        features = vision.feature_map(frames)
        layout_size = masks.shape[-2:]
        logits = F.adaptive_avg_pool2d(self.readout(features), layout_size).flatten(2)
        masks = masks.flatten(0, 1).flatten(2).float()
        mass = masks.sum(-1, keepdim=True)
        visible = mass[..., 0] > 0
        targets = masks / mass.clamp_min(1.)
        log_probability = logits.log_softmax(-1)
        error = F.kl_div(log_probability, targets, reduction='none').sum(-1)
        loss = (error * visible).sum() / visible.sum().clamp_min(1)
        if self.layout_weight:
            height, width = layout_size
            rows, columns = torch.meshgrid(torch.linspace(-1., 1., height, device=rgb.device),
                                           torch.linspace(-1., 1., width, device=rgb.device), indexing='ij')
            xy = torch.stack((columns.flatten(), rows.flatten()), dim=-1)
            estimated = log_probability.exp() @ xy
            observed = targets @ xy
            pairs = visible[:, 1::2] & visible[:, ::2]
            estimate_axis = estimated[:, 1::2] - estimated[:, ::2]
            observed_axis = observed[:, 1::2] - observed[:, ::2]
            axis_error = F.smooth_l1_loss(estimate_axis, observed_axis, beta=.10, reduction='none').sum(-1)
            loss = loss + self.layout_weight * (axis_error * pairs).sum() / pairs.sum().clamp_min(1)
        return loss


class ObjectLocalizationLoss(nn.Module):
    def __init__(self, feature_dim, views, *, crossbar=False, keepout=False, goal_marker=False, grid_size=24,
                 layout_weight=0.):
        super().__init__()
        self.views = views
        self.keepout = keepout
        self.parts = ['blue_object', 'red_keepout' if keepout else 'violet_gripper']
        if crossbar:
            self.parts.append('red_crossbar')
        if goal_marker:
            self.parts.append('gold_goal')
        self.grid_size = grid_size
        self.layout_weight = layout_weight
        self.readout = nn.Linear(feature_dim, views * len(self.parts) * grid_size ** 2)
        coordinates = torch.linspace(-1., 1., grid_size)
        rows, columns = torch.meshgrid(coordinates, coordinates, indexing='ij')
        self.register_buffer('coordinates', torch.stack((columns.flatten(), rows.flatten()), dim=1), persistent=False)

    @torch.no_grad()
    def target(self, images, clean_images=None):
        red, green, blue = images.to(torch.float32).unbind(dim=2)
        # The robot links have pale-blue caps. The object is saturated blue.
        object_color = blue_object_strength(red, green, blue)
        if self.keepout:
            strengths = [object_color, keepout_outline_strength(red, green, clean_images)]
        else:
            gripper_color = (blue - green - 27).clamp_min(0) * ((red - green) > 12) * ((blue - red) > 13) * (blue > 70)
            strengths = [object_color, gripper_color]
        if 'red_crossbar' in self.parts:
            crossbar_color = (red - green - 58).clamp_min(0) * ((red - blue) > 42) * (red >= 115)
            strengths.append(crossbar_color)
        if 'gold_goal' in self.parts:
            goal_color = (green - blue - 42).clamp_min(0) * ((red - green) > 14) * (red >= 115)
            strengths.append(goal_color)
        strength = torch.stack(strengths, dim=2)
        cells = F.adaptive_avg_pool2d(strength.flatten(0, 2)[:, None], self.grid_size)
        grid = cells.reshape(*strength.shape[:3], self.grid_size ** 2)
        mass = grid.sum(-1, keepdim=True)
        visible = mass.squeeze(-1) > 2
        return grid / mass.clamp_min(1), visible

    def forward(self, features, images, lengths, clean_images=None):
        observed = torch.arange(features.shape[1], device=features.device)[None] < lengths[:, None]
        clean = clean_images[observed] if self.keepout else None
        target, visible = self.target(images[observed], clean)
        logits = self.readout(features[observed]).reshape(-1, self.views, len(self.parts), self.grid_size ** 2)
        log_probability = logits.log_softmax(-1)
        divergence = F.kl_div(log_probability, target, reduction='none').sum(-1)
        loss = (divergence * visible).sum() / visible.sum().clamp_min(1)
        if self.layout_weight:
            predicted_centers = log_probability.exp() @ self.coordinates
            target_centers = target @ self.coordinates
            error = predicted_centers - target_centers
            relative_error = error[..., 1:, :] - error[..., :1, :]
            visible_pairs = visible[..., 1:] & visible[..., :1]
            layout = (relative_error.square().sum(-1) * visible_pairs).sum() / visible_pairs.sum().clamp_min(1)
            loss = loss + self.layout_weight * layout
        return loss
