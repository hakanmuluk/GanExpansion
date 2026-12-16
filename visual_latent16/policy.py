"""Independently gated RGB inference for the base, waypoint, and keepout."""
import numpy as np
import torch

from independent_composition.inference_guard import tripwires
from .models import load_base, load_skill


class Agent:
    def __init__(self, base, *, case="base", keepout=None, waypoint=None,
                 base_z, private_z=None, device="cuda"):
        if case not in ("base", "waypoint", "keepout"):
            raise ValueError(f"Unknown standalone task {case}")
        self.device = device
        self.case = case
        self.base, checkpoint = load_base(base, device)
        self.base.eval().requires_grad_(False)
        self.size = checkpoint["info"]["image_size"]
        self.bz = torch.as_tensor(base_z, dtype=torch.float32, device=device).reshape(1, 16)
        self.base_hidden = self.skill_hidden = None
        self.k = self.w = None
        self.skill = None
        if case != "base":
            self.skill, saved = load_skill(keepout if case == "keepout" else waypoint, self.base, device)
            self.skill.eval().requires_grad_(False)
            self.k = self.skill if case == "keepout" else None
            self.w = self.skill if case == "waypoint" else None
            self.marker_delta = saved["info"].get("rgb_skill_marker_delta", False)
            self.dilation = saved["info"].get("keepout_outline_dilation_pixels", 0) if self.k is not None else 0
            dimension = self.skill.actor.config.new_z_dim
            self.code = torch.as_tensor(private_z, dtype=torch.float32, device=device).reshape(1, dimension)

    def rgb(self, image):
        value = torch.as_tensor(image, device=self.device)
        expected = (self.base.vision.view_count, 3, self.size, self.size)
        if value.dtype != torch.uint8 or tuple(value.shape) != expected:
            raise ValueError(f"Expected uint8 RGB with shape {expected}")
        return value[None, None]

    def predict(self, base_rgb, *, keepout_rgb=None, waypoint_rgb=None):
        with tripwires(), torch.no_grad():
            unmarked = self.rgb(base_rgb)
            visual, self.base_hidden = self.base.vision(unmarked, self.base_hidden)
            if self.skill is None:
                actions = self.base.generator(visual[:, 0], self.bz)
            else:
                own = keepout_rgb if self.k is not None else waypoint_rgb
                if own is None:
                    raise ValueError("The enabled spatial adapter requires its instruction RGB")
                if self.k is not None and self.dilation:
                    from visual_cube16.keepout_marker_rgb import emphasize
                    highlighted, _, _ = emphasize(base_rgb[None], own[None])
                    own = highlighted[0]
                marked = self.rgb(own)
                if self.marker_delta:
                    from .marker_observation import marker_difference
                    marked = marker_difference(unmarked, marked)
                context, self.skill_hidden = self.skill.vision(marked, self.skill_hidden)
                actions = self.skill.actor(visual[:, 0], self.bz, self.code, context[:, 0])
        result = actions[0].detach().cpu().numpy()
        result[:, 4] = np.where(result[:, 4] >= 0, 1., -1.)
        return result

    def verify(self):
        if self.skill is not None:
            self.skill.assert_frozen()
