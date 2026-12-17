"""Pinned native simulator, scene sampling, and a fixed RGB/action codec."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


TASKS = ("base", "waypoint", "keepout")
IMAGE_SIZE = 256
REOBSERVE = 8
MAX_STEPS = 240
AGENT_RADIUS = 7.0
GOAL_RADIUS = 16.0
WAYPOINT_RADIUS = 12.0
DOORS = (56.0, 168.0)


@dataclass
class Scene:
    start: np.ndarray
    goal: np.ndarray
    waypoint: np.ndarray | None = None
    keepout: tuple[np.ndarray, float] | None = None

    def manifest(self):
        return {
            "start": self.start.tolist(),
            "goal": self.goal.tolist(),
            "waypoint": None if self.waypoint is None else self.waypoint.tolist(),
            "keepout": None if self.keepout is None else [self.keepout[0].tolist(), self.keepout[1]],
        }

    @classmethod
    def from_manifest(cls, data):
        waypoint = data["waypoint"]
        keepout = data["keepout"]
        return cls(
            np.asarray(data["start"]), np.asarray(data["goal"]),
            None if waypoint is None else np.asarray(waypoint),
            None if keepout is None else (np.asarray(keepout[0]), keepout[1]),
        )


def make_env():
    from stable_worldmodel.envs.two_room import TwoRoomEnv

    env = TwoRoomEnv(render_target=True)
    leaves = {
        ("door", "number"): 2,
        ("door", "position"): np.array([56, 168, 0]),
        ("door", "size"): np.array([21, 21, 21]),
        ("agent", "radius"): np.array([AGENT_RADIUS], np.float32),
        ("agent", "speed"): np.array([5.0], np.float32),
        ("agent", "color"): np.array([50, 90, 220], np.uint8),
        ("target", "color"): np.array([240, 180, 25], np.uint8),
        ("wall", "axis"): 1,
        ("wall", "thickness"): 10,
    }
    for (group, key), value in leaves.items():
        env.variation_space[group][key].set_init_value(value)
    return env


def reset(env, scene):
    return env.reset(seed=0, options={
        "state": scene.start.astype(np.float32),
        "target_state": scene.goal.astype(np.float32),
        "variation": [],
    })


def encode_rgb(image):
    frame = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
    return np.stack((frame, frame))


def mark(scene, task, size, opacity=None, appearance="fill"):
    layer = Image.new("RGBA", size)
    if task == "keepout":
        center, radius = scene.keepout
        color = (235, 25, 35, 100)
    elif task == "waypoint":
        center, radius = scene.waypoint, WAYPOINT_RADIUS
        color = (20, 205, 75, 105)
    else:
        raise ValueError(f"Unsupported marker for {task}")
    x, y = center
    bounds = (x-radius, y-radius, x+radius, y+radius)
    draw = ImageDraw.Draw(layer)
    if appearance == "outline":
        if task != "keepout":
            raise ValueError("The red outline represents the Keepout region")
        draw.ellipse(bounds, outline=(255, 15, 20, 242), width=4)
    elif appearance == "fill":
        if opacity is not None:
            color = (*color[:3], opacity)
        draw.ellipse(bounds, fill=color, outline=(*color[:3], 255), width=2)
    else:
        raise ValueError(appearance)
    return layer


def observe(env, overlay=None):
    image = Image.fromarray(env.render()).convert("RGB")
    base = encode_rgb(image)
    if overlay is None:
        return base, None
    marked = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    return base, encode_rgb(marked)


def encode_actions(actions):
    actions = np.asarray(actions, dtype=np.float32)
    idle = np.broadcast_to(np.array([0, 0, -1], np.float32), (len(actions), 3))
    return np.concatenate((actions, idle), axis=1)


def distance_to_segment(point, start, end):
    vector = end - start
    along = np.dot(point - start, vector) / max(float(np.dot(vector, vector)), 1e-12)
    nearest = start + min(1.0, max(0.0, along)) * vector
    return float(np.linalg.norm(point - nearest))


def room_point(rng, right):
    return rng.uniform([136, 28] if right else [28, 28], [196, 196] if right else [88, 196])


def sample_scene(task, seed, cross_room, *, endpoints=None, off_route=False):
    """Sample the same geometry distribution for demonstrations, dev and test."""
    rng = np.random.default_rng(seed)
    start_right = bool(rng.integers(2)) if endpoints is None else bool(endpoints.start[0] > 112)
    goal_right = start_right ^ cross_room
    for attempt in range(1000):
        if endpoints is None:
            start, goal = room_point(rng, start_right), room_point(rng, goal_right)
        else:
            start, goal = endpoints.start, endpoints.goal
        if np.linalg.norm(start - goal) < 37.0:
            continue
        scene = Scene(start, goal)
        if task == "base":
            return scene
        if task == "waypoint":
            # On cross-room cases, the marker can appear in either room.
            # Some same-room cases require a there-and-back doorway traversal.
            own_right = bool(rng.integers(2)) if cross_room else start_right ^ bool(rng.random() < .125)
            waypoint = room_point(rng, own_right)
            if min(np.linalg.norm(waypoint - start), np.linalg.norm(waypoint - goal)) < 33:
                continue
            if off_route and attempt < 80:
                door = min(DOORS, key=lambda y: abs(start[1]-y) + abs(goal[1]-y))
                guide = [start, np.array([112., door]), goal] if cross_room else [start, goal]
                path_distance = min(distance_to_segment(waypoint, a, b) for a, b in zip(guide, guide[1:]))
                if path_distance < 20.:
                    continue
            scene.waypoint = waypoint
            return scene
        if task != "keepout":
            raise ValueError(task)
        radius = float(rng.uniform(12, 20))
        choice = rng.random()
        if cross_room and choice < .2:
            # Make one doorway unavailable while preserving a valid second route.
            center = np.array([112., min(DOORS, key=lambda y: abs(start[1]-y)+abs(goal[1]-y))])
        elif choice < .75:
            # Put most markers near the natural path, on either possible side.
            if cross_room:
                doorway = min(DOORS, key=lambda y: abs(start[1]-y)+abs(goal[1]-y))
                edge = np.array([140. if start_right else 84., doorway])
                start_side = rng.random() < .5
                left, right = (start, edge) if start_side else (np.array([224.-edge[0], doorway]), goal)
            else:
                left, right = start, goal
            delta = right - left
            normal = np.array([-delta[1], delta[0]]) / max(np.linalg.norm(delta), 1.)
            center = left + rng.uniform(.32, .68) * delta + rng.uniform(-11, 11) * normal
        else:
            center = room_point(rng, bool(rng.integers(2)) if cross_room else start_right)
        if min(np.linalg.norm(center - start), np.linalg.norm(center - goal)) < radius + 18:
            continue
        if center[1] < 33 or center[1] > 191:
            continue
        scene.keepout = (center, radius)
        return scene
    raise RuntimeError(f"Unable to sample feasible scene {seed}, {task}")


class Outcome:
    def __init__(self, scene):
        self.scene = scene
        self.visited = False
        self.entered_goal_early = False
        self.keepout_violation = False
        self.wall_contacts = 0
        self.reached_goal = False

    def update(self, before, action, after, reached_goal):
        if np.linalg.norm(after - (before + 5 * np.clip(action, -1, 1))) > .03:
            self.wall_contacts += 1
        if self.scene.keepout is not None:
            center, radius = self.scene.keepout
            self.keepout_violation |= distance_to_segment(center, before, after) <= radius + AGENT_RADIUS
        if self.scene.waypoint is not None:
            self.visited |= distance_to_segment(self.scene.waypoint, before, after) < WAYPOINT_RADIUS
            self.entered_goal_early |= reached_goal and not self.visited
        self.reached_goal = bool(reached_goal)

    def success(self, task):
        valid = (
            task == "base"
            or (task == "waypoint" and self.visited and not self.entered_goal_early)
            or (task == "keepout" and not self.keepout_violation)
        )
        return bool(self.reached_goal and valid)
