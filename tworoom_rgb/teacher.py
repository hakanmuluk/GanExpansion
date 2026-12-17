"""Offline trajectory generation with no latent or privileged policy targets."""
import heapq
import math

import numpy as np

from .environment import (
    DOORS, MAX_STEPS, REOBSERVE, Outcome, distance_to_segment, encode_actions,
    mark, observe, reset,
)


def clear(start, end, circle):
    if np.any(end < 22) or np.any(end > 202):
        return False
    if max(start[0], end[0]) > 99 and min(start[0], end[0]) < 125:
        left, right = sorted((start, end), key=lambda p: p[0])
        slope = (right[1] - left[1]) / max(right[0] - left[0], 1e-12)
        enter = left[1] + (max(99., left[0]) - left[0]) * slope
        leave = left[1] + (min(125., right[0]) - left[0]) * slope
        if right[0] == left[0]:
            enter, leave = left[1], right[1]
        if not any(max(abs(enter - door), abs(leave - door)) <= 16. for door in DOORS):
            return False
    if circle is None:
        return True
    center, radius = circle
    return distance_to_segment(center, start, end) > radius


def plan(start, goal, circle, rng):
    doorway_rows = np.array(DOORS) + rng.uniform(-4., 4., 2)
    nodes = [start, goal, *(np.array([x, y]) for y in doorway_rows for x in (85., 139.))]
    if circle is not None:
        center, radius = circle
        for angle in np.linspace(0., 2. * np.pi, 12, endpoint=False):
            p = center + (radius + 9.) * np.array([np.cos(angle), np.sin(angle)])
            if clear(p, p, circle):
                nodes.append(p)
    edges = [[] for _ in nodes]
    door_cost = rng.uniform(0., 35., 2)
    for i, node in enumerate(nodes):
        for j in range(i):
            other = nodes[j]
            if not clear(node, other, circle) or not clear(other, node, circle):
                continue
            cost = np.linalg.norm(node - other)
            if (node[0] < 112) != (other[0] < 112):
                door = int((node[1] + other[1]) * .5 > 112)
                cost += door_cost[door]
            edges[i].append((j, cost))
            edges[j].append((i, cost))
    distance = [math.inf] * len(nodes)
    previous = {}
    distance[0] = 0.
    queue = [(0., 0)]
    while queue:
        cost, index = heapq.heappop(queue)
        if index == 1:
            break
        if cost > distance[index]:
            continue
        for next_index, edge in edges[index]:
            if cost + edge < distance[next_index]:
                distance[next_index] = cost + edge
                previous[next_index] = index
                heapq.heappush(queue, (cost + edge, next_index))
    if 1 not in previous:
        return None
    route = [goal]
    index = previous[1]
    while index:
        route.append(nodes[index])
        index = previous[index]
    return list(reversed(route))


def varied_route(start, route, circle, rng):
    points = []
    for end in route:
        delta = end - start
        length = np.linalg.norm(delta)
        if length > 32:
            normal = np.array([-delta[1], delta[0]]) / length
            candidate = start + rng.uniform(.3, .7) * delta + rng.normal(0, 6) * normal
            if clear(start, candidate, circle) and clear(candidate, end, circle):
                points.append(candidate)
        points.append(end)
        start = end
    return points


def path_for(scene, task, rng, clearance=11.):
    avoidance = None
    if task == "waypoint" or (task == "base" and scene.waypoint is not None):
        avoidance = (scene.goal, 19.)
        route = plan(scene.start, scene.waypoint, avoidance, rng)
        remainder = plan(scene.waypoint, scene.goal, None, rng)
        if route is None or remainder is None:
            return None
        return varied_route(scene.start, route, avoidance, rng) + varied_route(scene.waypoint, remainder, None, rng)
    if task == "keepout":
        center, radius = scene.keepout
        avoidance = (center, radius + clearance)
    route = plan(scene.start, scene.goal, avoidance, rng)
    if route is None:
        return None
    return varied_route(scene.start, route, avoidance, rng)


def demonstration(env, scene, task, rng, clearance=11., marker_opacity=None, marker_appearance="fill"):
    route = path_for(scene, task, rng, clearance)
    if route is None and task == "keepout" and clearance > 11.:
        route = path_for(scene, task, rng)
    if route is None:
        return None
    reset(env, scene)
    position = scene.start
    outcome = Outcome(scene)
    way_index = 0
    trace = []
    actions = []
    speeds = rng.uniform(.76, .99, 6)
    for step in range(MAX_STEPS):
        if step % REOBSERVE == 0:
            trace.append(position.copy())
        while way_index < len(route) - 1 and np.linalg.norm(route[way_index] - position) < 2.4:
            way_index += 1
        delta = route[way_index] - position
        speed = speeds[min(step // 12, len(speeds) - 1)]
        length = np.linalg.norm(delta)
        action = (delta * min(speed / max(length, 1e-9), .2)).astype(np.float32)
        state, _, done, _, _ = env.step(action)
        next_position = state[:2].numpy()
        actions.append(action)
        outcome.update(position, action, next_position, bool(done))
        position = next_position
        if done or outcome.keepout_violation or outcome.wall_contacts:
            break
    if not outcome.success(task) or outcome.wall_contacts:
        return None

    # Data generation only: replay the observed states through native rendering.
    overlay = None
    if task != "base":
        overlay = mark(scene, task, (env.IMG_SIZE, env.IMG_SIZE), marker_opacity, marker_appearance)
    images, own_images = [], []
    for position in trace:
        env._set_state(position)
        base, marked = observe(env, overlay)
        images.append(base)
        if overlay is not None:
            own_images.append(marked)
    return np.asarray(images), np.asarray(own_images), encode_actions(actions)
