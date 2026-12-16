"""RGB observations only. Native scene geometry supplies task instructions."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import math
import numpy as np

class Cameras:
    def __init__(self, env, size=96, *, angles=((175., -35.), (90., -75.)),
                 goal_marker_only=False, single_sample=False):
        import mujoco
        self.env, self.size = env, size
        self.goal_marker_only = goal_marker_only
        self.single_sample = single_sample
        # CubeEnv creates its model lazily at the first native reset.
        self.renderer = None
        self.renderer_model = None
        self.cameras = []
        for azimuth, elevation in angles:
            c = mujoco.MjvCamera()
            c.type = mujoco.mjtCamera.mjCAMERA_FREE
            c.lookat[:] = [.425, 0., .12]
            c.distance, c.azimuth, c.elevation = .83, azimuth, elevation
            self.cameras.append(c)

    def _line(self, scene, a, b, color, width=.0012):
        import mujoco
        assert scene.ngeom < len(scene.geoms)
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE,
                           np.array([width,0.,0.]), (np.asarray(a)+b)/2,
                           np.eye(3).ravel(), np.array(color,np.float32))
        mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,width,np.asarray(a),np.asarray(b))
        g.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
        g.objid = g.segid = -1
        scene.ngeom += 1

    def _region(self, scene, spec, skill):
        color = [1.,.06,.08,.95] if skill == 'keepout' else [.06,.92,.26,.95]
        center, radius = np.asarray(spec[:3]), float(spec[3])
        for normal in range(3):
            axes = [a for a in range(3) if a != normal]
            q = np.linspace(0., 2*math.pi, 25)
            points = np.tile(center, (len(q),1))
            points[:,axes[0]] += radius*np.cos(q)
            points[:,axes[1]] += radius*np.sin(q)
            for a,b in zip(points[:-1],points[1:]): self._line(scene,a,b,color)

    def observe(self, skill=None, spec=None):
        """No trajectories, states, flags, phase, text, or diagnostic graphics."""
        from cube.cube_gan.env import snapshot, goal_position
        import mujoco
        before = snapshot(self.env)
        model = self.env._model
        if self.renderer is None or (self.single_sample and self.renderer_model is not model):
            if self.renderer is not None:
                self.renderer.close()
            if self.single_sample:
                model.vis.quality.offsamples = 0
            self.renderer = mujoco.Renderer(model, height=self.size, width=self.size)
            self.renderer_model = model
        if skill not in (None,'keepout','waypoint'): raise ValueError(skill)
        if skill is not None and (spec is None or np.asarray(spec).shape != (4,)):
            raise ValueError('A region is rendered as scene geometry, never a policy tensor')
        frames = []
        for camera in self.cameras:
            self.renderer.update_scene(self.env._data, camera=camera)
            scene = self.renderer.scene
            cube_id = self.env._model.geom('object_0').id
            goal_id = self.env._model.geom('target_object_0').id
            hidden_targets = set()
            if self.goal_marker_only:
                hidden_targets = {goal_id, mujoco.mj_name2id(self.env._model, mujoco.mjtObj.mjOBJ_GEOM, 'target_bar_0')}
            for g in scene.geoms[:scene.ngeom]:
                if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid == cube_id:
                    g.rgba[:3] = [.08,.54,1.]
                elif g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in hidden_targets:
                    g.rgba[3] = 0.
                elif g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid == goal_id:
                    g.rgba[:] = [1.,.74,.04,.65]
            # Original task goal is visible even before the hand approaches it.
            goal = goal_position(self.env)
            q = np.linspace(0,2*math.pi,33)
            ring = np.c_[goal[0]+.04*np.cos(q),goal[1]+.04*np.sin(q),np.full(len(q),.023)]
            for a,b in zip(ring[:-1],ring[1:]): self._line(scene,a,b,[1.,.74,.04,1.],.0018)
            if skill is not None: self._region(scene,spec,skill)
            frames.append(self.renderer.render().copy().transpose(2,0,1))
        assert np.array_equal(before,snapshot(self.env)), 'Rendering changed integration state'
        return np.stack(frames).astype(np.uint8)

    def close(self):
        if self.renderer is not None:self.renderer.close()
