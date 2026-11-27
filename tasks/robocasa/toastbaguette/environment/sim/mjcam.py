"""Cameras for MuJoCo scenes: RGB, metric depth, instance masks and calibration, rendered on request.

Works on a raw mujoco.MjModel / MjData (robosuite, Meta-World, dm_control and gymnasium all expose them).
Rendering is offscreen; with MUJOCO_GL=osmesa it needs no GPU.
"""
from __future__ import annotations

import mujoco
import numpy as np

# MuJoCo cameras look along -z with +y up; OpenCV cameras look along +z with +y down.
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


class MjCameras:
    def __init__(self, model, data, cameras, height, width, geom_label=None, hide_groups=()):
        """cameras: {public name: MuJoCo camera name}. geom_label: uint8 array, mask index per geom id.
        hide_groups: geom groups not drawn (e.g. collision geoms)."""
        self.model, self.data = model, data
        self.cameras = dict(cameras)
        self.h, self.w = int(height), int(width)
        self.renderer = mujoco.Renderer(model, height=self.h, width=self.w)
        self.opt = mujoco.MjvOption()
        for g in hide_groups:
            self.opt.geomgroup[g] = 0
        # sites are markers (often transparent in RGB) but depth and segmentation would still draw them
        self.opt.sitegroup[:] = 0
        self.geom_label = geom_label
        self.ids = {}
        for pub, name in self.cameras.items():
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise ValueError("no camera %r in the model" % name)
            self.ids[pub] = cid

    def _scene(self, camera):
        self.renderer.update_scene(self.data, camera=self.ids[camera], scene_option=self.opt)

    def render(self, camera, depth=False, seg=False):
        r = self.renderer
        self._scene(camera)
        rgb = np.array(r.render(), dtype=np.uint8)
        z = m = None
        if depth:
            r.enable_depth_rendering()
            try:
                self._scene(camera)
                z = np.array(r.render(), dtype=np.float32)
            finally:
                r.disable_depth_rendering()
        if seg:
            r.enable_segmentation_rendering()
            try:
                self._scene(camera)
                s = np.array(r.render())
            finally:
                r.disable_segmentation_rendering()
            ids, types = s[..., 0], s[..., 1]
            ok = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
            m = np.where(ok, self.geom_label[np.where(ok, ids, 0)], 0).astype(np.uint8)
        return rgb, z, m

    def calibration(self, camera):
        cid = self.ids[camera]
        fovy = float(self.model.cam_fovy[cid])
        f = 0.5 * self.h / np.tan(np.deg2rad(fovy) / 2)
        K = np.array([[f, 0.0, self.w / 2.0], [0.0, f, self.h / 2.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3) @ MJ_TO_CV
        T[:3, 3] = self.data.cam_xpos[cid]
        return K, T


def geom_owners(model, owner_of_body):
    """Mask index per geom: owner_of_body(body_id) -> index, applied walking up the body tree."""
    cache = {}

    def owner(b):
        if b in cache:
            return cache[b]
        chain = []
        out = 0
        while True:
            chain.append(b)
            v = owner_of_body(b)
            if v is not None:
                out = v
                break
            if b == 0:
                break
            b = int(model.body_parentid[b])
        for c in chain:
            cache[c] = out
        return out

    return np.array([owner(int(model.geom_bodyid[g])) for g in range(model.ngeom)] + [0], dtype=np.uint8)
