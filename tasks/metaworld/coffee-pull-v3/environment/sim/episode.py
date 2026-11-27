"""Meta-World adapter: one Meta-World 3.1 MT1 environment, stepped live, with the official success check.

task.json keys used here:
  env                    Meta-World environment name, e.g. "assembly-v3" (gym id "Meta-World/MT1")
  instruction, max_steps, control_freq, image_size, action_names
  cameras                {public name: MuJoCo camera name}
  look_at                {MuJoCo camera name: [eye xyz, target xyz, fovy]}: fixed cameras re-aimed at start (the
                         stock corner cameras render upside down with mujoco.Renderer)
  objects                [[body-name prefix, mask label], ...]; robot, table and room get the fixed labels
pool entry: {"seed": int}: gym.make(..., seed=seed) and reset(seed=seed), so the official task sampler picks
the object and goal positions.

Robot-use layer (motion.MotionMixin): one arm, `arm`. The gripper point is Meta-World's own `tcp_center` (midway
between the two finger pads). Meta-World's action moves a mocap body welded to the hand by up to action_scale =
0.01 m per unit and step, and the hand follows it with a lag of a few steps, so the servo integrates: each step it
adds a fraction of the remaining TCP error to the mocap target (at most 1 cm, i.e. one action unit), closed loop
on the measured TCP, with the mocap kept within WINDUP of where the hand is. The hand's orientation is fixed by
Meta-World (no rotation). The gripper is open or closed only, sent as Meta-World's scripted-policy finger
commands (-1 open, 0.6 closed).
"""
from __future__ import annotations

import gymnasium as gym
import metaworld  # noqa: F401  (registers the Meta-World/* gym ids)
import mujoco
import numpy as np

from base import BaseEpisode, label_index
from motion import MotionMixin
from mjcam import MjCameras, geom_owners

FIXED = ["background", "table", "robot", "room"]
ROBOT_PREFIXES = ("right", "left", "hand", "base", "pedestal", "torso", "head", "screen", "controller", "mocap")
TABLE_PREFIXES = ("table", "RetainingWall")
HIDDEN_GROUP = 5  # not drawn by MjCameras (default geomgroup draws 0-2)
GAIN, HOLD, STALL = 0.15, 3, 15  # servo: fraction of the TCP error added to the mocap target per step; steps in tolerance; stall steps
WINDUP = 0.03                    # m: how far the mocap target may run ahead of the hand (bounds force on obstacles)


def look_at_quat(eye, target):
    """MuJoCo camera quaternion (w, x, y, z) for a camera at eye looking at target, world z up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = eye - target  # MuJoCo cameras look along their -z
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).reshape(-1))
    return q


# finger opening: distance between the claw bodies, fully closed on nothing .. fully open (measured, both envs)
CLAW_CLOSED, CLAW_OPEN = 0.0297, 0.1003
GRIP_OPEN_CMD, GRIP_CLOSE_CMD = -1.0, 0.6   # Meta-World's scripted policies' open / close finger commands


class Episode(MotionMixin, BaseEpisode):
    def __init__(self, task, entry):
        super().__init__(task, entry)
        seed = int(entry["seed"])
        self.env = gym.make("Meta-World/MT1", env_name=task["env"], seed=seed)
        self.obs, _ = self.env.reset(seed=seed)
        self.u = self.env.unwrapped
        self.model, self.data = self.u.model, self.u.data
        self._succ = False

        self.instruction = task["instruction"]
        self.max_steps = int(task["max_steps"])
        if self.max_steps > self.u.max_path_length:
            raise RuntimeError("max_steps above the environment's max_path_length %d" % self.u.max_path_length)
        self.control_freq = task["control_freq"]
        sp = self.env.action_space
        self.low, self.high = np.asarray(sp.low, dtype=np.float64), np.asarray(sp.high, dtype=np.float64)
        self.action_names = list(task["action_names"])
        if len(self.action_names) != len(self.low):
            raise RuntimeError("task.json lists %d action names, the env takes %d" % (len(self.action_names), len(self.low)))
        self.cameras = list(task["cameras"])
        h = w = int(task["image_size"])
        self.image_shape = [h, w, 3]
        m = self.model
        self.arm_joints = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "right_j%d" % i) for i in range(7)]

        # re-aim fixed world cameras (rendering only; nothing physical changes)
        for name, (eye, target, fovy) in task.get("look_at", {}).items():
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0 or m.cam_bodyid[cid] != 0:
                raise RuntimeError("look_at camera %r must be a fixed world camera" % name)
            m.cam_pos[cid] = eye
            m.cam_quat[cid] = look_at_quat(eye, target)
            m.cam_fovy[cid] = fovy
            m.cam_mode[cid] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        # fully transparent geoms (e.g. the mocap marker) stay out of depth and masks too
        for g in range(m.ngeom):
            if m.geom_rgba[g][3] == 0:
                m.geom_group[g] = HIDDEN_GROUP
        mujoco.mj_forward(m, self.data)

        objects = [tuple(x) for x in task["objects"]]
        self.labels, index = label_index([p for p, _ in objects], seed, FIXED)
        for p, lab in objects:
            self.labels[index[p]] = lab
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]

        def owner(b):
            n = names[b]
            for p, _ in objects:
                if n == p or n.startswith(p + "_"):
                    return index[p]
            if n.startswith(ROBOT_PREFIXES):
                return 2
            if n.startswith(TABLE_PREFIXES):
                return 1
            if b == 0:
                return 3
            return None

        self.cam = MjCameras(m, self.data, task["cameras"], h, w,
                             geom_label=geom_owners(m, owner), hide_groups=(HIDDEN_GROUP,))

        # robot-use layer
        self.scale = float(self.u.action_scale)
        self.tcp_off = np.asarray(self.u.tcp_center, dtype=np.float64) - self.data.mocap_pos[0]  # hand at rest
        # the mocap's box, moved to the TCP and rounded inward to whole centimetres
        self.box = (np.ceil((self.u.mocap_low + self.tcp_off) * 100 - 1e-6) / 100,
                    np.floor((self.u.mocap_high + self.tcp_off) * 100 + 1e-6) / 100)
        # many environments start the hand on the edge of its mocap bounds (e.g. y = 0.40), which the inward
        # rounding cuts off: widen the box to the whole centimetre around the start, so that moves from the start
        # are accepted (the leftover gap to the true bound, under 1 cm, is within the servo's tolerance or stalls)
        start = np.asarray(self.u.tcp_center, dtype=np.float64)
        self.box = (np.minimum(self.box[0], np.floor(start * 100 + 1e-6) / 100),
                    np.maximum(self.box[1], np.ceil(start * 100 - 1e-6) / 100))
        self.MOTION = dict(arms=("arm",), lin_step=self.scale, rot_step=0.0, rotate=False, grip="binary",
                           gain=GAIN, hold=HOLD, stall=STALL, settle=0)
        self.motion_init()

    # -- robot-use hooks -------------------------------------------------------
    def goal_box(self, arm):
        return self.box

    def tcp_pose(self, arm):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.data.body("hand").xmat)
        return np.asarray(self.u.tcp_center, dtype=np.float64).copy(), q

    def grip_reading(self, arm):
        d = float(np.linalg.norm(self.data.body("rightclaw").xpos - self.data.body("leftclaw").xpos))
        return float(np.clip((d - CLAW_CLOSED) / (CLAW_OPEN - CLAW_CLOSED), 0.0, 1.0))

    def motion_action(self, cmds):
        """Integrate the servo onto the mocap target, closed loop on the measured TCP."""
        dp, _, grip = cmds["arm"]
        mocap = self.data.mocap_pos[0]
        rest = self.tcp_pose("arm")[0] - self.tcp_off      # where the mocap would be with the hand at rest
        t = mocap + dp
        off = t - rest
        n = np.linalg.norm(off)
        if n > WINDUP:
            t = rest + off * (WINDUP / n)
        a = np.zeros(4)
        a[:3] = np.clip((t - mocap) / self.scale, -1.0, 1.0)
        a[3] = GRIP_OPEN_CMD if grip >= 0.5 else GRIP_CLOSE_CMD
        return a

    def _act(self, a):
        self.obs, _, _, _, info = self.env.step(a.astype(np.float32))
        self._succ = bool(info["success"] > 0.5)

    def _check_success(self):
        return self._succ

    def readings(self):
        return {"hand_pos": np.asarray(self.obs[:3], dtype=float).tolist(),
                "grip_open": float(self.obs[3]),
                "joint_pos": [float(self.data.qpos[self.model.jnt_qposadr[j]]) for j in self.arm_joints]}

    def render(self, camera, depth=False, seg=False):
        return self.cam.render(camera, depth=depth, seg=seg)

    def calibration(self, camera):
        return self.cam.calibration(camera)
