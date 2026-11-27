"""robosuite adapter: one robosuite 1.5 environment, stepped live, with the official success check.

task.json keys used here:
  env, env_kwargs        robosuite.make(env, **env_kwargs) (robots, env_configuration, task options)
  instruction, max_steps, control_freq, image_size
  cameras                {public name: MuJoCo camera name}
  action_names           one per action entry (the BASIC composite controller: OSC_POSE delta per arm,
                         then the gripper, per robot in order)
  readings               {public key: observation key}
  objects                [[body-name prefix, mask label], ...]; bodies of the robots, the table and the room
                         get the fixed labels
  arm_names              public arm names in robot order (default "arm" for one robot)
pool entry: {"seed": int}: seeds numpy and robosuite before the one reset, so the official placement
sampler places the objects.

Robot-use layer (motion.MotionMixin): the servo closes the loop on each arm's grip site (the point the OSC
controller drives) and sends OSC_POSE delta actions, converted from world to the arm's base frame (the frame
the BASIC controller takes deltas in; it is rotated for the opposed two-arm layout). One action unit is 5 cm or
0.5 rad of target offset; the gripper is binary (the Panda gripper action moves the fingers by its sign).
"""
from __future__ import annotations

import inspect

import mujoco
import numpy as np
import robosuite as suite
from robosuite.controllers import load_composite_controller_config

from base import BaseEpisode, label_index
from motion import MotionMixin
from mjcam import MjCameras, geom_owners

FIXED = ["background", "table", "robot", "room"]
ROBOT_PREFIXES = ("robot", "gripper", "mount", "base", "fixed_mount")


class Episode(MotionMixin, BaseEpisode):
    def __init__(self, task, entry):
        super().__init__(task, entry)
        seed = int(entry["seed"])
        np.random.seed(seed)
        kw = dict(task.get("env_kwargs", {}))
        kw.update(controller_configs=load_composite_controller_config(controller="BASIC"),
                  has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                  control_freq=task["control_freq"], horizon=10 ** 7, ignore_done=True, hard_reset=False,
                  reward_shaping=False)
        if "seed" in inspect.signature(suite.environments.base.MujocoEnv.__init__).parameters:
            kw["seed"] = seed
        self.env = suite.make(task["env"], **kw)
        self.obs = self.env.reset()
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data

        self.instruction = task["instruction"]
        self.max_steps = int(task["max_steps"])
        self.control_freq = task["control_freq"]
        lo, hi = self.env.action_spec
        self.low, self.high = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        self.action_names = list(task["action_names"])
        if len(self.action_names) != len(self.low):
            raise RuntimeError("task.json lists %d action names, the env takes %d" % (len(self.action_names), len(self.low)))
        self.cameras = list(task["cameras"])
        h = w = int(task["image_size"])
        self.image_shape = [h, w, 3]
        self.readings_map = dict(task["readings"])

        # mask: fixed labels, then one index per object instance, shuffled per episode
        objects = [tuple(x) for x in task["objects"]]
        self.labels, index = label_index([p for p, _ in objects], seed, FIXED)
        for p, lab in objects:
            self.labels[index[p]] = lab
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(self.model.nbody)]

        def owner(b):
            n = names[b]
            for p, _ in objects:
                if n.startswith(p):
                    return index[p]
            if n.startswith(ROBOT_PREFIXES):
                return 2
            if n.startswith("table"):
                return 1
            if b == 0:
                return 3
            return None

        self.cam = MjCameras(self.model, self.data, task["cameras"], h, w,
                             geom_label=geom_owners(self.model, owner), hide_groups=(0,))

        # robot-use layer
        robots = self.env.robots
        names = list(task.get("arm_names") or (["arm"] if len(robots) == 1 else ["arm%d" % i for i in range(len(robots))]))
        if len(names) != len(robots):
            raise RuntimeError("arm_names lists %d arms, the env has %d robots" % (len(names), len(robots)))
        self.rk = {}
        off = 0
        for name, r in zip(names, robots):
            base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, r.robot_model.root_body)
            grip = r.gripper["right"].dof > 0
            self.rk[name] = {"site": r.eef_site_id["right"], "R": self.data.xmat[base].reshape(3, 3).copy(),
                             "off": off, "grip": grip, "qpos": r._ref_gripper_joint_pos_indexes["right"] if grip else None}
            off += r.action_dim
        if off != len(self.low):
            raise RuntimeError("action layout: %d entries, the env takes %d" % (off, len(self.low)))
        grips = {v["grip"] for v in self.rk.values()}
        if len(grips) != 1:
            raise RuntimeError("all arms must have a gripper, or none")
        self.MOTION = dict(arms=names, lin_step=0.05, rot_step=0.3, rotate=True,
                           grip="binary" if grips.pop() else None, settle=0)
        self.motion_init()

    # -- robot-use hooks -------------------------------------------------------
    def tcp_pose(self, arm):
        sid = self.rk[arm]["site"]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.data.site_xmat[sid])
        return self.data.site_xpos[sid].copy(), q

    def grip_reading(self, arm):
        k = self.rk[arm]
        if not k["grip"]:
            return None
        q = self.data.qpos[k["qpos"]]
        return float(np.clip((q[0] - q[1]) / 0.08, 0.0, 1.0))      # Panda fingers: 0 .. 0.04 m each

    def motion_action(self, cmds):
        a = np.zeros(len(self.low))
        for arm, (dp, dr, grip) in cmds.items():
            k = self.rk[arm]
            o = k["off"]
            a[o:o + 3] = k["R"].T @ dp / 0.05
            a[o + 3:o + 6] = k["R"].T @ dr / 0.5
            if k["grip"]:
                a[o + 6] = 1.0 if grip < 0.5 else -1.0
        return a

    def _act(self, a):
        self.obs, _, _, _ = self.env.step(a)

    def _check_success(self):
        return self.env._check_success()

    def readings(self):
        out = {}
        for k, src in self.readings_map.items():
            v = np.asarray(self.obs[src], dtype=float).reshape(-1)
            out[k] = v.tolist()
        return out

    def render(self, camera, depth=False, seg=False):
        return self.cam.render(camera, depth=depth, seg=seg)

    def calibration(self, camera):
        return self.cam.calibration(camera)
