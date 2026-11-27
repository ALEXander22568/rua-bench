"""gym-aloha adapter: one bimanual ALOHA (two ViperX 300s arms) task from gym-aloha 0.1.5, stepped live, with
the official success check.

gym-aloha ships each task in two control modes on the same scene and success check: joint positions (the
registered gym ids) and end-effector poses (a mocap body welded to each gripper, the mode ACT's scripted
demonstrations were recorded in). This adapter runs the end-effector mode, through gym-aloha's own dm_control
task classes, so an action is a target pose for each gripper.

task.json keys used here:
  env                    "transfer_cube" or "insertion"
  instruction, max_steps, control_freq, image_size, action_names, action_low, action_high
  cameras                {public name: MuJoCo camera name}
  objects                [[body name, mask label], ...]; robot, table and room get the fixed labels
pool entry: {"seed": int}: the object poses come from gym-aloha's own sampler (sample_box_pose /
sample_insertion_pose) with that seed, as gym-aloha's reset(seed) does for the joint-mode tasks.

Robot-use layer (motion.MotionMixin): arms "left" and "right". The servo closes the loop on each hand's measured
pose and integrates the correction onto the hand's mocap target (low gain, at most 1 cm per step, the target kept
within 4 cm of the hand), so the weld's lag and its sag under gravity do not leave an offset. The grip command is
continuous.
"""
from __future__ import annotations

import collections

import mujoco
import numpy as np
from dm_control import mujoco as dm_mujoco
from dm_control.rl import control
from gym_aloha import constants as C
from gym_aloha.tasks import sim_end_effector as ee

from base import BaseEpisode, label_index
from motion import MotionMixin, q_from_axis_angle, qmul, qnorm
from mjcam import MjCameras, geom_owners

FIXED = ["background", "table", "robot", "room"]
TASKS = {
    "transfer_cube": ("bimanual_viperx_end_effector_transfer_cube.xml", ee.TransferCubeEndEffectorTask,
                      "sample_box_pose"),
    "insertion": ("bimanual_viperx_end_effector_insertion.xml", ee.InsertionEndEffectorTask,
                  "sample_insertion_pose"),
}


def _no_images(cls):
    """The task class with its per-step observation reduced to the numbers: upstream renders three 640x480
    images on every step, which the agent never sees (the sidecar renders on request instead). Physics,
    reset and reward are untouched."""
    class Task(cls):
        def get_observation(self, physics):
            obs = collections.OrderedDict()
            obs["qpos"] = self.get_qpos(physics)
            obs["qvel"] = self.get_qvel(physics)
            obs["env_state"] = self.get_env_state(physics)
            obs["mocap_pose_left"] = np.concatenate([physics.data.mocap_pos[0], physics.data.mocap_quat[0]]).copy()
            obs["mocap_pose_right"] = np.concatenate([physics.data.mocap_pos[1], physics.data.mocap_quat[1]]).copy()
            obs["gripper_ctrl"] = physics.data.ctrl.copy()
            return obs
    Task.__name__ = cls.__name__
    return Task


class Episode(MotionMixin, BaseEpisode):
    def __init__(self, task, entry):
        super().__init__(task, entry)
        seed = int(entry["seed"])
        xml, cls, sampler = TASKS[task["env"]]
        # the end-effector tasks call the sampler without a seed; bind it to the episode seed
        orig = getattr(ee, sampler)
        setattr(ee, sampler, lambda seed=None, _f=orig, _s=seed: _f(_s))
        try:
            physics = dm_mujoco.Physics.from_xml_path(str(C.ASSETS_DIR / xml))
            self.task_obj = _no_images(cls)(random=seed)
            self.env = control.Environment(physics, self.task_obj, time_limit=float("inf"),
                                           control_timestep=C.DT, n_sub_steps=None, flat_observation=False)
            self.ts = self.env.reset()
        finally:
            setattr(ee, sampler, orig)
        self.physics = physics
        self.model, self.data = physics.model.ptr, physics.data.ptr
        self.max_reward = self.task_obj.max_reward

        self.instruction = task["instruction"]
        self.max_steps = int(task["max_steps"])
        self.control_freq = task["control_freq"]
        self.low = np.asarray(task["action_low"], dtype=np.float64)
        self.high = np.asarray(task["action_high"], dtype=np.float64)
        self.action_names = list(task["action_names"])
        if not len(self.action_names) == len(self.low) == len(self.high) == 16:
            raise RuntimeError("the end-effector action has 16 entries")
        self.cameras = list(task["cameras"])
        h = w = int(task["image_size"])
        self.image_shape = [h, w, 3]
        m = self.model
        self.grip_body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "vx300s_%s/gripper_link" % s)
                          for s in ("left", "right")]
        # the weld from each mocap target to its gripper_link: pose of gripper_link in the target's frame
        self.weld = []
        for i in range(2):
            e = [k for k in range(m.neq) if m.eq_type[k] == mujoco.mjtEq.mjEQ_WELD and m.eq_obj2id[k] == self.grip_body[i]]
            if len(e) != 1 or m.body_mocapid[m.eq_obj1id[e[0]]] != i:
                raise RuntimeError("expected one weld from mocap %d to the gripper" % i)
            self.weld.append((m.eq_data[e[0]][3:6].copy(), m.eq_data[e[0]][6:10].copy()))

        objects = [tuple(x) for x in task["objects"]]
        self.labels, index = label_index([p for p, _ in objects], seed, FIXED)
        for p, lab in objects:
            self.labels[index[p]] = lab
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]

        def owner(b):
            n = names[b]
            for p, _ in objects:
                if n == p:
                    return index[p]
            if n.startswith(("vx300s_left", "vx300s_right", "mocap")):
                return 2
            if n in ("table", "midair"):
                return 1
            if b == 0:
                return 3
            return None

        self.cam = MjCameras(m, self.data, task["cameras"], h, w, geom_label=geom_owners(m, owner))
        self.MOTION = dict(arms=("left", "right"), lin_step=0.01, rot_step=0.06, gain=0.15, hold=5, stall=40,
                           rotate=True, grip="continuous")
        self.motion_init()

    # -- robot-use hooks -------------------------------------------------------
    SIDE = {"left": 0, "right": 1}

    def goal_box(self, arm):
        o = 0 if arm == "left" else 8
        return self.low[o:o + 3], self.high[o:o + 3]

    def tcp_pose(self, arm):
        p = self.hand_pose(self.SIDE[arm])
        return p[:3], p[3:]

    def grip_reading(self, arm):
        q = self.ts.observation["qpos"]
        return float(np.clip(q[6 if arm == "left" else 13], 0.0, 1.0))

    WINDUP = 0.04   # m: how far a hand's target may run ahead of the hand (bounds the force against an obstacle)

    def motion_action(self, cmds):
        """Integrate the servo onto each hand's mocap target, closed loop on the hand's measured pose."""
        a = np.zeros(16)
        for arm, (dp, dr, grip) in cmds.items():
            i = self.SIDE[arm]
            o = 8 * i
            hand = self.tcp_pose(arm)[0]
            t = self.data.mocap_pos[i] + dp
            off = t - hand
            n = np.linalg.norm(off)
            if n > self.WINDUP:
                t = hand + off * (self.WINDUP / n)
            a[o:o + 3] = t
            a[o + 3:o + 7] = qnorm(qmul(q_from_axis_angle(dr), self.data.mocap_quat[i]))
            a[o + 7] = grip
        return a

    def _act(self, a):
        a = np.array(a, dtype=np.float64)
        for i in (3, 11):  # each hand's quaternion, normalized; all zeros means the start orientation
            n = np.linalg.norm(a[i:i + 4])
            a[i:i + 4] = a[i:i + 4] / n if n > 1e-9 else [1.0, 0.0, 0.0, 0.0]
        self.ts = self.env.step(a)
        self.last_grip = (float(a[7]), float(a[15]))

    def hold_action(self):
        """Both hands' current targets and the last grip commands (before any step: the grip readings)."""
        d = self.data
        if getattr(self, "last_grip", None) is None:
            q = self.ts.observation["qpos"]
            g = [float(np.clip(q[6], self.low[7], self.high[7])), float(np.clip(q[13], self.low[15], self.high[15]))]
        else:
            g = list(self.last_grip)
        a = np.concatenate([d.mocap_pos[0], d.mocap_quat[0], [g[0]], d.mocap_pos[1], d.mocap_quat[1], [g[1]]])
        return np.clip(a, self.low, self.high)

    def _check_success(self):
        # gym-aloha: terminated = is_success = (reward == 4), the task's max_reward
        return self.ts.reward is not None and self.ts.reward == self.max_reward

    def readings(self):
        d = self.data
        out = {}
        for i, s in enumerate(("left", "right")):
            out[s + "_target"] = [float(x) for x in np.concatenate([d.mocap_pos[i], d.mocap_quat[i]])]
            out[s + "_hand"] = [float(x) for x in self.hand_pose(i)]
        q = self.ts.observation["qpos"]
        out["left_grip_open"], out["right_grip_open"] = float(q[6]), float(q[13])
        out["joint_pos"] = [float(x) for x in q]
        return out

    def hand_pose(self, i):
        """Pose of the frame the target drives, from the gripper's actual pose: equal to the target when the
        weld has settled (it lags while moving and sags a few mm under gravity)."""
        d = self.data
        b = self.grip_body[i]
        relpos, relquat = self.weld[i]
        inv, q, p = np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_negQuat(inv, relquat)
        mujoco.mju_mulQuat(q, d.xquat[b], inv)
        mujoco.mju_rotVecQuat(p, relpos, q)
        if q[0] < 0:
            q = -q
        return np.concatenate([d.xpos[b] - p, q])

    def render(self, camera, depth=False, seg=False):
        return self.cam.render(camera, depth=depth, seg=seg)

    def calibration(self, camera):
        return self.cam.calibration(camera)
