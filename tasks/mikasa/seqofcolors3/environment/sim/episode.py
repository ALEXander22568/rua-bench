"""MIKASA-Robo adapter: one MIKASA-Robo VLA memory environment (ManiSkill 3, Panda with a wrist camera), stepped live,
with the official success check.

task.json keys used here:
  env              the registered MIKASA-Robo id, e.g. "RememberColor3-VLA-v0" (gym.make with control_mode
                   pd_ee_delta_pose, obs_mode rgb, reward_mode normalized_dense, as in upstream's quick start)
  noop_phase       true for the tasks whose official wrapper stack (apply_mikasa_vla_wrappers) includes
                   CurriculumPhaseNoopActionWrapper: during the cue and empty phases every action is replaced by zeros
  instruction      upstream's language instruction; for the tasks whose upstream instruction has a per-episode value
                   (Rotate*: {angle_deg}) the env's own reset info fills it in and must match task.json
  max_steps        upstream's max_episode_steps for this id
  image_size       sensor camera resolution (upstream records 128x128; only the resolution changes)
  cameras          {public name: ManiSkill sensor name}
pool entry: {"seed": int}: torch, numpy and env.reset(seed=...) are seeded before the one reset.

The simulation runs on SAPIEN's CPU physics backend with one env (the step-by-step semantics of upstream's GPU
batch with num_envs=1); rendering uses Vulkan on the GPU. Images are the env's own sensor observations (rendered
after the env's evaluate(), which is where the memory tasks show and hide their cues), so the agent sees what an
upstream policy sees, at a higher resolution. The human-render camera is not offered: some tasks keep goal markers
in it that the sensor cameras do not show.

Robot-use layer (motion.MotionMixin): the servo closes the loop on the Panda TCP link (panda_hand_tcp, the link the
pd_ee_delta_pose controller drives) and sends pd_ee_delta_pose actions. The controller frame is
root_translation:root_aligned_body_rotation and the robot base is not rotated, so world translation deltas map straight
onto the action; the rotation part turns the gripper the opposite way about the same world axis (measured), so its sign
is flipped. One action unit is 0.1 m or 0.1 rad. The gripper is binary (+1 open, -1 closed).

Hidden objects: many MIKASA tasks hide an object during a phase by lifting it HEIGHT_OFFSET (1000 m) up and later
lowering it by the same amount. On this backend a dynamic object falls while it is up there, so it comes back inside
the table and is pushed out sideways (ShellGameTouch: every mug slides about 6 cm with the robot idle, more than the
official 5 cm mug-displacement limit, so the task could never succeed). freeze_hidden() keeps every object that is
above 100 m at the height it was lifted to, with zero velocity, so it comes back exactly where it was hidden. Nothing
else about the task changes.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

# ManiSkill 3.0.0b15 calls torch.cuda.synchronize() after every sensor capture, even on the CPU backend; with the
# CPU torch wheel that call raises, and there are no CUDA kernels to wait for, so make it a no-op
if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda *a, **k: None

import mani_skill.envs  # noqa: F401,E402  (registers ManiSkill's own envs)
import mikasa_robo_suite.vla.memory_envs  # noqa: F401,E402  (registers the MIKASA-Robo VLA envs)
from mikasa_robo_suite.vla.utils.wrappers import CurriculumPhaseNoopActionWrapper  # noqa: E402

from base import BaseEpisode  # noqa: E402
from motion import MotionMixin  # noqa: E402

POS_UNIT = 0.1      # m per action unit (ManiSkill Panda pd_ee_delta_pose: pos_lower/upper = -/+0.1)
ROT_UNIT = 0.1      # rad per action unit (rot_lower/upper = -/+0.1)


def _np(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _first(x):
    """Element 0 of a batched value (tensor, array or list), or the value itself."""
    if torch.is_tensor(x) or isinstance(x, np.ndarray):
        x = _np(x).reshape(-1)
        return x[0] if x.size else None
    if isinstance(x, (list, tuple)):
        return x[0] if x else None
    return x


def freeze_hidden(base, limit=100.0):
    """Wrap base.evaluate so objects lifted out of view (z > limit) do not fall while hidden (see the docstring)."""
    orig, held = base.evaluate, {}

    def still(a):
        try:
            a.set_linear_velocity(torch.zeros_like(a.linear_velocity))
            a.set_angular_velocity(torch.zeros_like(a.angular_velocity))
        except Exception:      # kinematic or static bodies have no velocity to clear
            pass

    def evaluate(*args, **kw):
        acts = list(base.scene.actors.values())
        for a in acts:          # put held objects back at their hidden height before the task logic sees them
            if a.name in held:
                p = a.pose.raw_pose
                if float(p.reshape(-1)[2]) > limit:
                    q = p.clone()
                    q[..., 2] = held[a.name]
                    a.pose = q
        out = orig(*args, **kw)
        for a in acts:
            z = float(a.pose.raw_pose.reshape(-1)[2])
            if a.name in held or z > limit:
                still(a)        # also on the step it comes back, so it lands with no leftover fall speed
            if z > limit:
                held.setdefault(a.name, z)
            else:
                held.pop(a.name, None)
        return out

    base.evaluate = evaluate


class Episode(MotionMixin, BaseEpisode):
    def __init__(self, task, entry):
        super().__init__(task, entry)
        seed = int(entry["seed"])
        np.random.seed(seed)
        torch.manual_seed(seed)
        h = w = int(task["image_size"])
        self.cam_map = dict(task["cameras"])
        env = gym.make(task["env"], num_envs=1, obs_mode="rgb", control_mode="pd_ee_delta_pose",
                       reward_mode="normalized_dense", render_mode=None, sim_backend="cpu",
                       sensor_configs=dict(width=w, height=h))
        if task.get("noop_phase"):
            env = CurriculumPhaseNoopActionWrapper(env)
        self.env = env
        self.base = env.unwrapped
        freeze_hidden(self.base)
        self.obs, self.info_env = env.reset(seed=seed)

        self.max_steps = int(task["max_steps"])
        self.control_freq = int(self.base.control_freq)
        live = self.info_env.get("language_instruction")
        live = _first(live) if not isinstance(live, str) else live
        self.instruction = task["instruction"]
        if live is not None and str(live) != self.instruction:
            raise RuntimeError("task.json instruction %r differs from the env's own %r" % (self.instruction, live))
        sp = env.action_space
        self.low = np.asarray(sp.low, dtype=np.float64).reshape(-1)
        self.high = np.asarray(sp.high, dtype=np.float64).reshape(-1)
        if len(self.low) != 7:
            raise RuntimeError("expected a 7-entry pd_ee_delta_pose action, got %d" % len(self.low))
        self.action_names = ["dx", "dy", "dz", "rx", "ry", "rz", "grip"]
        sensors = set(self.obs["sensor_data"].keys())
        missing = [s for s in self.cam_map.values() if s not in sensors]
        if missing:
            raise RuntimeError("no sensor camera %s (the env has %s)" % (missing, sorted(sensors)))
        self.cameras = list(self.cam_map)
        self.image_shape = [h, w, 3]

        self.MOTION = dict(arms=("arm",), lin_step=0.05, rot_step=0.1, rotate=True, grip="binary", settle=0)
        self.motion_init()

    # -- robot-use hooks -------------------------------------------------------
    def tcp_pose(self, arm):
        pose = self.base.agent.tcp.pose
        return _np(pose.p).reshape(-1, 3)[0].astype(np.float64), _np(pose.q).reshape(-1, 4)[0].astype(np.float64)

    def grip_reading(self, arm):
        q = _np(self.base.agent.robot.get_qpos()).reshape(-1)
        return float(np.clip((q[-2] + q[-1]) / 0.08, 0.0, 1.0))      # Panda fingers: 0 .. 0.04 m each

    def motion_action(self, cmds):
        dp, dr, grip = cmds["arm"]
        a = np.zeros(7)
        a[0:3] = np.asarray(dp) / POS_UNIT
        # Measured in this ManiSkill build (pd_ee_delta_pose, frame root_aligned_body_rotation): a positive
        # rotation action turns the gripper the opposite way about the same world axis, so the sign is flipped.
        a[3:6] = -np.asarray(dr) / ROT_UNIT
        a[6] = 1.0 if grip >= 0.5 else -1.0
        return a

    def hold_action(self):
        a = np.zeros(7)
        a[6] = 1.0 if (self.goal["arm"]["grip"] or 0) >= 0.5 else -1.0
        return a

    # -- stepping and checks ---------------------------------------------------
    def _act(self, a):
        act = torch.as_tensor(a, dtype=torch.float32).reshape(1, -1)
        self.obs, _, _, _, self.info_env = self.env.step(act)

    def _check_success(self):
        return bool(_first(self.info_env["success"]))

    def readings(self):
        q = _np(self.base.agent.robot.get_qpos()).reshape(-1)
        p, quat = self.tcp_pose("arm")
        return {"qpos": [round(float(v), 5) for v in q], "tcp_pos": p.tolist(), "tcp_quat_wxyz": quat.tolist()}

    def render(self, camera, depth=False, seg=False):
        img = _np(self.obs["sensor_data"][self.cam_map[camera]]["rgb"])
        img = img.reshape(img.shape[-3:])[..., :3]
        return np.ascontiguousarray(img, dtype=np.uint8), None, None

    def __del__(self):
        # free the SAPIEN scene and renderer when an episode is dropped (dev checks build many in one process)
        try:
            self.env.close()
        except Exception:
            pass

    def calibration(self, camera):
        p = self.base.scene.sensors[self.cam_map[camera]].get_params()
        K = _np(p["intrinsic_cv"]).reshape(3, 3)
        ext = _np(p["extrinsic_cv"]).reshape(3, 4)          # world -> camera, OpenCV axes
        T = np.eye(4)
        T[:3, :4] = ext
        return K, np.linalg.inv(T)
