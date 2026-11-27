"""RoboCasa adapter: one RoboCasa 1.0.1 kitchen task on robosuite, stepped live, with the official success check.

The scene is the task's own reset at a fixed seed, built the way robocasa's utils/env_utils.create_env builds an
environment (PandaOmron, the robot's default HYBRID_MOBILE_BASE controller, the chosen split's layouts and object
instances), then reset once. The task's own `_check_success` (after the task's own `update_state`, which robocasa
calls on every step) decides success.

task.json keys used here:
  env                    the RoboCasa task class name (robocasa's REGISTERED_KITCHEN_ENVS)
  split                  "target" | "pretrain" | "all" | null, as in create_env
  instruction            env.get_ep_meta()["lang"] at this seed (checked against the rebuilt scene)
  max_steps, control_freq, image_size
  cameras                {public name: MuJoCo camera name}
pool entry: {"seed": int}

Robot-use layer (motion.MotionMixin): one arm, `arm`, servoed on its grip site with OSC_POSE deltas in the
controller's reference frame (the `robot0_right_center` site on the mobile base, read on every step), one action
unit being 5 cm or 0.5 rad; the gripper is binary. The base and torso hold still during arm motions (arm mode).
The mobile base has its own command, `drive` (Python: robo.call("drive", forward=, left=, turn=, lift=)): move the
base by `forward`/`left` metres in its own frame and turn it by `turn` degrees (left positive), and raise the
torso by `lift` metres; it servos the base in base mode (the arm rides along) and then holds it.
"""
from __future__ import annotations

import inspect
import math
import random

import mujoco
import numpy as np
import robocasa  # noqa: F401  (registers the kitchen environments)
import robosuite
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.base import MujocoEnv

from base import BaseEpisode
from motion import MotionMixin, qmul, qnorm, q_from_axis_angle
from mjcam import MjCameras

ROBOT = "PandaOmron"
# robocasa utils/env_utils.create_env: the split's object instances and kitchen scenes
SPLITS = {
    None: {},
    "target": dict(obj_instance_split="target", layout_ids=None, style_ids=None,
                   layout_and_style_ids=list(zip(range(1, 11), range(1, 11)))),
    "pretrain": dict(obj_instance_split="pretrain", layout_ids=-2, style_ids=-2, layout_and_style_ids=None),
    "all": dict(obj_instance_split=None, layout_ids=-3, style_ids=-3, layout_and_style_ids=None),
}
DRIVE_MAX_M = 1.5           # per call, forward and left each
DRIVE_MAX_TURN = 180.0      # degrees per call
LIFT_MAX = 0.4              # m per call
DRIVE_STEPS = 400           # native steps one drive may use
BASE_MIN_CMD = 0.42          # just above the slide dead band
DRIVE_POS_TOL, DRIVE_YAW_TOL, LIFT_TOL = 0.01, math.radians(1.5), 0.005


def make_env(task, seed):
    """The task's environment at this seed, reset once (as create_env + env.reset())."""
    np.random.seed(seed)
    random.seed(seed)
    kw = dict(env_name=task["env"], robots=ROBOT,
              controller_configs=load_composite_controller_config(controller=None, robot=ROBOT),
              has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, use_object_obs=True,
              ignore_done=True, horizon=10 ** 7, translucent_robot=False, randomize_cameras=False,
              generative_textures=None, renderer="mjviewer")
    kw.update(SPLITS[task.get("split")])
    if "seed" in inspect.signature(MujocoEnv.__init__).parameters:
        kw["seed"] = seed
    env = robosuite.make(**kw)
    obs = env.reset()
    return env, obs


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Episode(MotionMixin, BaseEpisode):
    PRIMITIVE_OPS = ("drive",)

    def __init__(self, task, entry):
        super().__init__(task, entry)
        seed = int(entry.get("seed", 0))
        env, self.obs = make_env(task, seed)
        self.env = env
        self.lang = env.get_ep_meta().get("lang", "")
        if task.get("instruction") and self.lang != task["instruction"]:
            raise RuntimeError("the scene at seed %d says %r, the task says %r" % (seed, self.lang, task["instruction"]))
        self.model = env.sim.model._model
        self.data = env.sim.data._data

        self.instruction = task.get("instruction") or self.lang
        self.max_steps = int(task.get("max_steps") or 500)
        self.control_freq = task.get("control_freq", 20)
        lo, hi = env.action_spec
        self.low, self.high = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        self.action_names = ["dx", "dy", "dz", "rx", "ry", "rz", "grip", "base_x", "base_y", "base_yaw", "torso",
                             "base_mode"]
        self.cameras = list(task["cameras"])
        h = w = int(task.get("image_size", 256))
        self.image_shape = [h, w, 3]
        self.labels = ["background"]
        self.cam = MjCameras(self.model, self.data, task["cameras"], h, w,
                             geom_label=np.zeros(self.model.ngeom + 1, dtype=np.uint8), hide_groups=(0,))

        r = env.robots[0]
        cc = r.composite_controller
        split = dict(cc._action_split_indexes)
        osc = cc.part_controllers["right"]
        if (split.get("right") != (0, 6) or split.get("right_gripper") != (6, 7) or split.get("base") != (7, 10)
                or split.get("torso") != (10, 11) or len(self.low) != 12
                or osc.input_ref_frame != "base" or osc.input_type != "delta"
                or not np.allclose(osc.output_max, [0.05] * 3 + [0.5] * 3)):
            raise RuntimeError("unexpected controller layout: %s" % split)
        m = self.model
        self.rk = {"site": r.eef_site_id["right"],
                   "ref": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "%sright_center" % osc.naming_prefix),
                   "qpos": list(r._ref_gripper_joint_pos_indexes["right"])}
        base = cc.part_controllers["base"]
        self.rk["base"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "%scenter" % base.naming_prefix)
        if self.rk["ref"] < 0 or self.rk["base"] < 0:
            raise RuntimeError("no controller reference site")
        self.base_qpos = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]
                          for j in r.robot_model.base_joints]
        if len(self.base_qpos) != 3:
            raise RuntimeError("unexpected base joints: %s" % (r.robot_model.base_joints,))
        self.torso_joints = list(r.robot_model.torso_joints)
        self.torso_qpos = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.torso_joints]
        self.torso_range = [m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)].copy()
                            for j in self.torso_joints]
        self.MOTION = dict(arms=("arm",), lin_step=0.05, rot_step=0.3, rotate=True, grip="binary", settle=0)
        self.motion_init()

    # -- robot-use hooks -------------------------------------------------------
    def tcp_pose(self, arm):
        sid = self.rk["site"]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.data.site_xmat[sid])
        return self.data.site_xpos[sid].copy(), q

    def grip_reading(self, arm):
        q = self.data.qpos[self.rk["qpos"]]
        return float(np.clip((q[0] - q[1]) / 0.08, 0.0, 1.0))      # Panda fingers: 0 .. 0.04 m each

    def _grip_action(self):
        g = self.goal["arm"]["grip"]
        return 1.0 if (g is not None and g < 0.5) else -1.0

    def motion_action(self, cmds):
        dp, dr, grip = cmds["arm"]
        R = self.data.site_xmat[self.rk["ref"]].reshape(3, 3)       # the OSC "base" frame, read live
        a = np.zeros(len(self.low))
        a[0:3] = R.T @ dp / 0.05
        a[3:6] = R.T @ dr / 0.5
        a[6] = 1.0 if grip < 0.5 else -1.0
        a[11] = -1.0                                                 # arm mode: base and torso hold
        return a

    # -- the mobile base ---------------------------------------------------------
    def base_pose(self):
        sid = self.rk["base"]
        R = self.data.site_xmat[sid].reshape(3, 3)
        return self.data.site_xpos[sid][:2].copy(), yaw_of(R)

    def base_q(self):
        """forward slide, side slide (m, in the base's start frame) and yaw hinge (rad)"""
        return np.array([self.data.qpos[i] for i in self.base_qpos])

    def torso_height(self):
        return float(sum(self.data.qpos[i] for i in self.torso_qpos))

    def public_readings(self):
        """Where the base is and which way it faces, and the torso lift (all from the robot's own odometry)."""
        p, yaw = self.base_pose()
        f = [math.cos(yaw), math.sin(yaw)]
        return {"base": {"pos_xy": [round(float(v), 4) for v in p], "yaw_deg": round(math.degrees(yaw), 1),
                         "forward": [round(f[0], 4), round(f[1], 4), 0.0], "left": [round(-f[1], 4), round(f[0], 4), 0.0],
                         "torso_lift_m": round(self.torso_height(), 4)}}

    def info(self):
        out = super().info()
        out["mobile_base"] = {
            "command": "robo call drive forward=0.3 left=0 turn=0 lift=0 (Python: robo.call('drive', forward=0.3, ...))",
            "forward_left_m": "move the base by these metres along its own forward / left axes (at most %.1f each per call)" % DRIVE_MAX_M,
            "turn_deg": "turn the base in place by this many degrees, positive = counter-clockwise seen from above (at most %g per call)" % DRIVE_MAX_TURN,
            "lift_m": "raise (positive) or lower the torso, which carries the arm, by this many metres (at most %.1f per call)" % LIFT_MAX,
            "note": "turning swings state()['base']['pos_xy'] a little, since that point is off the turn axis; the arm rides along with the base and keeps its pose relative to the base; the gripper command is kept; "
                    "state()['base'] gives the base position, heading and torso lift; the reply's last_command says "
                    "whether the base got there",
            "steps_per_command": DRIVE_STEPS}
        return out

    def primitive_op(self, op, msg):
        if op != "drive":
            raise ValueError("unknown op %r" % (op,))

        def num(k, lim):
            v = msg.get(k, 0)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError("%s must be a finite number" % k)
            if abs(v) > lim + 1e-9:
                raise ValueError("%s is limited to %g per call" % (k, lim))
            return float(v)

        fwd, left = num("forward", DRIVE_MAX_M), num("left", DRIVE_MAX_M)
        turn, lift = math.radians(num("turn", DRIVE_MAX_TURN)), num("lift", LIFT_MAX)
        p0, yaw0 = self.base_pose()
        t0 = self.torso_height()
        # servo in the base's joint space (forward / side slides in the start frame, then the yaw hinge): the site
        # the agent reads sits off the yaw axis, so a turn moves it, but the joints do not drift
        jq = self.base_q()
        c, s = math.cos(jq[2]), math.sin(jq[2])
        goal_j = np.array([jq[0] + c * fwd - s * left, jq[1] + s * fwd + c * left, jq[2] + turn])
        lo = sum(r[0] for r in self.torso_range)
        hi = sum(r[1] for r in self.torso_range)
        goal_t = float(np.clip(t0 + lift, lo, hi))
        used, hist = 0, []
        grip = self._grip_action()

        def errs():
            q = self.base_q()
            return goal_j[:2] - q[:2], goal_j[2] - q[2], goal_t - self.torso_height(), q

        while used < DRIVE_STEPS and not self.done:
            e, ey, et, q = errs()
            if np.linalg.norm(e) <= DRIVE_POS_TOL and abs(ey) <= DRIVE_YAW_TOL and abs(et) <= LIFT_TOL:
                break
            c, s = math.cos(q[2]), math.sin(q[2])
            v = np.array([c * e[0] + s * e[1], -s * e[0] + c * e[1]])      # error in the base's own frame
            a = np.zeros(len(self.low))
            a[6] = grip
            # the slide actuators have a dead band below about 0.3 (probe: 0.2 -> 0.2 mm/step, 0.4 -> 7.5 mm/step),
            # so command at least BASE_MIN_CMD on any axis that is still off by more than a few mm
            cmd = np.clip(v * 4.0, -1.0, 1.0)
            for k in range(2):
                if abs(v[k]) > 0.004:
                    cmd[k] = math.copysign(max(abs(cmd[k]), BASE_MIN_CMD), v[k])
                else:
                    cmd[k] = 0.0
            a[7:9] = cmd
            a[9] = float(np.clip(ey * 2.0, -1.0, 1.0))
            a[10] = float(np.clip(et * 20.0, -1.0, 1.0))
            a[11] = 1.0                                                   # base mode: the arm rides along
            self.native_step(a)
            used += 1
            hist.append(np.append(self.base_q(), self.torso_height()))
            if len(hist) > 25:
                old = hist.pop(0)
                dlt = np.abs(hist[-1] - old)
                if dlt[0] < 0.003 and dlt[1] < 0.003 and dlt[2] < math.radians(0.3) and dlt[3] < 0.001:
                    break
        # stop the base, back in arm mode
        for _ in range(5):
            if self.done:
                break
            a = np.zeros(len(self.low))
            a[6] = grip
            a[11] = -1.0
            self.native_step(a)
            used += 1
        # the arm goals move with the base: re-express them by the base's planar motion and the torso lift
        p1, yaw1 = self.base_pose()
        dyaw = wrap(yaw1 - yaw0)
        Rz = np.array([[math.cos(dyaw), -math.sin(dyaw), 0], [math.sin(dyaw), math.cos(dyaw), 0], [0, 0, 1]])
        dz = self.torso_height() - t0
        qz = q_from_axis_angle([0, 0, dyaw])

        def carry(g):
            rel = g["pos"] - np.array([p0[0], p0[1], 0.0])
            g["pos"] = np.array([p1[0], p1[1], 0.0]) + Rz @ rel + np.array([0, 0, dz])
            g["quat"] = qnorm(qmul(qz, g["quat"]))

        carry(self.home_goal["arm"])
        p, q = self.tcp_pose("arm")            # hold the arm where it now is
        self.goal["arm"]["pos"] = np.array(p, dtype=np.float64)
        self.goal["arm"]["quat"] = qnorm(q)
        e, ey, et, _ = errs()
        reached = bool(np.linalg.norm(e) <= 2 * DRIVE_POS_TOL and abs(ey) <= 2 * DRIVE_YAW_TOL and abs(et) <= 2 * LIFT_TOL)
        fb = {"command": "drive", "steps_used": used, "reached": reached,
              "base_pos_error_m": round(float(np.linalg.norm(e)), 4), "base_yaw_error_deg": round(math.degrees(abs(ey)), 1),
              "torso_error_m": round(abs(et), 4)}
        if goal_t != t0 + lift:
            fb["note_torso"] = "the torso lift is limited to %.3f .. %.3f m" % (lo, hi)
        if not reached and not self.done:
            fb["note"] = "the base stopped short (blocked by something or out of steps); look at the images"
        self.feedback = fb
        return {"state": self.state()}

    def _act(self, a):
        self.obs, _, _, _ = self.env.step(a)

    def _check_success(self):
        return self.env._check_success()

    def readings(self):
        return {"torso_height": self.torso_height()}

    def render(self, camera, depth=False, seg=False):
        return self.cam.render(camera, depth=depth, seg=seg)

    def calibration(self, camera):
        return self.cam.calibration(camera)
