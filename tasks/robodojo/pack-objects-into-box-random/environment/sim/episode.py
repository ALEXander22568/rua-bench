"""RoboDojo adapter: one RoboDojo task (dual ARX-X5 arms, Isaac Sim 5.1 + Isaac Lab, official code f57e1633) at one
official evaluation layout.

The episode runs RoboDojo's own evaluation environment in this process, built the way its evaluation entry point
does it (src/eval_client/main.py): the eval config env_cfg/arx_x5.yml, the task's config and robot setup from
task/RoboDojo/config, create_eval_env(), reset() to the layout file of (eval seed, layout), then the same
run_reward() / get_score() / support-arm calls that run_eval() makes before the policy loop. The policy loop is
replaced by the robot-use commands below; each control step is one official take_action() with joint targets for
both arms and both grippers. So the step count, the step limit (the task's own step_lim, steps of 40 ms) and the
success check (is_episode_end() after every step: the task's reward reaching 1) are RoboDojo's. A task that ends
early by its own rule (a failure condition in its reward) ends the episode as failed. `finish` asks for the
official final check: the task's reward with final_check=True, as at the step limit.

task.json keys used here:
  task          the RoboDojo task name (task/RoboDojo/tasks/<task>.py)
  instruction   the official instruction at this seed and layout (checked against the simulator's at reset)
  max_steps     the task's official step_lim
  cameras       ["head", "wrist_l", "wrist_r"]
  image_size    [H, W] of the images the agent gets (default [240, 320]: RoboDojo's 640x480 renders box-downscaled)
pool entry: {"seed": eval seed (Assets/Eval_Layout/RoboDojo/arx_x5/<seed>/), "layout": layout number (the n-th
layout file of the task there, as RoboDojo's SeedManager numbers them)}

Robot-use layer: arms "left" and "right" in the world frame of the scene (metres, degrees; z up, the table top at
about z = 0.75). The TCP is the point between the fingertips: 0.145 m along the x axis of the end link (link6), the
X5's gripper_bias. A move, move_to, rotate or point is a straight line of the TCP (position interpolated, the
orientation slerped), cut into waypoints of at most 1 cm and 4 degrees; each waypoint is solved with RoboDojo's
cuRobo IK for that arm (robot_manager.ik_solver, seeded with the previous waypoint), and the whole line is refused,
with nothing moving, if a waypoint has no solution or the joints would jump between two waypoints. The joint path
then runs at most 0.08 rad per joint and step. The gripper value 0..1 is RoboDojo's own gripper action (0 closed,
1 fully open); a command ramps it over a few steps. The agent sees RGB images only: no depth, no camera matrices,
no object poses.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
import time

import numpy as np

from base import BaseEpisode
from motion import q_from_rpy, qmul, qnorm, rot_err, rpy

RD = os.environ.get("ROBODOJO_ROOT", "/opt/robodojo/RoboDojo")
CACHE = os.environ.get("ROBODOJO_SIMCACHE", "/opt/robodojo/simcache")
WORK = os.environ.get("ROBODOJO_WORKDIR", "/var/lib/robodojo")
LOG = "/var/log/robosim"
EVAL_CFG = "arx_x5"
CONTROL_HZ = 25.0              # RoboDojo's observation.collect_freq: one take_action() per 40 ms
TCP_OFFSET = 0.145             # m along link6's x axis (robot_config.yml gripper_bias)
MAX_MOVE_AXIS = 0.20           # m per axis of one move
MAX_MOVE_TO = 0.30             # m, straight-line distance of one move_to
MAX_ROT_AXIS = 90.0            # degrees per axis of one rotate
MAX_WAIT = 150                 # control steps per wait command
WP_POS = 0.01                  # m between IK waypoints (also the TCP speed cap: 0.25 m/s)
WP_ROT = math.radians(4.0)     # rad between IK waypoints (100 deg/s)
MAX_JOINT_STEP = 0.08          # rad per joint and control step (2 rad/s)
MAX_JOINT_JUMP = 0.35          # rad between two neighbouring waypoints: more means the IK changed branch
GRIP_RATE = 0.15               # gripper command change per step
GRIP_SETTLE = 4                # hold steps after a gripper command
SETTLE_STEPS = 3               # at most this many hold steps after a motion while the TCP is still off its goal
POS_TOL, ROT_TOL = 0.004, math.radians(2.0)
STOP_POS, STOP_ROT = 0.01, 5.0              # metres, degrees: beyond this the move counts as stopped short
CAMERAS = ("head", "wrist_l", "wrist_r")
IMAGE_SIZE = [240, 320]
POINT_PRESETS = {"down": (0.0, 0.0, -1.0), "forward": (0.0, 1.0, 0.0),
                 "down45": (0.0, math.sqrt(0.5), -math.sqrt(0.5))}
KIT_ARGS = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"   # scripts/eval_policy.sh
ARMS = ("left", "right")

_APP = None


def _note(msg):
    print("[episode] " + msg, file=sys.stderr, flush=True)


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError("%s must be a finite number" % name)
    return float(v)


def _ang(q_goal, q_now):
    """The rotation angle (rad) between two orientations."""
    return float(np.linalg.norm(rot_err(q_goal, q_now)))


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat2q(m):
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return qnorm(np.array(q, dtype=float))


def _slerp(q0, q1, t):
    q0, q1 = qnorm(np.asarray(q0, float)), qnorm(np.asarray(q1, float))
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        return qnorm(q0 + t * (q1 - q0))
    th = math.acos(min(1.0, d))
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


def _setup_process_env():
    """The environment RoboDojo's eval script sets up, offline: Kit's caches are the ones filled at build time."""
    for icd in ("/etc/vulkan/icd.d/nvidia_icd.json", "/usr/share/vulkan/icd.d/nvidia_icd.json"):
        if os.path.exists(icd):
            os.environ.setdefault("VK_ICD_FILENAMES", icd)
            os.environ.setdefault("VK_DRIVER_FILES", icd)
            break
    os.environ.update(ACCEPT_EULA="Y", OMNI_KIT_ACCEPT_EULA="YES", PRIVACY_CONSENT="N", PYTHONNOUSERSITE="1",
                      HF_HUB_OFFLINE="1", XDG_CACHE_HOME=CACHE + "/cache", XDG_DATA_HOME=CACHE + "/data",
                      XDG_CONFIG_HOME=CACHE + "/config", XDG_STATE_HOME=CACHE + "/state",
                      NVIDIA_USER_CACHE_PATH=CACHE + "/nv", OMNI_USER_CONFIG_PATH=CACHE + "/omniverse")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("ROBODOJO_RUN_ID", time.strftime("%Y-%m-%d_%H-%M-%S"))
    for p in (RD + "/XPolicyLab", RD):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)     # the eval env writes eval_result/... relative to the working directory


def app():
    """Isaac Sim, started as src/eval_client/main.py starts it (headless, cameras, the eval script's Kit args and
    RoboDojo's zero-delay render settings)."""
    global _APP
    if _APP is None:
        _setup_process_env()
        import argparse
        from isaaclab.app import AppLauncher
        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args(["--headless", "--enable_cameras", "--kit_args", KIT_ARGS])
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
        add_zero_delay_kit_args(args)
        _APP = AppLauncher(args).app
    return _APP


class _NoPolicy:
    """Stands in for the policy client: the commands below drive the robot, so nothing is sent anywhere."""

    def call(self, func_name=None, **kw):
        return None

    def close(self):
        pass


def make_env(task_name, seed):
    """The official evaluation environment of one task, as src/eval_client/main.py builds it (one env, no policy
    server, no PhysX log monitor)."""
    simulation_app = app()
    from omegaconf import OmegaConf
    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from src.eval_client.eval_env import create_eval_env
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization, resolve_random_task_num_envs
    task_registry = importlib.import_module("task.%s.task_registry" % BENCHMARK)
    bench_path = os.path.join(ROOT_DIR, "task", BENCHMARK)

    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, EVAL_CFG + ".yml"))
    eval_cfg.update(task_name=task_name, num_envs=1, device_id=0, eval_batch=False, policy_name="robot_use",
                    additional_info="rua", seed=int(seed), physx_monitor_enabled=False)
    deploy_cfg = {"policy_name": "robot_use", "port": 0, "host": "localhost", "protocol": "ws",
                  "policy_server_url": "", "evaluation_id": os.environ["ROBODOJO_RUN_ID"],
                  "trial_id": "%s-%s" % (task_name, os.environ["ROBODOJO_RUN_ID"]),
                  "action_case_id": task_name + "_case", "repeat_index": None}
    c = eval_cfg["config"]
    env_cfg = OmegaConf.create({
        "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", c["sim"] + ".yml")),
        "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", c["scene"] + ".yml")),
        "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", c["camera"] + ".yml")),
        "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", c["robot"] + ".yml")),
        "task_env": load_yaml(task_registry.task_config_path(os.path.join(bench_path, "config"), task_name)),
        "eval_cfg": eval_cfg, "deploy_cfg": deploy_cfg})
    num_envs = resolve_random_task_num_envs(task_name, 1, env_cfg.sim)
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)
    eval_cfg["eval_num"] = eval_num
    OmegaConf.update(env_cfg, "camera.default_frequency", eval_cfg["observation"].get("collect_freq", 0),
                     force_add=True)
    env_cfg.sim.seed = [0]
    import src.eval_client.eval_env as eval_env_module
    eval_env_module.WsModelClient = lambda **kw: _NoPolicy()     # the env would connect to a policy server here
    env = create_eval_env(env_cfg, simulation_app)
    env._stream_vision = lambda env_idx, frame: None     # no episode videos
    return env


class Episode(BaseEpisode):
    MOTION_OPS = ("move", "move_to", "rotate", "point", "gripper", "home", "wait")

    def __init__(self, task, entry):
        super().__init__(task, entry)
        self._t0 = time.time()
        self.name = task["task"]
        self.seed = int(entry.get("seed", task.get("seed", 0)))
        self.layout = int(entry.get("layout", task.get("layout", 0)))
        self.control_freq = CONTROL_HZ
        self.cameras = list(CAMERAS)
        size = task.get("image_size", IMAGE_SIZE)
        self._size = [int(size), int(size)] if isinstance(size, int) else [int(v) for v in size]
        self.labels = []
        self.feedback = None
        self.end_reason = None
        self._img = {}

        self.env = env = make_env(self.name, self.seed)
        if self.layout not in env.seed_manager.seed_info:
            raise ValueError("layout %d not found for %s at eval seed %d (%d layouts)"
                             % (self.layout, self.name, self.seed, len(env.seed_manager.seed_info)))
        env.reset(seed=[self.layout])
        # what run_eval() does before it hands over to the policy loop
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
            env.query_support_arm_traj(env_idx=0)

        rm = env.robot_manager
        self._robot = {}
        for robot in rm.robot_list:
            if robot.type == "target":
                self._robot[robot.arm_name.split("_")[0]] = robot
        self.arms = tuple(a for a in ARMS if a in self._robot)
        if len(self.arms) != 2:
            raise RuntimeError("expected the two target arms, got %s" % list(self._robot))
        self._ik = {a: rm.ik_solver[self._robot[a].robot_name] for a in self.arms}
        self.max_steps = int(env.step_lim)
        if int(task.get("max_steps", self.max_steps)) != self.max_steps:
            _note("step_lim %d in the simulator, %s in task.json; using the simulator's"
                  % (self.max_steps, task.get("max_steps")))
        self._q_cmd = {a: self._joints(a) for a in self.arms}
        self._q_home = {a: self._q_cmd[a].copy() for a in self.arms}
        self._g_cmd = {a: self._grip_measured(a) for a in self.arms}
        self.action_names = (["left_j%d" % i for i in range(1, 7)] + ["left_gripper"]
                             + ["right_j%d" % i for i in range(1, 7)] + ["right_gripper"])
        self.low = np.array([-math.pi] * 6 + [0.0] + [-math.pi] * 6 + [0.0])
        self.high = np.array([math.pi] * 6 + [1.0] + [math.pi] * 6 + [1.0])
        self.MOTION = dict(arms=self.arms, lin_step=MAX_MOVE_AXIS)

        obs = self._obs()
        self._cam = self._camera_names(obs)
        self.instruction = str(obs.get("instruction") or "")
        if task.get("instruction") and task["instruction"] != self.instruction:
            _note("task.json instruction differs from the simulator's: %r vs %r" % (task["instruction"],
                                                                                   self.instruction))
        env.is_episode_end()      # the eval loop's first check, before any action
        self._sync()
        self.image_shape = list(self.render(CAMERAS[0])[0].shape)
        os.makedirs(LOG, exist_ok=True)
        meta = {"task": self.name, "seed": self.seed, "layout": self.layout, "instruction": self.instruction,
                "step_lim": self.max_steps, "image_shape": self.image_shape, "arms": list(self.arms),
                "start_s": round(time.time() - self._t0, 1)}
        with open(os.path.join(LOG, "episode.json"), "w") as f:
            json.dump(meta, f, indent=1)

    # -- simulator ----------------------------------------------------------
    def _obs(self):
        """The official observation of env 0 (render until the cameras are current, then read them)."""
        om = self.env.obs_manager
        om.render_for_capture()
        return om.get_obs(env_idx_list=[0])[0]

    @staticmethod
    def _camera_names(obs):
        names = list(obs.get("vision", {}))
        out = {}
        for pub, keys in (("head", ("head",)), ("wrist_l", ("left",)), ("wrist_r", ("right",))):
            hit = [n for n in names if any(k in n.lower() for k in keys)]
            if len(hit) != 1:
                raise RuntimeError("cannot map camera %s onto %s" % (pub, names))
            out[pub] = hit[0]
        return out

    def _joints(self, arm):
        q = self.env.robot_manager.get_joint(self._robot[arm], env_idx_list=[0])[0]
        return np.asarray(q, dtype=float).reshape(-1)[:6].copy()

    def _grip_measured(self, arm):
        r = self._robot[arm]
        v = float(np.asarray(self.env.robot_manager.get_end_effector_real_val(r, env_idx_list=[0])[0]).reshape(-1)[0])
        lo, hi = r.gripper_scale
        g = (v - lo) / (hi - lo)
        if r.gripper_move["sign"] != 1:
            g = 1 - g
        return float(np.clip(g, 0.0, 1.0))

    def _link6(self, arm):
        p = np.asarray(self.env.robot_manager.get_real_endpose(self._robot[arm], env_idx_list=[0],
                                                               is_relative=True)[0], dtype=float)
        return p[:3].copy(), qnorm(p[3:7].copy())

    def tcp_pose(self, arm):
        p, q = self._link6(arm)
        return p + _qmat(q) @ np.array([TCP_OFFSET, 0.0, 0.0]), q

    @staticmethod
    def _tcp_to_link6(p, q):
        return np.asarray(p, float) - _qmat(q) @ np.array([TCP_OFFSET, 0.0, 0.0])

    def _sync(self):
        env = self.env
        self.steps = int(env.take_action_cnt[0])
        self._img = {}
        if env.end_flag[0]:
            if env.success[0]:
                self.success = True
                self.end_reason = "success"
            elif self.steps >= self.max_steps:
                self.end_reason = "step_limit"
            elif not self.finished:
                self.failed = True
                self.end_reason = "task_failure"

    def _take(self, q, g):
        a = {}
        for arm in ARMS:
            a["%s_arm_joint_state" % arm] = [float(v) for v in q[arm]]
            a["%s_ee_joint_state" % arm] = [float(np.clip(g[arm], 0.0, 1.0))]
        self.env.take_action(a)
        self._q_cmd = {k: np.asarray(v, float).copy() for k, v in q.items()}
        self._g_cmd = dict(g)
        self._sync()

    # -- BaseEpisode --------------------------------------------------------
    def _act(self, a):       # dev only (ROBOSIM_DEV=1): 6 joints + gripper per arm
        self._take({"left": a[0:6], "right": a[7:13]}, {"left": a[6], "right": a[13]})

    def native_step(self, a):
        self._act(np.clip(np.asarray(a, dtype=np.float64), self.low, self.high))

    def _check_success(self):
        return self.success

    def readings(self):
        return self.arm_state()

    def render(self, camera, depth=False, seg=False):
        if camera not in CAMERAS:
            raise ValueError("camera must be one of %s" % ", ".join(CAMERAS))
        if camera not in self._img:
            from PIL import Image
            obs = self._obs()
            for pub, name in self._cam.items():
                im = Image.fromarray(np.ascontiguousarray(obs["vision"][name]["color"][:, :, :3], dtype=np.uint8))
                if list(im.size) != [self._size[1], self._size[0]]:
                    im = im.resize((self._size[1], self._size[0]), Image.BOX)
                self._img[pub] = np.asarray(im)
        return self._img[camera], None, None

    def calibration(self, camera):
        raise ValueError("there is no camera calibration in this adapter")

    def arm_state(self):
        out = {}
        for arm in self.arms:
            p, q = self.tcp_pose(arm)
            m = _qmat(q)
            r, pi, y = rpy(q)
            w, x, yq, z = q
            out[arm] = {"tcp_pos": [round(float(v), 4) for v in p],
                        "tcp_quat_xyzw": [round(float(v), 4) for v in (x, yq, z, w)],
                        "tcp_rpy_deg": [round(math.degrees(v), 1) for v in (r, pi, y)],
                        "approach_dir": [round(float(v), 3) for v in m[:, 0]],
                        "open_dir": [round(float(v), 3) for v in m[:, 1]],
                        "gripper_opening": round(self._grip_measured(arm), 3),
                        "gripper_command": round(float(self._g_cmd[arm]), 3)}
        return out

    def motion_info(self):
        return {"arms": list(self.arms), "rotate": True, "gripper": "continuous",
                "limits": {"move_axis_m": MAX_MOVE_AXIS, "move_to_m": MAX_MOVE_TO, "rotate_axis_deg": MAX_ROT_AXIS,
                           "wait_steps": MAX_WAIT},
                "frames": {"world": "metres; z up; the table top is at about z = 0.75",
                           "tcp": "the point between the fingertips; approach_dir is the way the fingers point, "
                                  "open_dir the axis along which they open",
                           "gripper": "0 closed .. 1 fully open; gripper_opening is the measured finger opening",
                           "planning": "each motion is a straight line of the gripper, planned before it runs; if no "
                                       "joint path follows that line the command fails and nothing moves "
                                       "(last_command.plan_ok false)"},
                "extra_ops": {"point": "robo call point arm=left|right preset=down|forward|down45 open=x|y|z: turn "
                                       "the gripper to point straight down, forward (+y) or 45 degrees down, with "
                                       "the fingers opening along world axis `open`"}}

    def public_readings(self):
        return {"end_reason": self.end_reason} if self.end_reason else {}

    def finish_episode(self):
        """End the episode with the official final check (the task's reward with final_check=True)."""
        env = self.env
        if not self.done and not env.end_flag[0]:
            r = env.reward_manager.get_reward(final_check=True)
            ok = float(r[0]) > 1 - 1e-3
            env.end_flag[0], env.success[0] = True, bool(ok)
            self.success = bool(ok)
            self.end_reason = "success" if ok else "finished"
        self.finished = True

    def handle(self, msg):
        if msg.get("op") == "finish":
            self.finish_episode()
            self.feedback = {"command": "finish", "success": bool(self.success)}
            return {"state": self.state()}
        return super().handle(msg)

    # -- planning -----------------------------------------------------------
    def _solve(self, arm, seed_q, p_tcp, q):
        target = list(self._tcp_to_link6(p_tcp, q)) + list(qnorm(q))
        r = self._ik[arm].solve_ik_to_joint(list(seed_q), target,
                                            real_robot_pose=list(self._robot[arm].entity_origin_pose))
        if r.get("status") != "Success":
            return None
        return np.asarray(r["joint_value"], dtype=float).reshape(-1)[:6]

    def _plan_line(self, arm, p1, q1):
        """Joint waypoints for a straight TCP line from the current pose to (p1, q1), or (None, reason)."""
        p0, q0 = self.tcp_pose(arm)
        q1 = qnorm(np.asarray(q1, float))
        if float(np.dot(q0, q1)) < 0:
            q1 = -q1
        dist, ang = float(np.linalg.norm(p1 - p0)), _ang(q0, q1)
        n = max(1, int(math.ceil(dist / WP_POS)), int(math.ceil(ang / WP_ROT)))
        prev = self._q_cmd[arm]
        path = []
        for k in range(1, n + 1):
            t = k / n
            sol = self._solve(arm, prev, p0 + t * (p1 - p0), _slerp(q0, q1, t))
            if sol is None:
                return None, "ik_unreachable at %.0f%% of the line" % (100 * t)
            if float(np.max(np.abs(sol - prev))) > MAX_JOINT_JUMP + (MAX_JOINT_JUMP if k == 1 else 0):
                return None, "ik_discontinuous at %.0f%% of the line" % (100 * t)
            path.append(sol)
            prev = sol
        return self._retime(self._q_cmd[arm], path), None

    @staticmethod
    def _retime(start, path):
        out, prev = [], np.asarray(start, float)
        for q in path:
            k = max(1, int(math.ceil(float(np.max(np.abs(q - prev))) / MAX_JOINT_STEP)))
            for i in range(1, k + 1):
                out.append(prev + (q - prev) * (i / k))
            prev = q
        return out

    def _run_paths(self, paths, goal=None):
        """Run joint paths ({arm: [q, ...]}) together, holding the other arm, then settle on the goal pose."""
        n = max(len(p) for p in paths.values())
        for i in range(n):
            if self.done:
                return
            q = dict(self._q_cmd)
            for arm, p in paths.items():
                if p:
                    q[arm] = p[min(i, len(p) - 1)]
            self._take(q, self._g_cmd)
        if goal is None:
            return
        arm, p1, q1 = goal
        for _ in range(SETTLE_STEPS):
            p, q = self.tcp_pose(arm)
            if self.done or (np.linalg.norm(p - p1) <= POS_TOL and _ang(q, q1) <= ROT_TOL):
                return
            self._take(dict(self._q_cmd), self._g_cmd)

    def _line(self, arm, p1, q1, label):
        start = self.steps
        path, why = self._plan_line(arm, np.asarray(p1, float), q1)
        fb = {"command": label, "arm": arm, "goal_pos": [round(float(v), 4) for v in p1]}
        if path is None:
            fb.update(plan_ok=False, plan_fail_reason=why, steps_used=0,
                      note="no straight-line joint path to this goal (%s); nothing moved" % why)
            return fb
        self._run_paths({arm: path}, goal=(arm, np.asarray(p1, float), qnorm(np.asarray(q1, float))))
        p, q = self.tcp_pose(arm)
        perr = float(np.linalg.norm(p - p1))
        rerr = math.degrees(_ang(q, qnorm(np.asarray(q1, float))))
        fb.update(plan_ok=True, steps_used=self.steps - start, pos_error_m=round(perr, 4),
                  rot_error_deg=round(rerr, 1))
        if perr > STOP_POS or rerr > STOP_ROT:
            # Hold where the arm actually is instead of pushing on.
            self._q_cmd[arm] = self._joints(arm)
            fb["note"] = "the arm stopped short of the goal (contact or a joint limit) and holds where it is"
        return fb

    # -- motion ops ---------------------------------------------------------
    def _arm(self, msg, allow_all=False):
        arm = msg.get("arm")
        if allow_all and arm in (None, "all", "both"):
            return "all"
        if arm not in self.arms:
            raise ValueError("arm must be one of %s" % ", ".join(self.arms + (("all",) if allow_all else ())))
        return arm

    def motion_op(self, op, msg):
        if self.done:
            return {"error": "episode is over", "kind": "episode_over"}
        start = self.steps
        if op == "wait":
            n = msg.get("steps", 10)
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_WAIT:
                raise ValueError("steps must be an integer in 1..%d" % MAX_WAIT)
            for _ in range(n):
                if self.done:
                    break
                self._take(dict(self._q_cmd), self._g_cmd)
            fb = {"command": "wait"}
        elif op == "home":
            arm = self._arm(msg, allow_all=True)
            arms = self.arms if arm == "all" else (arm,)
            self._run_paths({a: self._retime(self._q_cmd[a], [self._q_home[a]]) for a in arms})
            fb = {"command": "home", "arm": arm}
        elif op == "gripper":
            arm = self._arm(msg)
            v = _num(msg.get("value"), "value")
            if not 0 <= v <= 1:
                raise ValueError("value must be in 0..1 (0 closed, 1 fully open)")
            g0 = float(self._g_cmd[arm])
            k = max(1, int(math.ceil(abs(v - g0) / GRIP_RATE)))
            for i in list(range(1, k + 1)) + [k] * GRIP_SETTLE:
                if self.done:
                    break
                g = dict(self._g_cmd)
                g[arm] = g0 + (v - g0) * i / k
                self._take(dict(self._q_cmd), g)
            fb = {"command": "gripper", "arm": arm, "value": v}
        elif op == "move":
            arm = self._arm(msg)
            d = np.array([_num(msg.get(k, 0), k) for k in ("dx", "dy", "dz")])
            if np.any(np.abs(d) > MAX_MOVE_AXIS + 1e-9):
                raise ValueError("move is limited to %.2f m per axis; split it into several moves" % MAX_MOVE_AXIS)
            p, q = self.tcp_pose(arm)
            fb = self._line(arm, p + d, q, "move")
        elif op == "move_to":
            arm = self._arm(msg)
            x = np.array([_num(msg.get(k), k) for k in ("x", "y", "z")])
            p, q = self.tcp_pose(arm)
            dist = float(np.linalg.norm(x - p))
            if dist > MAX_MOVE_TO + 1e-9:
                raise ValueError("move_to is limited to %.2f m from the gripper's current position (this target is "
                                 "%.3f m away); go through waypoints" % (MAX_MOVE_TO, dist))
            fb = self._line(arm, x, q, "move_to")
        elif op == "rotate":
            arm = self._arm(msg)
            ang = [_num(msg.get(k, 0), k) for k in ("roll", "pitch", "yaw")]
            if any(abs(v) > MAX_ROT_AXIS + 1e-9 for v in ang):
                raise ValueError("rotate is limited to %g degrees per axis" % MAX_ROT_AXIS)
            frame = msg.get("frame", "world")
            if frame not in ("world", "tool"):
                raise ValueError("frame must be 'world' or 'tool'")
            p, q = self.tcp_pose(arm)
            dq = q_from_rpy(*[math.radians(v) for v in ang])
            q1 = qmul(dq, q) if frame == "world" else qmul(q, dq)
            fb = self._line(arm, p, q1, "rotate")
        elif op == "point":
            arm = self._arm(msg)
            preset, axis = msg.get("preset"), msg.get("open")
            if preset not in POINT_PRESETS:
                raise ValueError("preset must be one of %s" % ", ".join(POINT_PRESETS))
            if axis not in ("x", "y", "z"):
                raise ValueError("open must be x, y or z (the world axis along which the fingers open)")
            a = np.array(POINT_PRESETS[preset])
            o = np.eye(3)["xyz".index(axis)]
            o = o - a * float(np.dot(o, a))
            if np.linalg.norm(o) < 1e-6:
                raise ValueError("the fingers cannot open along the axis they point along")
            o /= np.linalg.norm(o)
            q1 = _mat2q(np.column_stack([a, o, np.cross(a, o)]))
            p, q = self.tcp_pose(arm)
            if float(np.dot(q, q1)) < 0:
                q1 = -q1
            # of the two finger orders (open axis +o or -o), take the one closer to the current orientation
            q2 = qnorm(qmul(q1, np.array([0.0, 1.0, 0.0, 0.0])))
            if _ang(q, q2) < _ang(q, q1):
                q1 = q2
            fb = self._line(arm, p, q1, "point")
            fb["preset"], fb["open"] = preset, axis
        else:
            raise ValueError("unknown op %r" % (op,))
        fb["steps_used"] = self.steps - start
        self.feedback = fb
        return {"state": self.state()}
