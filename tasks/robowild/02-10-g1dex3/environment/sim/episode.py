"""RoboWild adapter: one RoboWild task (Isaac Lab) driven in-process through the official RoboWild harness.

The scene, the robot, the cameras and the success check are the official ones: the episode is opened with the
harness's own create_evaluation + frozen scalar lane (the same code path its Ray runtime uses, without Ray), and
success is the harness's trusted evaluation (`done`, then finish_lane: ten hold rows to settle, then the task's
env.evaluate()["success"]). As in the official ReAct protocol, the task is judged once, when the agent finishes
or the budget runs out, never in between. Setup adds SETTLE_STEPS hold-still control steps after reset (the
harness's settling steps, outside the agent's steps, task clock and budget) so that the start can be checked too.

task.json keys used here:
  task_id, robot_type, control_mode   the RoboWild task and the embodiment it runs on
  instruction                          the task's official instruction (the harness's own is used if it differs)
  call_limit                           the official Robot API call budget (100 Short / 200 Long)
pool entry: {"seed": 0}

Budget. Officially the agent gets `call_limit` Robot API calls and no native-step limit. Here every command that
moves the robot (move, move_to, rotate, gripper, home, wait and the part commands) is exactly one official call
(one move_robot, or one step for wait), so max_steps = call_limit and one "step" is one command. Reading state
and images is free, as reading the scene is not a world-changing call.

Robot-use layer. Every arm command is one official move_robot call (cuRobo plan from the live joints, joint limits
and self-collision only, then executed), so the rua ops map one to one:
  move / move_to / rotate   the arm's end-effector goal (TCP) in the world frame, see below
  gripper value             0 closed .. 1 open (the harness's closure is 1 - value)
  home                      back to the start TCP poses relative to the robot
  wait steps                hold rows (the harness's hold action) for that many native control steps
and the robot's other parts, when it has them, are commands of their own (`robo call OP key=value`):
  drive forward= left= turn=      the mobile base (metres along its own axes, degrees)
  torso x= z= pitch=              Dexmate's torso arm-centre (robot frame) and pitch (degrees)
  lift z=                         a lift column's height (m)
  height z=                       a humanoid's base height (m)
  orientation roll= pitch= yaw=   a humanoid's torso orientation (degrees, robot frame)
  head j1= j2= j3=                a head's joint angles (radians)
World frame: the floor frame at the robot's start pose (x forward, y left, z up, metres), i.e. the harness's odom
frame. The robot's base pose in it is in state()["base"].
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from base import BaseEpisode
from motion import (MAX_CMD_STEPS, MAX_MOVE_AXIS, MAX_MOVE_TO, MAX_ROT_AXIS, _num, q_from_rpy, qconj, qmul, qnorm,
                    rot_err, rpy)

ROBOWILD = Path(os.environ.get("ROBOWILD_CHECKOUT", "/opt/robowild/RoboWild"))
ASSETS = os.environ.get("ROBOWILD_ASSETS", "/opt/robowild/assets-full")
EVAL_ROOT = Path(os.environ.get("ROBOWILD_EVAL_ROOT", "/var/lib/robowild/eval"))
# An optional warm Kit shader cache (read-only), copied into the container's own Kit cache before Kit starts:
# without it every start compiles the RTX shaders again (about 10 minutes).
KIT_CACHE_SEED = Path(os.environ.get("ROBOWILD_KIT_CACHE_SEED", "/opt/robowild/kitcache"))
DRIVE_MAX_M = 1.0           # per call, forward and left each
DRIVE_MAX_TURN = 180.0      # degrees per call
REACH_M, REACH_DEG = 0.01, 5.0   # when no tracking verdict comes back
SETTLE_STEPS = 2            # hold-still control steps after reset (setup), so success can be judged at the start


def rotate(q, v):
    q = qnorm(q)
    return qmul(qmul(q, np.concatenate([[0.0], v])), qconj(q))[1:]


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _short(text):
    """The parts of a harness note that are about the robot, not about its SDK, files or tools."""
    keep = []
    for s in re.split(r"(?<=[.;])\s+", " ".join(str(text).split())):
        if re.search(r"robot_sdk|API\.md|\.json|\.urdf|meshes/|tool|observation|snapshot|proposal", s):
            continue
        keep.append(s)
    return " ".join(keep)


def seed_kit_cache():
    if not KIT_CACHE_SEED.is_dir():
        return
    import importlib.util
    import shutil
    dst = Path(importlib.util.find_spec("isaacsim").origin).parent / "kit" / "cache"   # without importing it
    dst.mkdir(parents=True, exist_ok=True)
    for src in KIT_CACHE_SEED.iterdir():
        if src.is_dir():
            shutil.copytree(src, dst / src.name, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst / src.name)


def open_lane(task):
    """Open the task's scene through the official harness, in this process; returns (pool, start)."""
    seed_kit_cache()
    from robowild_harness.integrations.registry import environment_entry
    from robowild_harness.runtime.batch import _load_callable, _load_manifest
    from robowild_harness.runtime.bootstrap import apply_environment_bootstrap
    from robowild_harness.runtime.eval import create_evaluation

    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    root = EVAL_ROOT / ("%s-%d" % (task["id"] if "id" in task else task["task_id"], int(time.time() * 1000)))
    agent = EVAL_ROOT / "agent.json"
    agent.write_text(json.dumps({"backend": "command", "command": ["/bin/true"]}))
    out = create_evaluation(
        root, environment="robowild", environment_checkout=ROBOWILD, task_selector=task["task_id"], agent_path=agent,
        assignment_options={"robot_type": task["robot_type"], "control_mode": task["control_mode"],
                            "assets_dir": ASSETS, "attempts": 1,
                            "curobo_source": str(ROBOWILD / "robowild-harness/third_party/curobo"),
                            "tools": {"profile": "full_rgb", "include": ["move_robot"]}},
        environment_python=Path(sys.executable), worker_python=Path(sys.executable), execution_mode="independent")
    man = _load_manifest(out / "manifest.json")
    if len(man["jobs"]) != 1:
        raise RuntimeError("task %s selected %d jobs" % (task["task_id"], len(man["jobs"])))
    job = man["jobs"][0]
    asg = dict(job["assignment"])
    if asg.get("task_id") != task["task_id"] or asg.get("robot_type") != task["robot_type"]:
        raise RuntimeError("assignment is %s/%s, not %s/%s" % (asg.get("task_id"), asg.get("robot_type"),
                                                               task["task_id"], task["robot_type"]))
    entry = environment_entry("robowild", man.get("integration"))
    apply_environment_bootstrap(entry.load_bootstrap_for()(asg))
    pool = _load_callable(entry.pool_factory)((asg,), mode="frozen", compatibility_key=str(job["compatibility_key"]))()
    start = pool.bind_lane(0, asg)
    return pool, start


class Episode(BaseEpisode):
    MOTION_OPS = ("move", "move_to", "rotate", "gripper", "home", "wait")

    def __init__(self, task, entry):
        super().__init__(task, entry)
        from robowild_harness.core.errors import PublicRobotError
        from robowild_harness.robot.tools.move_robot import _kinds
        self._PublicRobotError = PublicRobotError
        self.pool, start = open_lane(task)
        self.adapter = self.pool._adapter
        self.controller = self.pool._controller
        if getattr(self.adapter, "start_pose_invalid", False):
            raise RuntimeError("the robot starts inside scene geometry (start_pose_invalid): %s"
                               % json.dumps(getattr(self.adapter, "start_pose_check", None), default=str)[:500])
        self._settle(SETTLE_STEPS)
        self.instruction = " ".join(str(start.get("instruction") or task["instruction"]).split())
        self.instruction_differs = self.instruction != " ".join(str(task.get("instruction", "")).split())
        self.max_steps = int(task["call_limit"])
        ss = start["scene_state"]
        st = ss.get("status") or {}
        self.step_dt = float(st.get("step_dt") or 0.2)
        self.control_freq = round(1.0 / self.step_dt, 3)
        self.cameras = [im["name"] for im in ss["images"]]
        self.image_shape = [int(ss["images"][0]["height"]), int(ss["images"][0]["width"]), 3]
        self.labels = []
        self.low = self.high = np.zeros(0)
        self.action_names = []
        self.robot_type = task["robot_type"]

        desc = self.controller.description
        kinds = _kinds(desc)
        self.arms = tuple(a.name for a in desc.arms)
        self.parts = {k: t for t, k in kinds.items() if k != "arm"}       # kind -> goal target name
        self.PRIMITIVE_OPS = tuple(op for op, kind in (("drive", "base"), ("torso", "torso"), ("lift", "lift"),
                                                       ("height", "height"), ("orientation", "orientation"),
                                                       ("head", "head")) if kind in self.parts)
        self.head_joints = ()
        if "head" in self.parts:
            term = next(t for t in self.controller.setup.action_layout.terms
                        if t.target == "head" and t.semantics == "joint_position")
            self.head_joints = tuple(term.joint_names)
        self.notes = [n for n in (_short(x) for x in getattr(desc, "embodiment_notes", ())) if n]
        # gripper joint endpoints, for the measured opening (0 closed .. 1 open)
        self.grip_ends = {}
        try:
            d = json.load(open(Path(start["public_assets_directory"]) / "description.json"))
            for ee in d.get("end_effectors", []):
                self.grip_ends[ee["name"]] = {j["joint"]: (j["open_position"], j["closed_position"])
                                              for j in (ee.get("gripper_geometry") or {}).get("joints", [])
                                              if j.get("open_position") is not None
                                              and j.get("closed_position") is not None
                                              and j["open_position"] != j["closed_position"]}
        except (OSError, KeyError, ValueError):
            pass
        self.grip_terms = {t.target: t for t in self.controller.setup.action_layout.terms
                           if t.semantics == "gripper_position"}
        # The task-level verifier is never run between commands (the harness evaluates once, at done).
        self.MOTION = {"arms": self.arms, "lin_step": 0.015, "grip": "continuous", "rotate": True}
        self.outcome = None
        self.feedback = None
        self._read()
        self.goal = {}
        for a in self.arms:
            p, q = self.tcp_pose(a)
            self.goal[a] = {"pos": p.copy(), "quat": q.copy(), "grip": self._grip_command(a)}
        # home: the start TCP poses relative to the robot
        self.home_rb = {a: self._arm_rb(a) for a in self.arms}

    def _settle(self, n):
        """Setup, not the agent's: n hold-still control steps after reset, so the task has an observation and its
        success can be judged at the start (the evaluator needs one control step after reset). They are counted
        as the harness's settling steps, outside the agent's steps and task clock, and not in the budget."""
        from robowild_harness.tracing import scope
        ad = self.adapter
        ad._settling = True
        try:
            with scope(step_reason="setup_settling"):
                for _ in range(n):
                    ad.step_action(ad.get_hold_action())
        finally:
            ad._settling = False

    # -- robot state -------------------------------------------------------
    def _invoke(self, name, args):
        try:
            return self.pool.invoke(0, name, args)
        except self._PublicRobotError as e:
            raise ValueError(str(e))

    def _read(self):
        self.rs = self.pool.invoke(0, "get_robot_state", {})
        base = self.rs.get("base")
        if isinstance(base, dict):
            # the TCP poses are in robot_base, which is the base pose reported here (for the G1, the commanded
            # pelvis, heading only; measured_pose is the swaying physical pelvis and is not the arms' frame)
            self.base_p = np.asarray(base["position"], dtype=np.float64)
            self.base_q = qnorm(base["quaternion_wxyz"])
        else:
            self.base_p, self.base_q = np.zeros(3), np.array([1.0, 0, 0, 0])
        return self.rs

    def _arm_rb(self, arm):
        a = self.rs["arms"][arm]
        return np.asarray(a["eef_position"], dtype=np.float64), qnorm(a["eef_quaternion_wxyz"])

    def to_world(self, p, q):
        return self.base_p + rotate(self.base_q, p), qnorm(qmul(self.base_q, q))

    def to_robot(self, p, q):
        qi = qconj(self.base_q)
        return rotate(qi, np.asarray(p, dtype=np.float64) - self.base_p), qnorm(qmul(qi, q))

    def tcp_pose(self, arm):
        return self.to_world(*self._arm_rb(arm))

    def grip_reading(self, arm):
        ends = self.grip_ends.get(arm) or {}
        names = self.rs["arms"][arm].get("gripper_joint_names") or []
        pos = self.rs["arms"][arm].get("gripper_positions") or []
        vals = [float(np.clip((p - ends[n][1]) / (ends[n][0] - ends[n][1]), 0, 1))
                for n, p in zip(names, pos) if n in ends]
        return float(np.mean(vals)) if vals else None

    def _grip_command(self, arm):
        term = self.grip_terms.get(arm)
        if term is None:
            return None
        hold = np.asarray(self.controller.adapter.get_hold_action(), dtype=np.float64)
        c = hold[term.start:term.stop]
        o, k = np.asarray(term.open_encoding, dtype=float), np.asarray(term.closed_encoding, dtype=float)
        closure = float(np.clip(np.mean((c - o) / np.where(k - o == 0, 1, k - o)), 0, 1))
        return round(1.0 - closure, 3)

    def arm_state(self):
        out = {}
        for a in self.arms:
            p, q = self.tcp_pose(a)
            r, pi, y = rpy(q)
            w, x, yq, z = q
            g = self.grip_reading(a)
            out[a] = {"tcp_pos": [round(float(v), 4) for v in p],
                      "tcp_quat_xyzw": [round(float(v), 4) for v in (x, yq, z, w)],
                      "tcp_rpy_deg": [round(math.degrees(v), 1) for v in (r, pi, y)],
                      "gripper_opening": None if g is None else round(g, 3),
                      "gripper_command": self.goal[a]["grip"] if hasattr(self, "goal") else None}
        return out

    def public_readings(self):
        out = {}
        if "base" in self.parts:
            out["base"] = {"pos_xy": [round(float(v), 4) for v in self.base_p[:2]],
                           "yaw_deg": round(math.degrees(_yaw(self.base_q)), 1)}
        torso = self.rs.get("torso")
        if isinstance(torso, dict):
            t = {}
            if "position_xz" in torso:
                t["position_xz"] = [round(float(v), 4) for v in torso["position_xz"]]
            if "pitch_rad" in torso:
                t["pitch_deg"] = round(math.degrees(float(torso["pitch_rad"])), 1)
            if "quaternion_wxyz" in torso:
                t["rpy_deg"] = [round(math.degrees(v), 1) for v in rpy(torso["quaternion_wxyz"])]
            if "position" in torso:
                t["position"] = [round(float(v), 4) for v in torso["position"]]
            out["torso"] = t
        if self.head_joints:
            m = dict(zip(self.rs["joint_names"], self.rs["joint_positions"]))
            out["head_joints_rad"] = [round(float(m[n]), 4) for n in self.head_joints if n in m]
        if self.outcome is not None:
            out["result"] = self.outcome
        return out

    # -- info ---------------------------------------------------------------
    def _frame_text(self):
        if "height" in self.parts:      # legged (G1): odom z = 0 is the standing pelvis height at the start
            return ("the robot's start frame: x forward, y left, z up (m), with z = 0 at the height of the robot's "
                    "pelvis when standing at the start (about 0.75 m above the floor, so the floor is near z = -0.75); "
                    "arm positions are TCP (tool centre point) positions in it")
        return ("the floor frame at the robot's start pose: x forward, y left, z up (m); "
                "arm positions are TCP (tool centre point) positions in it")

    def motion_info(self):
        return {"arms": list(self.arms), "rotate": True, "gripper": "continuous",
                "limits": {"move_axis_m": MAX_MOVE_AXIS, "move_to_m": MAX_MOVE_TO, "rotate_axis_deg": MAX_ROT_AXIS,
                           "wait_steps": MAX_CMD_STEPS},
                "world_frame": self._frame_text(),
                "budget": "every command that moves the robot (move, move_to, rotate, gripper, home, wait and the "
                          "part commands) uses one step; reading state and images is free",
                "motion": "an arm command plans a joint-space path to the goal from the current joints (it keeps "
                          "the robot off its own body but does NOT avoid the table or objects: split motions near "
                          "them) and executes it; the reply's last_command says how close the TCP got"}

    def info(self):
        out = super().info()
        out["robot"] = self.robot_type
        if self.notes:
            out["robot_notes"] = self.notes
        hints = {}
        if "drive" in self.PRIMITIVE_OPS:
            hints["drive"] = ("robo call drive forward=0.3 left=0 turn=0 -- move the mobile base by forward/left metres "
                              "along its own axes (at most %.1f each) and turn it by turn degrees, positive = "
                              "counter-clockwise from above (at most %g); the arms ride along; state()['base'] gives "
                              "its pose in the world frame" % (DRIVE_MAX_M, DRIVE_MAX_TURN))
        if "torso" in self.PRIMITIVE_OPS:
            hints["torso"] = ("robo call torso x=-0.3 z=0.8 pitch=10 -- move the torso's arm centre to (x, z) metres "
                              "in the robot's own frame (x forward, z up; as state()['torso']['position_xz']) and "
                              "pitch it by pitch degrees (positive leans forward); any of them may be left out to keep "
                              "it; lowering or leaning lets the arms reach lower or farther; the arms ride along")
        if "lift" in self.PRIMITIVE_OPS:
            hints["lift"] = ("robo call lift z=0.9 -- set the lift column carrying the arm to height z metres "
                             "(state()['torso']); the arm rides along")
        if "height" in self.PRIMITIVE_OPS:
            hints["height"] = "robo call height z=0.7 -- set the robot's base height to z metres (squat or stand)"
        if "orientation" in self.PRIMITIVE_OPS:
            hints["orientation"] = ("robo call orientation roll=0 pitch=10 yaw=0 -- turn the torso to this "
                                    "orientation (degrees, robot frame)")
        if "head" in self.PRIMITIVE_OPS:
            hints["head"] = ("robo call head j1=0 j2=0.3 j3=0 -- turn the head (and its camera) to these joint angles "
                             "in radians (state()['head_joints_rad'] has the current ones); nothing else moves")
        if hints:
            hints["note"] = "each of these commands uses one step, like an arm command"
            out["parts"] = hints
        return out

    # -- commands -----------------------------------------------------------
    def handle(self, msg):
        if msg.get("op") == "finish":
            self._evaluate()
            self.finished = True
            self.feedback = {"command": "finish"}
            return {"state": self.state()}
        return super().handle(msg)

    def _arm(self, msg, allow_all=False):
        arm = msg.get("arm")
        if arm is None and len(self.arms) == 1:
            return self.arms[0]
        if allow_all and arm in (None, "all", "both"):
            return "all"
        if arm not in self.arms:
            raise ValueError("arm must be one of %s" % ", ".join(self.arms + (("all",) if allow_all else ())))
        return arm

    def motion_op(self, op, msg):
        if self.done:
            return {"error": "episode is over", "kind": "episode_over"}
        if op == "wait":
            n = msg.get("steps", 10)
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_CMD_STEPS:
                raise ValueError("steps must be an integer in 1..%d" % MAX_CMD_STEPS)
            hold = np.asarray(self.controller.adapter.get_hold_action(), dtype=np.float64).tolist()
            res = self._call("step", {"actions": [hold] * n})
            self.feedback = {"command": "wait", "native_steps": int(res.get("executed_steps", 0) or 0)}
            return self._after(res)
        if op == "home":
            arm = self._arm(msg, allow_all=True)
            arms = self.arms if arm == "all" else (arm,)
            for a in arms:
                p, q = self.to_world(*self.home_rb[a])
                self.goal[a]["pos"], self.goal[a]["quat"] = p, q
            return self._move("home", arms)
        arm = self._arm(msg)
        g = self.goal[arm]
        if op == "move":
            d = np.array([_num(msg.get(k, 0), k) for k in ("dx", "dy", "dz")])
            if (np.abs(d) > MAX_MOVE_AXIS + 1e-9).any():
                raise ValueError("move is limited to %.2f m per axis; split it into several moves" % MAX_MOVE_AXIS)
            g["pos"] = g["pos"] + d
            return self._move("move", (arm,))
        if op == "move_to":
            x = np.array([_num(msg.get(k), k) for k in ("x", "y", "z")])
            dist = float(np.linalg.norm(x - self.tcp_pose(arm)[0]))
            if dist > MAX_MOVE_TO + 1e-9:
                raise ValueError("move_to is limited to %.2f m from the gripper's current position (this target is "
                                 "%.3f m away); go through waypoints" % (MAX_MOVE_TO, dist))
            g["pos"] = x
            return self._move("move_to", (arm,))
        if op == "rotate":
            ang = [_num(msg.get(k, 0), k) for k in ("roll", "pitch", "yaw")]
            if any(abs(v) > MAX_ROT_AXIS + 1e-9 for v in ang):
                raise ValueError("rotate is limited to %g degrees per axis" % MAX_ROT_AXIS)
            frame = msg.get("frame", "world")
            if frame not in ("world", "tool"):
                raise ValueError("frame must be 'world' or 'tool'")
            dq = q_from_rpy(*[math.radians(v) for v in ang])
            g["quat"] = qnorm(qmul(dq, g["quat"]) if frame == "world" else qmul(g["quat"], dq))
            return self._move("rotate", (arm,))
        if op == "gripper":
            v = _num(msg.get("value"), "value")
            if not 0 <= v <= 1:
                raise ValueError("value must be in 0..1 (0 closed, 1 fully open)")
            if arm not in self.grip_terms:
                raise ValueError("arm %s has no gripper" % arm)
            res = self._call("move_robot", {"goals": [{"target": arm, "gripper": round(1.0 - v, 4)}]})
            g["grip"] = v
            self.feedback = {"command": "gripper", "arm": arm, "value": v,
                             "native_steps": int(res.get("executed_steps", 0) or 0)}
            out = self._after(res)
            o = self.grip_reading(arm)
            self.feedback["opening"] = None if o is None else round(o, 3)
            return out
        raise ValueError("unknown op %r" % (op,))

    def primitive_op(self, op, msg):
        def num(k, lim=None, default=None):
            v = msg.get(k, default)
            if v is None:
                return None
            v = _num(v, k)
            if lim is not None and abs(v) > lim + 1e-9:
                raise ValueError("%s is limited to %g per call" % (k, lim))
            return v

        if op == "drive":
            f, l = num("forward", DRIVE_MAX_M, 0), num("left", DRIVE_MAX_M, 0)
            t = num("turn", DRIVE_MAX_TURN, 0)
            goal = {"target": self.parts["base"], "position_xy": [f, l], "yaw": math.radians(t)}
        elif op == "torso":
            goal = {"target": self.parts["torso"]}
            x, z, p = num("x"), num("z"), num("pitch", 90)
            if x is None and z is None and p is None:
                raise ValueError("give at least one of x, z (m) and pitch (degrees)")
            if x is not None or z is not None:
                cur = (self.rs.get("torso") or {}).get("position_xz") or [0.0, 0.0]
                goal["position_xz"] = [cur[0] if x is None else x, cur[1] if z is None else z]
            if p is not None:
                goal["pitch_rad"] = math.radians(p)
        elif op in ("lift", "height"):
            z = num("z")
            if z is None:
                raise ValueError("z (m) is required")
            goal = {"target": self.parts[op], "position_z": z}
        elif op == "orientation":
            r, p, y = (num(k, 90, 0) for k in ("roll", "pitch", "yaw"))
            goal = {"target": self.parts["orientation"],
                    "quaternion_wxyz": q_from_rpy(*map(math.radians, (r, p, y))).tolist()}
        elif op == "head":
            m = dict(zip(self.rs["joint_names"], self.rs["joint_positions"]))
            js = []
            for i, n in enumerate(self.head_joints):
                v = num("j%d" % (i + 1))
                js.append(float(m[n]) if v is None else v)
            goal = {"target": "head", "joint_positions": js}
        else:
            raise ValueError("unknown op %r" % (op,))
        res = self._call("move_robot", {"goals": [goal]})
        self.feedback = {"command": op, "moved": bool(res.get("moved")),
                         "native_steps": int(res.get("executed_steps", 0) or 0)}
        if not res.get("moved"):
            f = res.get("failure") or {}
            self.feedback["failure"] = f.get("message") or f.get("category") or str(f)[:300]
        else:
            g = ((res.get("move") or {}).get("goals") or [{}])[0]
            for k in ("tracked", "position_error_m", "yaw_error_rad", "pitch_error_rad", "orientation_error_rad",
                      "joint_error_rad", "used_position_xz"):
                if k in g:
                    v = g[k]
                    self.feedback[k] = round(v, 4) if isinstance(v, float) else v
        if isinstance(res.get("safety_stop"), dict):
            self.feedback["safety_stop"] = res["safety_stop"].get("message")
        out = self._after(res)
        for a in self.arms:      # the arms rode along: hold them where they are now
            p, q = self.tcp_pose(a)
            self.goal[a]["pos"], self.goal[a]["quat"] = p, q
        return out

    def _call(self, name, args):
        """One official world-changing call: one step of the budget, whatever its outcome."""
        self.steps += 1
        try:
            res = self._invoke(name, args)
        except ValueError:
            self._read()
            self._maybe_end()
            raise
        return res if isinstance(res, dict) else {}

    def _move(self, name, arms):
        goals = []
        for a in arms:
            p, q = self.to_robot(self.goal[a]["pos"], self.goal[a]["quat"])
            goals.append({"target": a, "position": [float(v) for v in p], "quaternion_wxyz": [float(v) for v in q]})
        try:
            res = self._call("move_robot", {"goals": goals})
        except ValueError:
            for a in arms:
                self.goal[a]["pos"], self.goal[a]["quat"] = self.tcp_pose(a)
            raise
        fb = {"command": name, "native_steps": int(res.get("executed_steps", 0) or 0), "arms": {}}
        self._read()
        reached = True
        tracked = {g.get("target"): g.get("tracked") for g in ((res.get("move") or {}).get("goals") or [])}
        for a in arms:
            p, q = self.tcp_pose(a)
            pe = float(np.linalg.norm(self.goal[a]["pos"] - p))
            re_ = math.degrees(float(np.linalg.norm(rot_err(self.goal[a]["quat"], q))))
            ok = bool(res.get("moved")) and (tracked.get(a) if tracked.get(a) is not None
                                             else (pe <= REACH_M and re_ <= REACH_DEG))
            reached = reached and ok
            fb["arms"][a] = {"reached": ok, "pos_error_m": round(pe, 4), "rot_error_deg": round(re_, 1),
                             "goal_pos": [round(float(v), 4) for v in self.goal[a]["pos"]]}
            if not ok:   # hold where the gripper actually is, not at a goal it cannot reach
                self.goal[a]["pos"], self.goal[a]["quat"] = p, q
        fb["reached"] = reached
        if not res.get("moved"):
            f = res.get("failure") or {}
            fb["failure"] = f.get("message") or f.get("category") or str(f)[:300]
            fb["note"] = "no motion was found to this goal (out of reach, or a joint limit); nothing moved"
        elif not reached:
            fb["note"] = ("the gripper stopped short of the goal (blocked, out of reach or at a joint limit) and now "
                          "holds where it is; look at the images before going on")
        if isinstance(res.get("safety_stop"), dict):
            fb["safety_stop"] = res["safety_stop"].get("message")
        self.feedback = fb
        self._maybe_end()
        return {"state": self.state()}

    def _after(self, res):
        self._read()
        self._maybe_end()
        return {"state": self.state()}

    # -- the official judgement ----------------------------------------------
    def _maybe_end(self):
        if self.outcome is None and (self.steps >= self.max_steps or self.adapter.public_status().done):
            self._evaluate()

    def _evaluate(self):
        if self.outcome is not None:
            return
        if not self.pool.lane_done(0):
            self.pool.invoke(0, "done", {})
        res = self.pool.finish_lane(0, 1, int(self.adapter.public_status().steps_used), None)
        self.success = bool(res.get("success"))
        self.outcome = {"success": self.success, "reason": res.get("termination_reason")}
        self.finished = True

    def _check_success(self):
        """The task's own success check on the current scene, without ending the episode (authoring checks
        only); after the episode's judgement, that judgement."""
        if self.outcome is not None:
            return self.success
        ev = self.adapter._env.evaluate(env_ids=[self.adapter._env_index])
        s = ev["success"]
        s = s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)
        return bool(np.asarray(s).reshape(-1)[0])

    # -- images ---------------------------------------------------------------
    def render(self, camera, depth=False, seg=False):
        if camera not in self.cameras:
            raise ValueError("camera must be one of %s" % ", ".join(self.cameras))
        f = self.adapter.capture_rgbd_frames((camera,))[0]
        rgb = f.rgb
        rgb = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(rgb[..., :3]), None, None

    def calibration(self, camera):
        raise ValueError("there is no camera calibration")
