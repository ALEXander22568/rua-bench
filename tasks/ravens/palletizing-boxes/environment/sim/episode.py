"""Ravens adapter (rua): one Ravens task (PyBullet, UR5 arm with a suction cup, or a spatula for sweeping-piles),
stepped one primitive at a time with Ravens' own primitive and reward; success is the task's total reward above
0.99. It covers every one of Ravens' 15 tasks (the spatula's `push` for sweeping-piles, roll and pitch of the
place pose for block-insertion-sixdof) and gives a short `primitive_help` in info().

task.json keys used here:
  env                    Ravens task name, e.g. "towers-of-hanoi" (ravens.tasks.names)
  instruction, max_steps, image_size ([H, W]), action_names
  cameras                {public name: "front" | "left" | "right" | "top"}: the first three are Ravens' own agent
                         cameras (RealSenseD415.CONFIG, in that order); "top" is a perspective camera looking
                         straight down on the workspace, added here
  rigid_label, fixed_label   mask labels for the task's movable objects and its fixed objects
pool entry: {"seed": int}: np.random.seed(seed), env.seed(seed), env.set_task(task), env.reset(), as Ravens'
test.py does; the task's own reset samples the scene.

Robot-use layer: Ravens' arm only takes whole pick-and-place motions, so the agent's one motion command is
`pick_place(pick, place, yaw)` (PRIMITIVE_OPS), in world metres and degrees, which is one Ravens action and one
step of the task's own limit. Points outside Ravens' position bounds are refused, not clipped. The reply tells
what the robot itself measured during the motion: whether the suction cup held something after the pick, and
where the cup was when it touched down and when it let go (the suction's own activate/release/check_grasp calls
are observed, not changed). No object pose is returned.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pybullet as p
import ravens
from ravens import tasks
from ravens.environments.environment import Environment
from ravens.tasks import cameras as rcams
from ravens.tasks.grippers import Spatula

from base import BaseEpisode, label_index

FIXED = ["background", "table", "robot"]
TOP = {"image_size": (480, 640), "intrinsics": (450.0, 0, 320.0, 0, 450.0, 240.0, 0, 0, 1),
       "position": (0.5, 0.0, 1.0), "rotation": p.getQuaternionFromEuler((0, np.pi, -np.pi / 2)),
       "zrange": (0.01, 10.0), "noise": False}


HZ = 480                 # as Ravens' own demos.py and test.py
MIN_PUSH = 0.001         # Ravens' push divides by the push length


class StepClockEnvironment(Environment):
    """Ravens' Environment with one change: movej's 5 s limit counts physics steps (simulated time) instead of
    wall-clock seconds, so the outcome of a motion does not depend on how busy the machine is. The loop body
    is Ravens' own."""

    def movej(self, targj, speed=0.01, timeout=5):
        for _ in range(int(timeout * HZ)):
            currj = np.array([p.getJointState(self.ur5, i)[0] for i in self.joints])
            diffj = targj - currj
            if all(np.abs(diffj) < 1e-2):
                return False
            norm = np.linalg.norm(diffj)
            v = diffj / norm if norm > 0 else 0
            stepj = currj + v * speed
            p.setJointMotorControlArray(bodyIndex=self.ur5, jointIndices=self.joints, controlMode=p.POSITION_CONTROL,
                                        targetPositions=stepj, positionGains=np.ones(len(self.joints)))
            p.stepSimulation()
        return True


def yaw_quat(yaw):
    return p.getQuaternionFromEuler((0.0, 0.0, float(yaw)))


def _point(v, name, lo, hi):
    """A world point [x, y] or [x, y, z] within the bounds (z defaults to 0); refused, not clipped."""
    if not isinstance(v, (list, tuple)) or len(v) not in (2, 3):
        raise ValueError("%s must be [x, y] or [x, y, z] in metres" % name)
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError("%s must be finite numbers" % name)
        out.append(float(x))
    if len(out) == 2:
        out.append(0.0)
    for k, ax in enumerate("xyz"):
        if not lo[k] - 1e-9 <= out[k] <= hi[k] + 1e-9:
            raise ValueError("%s %s = %.3f is outside [%g, %g]; nothing moved" % (name, ax, out[k], lo[k], hi[k]))
    return out


class _Watched:
    """The task's own primitive, called unchanged; records its timeout flag (an arm motion did not finish in
    5 s). Other attributes (such as `height`) are passed through."""

    def __init__(self, prim, rec):
        self._prim, self._rec = prim, rec

    def __call__(self, *a, **k):
        r = self._prim(*a, **k)
        self._rec["timeout"] = bool(r[0] if isinstance(r, tuple) else r)
        return r

    def __getattr__(self, name):
        return getattr(self._prim, name)


class Episode(BaseEpisode):
    PRIMITIVE_OPS = ("pick_place",)
    NOT_HERE = ("move", "move_to", "rotate", "gripper", "home", "wait", "push", "pick_place")

    def __init__(self, task, entry):
        super().__init__(task, entry)
        seed = int(entry["seed"])
        assets = os.path.join(os.path.dirname(ravens.__file__), "environments", "assets")
        self.env = StepClockEnvironment(assets, disp=False, shared_memory=False, hz=HZ)
        self.rt = tasks.names[task["env"]]()
        self.rt.mode = "test"
        np.random.seed(seed)
        self.env.seed(seed)
        self.env.set_task(self.rt)
        self.env.reset()
        self._succ = self._reward_full()
        self._fail = False

        self.instruction = task["instruction"]
        self.max_steps = int(task["max_steps"])
        if self.max_steps != int(self.rt.max_steps):
            raise RuntimeError("max_steps %d differs from the task's own %d" % (self.max_steps, self.rt.max_steps))
        self.control_freq = None
        b = self.env.position_bounds
        lo, hi = np.asarray(b.low, dtype=np.float64), np.asarray(b.high, dtype=np.float64)
        self.low = np.concatenate([lo, lo, [-np.pi]])
        self.high = np.concatenate([hi, hi, [np.pi]])
        self.action_names = list(task["action_names"])
        if len(self.action_names) != len(self.low):
            raise RuntimeError("task.json lists %d action names, the adapter takes %d" % (len(self.action_names), len(self.low)))
        h, w = task["image_size"]
        self.image_shape = [int(h), int(w), 3]
        agent = dict(zip(("front", "left", "right"), rcams.RealSenseD415.CONFIG))
        agent["top"] = TOP
        self.cfg = {pub: agent[src] for pub, src in task["cameras"].items()}
        for c in self.cfg.values():
            if tuple(c["image_size"]) != (h, w):
                raise RuntimeError("camera image size differs from task.json")
        self.cameras = list(task["cameras"])

        # mask labels: plane and workspace = table, the arm and the suction cup = robot, then one index per object
        ids = self.env.obj_ids
        objs = [("rigid", i) for i in ids["rigid"]] + [("fixed", i) for i in ids["fixed"]]
        self.labels, index = label_index([i for _, i in objs], seed, FIXED)
        self.owner = {}
        for kind, i in objs:
            self.labels[index[i]] = task.get(kind + "_label", "object" if kind == "rigid" else "fixture")
            self.owner[i] = index[i]
        plane_ws = {0, 1}  # loaded first by Environment.reset (plane, then workspace)
        for b_ in range(p.getNumBodies()):
            uid = p.getBodyUniqueId(b_)
            if uid not in self.owner:
                self.owner[uid] = 1 if uid in plane_ws else 2

        # robot-use layer
        self.spatula = self.rt.ee is Spatula
        self.PRIMITIVE_OPS = ("push",) if self.spatula else ("pick_place",)
        self.place_rp = bool(task.get("place_roll_pitch")) or bool(getattr(self.rt, "sixdof", False))
        self.arms = ("arm",)
        self.pos_lo, self.pos_hi = lo.tolist(), hi.tolist()
        self.feedback = None
        self._rec = {}
        self._watch_suction()

    # -- robot-use layer: the pick-and-place primitive -------------------------
    def _tip(self):
        return [round(float(x), 4) for x in p.getLinkState(self.env.ur5, self.env.ee_tip)[0]]

    def _watch_suction(self):
        """Record what the suction cup itself reports during a primitive, and the primitive's timeout flag (the
        calls are passed through unchanged)."""
        ee, rec = self.env.ee, self._rec
        if self.spatula:
            self.rt.primitive = _Watched(self.rt.primitive, rec)
            return
        act, rel, chk = ee.activate, ee.release, ee.check_grasp

        def activate(*a, **k):
            rec.setdefault("contact", self._tip())
            return act(*a, **k)

        def release(*a, **k):
            if rec.get("held"):
                rec.setdefault("release", self._tip())
            return rel(*a, **k)

        def check_grasp(*a, **k):
            r = chk(*a, **k)
            rec.setdefault("held", bool(r))
            return r

        ee.activate, ee.release, ee.check_grasp = activate, release, check_grasp
        self.rt.primitive = _Watched(self.rt.primitive, rec)

    def arm_state(self):
        return {"arm": {"tcp_pos": self._tip()}}

    def info(self):
        out = super().info()
        out["arms"] = ["arm"]
        out["workspace"] = {"x": [self.pos_lo[0], self.pos_hi[0]], "y": [self.pos_lo[1], self.pos_hi[1]],
                            "z": [self.pos_lo[2], self.pos_hi[2]]}
        out["end_effector"] = "spatula" if self.spatula else "suction cup"
        if self.spatula:
            out["primitive_help"] = (
                "push(start, end): the spatula goes down to 5 mm above the table 2 cm behind start (table points [x, y] in metres), moves "
                "straight towards end, stops 5 cm short of it and lifts; whatever is in its way is pushed along. "
                "One call is one action. If an arm motion does not finish in time, Ravens ends the episode as failed. CLI: robo push --start X Y --end X Y")
        else:
            out["yaw_deg"] = [-180.0, 180.0]
            out["primitive_help"] = (
                "pick_place(pick, place, yaw): the suction cup (pointing down) descends from 0.32 m above pick "
                "until it touches something, sucks, lifts; if it holds an object it moves above place, turned by yaw "
                "degrees about z, descends until the object touches something and lets go. Points are world "
                "[x, y, z] in metres (z only sets where the descent starts; 0 = from 0.32 m above the table). One "
                "call is one action. If an arm motion does not finish in time, Ravens ends the episode as failed. CLI: robo pick_place --pick X Y Z --place X Y Z --yaw D")
            if self.place_rp:
                out["roll_pitch_deg"] = [-90.0, 90.0]
                out["primitive_help"] += (
                    ". Here the place pose can also be tilted: in Python, robo.call('pick_place', pick=[x, y, z], "
                    "place=[x, y, z], yaw=D, roll=D, pitch=D) (degrees, about the world x and y axes, applied as "
                    "roll, pitch, yaw); the descent then runs along the tilted pose's own axis")
        return out

    def handle(self, msg):
        op = msg.get("op")
        if op in self.NOT_HERE and op not in self.PRIMITIVE_OPS:
            only = ("whole pushes with its spatula, robo.push(start, end)" if self.spatula else
                    "whole pick-and-place motions with its suction cup, robo.pick_place(pick, place, yaw)")
            raise ValueError("this robot has no %s: the Ravens arm here only does %s (see robo.info())" % (op, only))
        return super().handle(msg)

    def primitive_op(self, op, msg):
        if op == "push":
            s = _point(msg.get("start"), "start", self.pos_lo, self.pos_hi)
            e = _point(msg.get("end"), "end", self.pos_lo, self.pos_hi)
            if math.hypot(e[0] - s[0], e[1] - s[1]) < MIN_PUSH:
                raise ValueError("push start and end must be at least %g m apart" % MIN_PUSH)
            self._rec.clear()
            before = self.steps
            self.native_step(np.array(s + e + [0.0]))
            timed_out = bool(self._rec.get("timeout"))
            self.feedback = {"command": "push", "start": s[:2], "end": e[:2], "steps_used": self.steps - before,
                             "reached": not timed_out, "timed_out": timed_out, "tcp_pos": self._tip()}
            return {"state": self.state()}
        pick = _point(msg.get("pick"), "pick", self.pos_lo, self.pos_hi)
        place = _point(msg.get("place"), "place", self.pos_lo, self.pos_hi)
        yaw = msg.get("yaw", 0.0)
        if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw) or abs(yaw) > 180 + 1e-9:
            raise ValueError("yaw must be a number of degrees in [-180, 180]")
        rp = []
        for k in ("roll", "pitch"):
            v = msg.get(k, 0.0)
            if v and not self.place_rp:
                raise ValueError("%s is not taken in this task: the place pose only turns about z (yaw)" % k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 90 + 1e-9:
                raise ValueError("%s must be a number of degrees in [-90, 90]" % k)
            rp.append(math.radians(float(v)))
        self.rp = rp
        self._rec.clear()
        before = self.steps
        self.native_step(np.array(pick + place + [math.radians(float(yaw))]))
        rec = dict(self._rec)
        timed_out = bool(rec.get("timeout"))
        self.feedback = {"command": "pick_place", "pick": pick, "place": place, "yaw_deg": float(yaw),
                         "steps_used": self.steps - before, "reached": not timed_out, "timed_out": timed_out,
                         "roll_deg": math.degrees(rp[0]), "pitch_deg": math.degrees(rp[1]),
                         "touched_at": rec.get("contact"), "held": rec.get("held"),
                         "released_at": rec.get("release"), "tcp_pos": self._tip()}
        return {"state": self.state()}

    # for the authoring checks (common/dev/checks.py)
    def random_primitive(self, rng):
        lo, hi = np.array(self.pos_lo), np.array(self.pos_hi)
        a, b = rng.uniform(lo[:2], hi[:2]), rng.uniform(lo[:2], hi[:2])
        if self.spatula:
            return {"op": "push", "start": a.tolist(), "end": b.tolist()}
        return {"op": "pick_place", "pick": [a[0], a[1], 0.0], "place": [b[0], b[1], 0.0],
                "yaw": float(rng.uniform(-90, 90))}

    def motion_check_cmds(self):
        if self.spatula:
            return [{"op": "push", "start": [0.4, -0.2], "end": [0.6, 0.2]},
                    {"op": "push", "start": [0.6, 0.2], "end": [0.4, -0.2]}]
        return [{"op": "pick_place", "pick": [0.3, -0.45, 0.0], "place": [0.7, 0.45, 0.0], "yaw": 0.0},
                {"op": "pick_place", "pick": [0.7, 0.45, 0.0], "place": [0.3, -0.45, 0.0], "yaw": 45.0}]

    def _act(self, a):
        if self.spatula:
            act = {"pose0": ((float(a[0]), float(a[1]), float(a[2])), (0.0, 0.0, 0.0, 1.0)),
                   "pose1": ((float(a[3]), float(a[4]), float(a[5])), (0.0, 0.0, 0.0, 1.0))}
        else:
            roll, pitch = getattr(self, "rp", (0.0, 0.0)) if self.place_rp else (0.0, 0.0)
            rot = p.getQuaternionFromEuler((float(roll), float(pitch), float(a[6])))
            act = {"pose0": ((float(a[0]), float(a[1]), float(a[2])), (0.0, 0.0, 0.0, 1.0)),
                   "pose1": ((float(a[3]), float(a[4]), float(a[5])), rot)}
        _, _, done, _ = self.env.step(act)
        self._succ = self._reward_full()
        # Ravens ends the episode (done) on success, when an arm motion times out, or by a task's own rule
        # (palletizing-boxes empties its goals once every box has been handed out); any end without the full
        # reward is a failure
        self._fail = bool(done) and not self._succ

    def _reward_full(self):
        # success = the task's total reward above 0.99, the rule Ravens' demos.py accepts a demonstration by;
        # task.done() alone is not used, since a task can end without its goal being met
        return float(self.rt._rewards) > 0.99

    def _check_success(self):
        return self._succ

    def _check_failure(self):
        return self._fail

    def readings(self):
        ee = p.getLinkState(self.env.ur5, self.env.ee_tip)[0]
        q = [float(p.getJointState(self.env.ur5, j)[0]) for j in self.env.joints]
        return {"suction_tip_pos": [float(x) for x in ee], "joint_pos": q}

    def render(self, camera, depth=False, seg=False):
        c = self.cfg[camera]
        h, w = c["image_size"]
        viewm, projm = self._matrices(c)
        _, _, color, zbuf, segm = p.getCameraImage(width=w, height=h, viewMatrix=viewm, projectionMatrix=projm,
                                                   shadow=1, flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                                                   renderer=p.ER_TINY_RENDERER)
        rgb = np.array(color, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        z = None
        if depth:
            zn, zf = c["zrange"]
            zb = np.array(zbuf, dtype=np.float64).reshape(h, w)
            z = (2.0 * zn * zf / (zf + zn - (2.0 * zb - 1.0) * (zf - zn))).astype(np.float32)
        m = None
        if seg:
            s = np.array(segm, dtype=np.int64).reshape(h, w)
            m = np.zeros((h, w), dtype=np.uint8)
            obj = np.where(s >= 0, s & ((1 << 24) - 1), -1)
            for uid, lab in self.owner.items():
                m[obj == uid] = lab
        return rgb, z, m

    @staticmethod
    def _matrices(c):
        # the same view and projection as Ravens' Environment.render_camera
        rotm = np.float32(p.getMatrixFromQuaternion(c["rotation"])).reshape(3, 3)
        lookdir = (rotm @ np.float32([0, 0, 1])).reshape(-1)
        updir = (rotm @ np.float32([0, -1, 0])).reshape(-1)
        lookat = np.asarray(c["position"]) + lookdir
        f = c["intrinsics"][0]
        fovh = 180 * np.arctan((c["image_size"][0] / 2) / f) * 2 / np.pi
        viewm = p.computeViewMatrix(c["position"], lookat, updir)
        projm = p.computeProjectionMatrixFOV(fovh, c["image_size"][1] / c["image_size"][0], *c["zrange"])
        return viewm, projm

    def calibration(self, camera):
        c = self.cfg[camera]
        fx, _, cx, _, fy, cy = c["intrinsics"][:6]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        T = np.eye(4)
        T[:3, :3] = np.asarray(p.getMatrixFromQuaternion(c["rotation"]), dtype=float).reshape(3, 3)
        T[:3, 3] = c["position"]
        return K, T
