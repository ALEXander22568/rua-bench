"""VIMA-Bench adapter (rua): one VIMA-Bench task (PyBullet, UR5 arm with a suction cup or a spatula), stepped one VIMA
action primitive at a time (one pick-and-place, or one push); success and failure are the task's own
check_success. The task's keyword arguments can come
from VIMA's own test partition (`partition`), and the multimodal prompt is kept as VIMA renders it: every image
placeholder in it becomes a static extra camera `prompt_<name>` and the instruction names that camera.

task.json keys used here:
  env                    VIMA-Bench task name, e.g. "pick_in_order_then_restore" (vima_bench.ALL_TASKS)
  partition              optional: a test partition of VIMA's own PARTITION_TO_SPECS (e.g.
                         "placement_generalization"); the task's keyword arguments are that partition's entry
  task_kwargs            keyword arguments for the task's constructor, when there is no `partition`
  instruction, max_steps, image_size ([H, W]), action_names
  cameras                {public name: "front" | "top"}: perspective cameras added here (VIMA's own agent cameras
                         are near-orthographic views from 1 km away at 128 x 256)
  hide_arm               VIMAEnvBase's hide_arm_rgb (default false here). VIMA's own agent views hide the arm by
                         setting its alpha to 0, which PyBullet's TinyRenderer ignores (it draws the arm black), so
                         the arm is drawn as it is; hiding it for a render by moving it away and back, or by
                         saveState/restoreState, changes the physics afterwards by up to ~1 mm, while a plain render
                         changes nothing
pool entry: {"seed": int}: np.random.seed(seed), env.seed(seed), env.reset(), as VIMA-Bench's own scripts do; the
task's own reset samples the scene and renders the prompt. The prompt of that seed is the episode's instruction:
its text as VIMA writes it, with each image placeholder {name} written as [image prompt_name]. The picture itself
is the camera `prompt_name`: VIMA's own prompt image (rendered by the task, 128 x 256 per view), its top view above
its front view, each enlarged 2x (nearest neighbour), so 512 x 512. It does not change during the episode.

Robot-use layer: VIMA's arm only takes whole motions, so the agent's one motion command is the end effector's own
primitive (PRIMITIVE_OPS): `pick_place(pick, place, yaw)` for the suction cup, `push(start, end)` for the
spatula, in world metres and degrees, each one VIMA action and one step of the task's own limit. Points outside
VIMA's position bounds are refused, not clipped. The reply tells what the robot itself measured during the
motion: for a pick, whether the cup held something and where it was when it touched down and let go (the
suction's own activate/release/check_grasp calls are observed, not changed), and whether an arm motion timed
out. No object pose is returned.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pybullet as p
from vima_bench.env.base import VIMAEnvBase
from vima_bench.tasks.components.end_effectors import Spatula

from base import BaseEpisode, label_index

FIXED = ["background", "table", "robot"]
HZ = 240                 # VIMAEnvBase's default
# Ravens' RealSenseD415 front camera (VIMA-Bench grew out of Ravens) and a camera 1 m above the workspace centre
# looking straight down, both 640 x 480
_FRONT_ROT = p.getQuaternionFromEuler((np.pi / 4, np.pi, -np.pi / 2))
CAMS = {
    "front": {"image_size": (480, 640), "intrinsics": (450.0, 0, 320.0, 0, 450.0, 240.0, 0, 0, 1),
              "position": (1.0, 0.0, 0.75), "rotation": _FRONT_ROT, "zrange": (0.01, 10.0)},
    "top": {"image_size": (480, 640), "intrinsics": (450.0, 0, 320.0, 0, 450.0, 240.0, 0, 0, 1),
            "position": (0.5, 0.0, 1.0), "rotation": p.getQuaternionFromEuler((0, np.pi, -np.pi / 2)),
            "zrange": (0.01, 10.0)},
}
PROMPT_SCALE = 2         # prompt pictures are enlarged this many times (nearest neighbour)
MIN_PUSH = 0.001         # a push shorter than this has no direction (VIMA's Push divides by its length)


class StepClockEnv(VIMAEnvBase):
    """VIMAEnvBase with one change: movej's 5 s limit counts physics steps (simulated time, 5 s at 240 Hz = 1,200
    iterations) instead of wall-clock seconds, so the outcome of a motion does not depend on how busy the machine
    is. The loop body is VIMA's own, including its two step_counter increments per iteration (one here, one in
    step_simulation), which set how often the sweep tasks' constraint check runs."""

    def movej(self, targj, speed=0.01, timeout=5):
        c = self.client_id
        for _ in range(int(timeout * HZ)):
            currj = np.array([p.getJointState(self.ur5, i, physicsClientId=c)[0] for i in self.joints])
            diffj = targj - currj
            if all(np.abs(diffj) < 1e-2):
                return False
            norm = np.linalg.norm(diffj)
            v = diffj / norm if norm > 0 else 0
            stepj = currj + v * speed
            p.setJointMotorControlArray(bodyIndex=self.ur5, jointIndices=self.joints, controlMode=p.POSITION_CONTROL,
                                        targetPositions=stepj, positionGains=np.ones(len(self.joints)),
                                        physicsClientId=c)
            self.step_counter += 1
            self.step_simulation()
        return True


def yaw_quat(yaw):
    return np.float32(p.getQuaternionFromEuler((0.0, 0.0, float(yaw))))


MOTION_WORDS = ("move", "move_to", "rotate", "gripper", "home", "wait", "pick_place", "push")


def _point(v, name, lo, hi):
    """A table point [x, y] (a third number, a height, is accepted and not used: VIMA's primitives find heights
    by contact) within the bounds; refused, not clipped."""
    if not isinstance(v, (list, tuple)) or len(v) not in (2, 3):
        raise ValueError("%s must be [x, y] in metres" % name)
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError("%s must be finite numbers" % name)
        out.append(float(x))
    out = out[:2]
    for k, ax in enumerate("xy"):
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
    def __init__(self, task, entry):
        super().__init__(task, entry)
        # VIMA makes some PyBullet calls without a client id (the suction's contact query among them), which go to
        # client 0, so only one env may be connected at a time: a build that fails disconnects its env
        try:
            self._build(task, entry)
        except Exception:
            if getattr(self, "env", None) is not None:
                self.env.close()
            raise

    def _build(self, task, entry):
        seed = int(entry["seed"])
        np.random.seed(seed)
        if task.get("partition"):
            from vima_bench.tasks import PARTITION_TO_SPECS
            kwargs = PARTITION_TO_SPECS["test"][task["partition"]].get(task["env"]) or {}
        else:
            kwargs = task.get("task_kwargs") or {}
        self.task_kwargs = dict(kwargs)
        self.env = StepClockEnv(modalities=["rgb"], task=task["env"], task_kwargs=dict(kwargs),
                                hz=HZ, hide_arm_rgb=bool(task.get("hide_arm", False)))
        self.env.seed(seed)
        self.env.reset()
        self.vt = self.env.task
        self.c = self.env.client_id
        self.spatula = isinstance(self.env.ee, Spatula)
        # VIMA's reset ends with one step() without an action whose check result it drops; read it again here.
        # Only a start that already counts as success is refused. A start "failure" is not: VIMA never ends an
        # episode before the first action, and some tasks' failure rule is about the last action (follow_order fails
        # when an action reaches no goal, which reads true before any action), so it is judged after each action.
        r = self.vt.check_success()
        self.start_success, self.start_failure = bool(r.success), bool(r.failure)
        if self.start_success:
            raise RuntimeError("seed %d starts with the check already true" % seed)
        self._succ = self._fail = False
        self.timed_out = False

        self.prompt_views = {}
        for name, asset in (self.env.prompt_assets or {}).items():
            views = [np.transpose(np.asarray(asset["rgb"][v], dtype=np.uint8), (1, 2, 0))
                     for v in ("top", "front") if v in asset["rgb"]]
            img = np.concatenate(views, axis=0)
            img = np.repeat(np.repeat(img, PROMPT_SCALE, axis=0), PROMPT_SCALE, axis=1)
            self.prompt_views["prompt_" + name] = np.ascontiguousarray(img)
        text = self.env.prompt
        for name in self.env.prompt_assets or {}:
            text = text.replace("{" + name + "}", "[image prompt_%s]" % name)
        if re.search(r"\{[A-Za-z_0-9]+\}", text):
            raise RuntimeError("prompt has a placeholder without an image: %r" % text)
        self.prompt_text = self.env.prompt
        if self.prompt_views:
            text += ("\n\nEach [image prompt_NAME] in this instruction is a picture, not words: it is camera "
                     "prompt_NAME (top view above, front view below). Those pictures are fixed; the other cameras "
                     "show the scene now.")
        self.instruction = text
        self.max_steps = int(task["max_steps"])
        if self.max_steps != int(self.vt.oracle_max_steps):
            raise RuntimeError("max_steps %d differs from the task's own %d" % (self.max_steps, self.vt.oracle_max_steps))
        self.control_freq = None
        b = self.env.position_bounds
        lo, hi = np.asarray(b.low, dtype=np.float64), np.asarray(b.high, dtype=np.float64)
        if self.spatula:
            self.low, self.high = np.concatenate([lo, lo]), np.concatenate([hi, hi])
        else:
            self.low = np.concatenate([lo, lo, [-np.pi]])
            self.high = np.concatenate([hi, hi, [np.pi]])
        self.action_names = list(task["action_names"])
        if len(self.action_names) != len(self.low):
            raise RuntimeError("task.json lists %d action names, the adapter takes %d" % (len(self.action_names), len(self.low)))
        h, w = task["image_size"]
        self.image_shape = [int(h), int(w), 3]
        self.cfg = {pub: CAMS[src] for pub, src in task["cameras"].items()}
        for cc in self.cfg.values():
            if tuple(cc["image_size"]) != (h, w):
                raise RuntimeError("camera image size differs from task.json")
        self.cameras = list(task["cameras"]) + list(self.prompt_views)

        # mask labels: plane and workspace = table, the arm and its end effector = robot, then one index per task
        # object, labelled with its VIMA object name (the shape; the colour is left to the image)
        ids = self.env.obj_ids
        objs = list(ids["rigid"]) + list(ids["fixed"])
        info = self.env.obj_id_reverse_mapping
        self.labels, index = label_index(objs, seed, FIXED)
        self.owner = {}
        for i in objs:
            self.labels[index[i]] = info[i]["obj_name"]
            self.owner[i] = index[i]
        plane_ws = {0, 1}  # loaded first by VIMAEnvBase.reset (plane, then workspace)
        for b_ in range(p.getNumBodies(physicsClientId=self.c)):
            uid = p.getBodyUniqueId(b_, physicsClientId=self.c)
            if uid not in self.owner:
                self.owner[uid] = 1 if uid in plane_ws else 2

        # robot-use layer
        self.PRIMITIVE_OPS = ("push",) if self.spatula else ("pick_place",)
        self.arms = ("arm",)
        self.pos_lo, self.pos_hi = lo.tolist(), hi.tolist()
        self.feedback = None
        self._rec = {}
        self._watch()

    # -- robot-use layer: the end effector's primitive --------------------------
    def _tip(self):
        return [round(float(x), 4) for x in p.getLinkState(self.env.ur5, self.env.ee_tip, physicsClientId=self.c)[0]]

    def _watch(self):
        """Record what the suction cup itself reports during a primitive, and the primitive's timeout flag (the
        calls are passed through unchanged)."""
        rec = self._rec
        if not self.spatula:
            ee = self.env.ee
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
        self.vt.primitive = _Watched(self.vt.primitive, rec)

    def arm_state(self):
        return {"arm": {"tcp_pos": self._tip()}}

    def info(self):
        out = super().info()
        out["arms"] = ["arm"]
        out["end_effector"] = "spatula" if self.spatula else "suction cup"
        out["workspace"] = {"x": [self.pos_lo[0], self.pos_hi[0]], "y": [self.pos_lo[1], self.pos_hi[1]]}
        if self.prompt_views:
            out["prompt_images"] = {k: list(v.shape) for k, v in self.prompt_views.items()}
        if self.spatula:
            out["primitive_help"] = (
                "push(start, end): the spatula moves above start, lowers to 5 mm above the table, slides straight "
                "to end and lifts; whatever is in its way is pushed along. Table points [x, y] in metres. One call "
                "is one action. If an arm motion does not finish in time, VIMA ends the episode as failed. CLI: robo push --start X Y --end X Y")
        else:
            out["yaw_deg"] = [-180.0, 180.0]
            out["primitive_help"] = (
                "pick_place(pick, place, yaw): the suction cup (pointing down) descends at pick until it touches "
                "something, sucks, lifts; if it holds an object it moves above place, turned by yaw degrees about "
                "z, descends until the object touches something and lets go. Table points [x, y] in metres. One "
                "call is one action. If an arm motion does not finish in time, VIMA ends the episode as failed. CLI: robo pick_place --pick X Y 0 --place X Y 0 --yaw D (the third number is not used)")
        return out

    def handle(self, msg):
        op = msg.get("op")
        if op in MOTION_WORDS and op not in self.PRIMITIVE_OPS:
            raise ValueError("this robot has no %s: its only motion command is %s (see robo.info())" % (
                op, "robo.push(start, end)" if self.spatula else "robo.pick_place(pick, place, yaw)"))
        return super().handle(msg)

    def primitive_op(self, op, msg):
        if op == "push":
            s = _point(msg.get("start"), "start", self.pos_lo, self.pos_hi)
            e = _point(msg.get("end"), "end", self.pos_lo, self.pos_hi)
            if math.hypot(e[0] - s[0], e[1] - s[1]) < MIN_PUSH:
                raise ValueError("push start and end must be at least %g m apart" % MIN_PUSH)
            a, fb = s + e, {"command": "push", "start": s, "end": e}
        else:
            pick = _point(msg.get("pick"), "pick", self.pos_lo, self.pos_hi)
            place = _point(msg.get("place"), "place", self.pos_lo, self.pos_hi)
            yaw = msg.get("yaw", 0.0)
            if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw) or abs(yaw) > 180 + 1e-9:
                raise ValueError("yaw must be a number of degrees in [-180, 180]")
            a = pick + place + [math.radians(float(yaw))]
            fb = {"command": "pick_place", "pick": pick, "place": place, "yaw_deg": float(yaw)}
        self._rec.clear()
        before = self.steps
        self.native_step(np.array(a))
        rec = dict(self._rec)
        timed_out = bool(rec.get("timeout"))
        fb.update(steps_used=self.steps - before, reached=not timed_out, timed_out=timed_out)
        if op == "pick_place":
            fb.update(touched_at=rec.get("contact"), held=rec.get("held"), released_at=rec.get("release"))
        fb["tcp_pos"] = self._tip()
        self.feedback = fb
        return {"state": self.state()}

    # for the authoring checks (common/dev/checks.py)
    def random_primitive(self, rng):
        lo, hi = np.array(self.pos_lo), np.array(self.pos_hi)
        a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
        if self.spatula:
            return {"op": "push", "start": a.tolist(), "end": b.tolist()}
        return {"op": "pick_place", "pick": a.tolist(), "place": b.tolist(), "yaw": float(rng.uniform(-90, 90))}

    def motion_check_cmds(self):
        if self.spatula:
            return [{"op": "push", "start": [0.3, -0.45], "end": [0.3, -0.3]},
                    {"op": "push", "start": [0.3, 0.45], "end": [0.3, 0.3]}]
        return [{"op": "pick_place", "pick": [0.3, -0.45], "place": [0.7, 0.45], "yaw": 0.0},
                {"op": "pick_place", "pick": [0.7, 0.45], "place": [0.3, -0.45], "yaw": 45.0}]

    def _act(self, a):
        a = [float(x) for x in a]
        if self.spatula:
            if np.hypot(a[2] - a[0], a[3] - a[1]) < MIN_PUSH:
                raise ValueError("push start and end must be at least %g m apart" % MIN_PUSH)
            act = {"pose0_position": np.float32(a[0:2]), "pose0_rotation": np.float32([0, 0, 0, 1]),
                   "pose1_position": np.float32(a[2:4]), "pose1_rotation": np.float32([0, 0, 0, 1])}
        else:
            act = {"pose0_position": np.float32(a[0:2]), "pose0_rotation": np.float32([0, 0, 0, 1]),
                   "pose1_position": np.float32(a[2:4]), "pose1_rotation": yaw_quat(a[4])}
        _, _, done, info = self.env.step(act)
        self._succ = bool(info["success"])
        # VIMA ends the episode (done) on success, on the task's own failure rule, or when an arm motion times
        # out; any end without success is a failure
        self.timed_out = bool(done) and not info["success"] and not info["failure"]
        self._fail = bool(done) and not self._succ

    def _check_success(self):
        return self._succ

    def _check_failure(self):
        return self._fail

    def readings(self):
        ee = p.getLinkState(self.env.ur5, self.env.ee_tip, physicsClientId=self.c)[0]
        q = [float(p.getJointState(self.env.ur5, j, physicsClientId=self.c)[0]) for j in self.env.joints]
        return {"tool_tip_pos": [float(x) for x in ee], "joint_pos": q}

    def render(self, camera, depth=False, seg=False):
        if camera in self.prompt_views:
            return self.prompt_views[camera].copy(), None, None
        cc = self.cfg[camera]
        h, w = cc["image_size"]
        viewm, projm = self._matrices(cc)
        _, _, color, zbuf, segm = p.getCameraImage(width=w, height=h, viewMatrix=viewm, projectionMatrix=projm,
                                                   shadow=1, flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                                                   renderer=p.ER_TINY_RENDERER, physicsClientId=self.c)
        rgb = np.array(color, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        z = None
        if depth:
            zn, zf = cc["zrange"]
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

    def _matrices(self, cc):
        # the same view and projection as VIMAEnvBase.render_camera (and Ravens')
        rotm = np.float32(p.getMatrixFromQuaternion(cc["rotation"])).reshape(3, 3)
        lookdir = (rotm @ np.float32([0, 0, 1])).reshape(-1)
        updir = (rotm @ np.float32([0, -1, 0])).reshape(-1)
        lookat = np.asarray(cc["position"]) + lookdir
        f = cc["intrinsics"][0]
        fovh = 180 * np.arctan((cc["image_size"][0] / 2) / f) * 2 / np.pi
        viewm = p.computeViewMatrix(cc["position"], lookat, updir, physicsClientId=self.c)
        projm = p.computeProjectionMatrixFOV(fovh, cc["image_size"][1] / cc["image_size"][0], *cc["zrange"],
                                             physicsClientId=self.c)
        return viewm, projm

    def calibration(self, camera):
        cc = self.cfg[camera]
        fx, _, cx, _, fy, cy = cc["intrinsics"][:6]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        T = np.eye(4)
        T[:3, :3] = np.asarray(p.getMatrixFromQuaternion(cc["rotation"]), dtype=float).reshape(3, 3)
        T[:3, 3] = cc["position"]
        return K, T
