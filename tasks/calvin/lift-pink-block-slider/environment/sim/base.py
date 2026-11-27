"""The simulator-independent part of an episode: action checks, the step loop, the API ops.

A simulator adapter (episode.py) subclasses BaseEpisode and sets, in its __init__:

    instruction, max_steps, control_freq, low, high (np arrays), action_names (list of str),
    cameras (list of public camera names), image_shape ([H, W, 3]), labels (list of mask labels; internal only,
    for the authoring checks: the agent's API never returns them)

and implements

    _act(a)               one control step with action a (already checked and clipped)
    _check_success()      the official success check, called after every step
    readings()            the robot's own readings (dict of lists/floats), never object poses
    render(camera, depth, seg) -> (rgb uint8 HxWx3, depth float32 HxW metres or None, mask uint8 HxW or None),
                          row 0 at the top. Depth and mask are for the authoring checks only: the API op `image`
                          returns RGB alone.
    calibration(camera)   -> (K 3x3, cam_to_world 4x4), OpenCV axes (x right, y down, z forward); for the
                          authoring checks only: the API has no calibration op and never returns it

Optionally _check_failure() (an official early end, e.g. the robot fell) and hold_action() (the action that keeps
the robot still, when that is not all zeros).

The agent's API is the robot-use one: an adapter either mixes in motion.MotionMixin (servoed, metric, per-arm
move / move_to / rotate / gripper / home / wait) or, when its simulator only takes whole motion primitives
(Ravens, VIMA), sets PRIMITIVE_OPS and implements primitive_op(op, msg). Native actions (`step`) are refused
unless the sidecar runs with ROBOSIM_DEV=1 (authoring checks only; the task never sets it).
"""
from __future__ import annotations

import base64
import os

import numpy as np

MAX_REPEAT = 100
DEV = os.environ.get("ROBOSIM_DEV") == "1"
CALIBRATION_OPS = ("camera", "calibration", "intrinsics", "camera_pose", "extrinsics")


class BaseEpisode:
    def __init__(self, task, entry):
        self.task = task
        self.entry = entry
        self.steps = 0
        self.success = False
        self.failed = False
        self.finished = False

    # -- to override -------------------------------------------------------
    def _check_failure(self):
        return False

    # -- generic -----------------------------------------------------------
    @property
    def done(self):
        return self.success or self.failed or self.finished or self.steps >= self.max_steps

    def state(self):
        s = {"step": self.steps, "steps_left": max(0, int(self.max_steps) - self.steps)}
        if hasattr(self, "arm_state"):
            s["arms"] = self.arm_state()
        s.update(self.public_readings())
        s.update(success=bool(self.success), done=bool(self.done))
        if getattr(self, "feedback", None) is not None:
            s["last_command"] = self.feedback
        return s

    def public_readings(self):
        """Extra readings shown next to the arms (task progress and the like); the adapter may narrow
        readings() here."""
        return {}

    def hold_action(self):
        """The action that keeps the robot where it is, when that is not all zeros (e.g. absolute pose
        targets); None means the all-zero action holds."""
        return None

    def step(self, action, repeat):
        if isinstance(repeat, bool) or not isinstance(repeat, int) or not 1 <= repeat <= MAX_REPEAT:
            raise ValueError("repeat must be an integer in 1..%d" % MAX_REPEAT)
        n = len(self.low)
        try:
            a = np.asarray(action, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("action must be %d numbers" % n)
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError("action must be %d finite numbers" % n)
        if (a < self.low - 1e-6).any() or (a > self.high + 1e-6).any():
            raise ValueError("action outside bounds %s..%s" % (self.low.tolist(), self.high.tolist()))
        for _ in range(repeat):
            if self.done:
                break
            self.native_step(a)

    def native_step(self, a):
        """One native control step with action a (clipped to the bounds), then the official checks."""
        a = np.clip(np.asarray(a, dtype=np.float64), self.low, self.high)
        self._act(a.copy())
        self.steps += 1
        self.success = self.success or bool(self._check_success())
        self.failed = self.failed or (not self.success and bool(self._check_failure()))

    PRIMITIVE_OPS = ()

    def info(self):
        out = {"instruction": self.instruction, "max_steps": int(self.max_steps),
               "control_freq": self.control_freq, "cameras": list(self.cameras),
               "image_shape": list(self.image_shape)}
        if hasattr(self, "motion_info"):
            out.update(self.motion_info())
        if self.PRIMITIVE_OPS:
            out["primitives"] = list(self.PRIMITIVE_OPS)
        if DEV:
            out.update(action_names=list(self.action_names), action_low=self.low.tolist(),
                       action_high=self.high.tolist())
        return out

    def advancing(self, op):
        return op in getattr(self, "MOTION_OPS", ()) or op in self.PRIMITIVE_OPS or op in ("step", "finish")

    def handle(self, msg):
        op = msg.get("op")
        if op == "info":
            return self.info()
        if op == "state":
            return {"state": self.state()}
        if op in CALIBRATION_OPS:
            raise ValueError("there is no camera calibration: the cameras give RGB images only")
        if op == "image" and msg.get("camera") not in self.cameras:
            raise ValueError("camera must be one of %s" % ", ".join(self.cameras))
        if op == "image":
            if msg.get("depth") or msg.get("seg"):
                raise ValueError("images are RGB only: there is no depth or mask")
            if any(k in msg for k in ("K", "intrinsics", "pose", "calibration", "cam_to_world")):
                raise ValueError("there is no camera calibration: the cameras give RGB images only")
            img = self.render(msg.get("camera"), depth=False, seg=False)[0]
            img = np.ascontiguousarray(img, dtype=np.uint8)
            return {"shape": list(img.shape), "data": base64.b64encode(img.tobytes()).decode()}
        if op == "finish":
            if not self.done:
                self.finished = True
            self.feedback = {"command": "finish"}
            return {"state": self.state()}
        if op in getattr(self, "MOTION_OPS", ()):
            return self.motion_op(op, msg)
        if op in self.PRIMITIVE_OPS:
            if self.done:
                return {"error": "episode is over", "kind": "episode_over"}
            return self.primitive_op(op, msg)
        if op == "step" and DEV:
            if self.done:
                return {"error": "episode is over", "kind": "episode_over"}
            self.step(msg.get("action"), msg.get("repeat", 1))
            return {"state": self.state()}
        if op == "step":
            raise ValueError("there are no raw actions in this task: use the motion commands (see robo --help)")
        raise ValueError("unknown op %r" % (op,))


def label_index(names, seed, fixed):
    """Mask indices for scene objects: the `fixed` labels first (0 is the background), then one index per
    object name in an order shuffled per episode. Returns (labels list, {name: index})."""
    names = sorted(set(names))
    order = np.random.RandomState(int(seed) + 7919).permutation(len(names))
    index = {names[k]: len(fixed) + i for i, k in enumerate(order)}
    labels = list(fixed) + [None] * len(names)
    return labels, index
