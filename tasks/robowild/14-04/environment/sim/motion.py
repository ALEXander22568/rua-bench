"""The robot-use layer: metric, per-arm motion primitives on top of a simulator's native control step.

The agent never sends native actions. It asks for a motion in world units (metres, degrees, gripper opening
0..1); the layer servos the arm there over native control steps, closed loop on the arm's own measured pose,
and reports what actually happened. Every native step counts against the task's official step limit and runs
the official success check, exactly as before.

An adapter that mixes in MotionMixin sets, in its __init__ (after the scene is built):

    MOTION = dict(
        arms=("arm",) or ("left", "right"),
        lin_step=0.015,          # largest TCP translation commanded per native step (m)
        rot_step=0.10,           # largest TCP rotation commanded per native step (rad)
        rotate=True,             # False if the robot's controller cannot turn the gripper
        grip="binary",           # "binary" (open/closed only), "continuous", or None (no gripper on these arms)
        gain=1.0,                # fraction of the remaining error commanded per step (before the step limits)
        hold=1,                  # steps in a row within tolerance before a motion counts as done
        stall=15,                # steps without progress before a motion gives up
        settle=0,                # extra native steps (at most) to let the measured TCP catch up with the servo
                                 # target after a motion (adapters whose servo_pose is a commanded target)
        frames={...},            # optional notes reported by info()
    )

and implements

    tcp_pose(arm)            -> (pos (3,), quat wxyz (4,)), the gripper's measured pose in the world frame
    grip_reading(arm)        -> float 0 (closed) .. 1 (open), the measured opening, or None
    motion_action(cmds)      -> one native action. cmds = {arm: (dp (3,) world m, dr (3,) world axis-angle rad,
                                grip 0..1)} for every arm; dp/dr are what to do in this one step (already
                                limited to lin_step/rot_step); grip is the commanded opening.

Optionally servo_pose(arm) (the pose the servo closes the loop on, default tcp_pose). An adapter whose action is
an absolute target (a mocap weld) keeps servo_pose = tcp_pose and integrates: target += dp each step, with a low
gain, so a sagging or lagging weld still brings the measured pose onto the goal.
"""
from __future__ import annotations

import math

import numpy as np

MAX_MOVE_AXIS = 0.20        # m per axis, robo.move
MAX_MOVE_TO = 0.30          # m, robo.move_to (straight-line distance from where the TCP is)
MAX_ROT_AXIS = 90.0         # degrees per axis, robo.rotate
MAX_CMD_STEPS = 150         # native steps one motion command may use
POS_TOL = 0.006             # m
ROT_TOL = math.radians(3.0)
STALL_STEPS = 15            # no progress for this many steps: stop and report reached=False
GRIP_MIN, GRIP_MAX = 6, 25  # native steps a gripper command takes


# -- quaternions (w, x, y, z) -------------------------------------------------
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qnorm(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    q = q / n if n > 1e-12 else np.array([1.0, 0, 0, 0])
    return q if q[0] >= 0 else -q


def q_from_axis_angle(v):
    v = np.asarray(v, dtype=np.float64)
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return np.concatenate([[math.cos(a / 2)], math.sin(a / 2) * v / a])


def axis_angle(q):
    q = qnorm(q)
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return np.zeros(3)
    return 2 * math.atan2(s, q[0]) * q[1:] / s


def q_from_rpy(roll, pitch, yaw):
    """Fixed world axes: roll about x, then pitch about y, then yaw about z (R = Rz Ry Rx)."""
    return qmul(qmul(q_from_axis_angle([0, 0, yaw]), q_from_axis_angle([0, pitch, 0])),
                q_from_axis_angle([roll, 0, 0]))


def rpy(q):
    w, x, y, z = qnorm(q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def rot_err(q_goal, q_now):
    """World-frame axis-angle that turns q_now into q_goal."""
    return axis_angle(qmul(qnorm(q_goal), qconj(qnorm(q_now))))


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError("%s must be a finite number" % name)
    return float(v)


class MotionMixin:
    """Mixed into BaseEpisode by adapters that support servoed motion."""

    MOTION_OPS = ("move", "move_to", "rotate", "gripper", "home", "wait")

    def motion_init(self):
        m = self.MOTION
        self.arms = tuple(m["arms"])
        self.goal = {}
        for arm in self.arms:
            p, q = self.servo_pose(arm)
            g = self.grip_reading(arm)
            self.goal[arm] = {"pos": np.array(p, dtype=np.float64), "quat": qnorm(q),
                              "grip": None if m.get("grip") is None else (1.0 if g is None else float(np.clip(round(g), 0, 1)))}
        self.home_goal = {a: {"pos": g["pos"].copy(), "quat": g["quat"].copy()} for a, g in self.goal.items()}
        self.feedback = None

    def servo_pose(self, arm):
        return self.tcp_pose(arm)

    def grip_reading(self, arm):
        return None

    @property
    def _rotates(self):
        return bool(self.MOTION.get("rotate", True))

    # -- readings ---------------------------------------------------------
    def arm_state(self):
        out = {}
        for arm in self.arms:
            p, q = self.tcp_pose(arm)
            r, pi, y = rpy(q)
            w, x, yq, z = qnorm(q)
            a = {"tcp_pos": [round(float(v), 4) for v in p],
                 "tcp_quat_xyzw": [round(float(v), 4) for v in (x, yq, z, w)],
                 "tcp_rpy_deg": [round(math.degrees(v), 1) for v in (r, pi, y)]}
            if self.MOTION.get("grip") is not None:
                g = self.grip_reading(arm)
                a["gripper_opening"] = None if g is None else round(float(g), 3)
                a["gripper_command"] = self.goal[arm]["grip"]
            out[arm] = a
        return out

    def motion_info(self):
        m = self.MOTION
        return {"arms": list(self.arms), "rotate": self._rotates, "gripper": m.get("grip"),
                "limits": {"move_axis_m": MAX_MOVE_AXIS, "move_to_m": MAX_MOVE_TO, "rotate_axis_deg": MAX_ROT_AXIS,
                           "steps_per_command": MAX_CMD_STEPS, "wait_steps": MAX_CMD_STEPS}}

    # -- commands ---------------------------------------------------------
    def _arm(self, msg, allow_all=False):
        arm = msg.get("arm")
        if arm is None and len(self.arms) == 1:
            return self.arms[0]
        if allow_all and arm in (None, "all", "both"):
            return "all"
        if arm not in self.arms:
            raise ValueError("arm must be one of %s" % ", ".join(self.arms + (("all",) if allow_all else ())))
        return arm

    def goal_box(self, arm):
        """(low, high) world-frame corners a gripper may be sent to, or None (the bench overrides it when its
        controller has position bounds, so a target outside them is refused instead of clipped)."""
        return None

    def _check_box(self, arm, p):
        box = self.goal_box(arm)
        if box is None:
            return
        lo, hi = (np.asarray(v, dtype=float) for v in box)
        if (p < lo - 1e-9).any() or (p > hi + 1e-9).any():
            raise ValueError("target (%.3f, %.3f, %.3f) is outside the box this gripper can be sent to: x in [%g, %g], "
                             "y in [%g, %g], z in [%g, %g]; nothing moved" % (*p, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))

    def motion_op(self, op, msg):
        if self.done:
            return {"error": "episode is over", "kind": "episode_over"}
        if op == "wait":
            n = msg.get("steps", 10)
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_CMD_STEPS:
                raise ValueError("steps must be an integer in 1..%d" % MAX_CMD_STEPS)
            used = 0
            while used < n and not self.done:
                self._servo_step()
                used += 1
            self.feedback = {"command": "wait", "steps_used": used}
            return {"state": self.state()}
        if op == "home":
            arm = self._arm(msg, allow_all=True)
            arms = self.arms if arm == "all" else (arm,)
            for a in arms:
                self.goal[a]["pos"] = self.home_goal[a]["pos"].copy()
                self.goal[a]["quat"] = self.home_goal[a]["quat"].copy()
            return self._motion("home", arms)
        arm = self._arm(msg)
        g = self.goal[arm]
        if op == "move":
            d = np.array([_num(msg.get(k, 0), k) for k in ("dx", "dy", "dz")])
            if (np.abs(d) > MAX_MOVE_AXIS + 1e-9).any():
                raise ValueError("move is limited to %.2f m per axis; split it into several moves" % MAX_MOVE_AXIS)
            self._check_box(arm, g["pos"] + d)
            g["pos"] = g["pos"] + d
            return self._motion("move", (arm,))
        if op == "move_to":
            x = np.array([_num(msg.get(k), k) for k in ("x", "y", "z")])
            dist = float(np.linalg.norm(x - np.asarray(self.tcp_pose(arm)[0], dtype=float)))
            if dist > MAX_MOVE_TO + 1e-9:
                raise ValueError("move_to is limited to %.2f m from the gripper's current position (this target is "
                                 "%.3f m away); go through waypoints" % (MAX_MOVE_TO, dist))
            self._check_box(arm, x)
            g["pos"] = x
            return self._motion("move_to", (arm,))
        if op == "rotate":
            if not self._rotates:
                raise ValueError("this robot's controller keeps the gripper's orientation fixed; it cannot rotate")
            ang = [_num(msg.get(k, 0), k) for k in ("roll", "pitch", "yaw")]
            if any(abs(v) > MAX_ROT_AXIS + 1e-9 for v in ang):
                raise ValueError("rotate is limited to %g degrees per axis" % MAX_ROT_AXIS)
            frame = msg.get("frame", "world")
            if frame not in ("world", "tool"):
                raise ValueError("frame must be 'world' or 'tool'")
            dq = q_from_rpy(*[math.radians(v) for v in ang])
            g["quat"] = qnorm(qmul(dq, g["quat"]) if frame == "world" else qmul(g["quat"], dq))
            return self._motion("rotate", (arm,))
        if op == "gripper":
            if self.MOTION.get("grip") is None:
                raise ValueError("these arms have no gripper")
            v = _num(msg.get("value"), "value")
            if not 0 <= v <= 1:
                raise ValueError("value must be in 0..1 (0 closed, 1 fully open)")
            if self.MOTION["grip"] == "binary":
                v = 1.0 if v >= 0.5 else 0.0
            g["grip"] = v
            used, last, stable = 0, None, 0
            while used < GRIP_MAX and not self.done:
                self._servo_step()
                used += 1
                o = self.grip_reading(arm)
                if used >= GRIP_MIN and o is not None and last is not None and abs(o - last) < 2e-3:
                    stable += 1
                    if stable >= 3:
                        break
                else:
                    stable = 0
                last = o
            o = self.grip_reading(arm)
            self.feedback = {"command": "gripper", "arm": arm, "value": v, "steps_used": used,
                             "opening": None if o is None else round(float(o), 3)}
            return {"state": self.state()}
        raise ValueError("unknown op %r" % (op,))

    def _errors(self, arm, pose=None):
        p, q = pose if pose is not None else self.servo_pose(arm)
        g = self.goal[arm]
        dr = rot_err(g["quat"], q) if self._rotates else np.zeros(3)
        return g["pos"] - np.asarray(p, dtype=np.float64), dr

    def _servo_step(self):
        m = self.MOTION
        lin, rot, k = float(m["lin_step"]), float(m["rot_step"]), float(m.get("gain", 1.0))
        cmds = {}
        for a in self.arms:
            dp, dr = self._errors(a)
            dp, dr = dp * k, dr * k
            n = np.linalg.norm(dp)
            if n > lin:
                dp = dp * (lin / n)
            r = np.linalg.norm(dr)
            if r > rot:
                dr = dr * (rot / r)
            cmds[a] = (dp, dr, self.goal[a]["grip"])
        self.native_step(self.motion_action(cmds))

    def _err(self, arms, pose_fn):
        pe, re = self._parts(arms, pose_fn)
        return max(pe / POS_TOL, re / ROT_TOL)

    def _parts(self, arms, pose_fn):
        """Worst position error (m) and worst rotation error (rad) over the arms."""
        pe = re = 0.0
        for a in arms:
            dp, dr = self._errors(a, pose_fn(a))
            pe, re = max(pe, float(np.linalg.norm(dp))), max(re, float(np.linalg.norm(dr)))
        return pe, re

    def _motion(self, name, arms):
        # Stop when within tolerance for `hold` steps in a row, or when blocked: over the last `stall` steps no
        # moving arm's gripper went 2 mm or turned 1 degree (a rotation may push the gripper off its position for a
        # while, so the error itself is not a measure of progress).
        m = self.MOTION
        hold, stall = int(m.get("hold", 1)), int(m.get("stall", STALL_STEPS))
        used, inside, hist = 0, 0, []
        while used < MAX_CMD_STEPS and not self.done:
            self._servo_step()
            used += 1
            pe, re = self._parts(arms, self.servo_pose)
            inside = inside + 1 if (pe <= POS_TOL and re <= ROT_TOL) else 0
            if inside >= hold:
                break
            hist.append({a: self.tcp_pose(a) for a in arms})
            if len(hist) > stall:
                old = hist.pop(0)
                moved = max(max(float(np.linalg.norm(np.asarray(hist[-1][a][0]) - np.asarray(old[a][0]))) / 0.002,
                                float(np.linalg.norm(rot_err(qnorm(hist[-1][a][1]), qnorm(old[a][1])))) / math.radians(1))
                            for a in arms)
                if moved < 1.0:
                    break
        # let the measured gripper catch up with a commanded target (adapters with settle > 0)
        settle, last = int(self.MOTION.get("settle", 0)), None
        for _ in range(settle):
            if self.done or used >= MAX_CMD_STEPS:
                break
            now = np.concatenate([np.asarray(self.tcp_pose(a)[0], dtype=np.float64) for a in arms])
            if last is not None and np.abs(now - last).max() < 5e-4 and self._err(arms, self.tcp_pose) <= 1.5:
                break
            last = now
            self._servo_step()
            used += 1
        fb = {"command": name, "steps_used": used, "arms": {}}
        reached = True
        for a in arms:
            dp, dr = self._errors(a, self.tcp_pose(a))
            ok = bool(np.linalg.norm(dp) <= POS_TOL * 1.5 and np.linalg.norm(dr) <= ROT_TOL * 1.5)
            reached = reached and ok
            fb["arms"][a] = {"reached": ok, "pos_error_m": round(float(np.linalg.norm(dp)), 4),
                             "rot_error_deg": round(math.degrees(float(np.linalg.norm(dr))), 1),
                             "goal_pos": [round(float(v), 4) for v in self.goal[a]["pos"]]}
            if not ok:   # hold where the gripper actually is, not at a goal it cannot reach
                p, q = self.tcp_pose(a)
                self.goal[a]["pos"] = np.array(p, dtype=np.float64)
                if self._rotates:
                    self.goal[a]["quat"] = qnorm(q)
        fb["reached"] = reached
        if not reached and not self.done:
            fb["note"] = ("the gripper stopped short of the goal (blocked, out of reach or at a joint limit) and now "
                          "holds where it is; look at the images before going on")
        self.feedback = fb
        return {"state": self.state()}
