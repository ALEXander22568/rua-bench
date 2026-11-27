"""robo: the robot of this task, as a Python object.

    from robo import robo
    print(robo.info())                    # instruction, arms, cameras, step limit, motion limits
    robo.show()                           # save every camera's current image; prints the PNG paths
    robo.move(dz=-0.05)                   # single-arm robots: arm may be left out
    robo.move(dx=0.03, arm="left")        # two-arm robots: name the arm
    robo.gripper(0)                       # 0 closed .. 1 fully open
    s = robo.state()                      # arms' gripper poses, step count, success, last command's feedback

The simulator runs in a separate container and keeps all state, so every Python process (or `robo` command)
talks to the same episode. Motion commands block until the motion is finished and return the new state; check
state["last_command"] to see whether the arm got where you asked. Images, state and thinking take no simulated
time. RGB images only: no depth, no object mask, no camera calibration, no object poses.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np

__all__ = ["Robot", "EpisodeOver", "robo"]

ADDRESSES = ("http://127.0.0.1:18765", "http://sim:18765")
OBS = os.environ.get("ROBO_OBS", "/app/obs")


class EpisodeOver(RuntimeError):
    """Raised when a motion command is sent after the episode has ended."""


class Robot:
    """The robot of this task's episode. Units: metres, degrees, gripper opening 0 (closed) .. 1 (open).

    Positions and rotations are in the world frame (z up) unless a method says otherwise. Motion commands
    run closed loop in the simulator and stop when the gripper reaches the goal, is blocked, or the step
    limit is hit; they never raise for a blocked motion, so read state()["last_command"]["reached"].
    """

    def __init__(self, url: str | None = None, timeout: float = 600.0):
        self.timeout = timeout
        self._url = url
        self._info = None

    # -- transport -------------------------------------------------------
    @property
    def url(self) -> str:
        if self._url is None:
            self._url = os.environ.get("ROBOSIM") or self._find()
        return self._url

    @staticmethod
    def _find(wait: float = 120.0) -> str:
        deadline = time.time() + wait
        while True:
            for a in ADDRESSES:
                try:
                    with urllib.request.urlopen(a + "/health", timeout=3) as r:
                        if r.status == 200:
                            return a
                except (OSError, urllib.error.URLError):
                    pass
            if time.time() > deadline:
                raise ConnectionError("the simulator is not reachable at %s" % " or ".join(ADDRESSES))
            time.sleep(1.0)

    def call(self, op: str, **args) -> dict:
        """Send one raw command to the simulator (every method below is a call). Raises ValueError for a
        refused command and EpisodeOver after the end."""
        msg = {"op": op}
        msg.update({k: v for k, v in args.items() if v is not None})
        req = urllib.request.Request(self.url + "/call", data=json.dumps(msg).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                reply = json.loads(r.read())
        except urllib.error.HTTPError as e:
            reply = json.loads(e.read() or b"{}")
            reply.setdefault("error", "HTTP %d" % e.code)
        if "error" in reply:
            if reply.get("kind") == "episode_over":
                raise EpisodeOver(reply["error"])
            raise ValueError(reply["error"])
        return reply

    def _act(self, op, **args) -> dict:
        return self.call(op, **args)["state"]

    # -- readings --------------------------------------------------------
    def info(self) -> dict:
        """Instruction, arms, cameras, image size, step limit, motion limits and (for some robots) the
        motion primitives. Does not change."""
        if self._info is None:
            self._info = self.call("info")
        return dict(self._info)

    @property
    def arms(self) -> tuple:
        return tuple(self.info().get("arms", ()))

    @property
    def cameras(self) -> tuple:
        return tuple(self.info()["cameras"])

    def state(self) -> dict:
        """step, steps_left, arms ({arm: tcp_pos, tcp_quat_xyzw, tcp_rpy_deg, gripper_opening,
        gripper_command}), success, done and last_command (feedback of the last motion command)."""
        return self.call("state")["state"]

    def image(self, camera: str | None = None) -> np.ndarray:
        """Current RGB image, uint8 (H, W, 3), row 0 at the top. Does not advance the simulation."""
        camera = camera or self.cameras[0]
        reply = self.call("image", camera=camera)
        return np.frombuffer(base64.b64decode(reply["data"]), dtype=np.uint8).reshape(reply["shape"]).copy()

    def show(self, *cameras: str, zoom: int | None = None) -> list:
        """Save the current image of each camera (default: all) as PNG under /app/obs, with an enlarged
        copy for viewing, print the paths and return them. Open the files to look at them."""
        from PIL import Image
        os.makedirs(OBS, exist_ok=True)
        step = self.state()["step"]
        k = len([f for f in os.listdir(OBS) if f.endswith(".png") and "_x" not in f])
        paths = []
        for cam in cameras or self.cameras:
            rgb = self.image(cam)
            stem = os.path.join(OBS, "%04d_step%04d_%s" % (k, step, cam))
            Image.fromarray(rgb).save(stem + ".png")
            z = zoom or max(1, 512 // max(rgb.shape[:2]))
            if z > 1:
                Image.fromarray(np.repeat(np.repeat(rgb, z, 0), z, 1)).save(stem + "_x%d.png" % z)
                paths.append(stem + "_x%d.png" % z)
            else:
                paths.append(stem + ".png")
            k += 1
        for p in paths:
            print(p)
        return paths

    # -- motion ----------------------------------------------------------
    def move(self, dx: float = 0, dy: float = 0, dz: float = 0, *, arm: str | None = None) -> dict:
        """Translate the gripper by (dx, dy, dz) metres in the world frame, keeping its orientation.
        At most 0.20 m per axis per call."""
        return self._act("move", arm=arm, dx=float(dx), dy=float(dy), dz=float(dz))

    def move_to(self, x: float, y: float, z: float, *, arm: str | None = None) -> dict:
        """Move the gripper to world position (x, y, z), keeping its orientation. At most 0.30 m from where
        it is; go through waypoints for longer paths."""
        return self._act("move_to", arm=arm, x=float(x), y=float(y), z=float(z))

    def rotate(self, roll: float = 0, pitch: float = 0, yaw: float = 0, *, frame: str = "world",
               arm: str | None = None) -> dict:
        """Turn the gripper in place by roll/pitch/yaw degrees about the world axes x, y, z (frame='world')
        or about the gripper's own axes (frame='tool'). At most 90 degrees per axis per call."""
        return self._act("rotate", arm=arm, roll=float(roll), pitch=float(pitch), yaw=float(yaw), frame=frame)

    def gripper(self, value: float, *, arm: str | None = None) -> dict:
        """Set the gripper opening: 0 closed (grasp), 1 fully open. The command is held through later
        motions until changed."""
        return self._act("gripper", arm=arm, value=float(value))

    def open_gripper(self, *, arm: str | None = None) -> dict:
        return self.gripper(1.0, arm=arm)

    def close_gripper(self, *, arm: str | None = None) -> dict:
        return self.gripper(0.0, arm=arm)

    def home(self, arm: str = "all") -> dict:
        """Move an arm (or all arms) back to its starting pose; the gripper command is kept."""
        return self._act("home", arm=arm)

    def wait(self, steps: int = 10) -> dict:
        """Hold every arm still for some control steps (e.g. to let things settle)."""
        return self._act("wait", steps=int(steps))

    def finish(self) -> dict:
        """End the episode now. Not needed: the episode ends by itself on success. Afterwards no motion is
        possible."""
        return self._act("finish")

    # -- whole-motion primitives (robots that have them; see info()["primitives"]) --------------------------
    def pick_place(self, pick, place, yaw: float = 0.0) -> dict:
        """Suction pick at world point pick (x, y, z), carry, and place at place (x, y, z) after turning the
        object by yaw degrees about z. One call is one whole motion."""
        return self._act("pick_place", pick=[float(v) for v in pick], place=[float(v) for v in place],
                         yaw=float(yaw))

    def push(self, start, end) -> dict:
        """Push with the tool along the table from world (x, y) start to world (x, y) end."""
        return self._act("push", start=[float(v) for v in start], end=[float(v) for v in end])

    @property
    def success(self) -> bool:
        return bool(self.state()["success"])

    @property
    def done(self) -> bool:
        return bool(self.state()["done"])


robo = Robot()
