"""LIBERO-Pro 2.0 adapter: one LIBERO task on the official LIBERO-Pro 2.0 simulator, stepped live, with the official
success check.

The scene, reset, settling steps, controller (OSC_POSE, relative) and success check come from the official
LIBERO-Pro 2.0 environment adapter (libero_remote.environment.libero.LiberoEnvironmentAdapter), as in the official
evaluation service, always with the unperturbed case BASE.

task.json keys used here:
  suite, task_id         LIBERO suite and task index (libero_spatial / libero_object / libero_goal / libero_10 from the
                         LIBERO-Pro 2.0 task manifest; libero_90 from upstream LIBERO, BDDL given in bddl)
  bddl                   optional explicit BDDL path (libero_90)
  instruction, max_steps, control_freq, image_size
  cameras                {public name: LIBERO camera name}
pool entry: {"init_state": int, "seed": int}: the official init state the episode starts from, and the seed.

Robot-use layer (motion.MotionMixin): the servo closes the loop on the Panda grip site (the point the OSC controller
drives) and sends OSC_POSE delta actions in the world frame. One action unit is 5 cm or 0.5 rad of target offset;
the gripper is binary (LIBERO: -1 opens, +1 closes).
"""
from __future__ import annotations

import numpy as np

from base import BaseEpisode
from motion import MotionMixin

LIBERO_CAMERAS = ("agentview", "robot0_eye_in_hand")


def _quat_wxyz(mat):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    m = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    t = np.trace(m)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(max(1.0 + m[i, i] - m[j, j] - m[k, k], 1e-12))
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.asarray(q)
    return q / np.linalg.norm(q)


class Episode(MotionMixin, BaseEpisode):
    def __init__(self, task, entry):
        super().__init__(task, entry)
        import libero_remote.environment.libero as official

        suite = str(task["suite"])
        if suite == "libero_90":
            # Not in the LIBERO-Pro 2.0 manifest: the same adapter, with the upstream LIBERO BDDL given explicitly.
            official.SUPPORTED_SUITES = set(official.SUPPORTED_SUITES) | {"libero_90"}
        self.size = int(task["image_size"])
        spec = dict(suite=suite, task_id=int(task["task_id"]), init_state_id=int(entry.get("init_state", 0)),
                    seed=int(entry.get("seed", 0)), variant="base", max_steps=int(task["max_steps"]),
                    camera_names=list(LIBERO_CAMERAS), camera_height=self.size, camera_width=self.size,
                    control_mode="relative")
        if task.get("bddl"):
            spec["_bddl_path"] = task["bddl"]
        self.adapter = official.LiberoEnvironmentAdapter()
        first = self.adapter.create(spec)
        self.raw = self.adapter._env          # LIBERO OffScreenRenderEnv
        self.rs = self.raw.env                # robosuite environment
        # The official adapter renders both cameras on every step; images are rendered here only when asked.
        for key, observable in self.rs._observables.items():
            if key.endswith("_image"):
                observable.set_enabled(False)
                observable.set_active(False)
        plan = first["environment_reproducibility"]["perturbation_plan"].get("case_id")
        if plan != "BASE":
            raise RuntimeError("expected the unperturbed case BASE, got %s" % plan)

        self.instruction = task["instruction"]
        if str(first["language_instruction"]).strip() != self.instruction.strip():
            raise RuntimeError("task.json instruction %r differs from the simulator's %r"
                               % (self.instruction, first["language_instruction"]))
        self.max_steps = int(task["max_steps"])
        schema = first["action_schema"]
        self.control_freq = int(schema["control_freq"])
        self.low = np.asarray(schema["low"], dtype=np.float64)
        self.high = np.asarray(schema["high"], dtype=np.float64)
        self.action_names = ["dx", "dy", "dz", "rx", "ry", "rz", "grip"]
        self.cameras = list(task["cameras"])
        self.cam_names = dict(task["cameras"])
        self.image_shape = [self.size, self.size, 3]
        self.labels = []
        o = first["observation"]
        self.obs = {"robot0_eef_pos": o["robot0_eef_pos"], "robot0_gripper_qpos": o["robot0_gripper_qpos"]}

        robot = self.rs.robots[0]
        ctrl = robot.controller
        self.pos_scale = float(np.asarray(ctrl.output_max)[0])       # 0.05 m per action unit
        self.rot_scale = float(np.asarray(ctrl.output_max)[3])       # 0.5 rad per action unit
        self.site = robot.eef_site_id
        self.gq = list(robot._ref_gripper_joint_pos_indexes)
        self.MOTION = dict(arms=["arm"], lin_step=0.05, rot_step=0.3, rotate=True, grip="binary", settle=0)
        self.motion_init()

    # -- robot-use hooks -------------------------------------------------------
    def tcp_pose(self, arm):
        d = self.rs.sim.data
        return np.array(d.site_xpos[self.site], dtype=np.float64), _quat_wxyz(d.site_xmat[self.site])

    def grip_reading(self, arm):
        q = self.rs.sim.data.qpos[self.gq]
        return float(np.clip((q[0] - q[1]) / 0.08, 0.0, 1.0))      # Panda fingers: 0 .. 0.04 m each

    def motion_action(self, cmds):
        dp, dr, grip = cmds["arm"]
        a = np.zeros(7)
        a[0:3] = np.asarray(dp) / self.pos_scale
        a[3:6] = np.asarray(dr) / self.rot_scale
        a[6] = -1.0 if grip >= 0.5 else 1.0                        # LIBERO: -1 open, +1 close
        return a

    def hold_action(self):
        a = np.zeros(7)
        a[6] = -1.0 if self.goal["arm"]["grip"] >= 0.5 else 1.0
        return a

    def _act(self, a):
        # Same as LiberoEnvironmentAdapter.step, without the camera images.
        self.obs, _, _, _ = self.raw.step(np.asarray(a, dtype=np.float32))

    def _check_success(self):
        return bool(self.raw.check_success())

    def readings(self):
        return {"eef_pos": np.asarray(self.obs["robot0_eef_pos"], dtype=float).tolist(),
                "gripper_qpos": np.asarray(self.obs["robot0_gripper_qpos"], dtype=float).tolist()}

    def render(self, camera, depth=False, seg=False):
        if camera not in self.cam_names:
            raise ValueError("camera must be one of %s" % ", ".join(self.cameras))
        rgb = self.rs.sim.render(camera_name=self.cam_names[camera], width=self.size, height=self.size)
        return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[::-1]), None, None   # row 0 at the top

    def calibration(self, camera):
        raise ValueError("there is no camera calibration")
