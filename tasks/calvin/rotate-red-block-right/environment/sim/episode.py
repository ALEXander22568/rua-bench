"""CALVIN adapter for rua: one of CALVIN's 34 subtasks per episode, on CALVIN's PyBullet play table (environment D,
Franka Panda with the longer fingers), stepped at CALVIN's 30 Hz control rate with CALVIN's relative end-effector
actions. Success is CALVIN's own task oracle for that subtask (`Tasks.get_task_info_for_set(start_info, info,
{subtask})`, new_playtable_tasks.yaml), checked after every control step against the info taken at the start, with
CALVIN's 360 control steps (EP_LEN) for the subtask, as evaluate_policy.py does for each subtask of a chain.

task.json keys used here:
  instruction, subtask, max_steps (360), control_freq, image_size ([H, W]), cameras, action_names
  cameras                {public name: "static" | "gripper"}: CALVIN's two RGB-D cameras, with their own poses and
                         fields of view, rendered with TinyRenderer at image_size
pool entry: {"eval_index", "initial_state", "eval_sequence", "position", "robot_obs", "scene_obs", "setup"}: the start
state, from one of CALVIN's 1000 evaluation sequences (multistep_sequences.get_sequences), as
get_env_state_for_initial_condition makes it (robot_obs 15, scene_obs 24); the sidecar resets the env with
env.reset(robot_obs, scene_obs), as evaluate_policy.py does. For the subtasks no official start state allows
first (a block held, in the drawer or stacked), `setup` lists what the subtasks before it in that sequence leave
behind, done here before the episode starts and checked: {"op": "grasp", "block"} (a scripted grasp and lift),
{"op": "in_drawer", "block"} (the block dropped into the open drawer), {"op": "stack", "top", "bottom"}.

Robot-use layer (motion.MotionMixin): CALVIN's relative action adds to the controller's kept target pose (target
position += 2 cm x [dx, dy, dz], target roll-pitch-yaw += 0.05 rad x [droll, dpitch, dyaw]; robot.py
relative_to_absolute with use_target_pose=True), which CALVIN's IK and joint position control then follow. So the
servo closes the loop on that kept target (servo_pose), moving it at most LIN_STEP / ROT_STEP per control step
toward the goal, and then lets the measured tool-centre point catch up (settle); the reply compares the measured
TCP with the goal. A world axis-angle turn is turned into the roll-pitch-yaw increment that takes the kept target
there. The gripper is binary, as CALVIN's evaluation wrapper makes it (> 0 opens). CALVIN's controller has no
workspace bounds (the target is not clipped), so there is no goal box.
"""
from __future__ import annotations

import numpy as np
import pybullet as p
import hydra
from omegaconf import OmegaConf

from base import BaseEpisode, label_index
from motion import MotionMixin

ENV_ROOT = "/opt/src/calvin_env"
CALVIN = "/opt/src/calvin/calvin_models/conf"
CONF = ENV_ROOT + "/conf"
FIXED = ["background", "floor", "robot", "table"]
BLOCKS = {"block_red": "block", "block_blue": "block", "block_pink": "block"}
# links of the table (calvin_table_D.urdf) that get their own mask label; the rest of the table is "table"
PARTS = {"slide_link": "sliding door", "drawer_link": "drawer", "button_link": "button", "switch_link": "switch",
         "light_link": "light bulb", "led_link": "led", "plank_link": "shelf"}
LIN_STEP = 0.02      # m the kept target moves per control step (CALVIN's 2 cm action unit)
ROT_STEP = 0.05      # rad per control step (CALVIN's 0.05 rad action unit)
SETTLE = 20          # control steps at most for the measured TCP to catch up with the target after a motion


def calvin_cfg():
    """CALVIN's env config for environment D, composed from calvin_env/conf as Hydra would (env play_table_env,
    scene calvin_scene_D, robot panda + panda_longer_finger, no cameras: they are rendered here)."""
    robot = OmegaConf.load(CONF + "/robot/panda.yaml")
    longer = OmegaConf.load(CONF + "/robot/panda_longer_finger.yaml")
    del longer["defaults"]
    root = OmegaConf.create({"data_path": ENV_ROOT + "/data", "use_vr": False, "cameras": {},
                             "robot": OmegaConf.merge(robot, longer),
                             "scene": OmegaConf.load(CONF + "/scene/calvin_scene_D.yaml"),
                             "env": OmegaConf.load(CONF + "/env/play_table_env.yaml")})
    OmegaConf.resolve(root)
    return root


def task_oracle():
    return hydra.utils.instantiate(OmegaConf.load(CALVIN + "/callbacks/rollout/tasks/new_playtable_tasks.yaml"))


def annotations():
    return OmegaConf.load(CALVIN + "/annotations/new_playtable_validation.yaml")


def look(eye, at, up):
    """cam_to_world (OpenCV axes) of p.computeViewMatrix(eye, at, up)."""
    eye, at, up = (np.asarray(v, dtype=float) for v in (eye, at, up))
    f = at - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = s, -u, f, eye
    return T


class Episode(MotionMixin, BaseEpisode):
    def __init__(self, task, entry):
        super().__init__(task, entry)
        try:
            self._build(task, entry)
        except Exception:
            if getattr(self, "env", None) is not None:
                self.close()
            raise

    def _build(self, task, entry):
        cfg = calvin_cfg()
        # as CALVIN's evaluation builds it (calvin_agent.evaluation.utils.get_env), without EGL and without cameras
        self.env = hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False, use_scene_info=True, use_egl=False)
        self.c = self.env.cid
        self._closed = False
        self.env.close = self.close     # CALVIN's env.close() (and its __del__) then run the safe close below
        self.env.reset(robot_obs=np.asarray(entry["robot_obs"], dtype=float),
                       scene_obs=np.asarray(entry["scene_obs"], dtype=float))
        self.oracle = task_oracle()
        self.subtask = str(task["subtask"])
        if self.subtask not in self.oracle.tasks:
            raise RuntimeError("unknown CALVIN subtask %r" % self.subtask)
        self.instruction = str(task["instruction"])
        self.max_steps = int(task["max_steps"])
        self.control_freq = int(task["control_freq"])
        if self.control_freq != self.env.control_freq or self.env.action_repeat != 8:
            raise RuntimeError("control rate differs from CALVIN's (30 Hz, 8 physics steps)")
        self.low = -np.ones(7)
        self.high = np.ones(7)
        self.action_names = list(task["action_names"])
        if len(self.action_names) != 7:
            raise RuntimeError("task.json must list 7 action names")
        self.grip = 1 if float(entry["robot_obs"][14]) > 0 else -1
        h, w = task["image_size"]
        self.image_shape = [int(h), int(w), 3]
        self.cameras = list(task["cameras"])
        self.cam = {}
        for pub, src in task["cameras"].items():
            cc = dict(OmegaConf.to_container(OmegaConf.load(CONF + "/cameras/cameras/%s.yaml" % src)))
            cc["kind"] = src
            self.cam[pub] = cc
        r = self.env.robot
        names = {p.getJointInfo(r.robot_uid, i, physicsClientId=self.c)[12].decode(): i
                 for i in range(p.getNumJoints(r.robot_uid, physicsClientId=self.c))}
        self.gripper_cam_link = names["gripper_cam"]

        sc = self.env.scene
        self.table_uid = sc.fixed_objects[0].uid
        self.table_links = {p.getJointInfo(self.table_uid, i, physicsClientId=self.c)[12].decode(): i
                            for i in range(p.getNumJoints(self.table_uid, physicsClientId=self.c))}
        self.block_uid = {o.name: o.uid for o in sc.movable_objects}
        keys = [o.name for o in sc.movable_objects] + list(PARTS)
        self.labels, index = label_index(keys, int(entry.get("eval_index", 0)), FIXED)
        self.body_label = {r.robot_uid: 2, self.table_uid: 3}
        self.part_label = {}
        for o in sc.movable_objects:
            self.labels[index[o.name]] = BLOCKS.get(o.name, o.name)
            self.body_label[o.uid] = index[o.name]
        for ln, lab in PARTS.items():
            self.labels[index[ln]] = lab
            self.part_label[self.table_links[ln]] = index[ln]
        for b in range(p.getNumBodies(physicsClientId=self.c)):
            uid = p.getBodyUniqueId(b, physicsClientId=self.c)
            self.body_label.setdefault(uid, 1)          # the plane

        # robot-use layer
        self.MOTION = dict(arms=("arm",), lin_step=LIN_STEP, rot_step=ROT_STEP, rotate=True, grip="binary",
                           settle=SETTLE)
        self._setup_mode = False
        self.motion_init()
        if entry.get("setup"):
            self._run_setup(entry["setup"])
        self.start_info = self._info = self.env.get_info()
        if self.oracle.get_task_info_for_set(self.start_info, self.start_info, {self.subtask}):
            raise RuntimeError("the subtask's check is already true at start")

    # -- setup: the state the subtasks before this one leave behind ---------
    def _aabb(self, name):
        lo, hi = p.getAABB(self.block_uid[name], physicsClientId=self.c)
        return np.array(lo), np.array(hi)

    def _contacts(self, uid):
        return {(c[2], c[4]) for c in p.getContactPoints(bodyA=uid, physicsClientId=self.c)}

    def _hold(self, n):
        for _ in range(n):
            self.env.step(np.array(self.hold_action(), dtype=float))

    def _teleport(self, name, pos):
        uid = self.block_uid[name]
        _, orn = p.getBasePositionAndOrientation(uid, physicsClientId=self.c)
        p.resetBasePositionAndOrientation(uid, list(pos), orn, physicsClientId=self.c)
        p.resetBaseVelocity(uid, [0, 0, 0], [0, 0, 0], physicsClientId=self.c)

    def _run_setup(self, ops):
        saved = self.max_steps
        self.max_steps = 10 ** 6
        self._setup_mode = True
        try:
            for op in ops:
                getattr(self, "_setup_" + op["op"])(op)
            self._hold(15)
        finally:
            self._setup_mode = False
            self.max_steps = saved
        robot = self.env.robot.robot_uid
        for op in ops:      # what the subtask before this one leaves behind must hold
            if op["op"] == "grasp":
                uid = self.block_uid[op["block"]]
                rc = {c[2] for c in p.getContactPoints(bodyA=robot, physicsClientId=self.c)}
                bc = {c[0] for c in self._contacts(uid)}
                if rc != {uid} or bc != {robot}:
                    raise RuntimeError("setup grasp of %s failed (robot contacts %s, block contacts %s)"
                                       % (op["block"], rc, bc))
            elif op["op"] == "in_drawer":
                if (self.table_uid, self.table_links["drawer_link"]) not in self._contacts(self.block_uid[op["block"]]):
                    raise RuntimeError("setup: %s is not in the drawer" % op["block"])
            elif op["op"] == "stack":
                bc = {c[0] for c in self._contacts(self.block_uid[op["top"]])}
                if bc != {self.block_uid[op["bottom"]]}:
                    raise RuntimeError("setup: %s is not resting on %s alone" % (op["top"], op["bottom"]))
        self.steps = 0
        self.success = self.failed = self.finished = False
        self.motion_init()

    def _setup_in_drawer(self, op):
        lo, hi = p.getAABB(self.table_uid, self.table_links["drawer_link"], physicsClientId=self.c)
        blo, bhi = self._aabb(op["block"])
        c = (np.array(lo) + np.array(hi)) / 2
        cur = p.getBasePositionAndOrientation(self.block_uid[op["block"]], physicsClientId=self.c)[0]
        self._teleport(op["block"], [c[0], c[1], hi[2] + 0.01 + (cur[2] - blo[2])])
        self._hold(40)

    def _setup_stack(self, op):
        tlo, thi = self._aabb(op["bottom"])
        blo, _ = self._aabb(op["top"])
        top = p.getBasePositionAndOrientation(self.block_uid[op["top"]], physicsClientId=self.c)[0]
        bot = p.getBasePositionAndOrientation(self.block_uid[op["bottom"]], physicsClientId=self.c)[0]
        self._teleport(op["top"], [bot[0], bot[1], thi[2] + 0.003 + (top[2] - blo[2])])
        self._hold(40)

    def _setup_grasp(self, op):
        uid = self.block_uid[op["block"]]
        pos, orn = p.getBasePositionAndOrientation(uid, physicsClientId=self.c)
        lo, hi = self._aabb(op["block"])
        mid = (lo + hi) / 2
        # turn the gripper so its fingers close across the block's narrower side
        R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        ext = (hi - lo)[:2]
        bx = R[:2, 0] / np.linalg.norm(R[:2, 0])
        # the block's local x and y extents along the world, from its local AABB
        shape = p.getCollisionShapeData(uid, -1, physicsClientId=self.c)[0][3]
        narrow = bx if shape[0] <= shape[1] else np.array([-bx[1], bx[0]])
        tq = self.tcp_pose("arm")[1]
        Rt = np.array(p.getMatrixFromQuaternion([tq[1], tq[2], tq[3], tq[0]])).reshape(3, 3)
        close_axis = Rt[:2, op.get("finger_axis", 1)]
        a = np.arctan2(narrow[1], narrow[0]) - np.arctan2(close_axis[1], close_axis[0])
        a = (a + np.pi / 2) % np.pi - np.pi / 2
        self.handle({"op": "gripper", "value": 1})
        self.handle({"op": "rotate", "yaw": float(np.degrees(a))})
        self.handle({"op": "move_to", "x": float(mid[0]), "y": float(mid[1]), "z": float(mid[2] + 0.10)})
        self.handle({"op": "move_to", "x": float(mid[0]), "y": float(mid[1]), "z": float(mid[2] + op.get("dz", 0.0))})
        self.handle({"op": "gripper", "value": 0})
        self.handle({"op": "move", "dz": 0.10})

    # -- robot-use hooks -------------------------------------------------------
    def tcp_pose(self, arm):
        """The measured tool-centre point (CALVIN's tcp link, as get_observation reads it)."""
        r = self.env.robot
        pos, orn = p.getLinkState(r.robot_uid, r.tcp_link_id, physicsClientId=self.c)[:2]
        x, y, z, w = orn
        return np.array(pos, dtype=float), np.array([w, x, y, z])

    def servo_pose(self, arm):
        """The pose target CALVIN's controller keeps and adds the relative actions to."""
        r = self.env.robot
        x, y, z, w = p.getQuaternionFromEuler(list(r.target_orn))
        return np.array(r.target_pos, dtype=float), np.array([w, x, y, z])

    def grip_reading(self, arm):
        obs, _ = self.env.robot.get_observation()
        return float(np.clip(obs[6] / 0.08, 0.0, 1.0))      # the two fingers' joint positions, 0 .. 0.04 m each

    def motion_action(self, cmds):
        dp, dr, grip = cmds["arm"]
        r = self.env.robot
        a = np.zeros(7)
        a[0:3] = np.asarray(dp) / (r.max_rel_pos * r.magic_scaling_factor_pos)
        # the roll-pitch-yaw increment that turns the kept target by dr (world axis-angle)
        e0 = np.asarray(r.target_orn, dtype=float)
        n = float(np.linalg.norm(dr))
        if n > 1e-12:
            x, y, z, w = p.getQuaternionFromEuler(list(e0))
            ax = np.asarray(dr) / n
            dq = list(ax * np.sin(n / 2)) + [np.cos(n / 2)]
            _, q1 = p.multiplyTransforms([0, 0, 0], dq, [0, 0, 0], [x, y, z, w])
            de = np.asarray(p.getEulerFromQuaternion(q1)) - e0
            de = (de + np.pi) % (2 * np.pi) - np.pi
            a[3:6] = de / (r.max_rel_orn * r.magic_scaling_factor_orn)
        a[6] = 1.0 if grip >= 0.5 else -1.0
        return a

    def _act(self, a):
        a = np.asarray(a, dtype=float)
        # CALVIN's evaluation wrapper binarises the gripper: > 0 opens (1), anything else closes (-1)
        self.grip = 1 if a[6] > 0 else -1
        act = np.concatenate([a[:6], [self.grip]])
        _, _, _, self._info = self.env.step(act)    # CALVIN's own step: apply_action, 8 physics steps, scene.step

    def _check_success(self):
        if self._setup_mode:
            return False
        return bool(self.oracle.get_task_info_for_set(self.start_info, self._info, {self.subtask}))

    def hold_action(self):
        return [0.0] * 6 + [float(self.grip)]

    def readings(self):
        obs, _ = self.env.robot.get_observation()
        return {"tcp_pos": [float(x) for x in obs[0:3]], "tcp_euler": [float(x) for x in obs[3:6]],
                "gripper_width": float(obs[6]), "joint_pos": [float(x) for x in obs[7:14]],
                "gripper_action": int(obs[14])}

    # -- cameras ------------------------------------------------------------
    def _pose(self, cc):
        if cc["kind"] == "static":
            return cc["look_from"], cc["look_at"], cc["up_vector"]
        # CALVIN's GripperCamera.render
        pos, orn = p.getLinkState(self.env.robot.robot_uid, self.gripper_cam_link, physicsClientId=self.c)[:2]
        rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        return np.array(pos), np.array(pos) + rot[:, 1], -rot[:, 2]

    def render(self, camera, depth=False, seg=False):
        cc = self.cam[camera]
        h, w = self.image_shape[:2]
        eye, at, up = self._pose(cc)
        viewm = p.computeViewMatrix(eye, at, up, physicsClientId=self.c)
        projm = p.computeProjectionMatrixFOV(fov=cc["fov"], aspect=w / h, nearVal=cc["nearval"], farVal=cc["farval"],
                                             physicsClientId=self.c)
        _, _, color, zbuf, segm = p.getCameraImage(width=w, height=h, viewMatrix=viewm, projectionMatrix=projm,
                                                   flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                                                   renderer=p.ER_TINY_RENDERER, physicsClientId=self.c)
        rgb = np.array(color, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        z = None
        if depth:
            zn, zf = cc["nearval"], cc["farval"]
            zb = np.array(zbuf, dtype=np.float64).reshape(h, w)
            z = (zf * zn / (zf - (zf - zn) * zb)).astype(np.float32)   # CALVIN's z_buffer_to_real_distance
        m = None
        if seg:
            s = np.array(segm, dtype=np.int64).reshape(h, w)
            m = np.zeros((h, w), dtype=np.uint8)
            obj = np.where(s >= 0, s & ((1 << 24) - 1), -1)
            link = np.where(s >= 0, (s >> 24) - 1, -2)
            for uid, lab in self.body_label.items():
                m[obj == uid] = lab
            for li, lab in self.part_label.items():
                m[(obj == self.table_uid) & (link == li)] = lab
        return rgb, z, m

    def calibration(self, camera):
        cc = self.cam[camera]
        h, w = self.image_shape[:2]
        fy = (h / 2.0) / np.tan(np.radians(cc["fov"]) / 2.0)
        fx = fy                                                         # square pixels (aspect = w / h)
        K = np.array([[fx, 0, w / 2.0], [0, fy, h / 2.0], [0, 0, 1]], dtype=float)
        return K, look(*self._pose(cc))

    def close(self):
        # once only: PyBullet reuses client ids, so a second disconnect could end a later connection
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            p.disconnect(physicsClientId=self.c)
        except Exception:
            pass
        # CALVIN's own close (also run by its __del__) and the BulletClient's __del__ would otherwise disconnect
        # this client id again later, when PyBullet may have handed the same id to a new connection
        self.env.ownsPhysicsClient = False
        if getattr(self.env.p, "_client", -1) >= 0:
            self.env.p._client = -1
