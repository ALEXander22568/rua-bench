"""Write tasks.jsonl for the 341 RoboWild setups (xlang-ai/RoboWild c947884b, README "Agent evaluation"):

    239 tasks with the Dexmate Vega-1 (every task directory under source/robowild/robowild/tasks/robowild), plus
    the 34 tasks of cross_embodiment_tasks.csv with each of AgileX Aloha, mobile Franka and Unitree G1 + Dex3
    (34 x 3 = 102).

The instruction is the task config's `instruction`; the budget is its `robot_api_call_limit` (100 for Short tasks,
200 for Long ones), which the sim enforces as the number of motion commands (each one is one Robot API call, a
move_robot in the official ReAct setting). Control modes follow docs/agent_evaluation.md: joint_position, and the
ScaleBFM whole-body controller (bfm) for the G1.

    python3 catalog.py /path/to/RoboWild > tasks.jsonl
"""
import csv
import json
import os
import sys

import yaml

CROSS = (("Aloha", "aloha", "joint_position"), ("franka_mobile", "franka_mobile", "joint_position"),
         ("G1Dex3", "g1dex3", "bfm"))
# the RGB cameras of each embodiment (integrations/robowild/embodiments/*.py, CameraMount)
CAMERAS = {"Dexmate": ["head_cam", "wrist_cam_left", "wrist_cam_right"],
           "Aloha": ["mid_cam", "wrist_cam_fl", "wrist_cam_fr"],
           "franka_mobile": ["left_cam", "right_cam", "wrist_cam"],
           "G1Dex3": ["head_cam", "wrist_cam_left", "wrist_cam_right"]}


def task(root, task_id, robot, mode):
    cfg = yaml.safe_load(open(os.path.join(root, "source/robowild/robowild/tasks/robowild", task_id, "config.yaml")))
    if robot not in cfg["robots"]["profiles"]:
        raise SystemExit("task %s has no %s profile" % (task_id, robot))
    return {"task_id": task_id, "robot_type": robot, "control_mode": mode,
            "instruction": " ".join(str(cfg["instruction"]).split()),
            "call_limit": int(cfg["robot_api_call_limit"]), "scene": cfg["scene"], "cameras": CAMERAS[robot]}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/opt/robowild/RoboWild"
    tdir = os.path.join(root, "source/robowild/robowild/tasks/robowild")
    rows = []
    for t in sorted(d for d in os.listdir(tdir) if os.path.isfile(os.path.join(tdir, d, "config.yaml"))):
        rows.append((t, task(root, t, "Dexmate", "joint_position")))
    cross = [r["Task"] for r in csv.DictReader(open(os.path.join(root, "cross_embodiment_tasks.csv")))]
    for robot, tag, mode in CROSS:
        for t in cross:
            rows.append(("%s-%s" % (t, tag), task(root, t, robot, mode)))
    if len(rows) != 341 or len({r[0] for r in rows}) != 341:
        raise SystemExit("expected 341 setups, got %d" % len(rows))
    for rid, t in rows:
        print(json.dumps({"id": rid, "task": t, "entries": [{"seed": 0}]}))


if __name__ == "__main__":
    main()
