"""Write tasks.jsonl for gym-aloha 0.1.5's two tasks (bimanual ViperX, end-effector mode), seed 0.

gym-aloha has no language instruction, so each task gets one short line that says what its own success check
(reward 4) asks for. Step limit: 400 control steps at 50 Hz, ACT's episode_len for both simulated tasks and
LeRobot's gym-aloha evaluation length. gym-aloha registers its gym ids with max_episode_steps=300, but ACT's own
scripted demonstrations need 350-364 steps to finish the insertion, so 300 would cut off the reference solution.
    python3 catalog.py > tasks.jsonl
"""
import json

MAX_STEPS = 400
LOW = [-0.6, 0.1, 0.0, -1.0, -1.0, -1.0, -1.0, 0.0] * 2
HIGH = [0.6, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0] * 2
CAMERAS = {"top": "top", "front": "angle", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
ACTION_NAMES = ["%s_%s" % (h, n) for h in ("left", "right") for n in ("x", "y", "z", "qw", "qx", "qy", "qz", "grip")]

TASKS = {
    "transfer_cube": ("hand the red cube over to the left arm, so that the left gripper holds it up off the table",
                      [["box", "red cube"]]),
    "insertion": ("insert the red peg into the blue socket until the peg touches the pin inside the socket",
                  [["peg", "red peg"], ["socket", "blue socket"]]),
}


def task(env, instruction, objects):
    return {"instruction": instruction, "max_steps": MAX_STEPS, "control_freq": 50, "image_size": 256,
            "env": env, "objects": objects, "cameras": CAMERAS, "action_names": ACTION_NAMES,
            "action_low": LOW, "action_high": HIGH}


if __name__ == "__main__":
    for env, (ins, objs) in TASKS.items():
        print(json.dumps({"id": env, "task": task(env, ins, objs), "entries": [{"seed": 0}]}))
