"""Write tasks.jsonl for all 50 Meta-World 3.1.1 MT50 environments (v3, Sawyer arm), seed 0.

Meta-World has no language instruction, so each environment gets one short line that says what its own success
check asks for. Where the check compares an object (or the gripper) with a goal point that is not drawn in the
scene (the goal marker is a hidden site), the line gives that point for seed 0, in world metres (the frame of the
gripper position and of move_to). The points come from dev/goals.json, written by dev/goals.py inside the image.
The step limit is the environment's own max_path_length (500 for every environment).
    python3 catalog.py > tasks.jsonl
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_STEPS = 500           # Meta-World's max_path_length, the same for all 50 environments
LOOK_AT = {"corner": [[0.0, 1.45, 0.6], [0.0, 0.68, 0.05], 45.0],
           "corner2": [[0.95, 0.62, 0.5], [0.0, 0.68, 0.05], 45.0],
           "corner3": [[0.0, 0.66, 1.25], [0.0, 0.67, 0.0], 45.0]}
CAMERAS = {"front": "corner", "side": "corner2", "top": "corner3", "wrist": "behindGripper"}

INSTR = {
    "assembly": "pick up the nut by its green handle and put its ring down over the red peg",
    "basketball": "pick up the ball and put it into the basketball hoop",
    "bin-picking": "pick up the cube from the red bin and put it into the blue bin",
    "box-close": "pick up the lid and put it on the box",
    "button-press-topdown": "press the button all the way down from above",
    "button-press-topdown-wall": "press the button all the way down from above",
    "button-press": "push the button all the way in",
    "button-press-wall": "push the button all the way in, reaching past the wall in front of it",
    "coffee-button": "press the button on the front of the coffee machine",
    "coffee-pull": "pull the mug away from the coffee machine to the point {g}",
    "coffee-push": "push the mug across the table until it sits under the coffee machine's spout",
    "dial-turn": "turn the dial half a turn",
    "disassemble": "grasp the nut's green handle and lift the nut up off the red peg",
    "door-close": "push the open door closed",
    "door-lock": "turn the lock on the door down",
    "door-open": "pull the door open all the way",
    "door-unlock": "turn the lock on the door up",
    "drawer-close": "push the drawer closed",
    "drawer-open": "pull the drawer fully open",
    "faucet-close": "turn the faucet handle clockwise, as seen from above, by a quarter turn",
    "faucet-open": "turn the faucet handle counter-clockwise, as seen from above, by a quarter turn",
    "hammer": "pick up the hammer and hammer the nail into the wall",
    "hand-insert": "move the block into the hole in the table",
    "handle-press-side": "press the handle all the way down",
    "handle-press": "press the handle all the way down",
    "handle-pull-side": "pull the handle all the way up",
    "handle-pull": "pull the handle all the way up",
    "lever-pull": "pull the lever up until it points straight up",
    "peg-insert-side": "pick up the green peg and push its end into the hole in the side of the box",
    "peg-unplug-side": "grasp the plug that sticks out of the side of the box and pull it out of its socket",
    "pick-out-of-hole": "pick the puck up out of the hole and hold it at the point {g}",
    "pick-place": "pick up the puck and hold it at the point {g}",
    "pick-place-wall": "pick up the puck, lift it over the wall and hold it at the point {g}",
    "plate-slide-back-side": "slide the plate out of the goal along the table to the point {g}",
    "plate-slide-back": "slide the plate out of the goal along the table to the point {g}",
    "plate-slide-side": "slide the plate along the table into the goal",
    "plate-slide": "slide the plate along the table into the goal",
    "push-back": "push the puck along the table to the point {g}",
    "push": "push the puck along the table to the point {g}",
    "push-wall": "push the puck around the wall to the point {g}",
    "reach": "move the gripper to the point {g}",
    "reach-wall": "move the gripper to the point {g}, past the wall",
    "shelf-place": "pick up the cube and put it on the shelf, at the point {g}",
    "soccer": "push the ball into the goal",
    "stick-pull": ("pick up the stick, hook it into the thermos handle and pull the thermos with it so that the handle "
                   "ends up near the point {g}"),
    "stick-push": "pick up the stick and, holding it, use it to push the thermos to the point {g}",
    "sweep-into": "sweep the puck into the hole in the table",
    "sweep": "sweep the puck along the table to the point {g} at the table's edge",
    "window-close": "slide the window closed",
    "window-open": "slide the window open",
}


def point(p):
    return "(x %.3f, y %.3f, z %.3f) m" % tuple(p)


def task(env, goal):
    base = env[:-3]
    ins = INSTR[base].format(g=point(goal))
    return {"instruction": ins, "max_steps": MAX_STEPS, "control_freq": 80, "image_size": 256,
            "env": env, "look_at": LOOK_AT, "objects": [], "cameras": CAMERAS,
            "action_names": ["dx", "dy", "dz", "grip"]}


if __name__ == "__main__":
    goals = json.load(open(os.path.join(HERE, "dev", "goals.json")))
    assert len(goals) == 50 and set(g[:-3] for g in goals) == set(INSTR), sorted(set(INSTR) ^ set(g[:-3] for g in goals))
    for env in sorted(goals):
        assert goals[env]["max_path_length"] == MAX_STEPS
        print(json.dumps({"id": env, "task": task(env, goals[env]["goal"]), "entries": [{"seed": 0}]}))
