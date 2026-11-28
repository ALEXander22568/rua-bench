"""Write tasks.jsonl for CALVIN's 34 subtasks (new_playtable_tasks.yaml), one episode each.

instruction: CALVIN's own text for the subtask, the first entry of new_playtable_validation.yaml (what
evaluate_policy.py gives); max_steps: CALVIN's EP_LEN, 360 control steps at 30 Hz; success: CALVIN's task oracle
for the subtask. The start state (entries[0], seed 0) comes from starts.json, written by dev/starts.py from
CALVIN's 1000 evaluation sequences. Cameras: CALVIN's static and gripper cameras, RGB only.
    python3 catalog.py > tasks.jsonl
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = {
    "rotate_red_block_right": "take the red block and rotate it to the right",
    "rotate_red_block_left": "take the red block and rotate it to the left",
    "rotate_blue_block_right": "take the blue block and rotate it to the right",
    "rotate_blue_block_left": "take the blue block and rotate it to the left",
    "rotate_pink_block_right": "take the pink block and rotate it to the right",
    "rotate_pink_block_left": "take the pink block and rotate it to the left",
    "push_red_block_right": "go push the red block right",
    "push_red_block_left": "go push the red block left",
    "push_blue_block_right": "go push the blue block right",
    "push_blue_block_left": "go push the blue block left",
    "push_pink_block_right": "go push the pink block right",
    "push_pink_block_left": "go push the pink block left",
    "move_slider_left": "push the sliding door to the left side",
    "move_slider_right": "push the sliding door to the right side",
    "open_drawer": "pull the handle to open the drawer",
    "close_drawer": "push the handle to close the drawer",
    "lift_red_block_table": "grasp and lift the red block",
    "lift_red_block_slider": "lift the red block from the sliding cabinet",
    "lift_red_block_drawer": "Take the red block from the drawer",
    "lift_blue_block_table": "grasp and lift the blue block",
    "lift_blue_block_slider": "lift the blue block from the sliding cabinet",
    "lift_blue_block_drawer": "Take the blue block from the drawer",
    "lift_pink_block_table": "grasp and lift the pink block",
    "lift_pink_block_slider": "lift the pink block from the sliding cabinet",
    "lift_pink_block_drawer": "Take the pink block from the drawer",
    "place_in_slider": "store the grasped block in the sliding cabinet",
    "place_in_drawer": "store the grasped block in the drawer",
    "stack_block": "stack the grasped block",
    "unstack_block": "remove the stacked block",
    "turn_on_lightbulb": "use the switch to turn on the light bulb",
    "turn_off_lightbulb": "use the switch to turn off the light bulb",
    "turn_on_led": "press the button to turn on the led light",
    "turn_off_led": "press the button to turn off the led light",
    "push_into_drawer": "slide the block that it falls into the drawer",
}
EP_LEN = 360


def task(sub):
    return {"instruction": TEXT[sub], "subtask": sub, "max_steps": EP_LEN, "control_freq": 30,
            "image_size": [256, 256], "cameras": {"static": "static", "gripper": "gripper"},
            "action_names": ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]}


if __name__ == "__main__":
    starts = json.load(open(os.path.join(HERE, "starts.json")))
    assert sorted(starts) == sorted(TEXT), "starts.json must cover the 34 subtasks"
    for sub in TEXT:
        print(json.dumps({"id": sub, "task": task(sub), "entries": [starts[sub]]}))
