"""Write tasks.jsonl for all 15 Ravens tasks (google-research/ravens 4752ffab, `ravens.tasks.names`).

Ravens' tasks have no language instruction, so each gets one short line that says what its own goal check asks
for. The step limit is the task's own `max_steps`, where Ravens' test.py stops an episode. Layout 0 is the first
of Ravens' test seeds: demos.py uses odd seeds for the test split and keeps only the seeds its oracle solves, so
that is seed 1 for every task but palletizing-boxes, whose oracle fails seed 1 (dev/oracle_check.py) and solves 3.
    python3 catalog.py > tasks.jsonl
"""
import json

# task: (max_steps, instruction, rigid label, fixed label)
TASKS = {
    "align-box-corner": (3, "put the brown box on the green L-shaped corner marker so that two of the box's corners "
                            "and edges line up with the marker", "box", "corner marker"),
    "assembling-kits": (10, "put each of the five coloured shapes into the hole of the same shape in the kit, turned "
                            "to fit the hole", "shape", "kit"),
    "assembling-kits-easy": (10, "put each of the five shapes into the hole of the same shape in the kit, turned to "
                                 "fit the hole", "shape", "kit"),
    "block-insertion": (3, "insert the red L-shaped block into the L-shaped fixture", "block", "fixture"),
    "block-insertion-easy": (3, "insert the red L-shaped block into the L-shaped fixture", "block", "fixture"),
    "block-insertion-nofixture": (3, "move the red L-shaped block to its target pose on the table; the target is not "
                                     "marked, so the task can only be met by chance", "block", "fixture"),
    "block-insertion-sixdof": (3, "insert the red L-shaped block into the L-shaped fixture, which is tilted and "
                                  "raised above the table", "block", "fixture"),
    "block-insertion-translation": (3, "insert the red L-shaped block into the L-shaped fixture", "block", "fixture"),
    "manipulating-rope": (20, "lay the rope straight along the open side of the three-sided green square, so that it "
                              "joins the two free ends of the square", "rope bead", "square"),
    "packing-boxes": (20, "pack all the boxes on the table into the container", "box", "container"),
    "palletizing-boxes": (30, "put all 18 boxes on the pallet: they are handed out one at a time, and every box has to "
                              "end up stacked within the pallet's outline", "box", "pallet"),
    "place-red-in-green": (10, "put every red block into a green bowl, a different bowl for each block", "block",
                           "bowl"),
    "stack-block-pyramid": (12, "stack the six blocks into a pyramid on the stand: the green, blue and purple blocks in "
                                "a row along the stand, the yellow and orange blocks on top of them, and the red block "
                                "on top", "block", "stand"),
    "sweeping-piles": (20, "push the pile of small blocks into the green square zone with the spatula", "small block",
                       "zone"),
    "towers-of-hanoi": (14, "move the stack of three disks from the rod it is on to the rod at the other end of the "
                            "stand, one disk at a time, never putting a disk on a smaller one", "disk", "stand"),
}
PICK_PLACE = ["pick_x", "pick_y", "pick_z", "place_x", "place_y", "place_z", "place_yaw"]
PUSH = ["start_x", "start_y", "start_z", "end_x", "end_y", "end_z", "unused"]
SEED = 1
FIRST_SEED = {"palletizing-boxes": 3}


def task(env):
    steps, ins, rigid, fixed = TASKS[env]
    return {"instruction": ins, "max_steps": steps, "control_freq": None, "image_size": [480, 640], "env": env,
            "cameras": {"front": "front", "left": "left", "right": "right", "top": "top"},
            "action_names": PUSH if env == "sweeping-piles" else PICK_PLACE,
            "rigid_label": rigid, "fixed_label": fixed}


if __name__ == "__main__":
    for env in TASKS:
        print(json.dumps({"id": env, "task": task(env), "entries": [{"seed": FIRST_SEED.get(env, SEED)}]}))
