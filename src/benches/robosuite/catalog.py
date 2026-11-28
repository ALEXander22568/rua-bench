"""Write tasks.jsonl for all 19 robosuite 1.5.2 environments (Panda robots, BASIC controller).

robosuite environments have no language instruction, so each gets one short line that says what its own success
check asks for. The step limit is the environment's default horizon (1000 control steps at 20 Hz for all 19).
    python3 catalog.py > tasks.jsonl
"""
import json

MAX_STEPS = 1000          # robosuite's default horizon, the same for every environment here

SINGLE = {
    "Lift": "lift the cube off the table",
    "Stack": "stack the red cube on top of the green cube and let go of it",
    "NutAssembly": "fit the square nut onto the square peg and the round nut onto the round peg, then let go",
    "NutAssemblySingle": "fit the nut onto the peg of the same shape, then let go",
    "NutAssemblySquare": "fit the square nut onto the square peg, then let go",
    "NutAssemblyRound": "fit the round nut onto the round peg, then let go",
    "PickPlace": ("put each of the four objects (milk carton, bread, cereal box, can) into the compartment of the "
                  "other bin that belongs to it"),
    "PickPlaceSingle": "put the object into the compartment of the other bin that belongs to it",
    "PickPlaceMilk": "put the milk carton into its compartment of the other bin",
    "PickPlaceBread": "put the bread into its compartment of the other bin",
    "PickPlaceCereal": "put the cereal box into its compartment of the other bin",
    "PickPlaceCan": "put the can into its compartment of the other bin",
    "Door": "open the door",
    "Wipe": "wipe all the dirt markings off the table",
    "ToolHang": "assemble the stand by inserting the hook piece into its base, then hang the wrench on the hook",
}
TWO = {
    "TwoArmLift": "lift the pot off the table using both of its handles",
    "TwoArmPegInHole": "move the two arms so the peg on the right arm goes through the hole in the plate on the left arm",
    "TwoArmHandover": ("pick up the hammer with the right arm and hand it over to the left arm, so that the left arm "
                       "holds it by the handle above the table and the right arm no longer touches it"),
    "TwoArmTransport": ("take the lid off the start bin, move the hammer from the start bin into the target bin, and put "
                        "the trash cube from the target bin into the trash bin"),
}
GRIPPERLESS = {"Wipe", "TwoArmPegInHole"}
NO_SIDEVIEW = {"PickPlace", "PickPlaceSingle", "PickPlaceMilk", "PickPlaceBread", "PickPlaceCereal", "PickPlaceCan"}


def readings(k, grip):
    r = {"eef_pos": "robot%d_eef_pos" % k, "eef_quat": "robot%d_eef_quat" % k}
    if grip:
        r["gripper_qpos"] = "robot%d_gripper_qpos" % k
    return r


def names(grip):
    return ["dx", "dy", "dz", "rx", "ry", "rz"] + (["grip"] if grip else [])


def task(env, instruction, two):
    grip = env not in GRIPPERLESS
    t = {"instruction": instruction, "max_steps": MAX_STEPS, "control_freq": 20, "image_size": 256,
         "env": env, "objects": []}
    if not two:
        t["cameras"] = {"front": "agentview", **({"top": "birdview"} if env in NO_SIDEVIEW else {"side": "sideview"}),
                        "wrist": "robot0_eye_in_hand"}
        t["env_kwargs"] = {"robots": "Panda"}
        t["action_names"] = names(grip)
        t["readings"] = readings(0, grip)
        t["arm_names"] = ["arm"]
        return t
    opposed = env == "TwoArmTransport"
    arms = ["arm0", "arm1"] if opposed else ["right", "left"]     # parallel: robot0 stands at -y, the robot's right
    t["env_kwargs"] = {"robots": ["Panda", "Panda"], "env_configuration": "opposed" if opposed else "parallel"}
    t["cameras"] = ({"front": "frontview", "shoulder0": "shouldercamera0", "shoulder1": "shouldercamera1",
                     "wrist0": "robot0_eye_in_hand", "wrist1": "robot1_eye_in_hand"} if opposed else
                    {"front": "frontview", "top": "birdview", "wrist_right": "robot0_eye_in_hand",
                     "wrist_left": "robot1_eye_in_hand"})
    t["action_names"] = [n + str(k) for k in (0, 1) for n in names(grip)]
    t["readings"] = {}
    for k, a in enumerate(arms):
        t["readings"].update({"%s_%s" % (a, key): src for key, src in readings(k, grip).items()})
    t["arm_names"] = arms
    return t


if __name__ == "__main__":
    for env, ins in SINGLE.items():
        print(json.dumps({"id": env, "task": task(env, ins, False)}))
    for env, ins in TWO.items():
        print(json.dumps({"id": env, "task": task(env, ins, True)}))
