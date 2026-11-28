"""Write tasks.jsonl for all 17 VIMA-Bench tasks (vimalabs/VimaBench 97e0af11). Runs inside rua-sim-vima, since
the instruction and the step limit come from VIMA itself:

    docker run --rm --network none -v $PWD/benches/vima:/chk rua-sim-vima python3 /chk/catalog.py /chk/tasks.jsonl
(the output is a file, not stdout: importing vima_bench prints a line)

Task arguments: VIMA's own test partition. The 13 tasks of placement_generalization (the L1 test level) take
that partition's entry; the other 4 tasks only appear in novel_task_generalization (L4), whose entries are empty
(the tasks' default arguments).
Layout 0 is seed 0 (VIMA's scripts seed the env directly); a seed whose start check is already true or failed is
skipped for the next one, and the line says which seed it uses.
Instruction: VIMA's own prompt for that seed, each image placeholder written as [image prompt_NAME] and the image
given as an extra camera prompt_NAME (see episode.py). The step limit is the task's own oracle_max_steps.
The arm is hidden in the camera images, as in VIMA's own observations (vima_bench.make: hide_arm_rgb=True); in the
top view the arm at its start pose would cover part of the table.
"""
import json
import sys

sys.path.insert(0, "/opt/robosim")
import numpy as np  # noqa: E402

import episode as E  # noqa: E402

L1 = ["visual_manipulation", "scene_understanding", "rotate", "sweep_without_exceeding", "twist", "novel_adj",
      "novel_noun", "follow_order", "rearrange", "manipulate_old_neighbor", "pick_in_order_then_restore",
      "rearrange_then_restore", "same_shape"]
L4 = ["sweep_without_touching", "novel_adj_and_noun", "follow_motion", "same_texture"]
CAMS = {"front": "front", "top": "top"}
PICK_PLACE = ["pick_x", "pick_y", "place_x", "place_y", "place_yaw"]
PUSH = ["start_x", "start_y", "end_x", "end_y"]


def probe(env_name, partition, seed):
    """The task's own oracle_max_steps and end effector for this seed, from a bare VIMA env."""
    from vima_bench.tasks import PARTITION_TO_SPECS
    kwargs = PARTITION_TO_SPECS["test"][partition].get(env_name) or {}
    np.random.seed(seed)
    env = E.StepClockEnv(modalities=["rgb"], task=env_name, task_kwargs=dict(kwargs), hz=E.HZ, hide_arm_rgb=False)
    try:
        env.seed(seed)
        env.reset()
        return int(env.task.oracle_max_steps), isinstance(env.ee, E.Spatula)
    finally:
        env.close()


def line(env_name, partition):
    for seed in range(10):
        steps, spatula = probe(env_name, partition, seed)
        task = {"instruction": "", "max_steps": steps, "control_freq": None, "image_size": [480, 640],
                "env": env_name, "partition": partition, "cameras": CAMS, "hide_arm": True,
                "action_names": PUSH if spatula else PICK_PLACE}
        try:
            ep = E.Episode(task, {"seed": seed})
        except RuntimeError as e:
            if "starts with the check" in str(e):
                print("%s: seed %d skipped (%s)" % (env_name, seed, e), file=sys.stderr)
                continue
            raise
        task["instruction"] = ep.instruction
        task["prompt_text"] = ep.prompt_text
        task["prompt_cameras"] = list(ep.prompt_views)
        ep.env.close()
        return {"id": env_name, "task": task, "entries": [{"seed": seed}]}
    raise RuntimeError("%s: no usable seed in 0-9" % env_name)


if __name__ == "__main__":
    rows = [line(n, "placement_generalization") for n in L1] + [line(n, "novel_task_generalization") for n in L4]
    with open(sys.argv[1], "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
