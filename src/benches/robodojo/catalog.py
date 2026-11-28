"""Write tasks.jsonl for RoboDojo: the 54 task files of RoboDojo f57e1633 (task/RoboDojo/tasks/*.py), one episode
each at eval seed 0, layout 0.

    python3 catalog.py SRC_TASKS_DIR [META_DIR]

SRC_TASKS_DIR  RoboDojo's task/RoboDojo/tasks/ (the task list and each task's official step limit, `self.step_lim`)
META_DIR       optional: the episode.json files that episode.py writes at reset (META_DIR/<task>/episode.json, from
               the check run). They give the official instruction: RoboDojo builds it at reset from the layout
               (gen_instruction through its DescManager), so it is read from the simulator, not written by hand.
               Without META_DIR the instruction is left empty (enough for the check run, not for the agent).

Limits: max_steps is the task's own step_lim, in official control steps of 40 ms (the same limit RoboDojo's
evaluation uses; the simulator ends the episode there). Entry: {"seed": 0, "layout": 0}, the first layout of eval
seed 0 (Assets/Eval_Layout/RoboDojo/arx_x5/0/). Cameras: head and the two wrist cameras, RGB only, rendered at
RoboDojo's 640x480 and given to the agent at 320x240 (image_size).
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    src = sys.argv[1]
    meta_dir = sys.argv[2] if len(sys.argv) > 2 else None
    names = sorted(f[:-3] for f in os.listdir(src) if f.endswith(".py") and not f.startswith("_"))
    lines, missing = [], []
    for name in names:
        m = re.search(r"self\.step_lim\s*=\s*(\d+)", open(os.path.join(src, name + ".py")).read())
        if not m:
            raise SystemExit("no step_lim in %s.py" % name)
        step_lim = int(m.group(1))
        instruction = ""
        if meta_dir:
            p = os.path.join(meta_dir, name, "episode.json")
            if os.path.exists(p):
                meta = json.load(open(p))
                instruction = meta["instruction"]
                if meta["step_lim"] != step_lim:
                    raise SystemExit("%s: step_lim %d in the source, %d in the simulator" % (name, step_lim,
                                                                                           meta["step_lim"]))
            else:
                missing.append(name)
        task = {"task": name, "instruction": instruction, "max_steps": step_lim, "control_freq": 25,
                "cameras": ["head", "wrist_l", "wrist_r"], "image_size": [240, 320], "seed": 0, "layout": 0}
        lines.append({"id": name, "task": task, "entries": [{"seed": 0, "layout": 0}]})
    with open(os.path.join(HERE, "tasks.jsonl"), "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    print("%d tasks%s" % (len(lines), ("; no instruction yet: " + " ".join(missing)) if missing else ""))


if __name__ == "__main__":
    main()
