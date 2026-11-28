"""Write tasks.jsonl for the 130 LIBERO tasks on the LIBERO-Pro 2.0 simulator. Runs inside the sim image:

    docker run --rm --network none -v $PWD/benches/liberopro2/catalog.py:/c.py:ro rua-sim-liberopro2 \
        python3 /c.py > benches/liberopro2/tasks.jsonl

130 = LIBERO-130: the four LIBERO-Pro 2.0 suites (libero_spatial, libero_object, libero_goal, libero_10; 10 tasks
each, the unperturbed case BASE from the official task manifest) plus libero_90 (90 tasks, upstream LIBERO BDDL and
init states, on the same simulator).
  instruction   the official language instruction: the BDDL's :language in lower case, as the simulator reports it
  max_steps     the LIBERO-Pro 2.0 manifest's limit for the four suites (spatial 220, object 280, goal 300,
                libero_10 520); libero_90 has none there, so 400, the limit the OpenVLA LIBERO evaluation uses
                (whose four other limits are the same as the manifest's)
  entries       official init state 0, seed 0
"""
import json
import os
import re
import sys

from libero.libero import benchmark

LP2 = os.environ["LP2"]
L90 = "/opt/lp2src/libero90/libero/libero/bddl_files/libero_90"
SUITES = [("libero_spatial", "spatial"), ("libero_object", "object"), ("libero_goal", "goal"),
          ("libero_10", "libero10")]
L90_MAX_STEPS = 400


def language(path):
    m = re.search(r"\(:language\s+(.*?)\)", open(path).read(), re.S)
    return " ".join(m.group(1).split()).lower()      # the simulator reports it in lower case


def task(suite, tid, instruction, max_steps, bddl=None):
    t = {"suite": suite, "task_id": tid, "instruction": instruction, "max_steps": max_steps, "control_freq": 20,
         "image_size": 256, "cameras": {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}}
    if bddl:
        t["bddl"] = bddl
    return t


def main():
    out, sys.stdout = sys.stdout, sys.stderr      # the libraries print notes to stdout
    man = json.load(open(os.environ["LIBERO_REMOTE_TASK_MANIFEST"]))["tasks"]
    base = {(x["suite"], x["base_task_id"]): x for x in man if x["case_id"] == "BASE"}
    n = 0
    for suite, short in SUITES:
        for tid in range(10):
            x = base[(suite, tid)]
            ins = language(os.path.join(LP2, "service-source", "assets", x["bddl_path"]))
            out.write(json.dumps({"id": "%s-%02d" % (short, tid), "task": task(suite, tid, ins, int(x["max_steps"])),
                              "entries": [{"init_state": 0, "seed": 0}]}) + "\n")
            n += 1
    s = benchmark.get_benchmark_dict()["libero_90"]()
    for tid in range(s.get_num_tasks()):
        t = s.get_task(tid)
        path = os.path.join(L90, t.name + ".bddl")
        out.write(json.dumps({"id": "libero90-%02d" % tid, "task": task("libero_90", tid, language(path), L90_MAX_STEPS, path),
                          "entries": [{"init_state": 0, "seed": 0}]}) + "\n")
        n += 1
    print("%d tasks" % n, file=sys.stderr)


if __name__ == "__main__":
    main()
