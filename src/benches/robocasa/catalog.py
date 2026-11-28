"""Write tasks.jsonl for all 317 RoboCasa 1.0.1 tasks: the 65 atomic and 252 composite tasks of robocasa's
dataset registry (robocasa/utils/dataset_registry.py, ATOMIC_TASK_DATASETS + COMPOSITE_TASK_DATASETS, at the
pinned v1.0.1 commit 7bfc60c), the task list RoboCasa365 publishes datasets and benchmarks for.

Per task:
  instruction   the task's own language, env.get_ep_meta()["lang"], of the scene built at seed 0 (split "target",
                the benchmark's evaluation split: kitchen scenes 1-10 and the target object instances)
  max_steps     the task's official horizon from the same registry entry (control steps at 20 Hz)
Each scene is built in a fresh process, exactly as the episode builds it, so the instruction matches the episode.
Runs inside the rua-sim-robocasa image:
    docker run --rm -v $PWD:/w rua-sim-robocasa python3 /w/catalog.py [--jobs N] > tasks.jsonl
"""
import argparse
import os
import json
import multiprocessing as mp
import sys
import traceback

sys.path.insert(0, "/opt/robosim")

SPLIT = "target"
SEED = 0
CAMERAS = {"left": "robot0_agentview_left", "right": "robot0_agentview_right", "wrist": "robot0_eye_in_hand"}


def registry():
    from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS
    out = []
    for kind, reg in (("atomic", ATOMIC_TASK_DATASETS), ("composite", COMPOSITE_TASK_DATASETS)):
        for name, d in reg.items():
            out.append((name, kind, int(d["horizon"])))
    return out


def lang(args):
    name, kind, horizon = args
    task = {"env": name, "split": SPLIT}
    try:
        from episode import make_env
        env, _ = make_env(task, SEED)
        meta = env.get_ep_meta()
        ok = not bool(env._check_success())
        env.close()
        return name, meta.get("lang"), ok, None
    except Exception as e:  # noqa: BLE001
        return name, None, None, "%s: %s | %s" % (type(e).__name__, e, traceback.format_exc()[-600:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    # robocasa prints import warnings on stdout; keep stdout for the JSON lines only (spawned workers inherit fd 1)
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    tasks = registry()
    if a.only:
        tasks = [t for t in tasks if t[0] in set(a.only)]
    print("%d tasks" % len(tasks), file=sys.stderr)
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=1) as pool:
        res = {n: (l, ok, err) for n, l, ok, err in pool.imap_unordered(lang, tasks)}
    for name, kind, horizon in tasks:
        l, ok, err = res[name]
        if err:
            print("BUILD FAILED %s: %s" % (name, err), file=sys.stderr)
        elif not ok:
            print("SUCCESS AT START %s" % name, file=sys.stderr)
        t = {"instruction": l, "max_steps": horizon, "control_freq": 20, "image_size": 256, "env": name,
             "split": SPLIT, "kind": kind, "cameras": CAMERAS}
        line = {"id": name, "task": t, "entries": [{"seed": SEED}]}
        if err:
            line["catalog_error"] = err[:300]
        elif not ok:
            line["note"] = "the official success test is already true at seed 0"
        print(json.dumps(line), file=out, flush=True)


if __name__ == "__main__":
    main()
