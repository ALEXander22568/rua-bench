"""Dev check, run inside a rua-sim-<bench> image: for each task line given, build the episode at seed 0, check the
success test is false at the start, run a few robot-use commands, and save one PNG per camera.

    docker run --rm --network none -v TASKS:/chk/tasks.jsonl:ro -v OUT:/chk/out rua-sim-BENCH \
        python3 /opt/robosim/check_tasks.py /chk/tasks.jsonl /chk/out [TASK_ID ...]
Prints one JSON line per task: {"id", "ok", "success0", "steps", "cams", "arms", "error"}.
"""
import io
import json
import os
import sys
import time
import traceback

sys.path.insert(0, "/opt/robosim")
from episode import Episode  # noqa: E402


def png(img):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(img).save(b, format="PNG")
    return b.getvalue()


def check(line, out):
    t0 = time.time()
    task, entries = line["task"], line.get("entries")
    entry = entries[0] if entries else {"seed": 0}
    r = {"id": line["id"]}
    ep = Episode(task, entry)
    r["success0"] = bool(ep._check_success())
    info = ep.handle({"op": "info"}) if hasattr(ep, "handle") else {}
    r["arms"] = (info or {}).get("arms") if isinstance(info, dict) else None
    cams = list(task.get("cameras") or [])
    os.makedirs(out, exist_ok=True)
    for c in cams:
        img = ep.render(c)
        img = img[0] if isinstance(img, tuple) else img
        open(os.path.join(out, "%s_%s.png" % (line["id"], c)), "wb").write(png(img))
    r["cams"] = cams
    # a few motion commands, when the episode has the motion layer
    if hasattr(ep, "MOTION") and ep.MOTION.get("arms"):
        arm = ep.MOTION["arms"][0]
        for cmd in ({"op": "move", "arm": arm, "dz": 0.03}, {"op": "move", "arm": arm, "dz": -0.03},
                    {"op": "wait", "steps": 2}):
            if cmd["op"] == "move" and not ep.MOTION.get("lin_step"):
                continue
            ep.handle(cmd)
    r["steps"] = getattr(ep, "steps", None)
    r["success_after"] = bool(ep._check_success())
    r["ok"] = not r["success0"]
    r["sec"] = round(time.time() - t0, 1)
    return r


def main():
    path, out = sys.argv[1], sys.argv[2]
    want = set(sys.argv[3:])
    for raw in open(path):
        line = json.loads(raw)
        if want and line["id"] not in want:
            continue
        try:
            r = check(line, out)
        except Exception as e:  # noqa: BLE001
            r = {"id": line["id"], "ok": False, "error": "%s: %s" % (type(e).__name__, e),
                 "trace": traceback.format_exc()[-1500:]}
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # some simulators (Isaac Sim) do not return from interpreter shutdown
