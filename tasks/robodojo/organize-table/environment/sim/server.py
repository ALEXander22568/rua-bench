"""The simulator sidecar: one episode behind a small HTTP API.

On start it draws one episode from /opt/robosim/pool.json, builds the scene with the task's simulator adapter
(episode.py) and serves

    GET  /health            200 once the scene is built
    POST /call  {"op": ...} info | state | image | finish, and the motion commands (move, move_to, rotate,
                gripper, home, wait) or the task's motion primitives (see the robo client in the main container)

The simulation only advances on motion commands. There is no reset and no way to read object poses. Every call is logged
to /var/log/robosim/calls.jsonl and the outcome to /var/log/robosim/result.json (rewritten after every motion command).
"""
import json
import os
import secrets
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from episode import Episode  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = "/var/log/robosim"
PORT = int(os.environ.get("ROBOSIM_PORT", "18765"))
MAX_BODY = 8192

EP = None          # the Episode, once built
META = {}          # what was drawn (kept in the sidecar; never sent to the client)
COUNTS = {}


def write_json(name, value):
    tmp = os.path.join(LOG, "." + name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1)
    os.replace(tmp, os.path.join(LOG, name))


def write_result():
    write_json("result.json", {"episode": META, "steps": EP.steps, "max_steps": EP.max_steps,
                               "success": bool(EP.success), "done": bool(EP.done), "calls": COUNTS,
                               "instruction": EP.instruction, "updated": time.time()})


def log_call(entry):
    with open(os.path.join(LOG, "calls.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, value):
        raw = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200 if EP is not None else 503, {"ready": EP is not None})
        else:
            self.reply(404, {"error": "unknown path"})

    def do_POST(self):
        if self.path != "/call":
            return self.reply(404, {"error": "unknown path"})
        if EP is None:
            return self.reply(503, {"error": "the scene is still being built"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                raise ValueError("request body must be 1..%d bytes" % MAX_BODY)
            msg = json.loads(self.rfile.read(size))
            if not isinstance(msg, dict):
                raise ValueError("request must be a JSON object")
        except (ValueError, UnicodeError) as e:
            return self.reply(400, {"error": str(e)})
        op = msg.get("op")
        COUNTS[str(op)] = COUNTS.get(str(op), 0) + 1
        before = EP.steps
        try:
            out = EP.handle(msg)
        except (ValueError, TypeError, KeyError) as e:
            out = {"error": str(e)}
        except Exception as e:   # a simulator fault: report it, keep serving
            traceback.print_exc()
            out = {"error": "simulator error: %s" % e}
        entry = {"t": round(time.time(), 3), "op": op, "step": EP.steps}
        if EP.advancing(op):
            entry.update(args={k: v for k, v in msg.items() if k != "op"}, advanced=EP.steps - before,
                         success=bool(EP.success), done=bool(EP.done))
        elif op == "image":
            entry.update(camera=msg.get("camera"))
        if "error" in out:
            entry["error"] = out["error"]
        log_call(entry)
        if EP.advancing(op):
            write_result()
        code = 200 if "error" not in out else (409 if out.get("kind") == "episode_over" else 400)
        self.reply(code, out)

    def log_message(self, *args):
        pass


def draw(pool):
    forced = os.environ.get("ROBOSIM_EPISODE")      # for authoring runs only; the agent cannot set it
    k = int(forced) if forced not in (None, "") else secrets.randbelow(len(pool))
    return k, pool[k]


def main():
    global EP
    os.makedirs(LOG, exist_ok=True)
    task = json.load(open(os.path.join(HERE, "task.json")))
    pool = json.load(open(os.path.join(HERE, "pool.json")))
    k, e = draw(pool)
    # The record names the drawn entry; bulky fields (a stored scene model or state) are left out of it, they
    # stay in pool.json under the same index.
    META.update(index=k, pool_size=len(pool),
                **{x: v for x, v in e.items() if len(json.dumps(v)) <= 2000})
    t0 = time.time()
    # Build the scene first, then serve from this same thread (the offscreen GL context belongs to it).
    # Until the server is up, the compose healthcheck fails and main waits.
    EP = Episode(task, e)
    META["build_s"] = round(time.time() - t0, 1)
    write_result()
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
