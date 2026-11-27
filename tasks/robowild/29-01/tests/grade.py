"""Score the episode: stop what the agent left running, end the episode in the simulator (`finish`), then read
the simulator's state. Reward 1 if the benchmark's own success check holds, else 0."""
import json
import os
import signal
import time
import urllib.request

SIM = "http://sim:18765"
OUT = "/logs/verifier"


def call(op, timeout):
    req = urllib.request.Request(SIM + "/call", data=json.dumps({"op": op}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stop_agent_processes():
    me = os.getpid()
    for p in os.listdir("/proc"):
        if p.isdigit() and int(p) != me:
            try:
                if os.stat("/proc/" + p).st_uid == 1000:
                    os.kill(int(p), signal.SIGKILL)
            except OSError:
                pass


def main():
    stop_agent_processes()
    time.sleep(1)
    reply = {}
    for attempt in range(3):
        try:
            call("finish", 1200)        # judged once at finish on some benchmarks (it can take minutes)
            reply = call("state", 120)
            break
        except Exception as e:  # noqa: BLE001
            reply = {"error": repr(e)}
            time.sleep(10)
    state = reply.get("state") or {}
    success = state.get("success") is True
    json.dump({"success": success, "state": state, "error": reply.get("error")},
              open(os.path.join(OUT, "state.json"), "w"), indent=1)
    open(os.path.join(OUT, "reward.txt"), "w").write("1" if success else "0")
    print("success" if success else "no success", reply.get("error") or "")


if __name__ == "__main__":
    main()
