"""Export rua tasks as Harbor tasks: one task directory per (bench, task id), seed 0.

    python3 harbor/export.py OUT [BENCH ...] [--only ID ...]

Writes OUT/tasks/<bench>/<task>/ with
  task.toml                     Harbor task config (schema 1.4)
  instruction.md                prompt.md with the task's instruction
  environment/Dockerfile        `main`: the agent's container, a slim Python image with the `robo` client only
  environment/docker-compose.yaml   adds `sim` (the simulator, on an internal network only main can reach)
  environment/robo/             the robot client (agent/robo)
  environment/sim/              the simulator image: the bench's Dockerfile (or harbor/public/<bench>.Dockerfile) and
                                files, sim/*.py, the bench's upstream LICENSE, and this task's task.json + pool.json
  tests/test.sh, tests/grade.py the verifier: ends the episode in the simulator and reads its official success check
Benches without a bench.json are skipped. The task's files are COPYed last in the sim Dockerfile, so every task of a
bench shares the image layers above them.
"""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUA = os.path.dirname(HERE)
PUBLIC = os.path.join(HERE, "public")

# Benches whose sim image is not yet buildable from public sources only.
NOT_PUBLIC = {"robodojo": "its robot server (robo-server) is not published"}

MAIN_DOCKERFILE = """\
# The agent's container: a slim Python image with the robot client only. The simulator runs in the `sim` service
# (environment/sim/, on an internal network); this image has no simulator, no scene data and no episode list.
FROM python:3.12.13-slim@sha256:cab2dbf575e971934a81e4622f5aba17aa7929719bd7e31033a3a83b97fd0464
RUN pip install --no-cache-dir --retries 10 --timeout 120 numpy==2.1.3 pillow==11.0.0
COPY robo/ /opt/rua/robo/
ENV PYTHONPATH=/opt/rua ROBOSIM=http://sim:18765 ROBO_OBS=/app/obs PYTHONUNBUFFERED=1
RUN printf '#!/bin/sh\\nexec python3 -m robo.cli "$@"\\n' > /usr/local/bin/robo && chmod 755 /usr/local/bin/robo \\
    && chmod -R a+rX /opt/rua \\
    && useradd -m -u 1000 -s /bin/bash agent && mkdir -p /app/obs && chown -R agent:agent /app
WORKDIR /app
"""

TEST_SH = """\
#!/bin/sh
# Runs as root in the agent's container after the agent has stopped.
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt
exec python3 /tests/grade.py
"""

GRADE_PY = '''\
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
'''

INFO = {
    "aloha": ("ALOHA", "bimanual ViperX arms", ["mujoco", "bimanual"]),
    "calvin": ("CALVIN", "a Franka arm", ["pybullet", "long-horizon"]),
    "liberopro2": ("LIBERO-Pro 2.0", "a Franka arm", ["mujoco", "robosuite"]),
    "metaworld": ("Meta-World", "a Sawyer arm", ["mujoco"]),
    "ravens": ("Ravens", "a UR5 arm with a suction cup", ["pybullet", "pick-and-place"]),
    "robocasa": ("RoboCasa", "a mobile Franka arm in a kitchen", ["mujoco", "mobile-manipulation"]),
    "robodojo": ("RoboDojo", "bimanual ARX X5 arms", ["isaac-sim", "bimanual"]),
    "robosuite": ("robosuite", "one or two Franka arms", ["mujoco"]),
    "robowild": ("RoboWild", "a mobile robot in a household scene", ["isaac-sim", "mobile-manipulation"]),
    "vima": ("VIMA-Bench", "a UR5 arm with a suction cup", ["pybullet", "multimodal-prompt"]),
    "mikasa": ("MIKASA-Robo", "a Franka arm", ["maniskill", "memory"]),
    "automate": ("AutoMate", "a Franka arm", ["isaac-lab", "assembly", "industrial"]),
}


SIMULATOR = {"aloha": "MuJoCo", "calvin": "PyBullet", "liberopro2": "MuJoCo (robosuite)", "metaworld": "MuJoCo",
             "ravens": "PyBullet", "robocasa": "MuJoCo (robosuite)", "robodojo": "Isaac Sim", "robosuite": "MuJoCo",
             "robowild": "Isaac Sim", "vima": "PyBullet", "mikasa": "SAPIEN (ManiSkill 3)", "automate": "Isaac Sim (Isaac Lab)"}


def write_readme(out, counts):
    rows = []
    for b in sorted(counts, key=lambda k: INFO.get(k, (k,))[0].lower()):
        conf = json.load(open(os.path.join(RUA, "benches", b, "bench.json")))
        rows.append("| %s | %s | %d | %s |" % (INFO.get(b, (b,))[0], SIMULATOR.get(b, ""), counts[b],
                                            "yes" if conf.get("gpu") else "no"))
    text = open(os.path.join(HERE, "README.md.tmpl")).read()
    text = text.replace("{n_total}", str(sum(counts.values()))).replace("{n_bench}", str(len(counts)))
    open(os.path.join(out, "README.md"), "w").write(text.replace("{table}", "\n".join(rows)))
    shutil.copy2(os.path.join(HERE, "LICENSE"), os.path.join(out, "LICENSE"))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def toml_str(s):
    return json.dumps(s, ensure_ascii=False)


def sim_dockerfile(bench):
    """The bench's sim Dockerfile, public variant first; `# @include FILE` lines are replaced by that file."""
    p = os.path.join(PUBLIC, bench + ".Dockerfile")
    src = open(p).read() if os.path.exists(p) else open(os.path.join(RUA, "benches", bench, "Dockerfile")).read()
    out = []
    for line in src.splitlines():
        m = re.match(r"#\s*@include\s+(\S+)\s*$", line)
        out.append(open(os.path.join(PUBLIC, m.group(1))).read().rstrip("\n") if m else line)
    text = "\n".join(out) + "\n"
    if re.search(r"^FROM\s+(\$\{?BASE|robodojo-|train-|rua-)", text, re.M):
        raise SystemExit("%s: sim Dockerfile starts FROM a local image; add harbor/public/%s.Dockerfile" % (bench, bench))
    return text + "\n# ---- this task's episode (last, so all tasks of the bench share the layers above) ----\n" \
                  "COPY task.json pool.json /opt/robosim/\n"


def compose(bench, conf, hf_secret=False):
    lines = ["services:",
             "  main:",
             "    networks: [default, simnet]",
             "    depends_on:",
             "      sim:",
             "        condition: service_healthy",
             "  sim:",
             "    build:",
             "      context: ./sim"] + (["      secrets: [hf_token]"] if hf_secret else []) + [
             "    init: true",
             "    networks: [simnet]",
             "    cpus: %s" % conf.get("cpus", 4),
             "    mem_limit: %s" % conf.get("mem", "8g"),
             "    shm_size: %s" % conf.get("shm", "2g"),
             "    healthcheck:",
             "      test: [\"CMD\", \"python3\", \"-c\", \"import urllib.request; "
             "urllib.request.urlopen('http://127.0.0.1:18765/health', timeout=3)\"]",
             "      interval: 10s",
             "      timeout: 5s",
             "      start_period: %ds" % (3600 if conf.get("gpu") else 600),
             "      retries: 30"]
    if conf.get("gpu"):
        lines += ["    deploy:",
                  "      resources:",
                  "        reservations:",
                  "          devices:",
                  "            - driver: nvidia",
                  "              # the GPU for the simulator: set RUA_GPU to pick another one",
                  "              device_ids: [\"${RUA_GPU:-0}\"]",
                  "              capabilities: [gpu, compute, utility, graphics, video, display]"]
    lines += ["networks:",
              "  default: {}",
              "  simnet:",
              "    internal: true"]
    if hf_secret:
        lines += ["secrets:",
                  "  hf_token:",
                  "    # optional: a Hugging Face token for the asset download",
                  "    environment: HF_TOKEN"]
    return "\n".join(lines) + "\n"


def task_toml(bench, tid, conf, name):
    label, robot, kw = INFO.get(bench, (bench, "a robot", []))
    gpu = conf.get("gpu")
    return "\n".join([
        'schema_version = "1.4"',
        'artifacts = [{ service = "sim", source = "/var/log/robosim", destination = "robosim" }]',
        "",
        "[task]",
        "name = %s" % toml_str(name),
        "description = %s" % toml_str("%s task %s: control %s through the `robo` command line tool, from RGB "
                                      "images only" % (label, tid, robot)),
        "keywords = %s" % json.dumps(["robotics", "embodied", "robot-use", "rgb", slug(label)] + kw),
        "",
        "[metadata]",
        "benchmark = %s" % toml_str(label),
        "benchmark_task = %s" % toml_str(tid),
        "seed = 0",
        "sim_gpu = %s" % ("true" if gpu else "false"),
        "",
        "[agent]",
        "timeout_sec = 10800.0",
        'user = "agent"',
        "",
        "[environment]",
        "build_timeout_sec = %s" % ("10800.0" if gpu else "5400.0"),
        "cpus = 2",
        "memory_mb = 4096",
        "storage_mb = 10240",
        'network_mode = "public"',
        "",
        "[verifier]",
        "timeout_sec = 1800.0",
        'environment_mode = "shared"',
        'user = "root"',
        ""])


def export_task(out, bench, conf, prompt, t, sim_files, dockerfile):
    tid = t["id"]
    d = os.path.join(out, "tasks", bench, slug(tid))
    if os.path.exists(d):
        shutil.rmtree(d)
    env = os.path.join(d, "environment")
    sim = os.path.join(env, "sim")
    os.makedirs(sim)
    os.makedirs(os.path.join(d, "tests"))
    shutil.copytree(os.path.join(RUA, "agent", "robo"), os.path.join(env, "robo"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    open(os.path.join(env, "Dockerfile"), "w").write(MAIN_DOCKERFILE)
    open(os.path.join(env, "docker-compose.yaml"), "w").write(compose(bench, conf, hf_secret="id=hf_token" in dockerfile))
    for src in sim_files:
        shutil.copy2(src, os.path.join(sim, os.path.basename(src)))
    open(os.path.join(sim, "Dockerfile"), "w").write(dockerfile)
    entries = t.get("entries")
    json.dump(t["task"], open(os.path.join(sim, "task.json"), "w"), indent=1)
    json.dump([entries[0] if entries else {"seed": 0}], open(os.path.join(sim, "pool.json"), "w"), indent=1)
    instruction = t.get("prompt_instruction") or t["task"]["instruction"]
    open(os.path.join(d, "instruction.md"), "w").write(prompt.format(instruction=instruction).rstrip("\n") + "\n")
    name = "rua-bench/%s-%s" % (bench, slug(tid))
    open(os.path.join(d, "task.toml"), "w").write(task_toml(bench, tid, conf, name))
    open(os.path.join(d, "tests", "test.sh"), "w").write(TEST_SH)
    os.chmod(os.path.join(d, "tests", "test.sh"), 0o755)
    open(os.path.join(d, "tests", "grade.py"), "w").write(GRADE_PY)
    return d


def bench_sim_files(bench):
    bdir = os.path.join(RUA, "benches", bench)
    files = []
    for f in sorted(os.listdir(bdir)):
        p = os.path.join(bdir, f)
        if os.path.isfile(p) and f not in ("bench.json", "tasks.jsonl", "Dockerfile") and not f.startswith("."):
            files.append(p)
    files += [os.path.join(RUA, "sim", f) for f in sorted(os.listdir(os.path.join(RUA, "sim"))) if f.endswith(".py")]
    if not os.path.exists(os.path.join(bdir, "LICENSE")):
        raise SystemExit("%s: no upstream LICENSE" % bench)
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("benches", nargs="*")
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--include-not-public", action="store_true")
    a = p.parse_args()
    # the prompt: the same as rua's, without naming one agent's file tool
    prompt = open(os.path.join(RUA, "prompt.md")).read().replace("open them with the Read tool", "open them")
    benches = a.benches or sorted(b for b in os.listdir(os.path.join(RUA, "benches"))
                                  if os.path.exists(os.path.join(RUA, "benches", b, "bench.json")))
    counts = {}
    for b in benches:
        if b in NOT_PUBLIC and not a.include_not_public:
            print("skip %s: %s" % (b, NOT_PUBLIC[b]))
            continue
        conf = json.load(open(os.path.join(RUA, "benches", b, "bench.json")))
        files = bench_sim_files(b)
        dockerfile = sim_dockerfile(b)
        # only what the simulator image uses, and the upstream license
        files = [f for f in files if os.path.basename(f) == "LICENSE" or os.path.basename(f) in dockerfile]
        n = 0
        for raw in open(os.path.join(RUA, "benches", b, "tasks.jsonl")):
            t = json.loads(raw)
            if a.only and t["id"] not in a.only:
                continue
            export_task(a.out, b, conf, prompt, t, files, dockerfile)
            n += 1
        counts[b] = n
        print("%s: %d tasks" % (b, n))
    print("total %d tasks" % sum(counts.values()))
    if not a.only:
        write_readme(a.out, counts)


if __name__ == "__main__":
    sys.exit(main())
