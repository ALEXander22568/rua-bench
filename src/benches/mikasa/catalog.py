"""Write tasks.jsonl for the MIKASA-Robo VLA memory tasks (upstream CognitiveAISystems/MIKASA-Robo at 509b875f).

The task list is upstream's VLA set: the 90 envs of mikasa_robo_vla_envs.csv, which are also the keys of
VLA_WRAPPER_CONFIGS in mikasa_robo_suite/vla/utils/apply_wrappers.py (copied here as dev/mikasa_robo_vla_envs.csv).
Each line keeps upstream's own facts for its env, read from the built image by dev/probe_envs.py at seed 0
(dev/env_facts.jsonl):
  instruction   the env's language_instruction from reset info (for most envs the CSV text; Rotate* fill in the
                seed's angle)
  max_steps     the registered max_episode_steps (the CSV's "Max Length" column differs for one env,
                FindImposterShapeAndColor5x3: CSV 25, registered 40; the registered value is what the env enforces)
  noop_phase    the env's apply_mikasa_vla_wrappers stack has CurriculumPhaseNoopActionWrapper
Cameras are the two sensor cameras an upstream policy sees (front = base_camera, wrist = hand_camera).
    python3 catalog.py > tasks.jsonl
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DROP = {}          # env id -> reason; filled only for envs that cannot work through the robot-use API


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "dev", "mikasa_robo_vla_envs.csv")), delimiter=";"))
    facts = {}
    for raw in open(os.path.join(HERE, "dev", "env_facts.jsonl")):
        f = json.loads(raw)
        facts[f["env"]] = f
    for r in rows:
        env = r["Name"]
        if env in DROP:
            continue
        f = facts[env]
        if f.get("error"):
            raise SystemExit("%s failed in the probe: %s" % (env, f["error"]))
        task = {"env": env, "instruction": f["instruction"], "max_steps": f["max_episode_steps"],
                "control_freq": 20, "image_size": 256, "noop_phase": bool(f["noop_phase"]),
                "cameras": {"front": "base_camera", "wrist": "hand_camera"},
                "memory_type": r["Memory Type"], "horizon": r["Horizon Split"]}
        tid = env[:-len("-VLA-v0")]
        print(json.dumps({"id": tid, "task": task, "entries": [{"seed": 0}]}))


if __name__ == "__main__":
    main()
