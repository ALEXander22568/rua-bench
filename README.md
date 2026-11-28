# rua-bench

Robot-use tasks for coding agents, packaged as [Harbor](https://github.com/laude-institute/harbor) tasks.

In every task an agent controls a simulated robot through one command line tool, `robo`. It sees RGB camera images and the robot's own gripper readings. It gets no object poses, no depth and no camera calibration. Motion commands are metric and per arm: move, move_to, rotate, gripper, home and wait. The simulator plans and executes each one, then returns the new state. Robots that only have motion primitives get pick_place or push instead. Each episode has the benchmark's official step limit. The score is the benchmark's own success check.

1069 tasks from 11 benchmarks:

| Benchmark | Simulator | Tasks | GPU for the simulator |
|---|---|---:|---|
| ALOHA | MuJoCo | 2 | no |
| CALVIN | PyBullet | 34 | no |
| LIBERO-Pro 2.0 | MuJoCo (robosuite) | 130 | no |
| Meta-World | MuJoCo | 50 | no |
| MIKASA-Robo | SAPIEN (ManiSkill 3) | 90 | yes |
| Ravens | PyBullet | 15 | no |
| RoboCasa | MuJoCo (robosuite) | 317 | no |
| RoboDojo | Isaac Sim | 54 | yes |
| robosuite | MuJoCo | 19 | no |
| RoboWild | Isaac Sim | 341 | yes |
| VIMA-Bench | PyBullet | 17 | no |

## Running a task

You need Docker with Compose v2 and Harbor. The benchmarks with a GPU simulator also need an NVIDIA GPU and the NVIDIA Container Toolkit.

```bash
uv tool install harbor
harbor run -p tasks/robosuite/lift -a claude-code -m <model>
harbor run -p tasks/robocasa -a codex -m <model> -n 4      # every task of one benchmark
```

The first run of a benchmark builds its simulator image. That takes a few minutes for the MuJoCo and PyBullet benchmarks. RoboWild and RoboDojo, on Isaac Sim, take an hour or more and download about 18 GB and 10 GB of assets from Hugging Face, respectively. Set `HF_TOKEN` before the build to avoid the rate limit on anonymous downloads. Later tasks of the same benchmark reuse those image layers. A GPU simulator uses GPU 0. Set `RUA_GPU` to pick another one:

```bash
RUA_GPU=2 harbor run -p tasks/robowild/01-01 -a claude-code -m <model>
```

## Task layout

```
tasks/<benchmark>/<task>/
  task.toml                     Harbor config: time limits, the agent runs as the non-root user `agent`
  instruction.md                the prompt
  environment/Dockerfile        the agent's container: Python and the `robo` client, nothing else
  environment/docker-compose.yaml   adds the `sim` service on an internal network that only the agent's container reaches
  environment/sim/              the simulator image: upstream benchmark at pinned versions, the robot server, this task's episode
  tests/                        the verifier: ends the episode, then reads the simulator's success check
```

The simulator keeps all state. The agent's container has no scene data, no episode list and no success check. After the agent stops, the verifier sends `finish` to the simulator and writes reward 1 if the benchmark's success check holds, else 0. The simulator's log, `result.json` and `calls.jsonl`, comes back as a trial artifact.

## The robot interface

```
robo info                                  instruction, arms, cameras, step limit, motion limits
robo state                                 gripper poses, step count, success, done, last command's feedback
robo show [CAMERA ...]                     save camera images under /app/obs and print the PNG paths
robo move [--arm A] [--dx M] [--dy M] [--dz M]          translate the gripper (world frame, metres)
robo move_to [--arm A] X Y Z                            move the gripper to a world position (metres)
robo rotate [--arm A] [--roll D] [--pitch D] [--yaw D] [--frame world|tool]   turn the gripper (degrees)
robo gripper [--arm A] VALUE               0 closed .. 1 fully open
robo home [--arm A|all]                    back to the starting pose
robo wait [STEPS]                          hold still for some control steps
robo finish                                end the episode now
robo pick_place --pick X Y Z --place X Y Z [--yaw D]      (robots with motion primitives only)
robo push --start X Y --end X Y                         (robots with motion primitives only)
robo call OP [KEY=VALUE ...]               other commands listed by `robo info`, e.g. a mobile base
```

The same calls are available in Python as `from robo import robo`.

## Source

`src/` holds what generates `tasks/`:

- `src/benches/<benchmark>/`: the simulator image (`Dockerfile`), the adapter that runs one task of the benchmark behind the robot interface (`episode.py`), the script that lists the benchmark's tasks (`catalog.py`, writes `tasks.jsonl`) and the upstream `LICENSE`.
- `src/sim/`: the robot server that all benchmarks share. It serves the robot interface over HTTP and turns each motion command into the benchmark's own control steps.
- `src/agent/robo/`: the `robo` client.
- `src/harbor/`: the exporter. The RoboWild and RoboDojo simulator images are in `src/harbor/public/`.

To rebuild every task after a change:

```bash
python3 src/harbor/export.py .
```

## Licenses

The code in `src/` and the task packaging are under the Apache License 2.0 (`LICENSE`). Each task's `environment/sim/LICENSE` is the license of the upstream benchmark. Its code and assets are downloaded at build time from the upstream sources, at the versions pinned in `environment/sim/Dockerfile`. Building an Isaac Sim image accepts the NVIDIA Omniverse License.
