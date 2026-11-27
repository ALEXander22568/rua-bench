# The simulator sidecar: CALVIN's PyBullet environment (mees/calvin_env at a pinned commit, MIT) with its CPU
# TinyRenderer, CALVIN's evaluation task checks and instruction texts (mees/calvin at a pinned commit, MIT) and
# the HTTP server. Every Python package is pinned and installed with --no-deps (gym 0.21.0, which
# calvin_env's code is written against, and antlr4-python3-runtime 4.9.3, which hydra-core 1.3 needs, only ship
# as sdists; gym's setup.py needs setuptools < 66, so the build uses setuptools 65.5.0 without build isolation).
# Both sources come from GitHub's tarball of their commit (sha256-checked). What is cut, none of it used here:
#  - tacto (the tactile sensor, a git submodule that is not in the tarball anyway) and calvin_env's tactile
#    camera; the cameras used here are the static and the gripper camera, rendered with TinyRenderer, not EGL.
#  - the meshes of tables A, B and C: only environment D is used.
#  - of mees/calvin only the evaluation sequence generator and start-state code
#    (calvin_models/calvin_agent/evaluation/{multistep_sequences,utils}.py, used by the authoring scripts in
#    dev/, never at run time), the task-check config and the instruction texts are kept; no model
#    code, no dataset.
#  - GitPython is not installed: a stub (git_stub.py) answers calvin_env's one question, its own commit hash,
#    which it only logs.
FROM python:3.11.18-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://deb.debian.org#$APT_MIRROR#g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/robosim/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 setuptools==65.5.0 wheel==0.38.4 \
    && pip install --no-cache-dir --retries 10 --timeout 120 --no-deps --no-build-isolation -r /opt/robosim/requirements.txt
ARG CALVIN_ENV_COMMIT=797142c588c21e76717268b7b430958dbd13bf48
ARG CALVIN_ENV_SHA256=a79e13f94cc262be72372115076a6d06e24efdf5d646fadeb3a5a2f2c47fdf7e
ARG CALVIN_COMMIT=fa03f01f19c65920e18cf37398a9ce859274af76
ARG CALVIN_SHA256=9d95ac234d5b8fa3581aa78020a9287476d3d9f543e656063bd4370e0b2cdfc3
RUN mkdir -p /opt/src/calvin_env /opt/src/calvin /opt/dl && cd /opt/dl \
    && curl -fsSL --retry 5 -o env.tgz https://codeload.github.com/mees/calvin_env/tar.gz/$CALVIN_ENV_COMMIT \
    && curl -fsSL --retry 5 -o calvin.tgz https://codeload.github.com/mees/calvin/tar.gz/$CALVIN_COMMIT \
    && echo "$CALVIN_ENV_SHA256  env.tgz" | sha256sum -c - && echo "$CALVIN_SHA256  calvin.tgz" | sha256sum -c - \
    && tar -xzf env.tgz -C /opt/src/calvin_env --strip-components 1 \
    && tar -xzf calvin.tgz -C /opt/dl --strip-components 1 \
       calvin-$CALVIN_COMMIT/LICENSE \
       calvin-$CALVIN_COMMIT/calvin_models/calvin_agent/evaluation/multistep_sequences.py \
       calvin-$CALVIN_COMMIT/calvin_models/calvin_agent/evaluation/utils.py \
       calvin-$CALVIN_COMMIT/calvin_models/conf/annotations/new_playtable_validation.yaml \
       calvin-$CALVIN_COMMIT/calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml \
    && mv /opt/dl/LICENSE /opt/dl/calvin_models /opt/src/calvin/ && rm -rf /opt/dl \
    && cd /opt/src/calvin_env && rm -rf tacto egl_check data/calvin_table_A data/calvin_table_B data/calvin_table_C \
    && mkdir -p /opt/stubs/git
COPY git_stub.py /opt/stubs/git/__init__.py
ENV OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/src/calvin_env:/opt/stubs
RUN python3 -c "import pybullet, quaternion, hydra, cv2, gym; from calvin_env.envs.play_table_env import PlayTableSimEnv; from calvin_env.envs.tasks import Tasks; print(pybullet.__file__)"
COPY server.py base.py motion.py episode.py /opt/robosim/
RUN mkdir -p /var/log/robosim
EXPOSE 18765
CMD ["python3", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
