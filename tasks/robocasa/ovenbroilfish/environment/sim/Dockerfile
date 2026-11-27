# The simulator sidecar for all RoboCasa 1.0.1 tasks: robosuite (pinned master commit) + robocasa v1.0.1
# (pinned commit) on MuJoCo 3.3.1 with CPU (OSMesa) rendering, and the HTTP server. Python packages are pinned
# and installed with --no-deps. The kitchen assets are the six packs RoboCasa's own
# scripts/download_kitchen_assets.py --type all fetches (textures, AI-generated textures, LightWheel fixtures,
# Objaverse / AI-generated / LightWheel objects), unpacked where that script unpacks them, so every task's
# object and fixture registry is complete inside the image. Task and seed come in at run time (task.json).
FROM python:3.11.18-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://deb.debian.org#$APT_MIRROR#g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends libosmesa6 libgl1 libglib2.0-0 curl ca-certificates unzip \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/robosim/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 --no-deps -r /opt/robosim/requirements.txt
ARG ROBOSUITE_COMMIT=5ce6643f3092639d08f7b0f90ed1c6a84f50552c
ARG ROBOSUITE_SHA256=24330cf5265effb1b5733c7ea2afda0e68899abe4b3c3de39e40b7db2b1b432e
ARG ROBOCASA_COMMIT=7bfc60c9d26c02506d4265cbe0e86b35e6e25d42
ARG ROBOCASA_SHA256=8c0585e27c8f85eb9d4aae9d663e526557861bcf85bac8a68d4202256e12f549
RUN mkdir -p /opt/src/robosuite /opt/src/robocasa && cd /tmp \
    && curl -fsSL --retry 5 -o robosuite.tgz https://codeload.github.com/ARISE-Initiative/robosuite/tar.gz/$ROBOSUITE_COMMIT \
    && echo "$ROBOSUITE_SHA256  robosuite.tgz" | sha256sum -c - \
    && tar -xzf robosuite.tgz -C /opt/src/robosuite --strip-components 1 \
    && curl -fsSL --retry 5 -o robocasa.tgz https://codeload.github.com/robocasa/robocasa/tar.gz/$ROBOCASA_COMMIT \
    && echo "$ROBOCASA_SHA256  robocasa.tgz" | sha256sum -c - \
    && tar -xzf robocasa.tgz -C /opt/src/robocasa --strip-components 1 \
    && rm -f robosuite.tgz robocasa.tgz
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# The asset packs (Box links from robocasa's models/assets/box_links/box_links_assets.json), fetched in parallel,
# size-checked against the published zip sizes, unpacked as download_kitchen_assets.py does, zips deleted.
RUN set -e; A=/opt/src/robocasa/robocasa/models/assets; B=https://utexas.box.com/shared/static; mkdir -p $A/objects /tmp/z; \
    get() { curl -fsSL --retry 10 --retry-all-errors --connect-timeout 30 -o /tmp/z/$1.zip $B/$2.zip \
            && test "$(stat -c %s /tmp/z/$1.zip)" = "$3" || { echo "download failed: $1"; exit 1; }; }; \
    get textures 4i85ileasdvstmlln5sbvzptz7keuoy1 543180421 & \
    get generative_textures ebaad09k82tmfmlq6ohdkmrh8izl9vn5 1184675536 & \
    get fixtures idbncsadpnaz1jfl4i6m8qejawk7p9pi 529745465 & \
    get objaverse 03eionyo8fk3a9dsksq9jb8du5lqfw8h 2163884721 & \
    get aigen_objs nwi1vrn5pgbo95kushkasa3nx1i012ff 5773223039 & \
    get lightwheel vckqvvkh1z8t69k8qcpcmee6k66stii4 791939656 & \
    for j in 1 2 3 4 5 6; do wait -n; done; \
    for z in textures generative_textures fixtures; do unzip -q -o /tmp/z/$z.zip -d $A; done; \
    for z in objaverse aigen_objs lightwheel; do unzip -q -o /tmp/z/$z.zip -d $A/objects; done; \
    rm -rf /tmp/z; du -sh $A/* $A/objects/*
# NUMBA_OPT=0: llvmlite 0.44's optimiser crashes on some CPUs while compiling robosuite's transform helpers;
# without optimisation the same functions compile and give the same results, a little slower.
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 NUMBA_OPT=0 \
    PYTHONPATH=/opt/src/robosuite:/opt/src/robocasa
RUN python3 -c "import robosuite, robocasa, mujoco; print(robosuite.__version__, mujoco.__version__)"
COPY server.py base.py motion.py mjcam.py episode.py check_tasks.py /opt/robosim/
RUN mkdir -p /var/log/robosim
EXPOSE 18765
CMD ["python3", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
