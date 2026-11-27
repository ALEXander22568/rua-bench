# The simulator sidecar: gym-aloha 0.1.5 on MuJoCo 2.3.3 and dm_control 1.0.9 (the versions ACT pins; ACT's scripted
# demonstrations, which gym-aloha's scenes and tasks come from, fail on MuJoCo 3.x), CPU (OSMesa) rendering, the
# episode pool and the HTTP server. Every Python package is pinned and installed with --no-deps (imageio is left out:
# nothing imports it). Python 3.11: MuJoCo 2.3.3 has no wheels for 3.12.
FROM python:3.11.18-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://deb.debian.org#$APT_MIRROR#g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends libosmesa6 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
COPY requirements.txt /opt/robosim/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 --no-deps -r /opt/robosim/requirements.txt \
    && python3 -c "import gym_aloha.env, dm_control, mujoco; print(mujoco.__version__)"
COPY server.py base.py motion.py mjcam.py episode.py /opt/robosim/
RUN mkdir -p /var/log/robosim
EXPOSE 18765
CMD ["python3", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
