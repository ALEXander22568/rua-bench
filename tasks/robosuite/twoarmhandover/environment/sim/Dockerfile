# The simulator sidecar: robosuite 1.5.2 on MuJoCo with CPU (OSMesa) rendering, the episode pool and the
# HTTP server. Every Python package the run needs is pinned and installed with --no-deps (optional upstream extras such as mink are left out).
FROM python:3.12.13-slim@sha256:cab2dbf575e971934a81e4622f5aba17aa7929719bd7e31033a3a83b97fd0464
ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://deb.debian.org#$APT_MIRROR#g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends libosmesa6 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/robosim/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 --no-deps -r /opt/robosim/requirements.txt \
    && python3 -c "import robosuite, mujoco; print(robosuite.__version__, mujoco.__version__)"
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
COPY server.py base.py motion.py mjcam.py episode.py /opt/robosim/
RUN mkdir -p /var/log/robosim
EXPOSE 18765
CMD ["python3", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
