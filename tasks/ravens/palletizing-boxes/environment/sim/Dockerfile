# The simulator sidecar: Ravens (google-research/ravens at a pinned commit, Apache-2.0) on PyBullet 3.2.7 with its
# CPU TinyRenderer, the episode pool and the HTTP server. Every Python package is pinned and installed with
# --no-deps. The Ravens source comes from GitHub's tarball of that commit (sha256-checked). Its top-level
# ravens/__init__.py only imports the learning agents (TensorFlow) and is cut to its licence header; nothing in
# the environment, tasks, assets or reward code is changed.
FROM python:3.11.18-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://deb.debian.org#$APT_MIRROR#g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/robosim/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 --no-deps -r /opt/robosim/requirements.txt
ARG RAVENS_COMMIT=4752ffab487ebd387781ad7890aa540ae2780970
ARG RAVENS_SHA256=bd5dbea7215d986677ef190183859bbae1907098c9a5df9f1ece9f5dc74367f7
RUN mkdir -p /opt/src/ravens && cd /tmp \
    && curl -fsSL --retry 5 -o ravens.tgz https://codeload.github.com/google-research/ravens/tar.gz/$RAVENS_COMMIT \
    && echo "$RAVENS_SHA256  ravens.tgz" | sha256sum -c - \
    && tar -xzf ravens.tgz -C /opt/src/ravens --strip-components 1 && rm -f ravens.tgz \
    && head -n 15 /opt/src/ravens/ravens/__init__.py > /tmp/init.py && mv /tmp/init.py /opt/src/ravens/ravens/__init__.py
ENV OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/src/ravens
RUN python3 -c "import pybullet, ravens.tasks, ravens.environments.environment; print(pybullet.__file__)"
COPY server.py base.py motion.py episode.py /opt/robosim/
RUN mkdir -p /var/log/robosim
EXPOSE 18765
CMD ["python3", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
