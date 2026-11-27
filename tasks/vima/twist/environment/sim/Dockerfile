# The simulator sidecar: VIMA-Bench (vimalabs/VimaBench at a pinned commit, MIT) on PyBullet 3.2.7 with its CPU
# TinyRenderer, the episode pool and the HTTP server. Every Python package is pinned and installed with --no-deps
# (gym 0.21.0, which VIMA-Bench pins, only ships as an sdist whose setup.py needs setuptools < 66, so the build
# uses setuptools 65.5.0 without build isolation). The VIMA-Bench source comes from GitHub's tarball of that
# commit (sha256-checked). Two cuts, none in the environment, task or success code:
#  - torch and kornia are not installed. vima_bench/tasks/utils/misc_utils.py imports both at the top, but only
#    image helpers that the simulator and the four tasks used here never call need them (as does the prompt
#    renderer's image path, which is not used). Two stub modules stand in: `import torch` succeeds, and any
#    attribute of it raises ImportError naming the stub, so a call that did need torch would fail loudly.
#  - the README images (images/) are deleted. The textures and the Google Scanned Objects meshes are kept: the
#    official test partitions use textured colours (granite, tiger, checkerboard, ...).
FROM python:3.11.18-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://deb.debian.org#$APT_MIRROR#g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/robosim/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 setuptools==65.5.0 wheel==0.38.4 \
    && pip install --no-cache-dir --retries 10 --timeout 120 --no-deps --no-build-isolation -r /opt/robosim/requirements.txt
ARG VIMA_COMMIT=97e0af11e126fd477c9d81eeabfb6c739021c680
ARG VIMA_SHA256=3cefd19d994392b90cb67e261411ae9856a6bc4c6b23906a49a863aea3fd6a4b
RUN mkdir -p /opt/src/vima && cd /tmp \
    && curl -fsSL --retry 5 -o vima.tgz https://codeload.github.com/vimalabs/VimaBench/tar.gz/$VIMA_COMMIT \
    && echo "$VIMA_SHA256  vima.tgz" | sha256sum -c - \
    && tar -xzf vima.tgz -C /opt/src/vima --strip-components 1 && rm -f vima.tgz \
    && cd /opt/src/vima && rm -rf images \
    && mkdir -p /opt/stubs/torch /opt/stubs/kornia \
    && for m in torch kornia; do printf '%s\n' \
       "\"\"\"Stub: $m is not installed in this image (the VIMA-Bench simulator does not need it).\"\"\"" \
       "def __getattr__(name):" \
       "    raise ImportError('$m.%s: $m is a stub in this image' % name)" > /opt/stubs/$m/__init__.py; done
ENV OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/src/vima:/opt/stubs
RUN python3 -c "import pybullet, vima_bench; from vima_bench.env.base import VIMAEnvBase; print(pybullet.__file__)"
COPY server.py base.py motion.py episode.py /opt/robosim/
RUN mkdir -p /var/log/robosim
EXPOSE 18765
CMD ["python3", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
