# The simulator sidecar: LIBERO-Pro 2.0 (official release d1933228 on Hugging Face) with CPU (OSMesa) rendering, the
# episode pool and the HTTP server. libero_90 (not part of the LIBERO-Pro 2.0 release) uses the BDDL and init-state
# files of upstream LIBERO at commit 8f1084e3, pinned by sha256, on the same simulator.
FROM ubuntu:22.04@sha256:9abcaffc92a5279fff3a6a41635c0800ea33e528425fb389658806476e7defde
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl unzip libosmesa6 libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /usr/local/bin/micromamba \
      https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64 \
    && chmod +x /usr/local/bin/micromamba
ARG HF=https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Eval/resolve/d1933228f8be59f5d8fa1d8e2e251b463dfb64bc
WORKDIR /opt/lp2src
RUN curl -fsSL -o evaluation.zip $HF/evaluation.zip \
    && echo "473def4e586eeee7e413092e93205d602c45551623746a5fc05893812acc1db2  evaluation.zip" | sha256sum -c \
    && unzip -q evaluation.zip && rm evaluation.zip
RUN micromamba create -y -p /opt/lp2 -f LIBERO-Pro-evaluation/environment.yml && micromamba clean -a -y
ENV PATH=/opt/lp2/bin:$PATH
RUN /opt/lp2/bin/python -m pip install --no-cache-dir -r LIBERO-Pro-evaluation/requirements-lock.txt \
    && /opt/lp2/bin/python -m pip install --no-cache-dir --no-build-isolation --no-deps \
         -e ./LIBERO-Pro-evaluation/simulator-source -e ./LIBERO-Pro-evaluation/service-source
RUN curl -fsSL -o assets.zip $HF/assets.zip \
    && echo "1d9b1a256708b3e1906cd2730bdf980ff96a38930ae297c3cf950be794a04c08  assets.zip" | sha256sum -c \
    && unzip -q assets.zip -d LIBERO-Pro-evaluation/simulator-source/libero/libero && rm assets.zip
ENV LP2=/opt/lp2src/LIBERO-Pro-evaluation
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
    LIBERO_PRO_ROOT=$LP2/simulator-source LIBERO_CONFIG_PATH=/opt/lp2cfg \
    LIBERO_REMOTE_TASK_MANIFEST=$LP2/service-source/assets/task_manifest.json \
    LIBERO_REMOTE_BDDL_ROOT=$LP2/service-source/assets/bddl/libero-pro2.0-1680-v1 \
    PYTHONUNBUFFERED=1
RUN mkdir -p /opt/lp2cfg && printf 'assets: "%s"\nbddl_files: "%s"\nbenchmark_root: "%s"\ndatasets: "%s"\ninit_states: "%s"\n' \
      $LP2/simulator-source/libero/libero/assets $LIBERO_REMOTE_BDDL_ROOT $LP2/simulator-source/libero/libero \
      $LP2/simulator-source/libero/datasets $LP2/simulator-source/libero/libero/init_files > /opt/lp2cfg/config.yaml
# conda's libglapi clashes with the system libOSMesa; load the system one first.
ENV LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libglapi.so.0
# libero_90: upstream LIBERO BDDL + init states (init states go where the simulator's suite looks for them)
COPY libero90.sha256 /opt/lp2src/libero90/libero90.sha256
RUN cd /opt/lp2src/libero90 \
    && B=https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/8f1084e3132a39270c3a13ebe37270a43ece2a01 \
    && awk '{print $2}' libero90.sha256 | while read p; do mkdir -p "$(dirname "$p")" \
         && curl -fsSL --retry 5 -o "$p" "$B/$p"; done \
    && sha256sum -c --quiet libero90.sha256 \
    && cp -r libero/libero/init_files/libero_90 $LP2/simulator-source/libero/libero/init_files/libero_90
ENV OMP_NUM_THREADS=1
COPY server.py base.py motion.py mjcam.py episode.py /opt/robosim/
RUN mkdir -p /var/log/robosim
WORKDIR /opt/robosim
EXPOSE 18765
CMD ["python3", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
