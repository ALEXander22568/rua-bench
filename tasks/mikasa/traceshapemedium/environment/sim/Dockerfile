# The simulator sidecar for MIKASA-Robo (memory tasks, VLA set): ManiSkill 3.0.0b15 / SAPIEN 3.0.0b1 on the CPU physics
# backend, rendered with Vulkan on the NVIDIA GPU the container is given (for example docker --gpus device=N).
# Upstream code: github.com/CognitiveAISystems/MIKASA-Robo at commit 509b875f (main, 2026-06-30); only the package
# directory mikasa_robo_suite/vla (the environments) and the LICENSE are kept from its source archive.
FROM python:3.11.13-slim@sha256:9bffe4353b925a1656688797ebc68f9c525e79b1d377a764d232182a519eeec4
ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG MIKASA_COMMIT=509b875f3d207c287497c0a897661062de928bb0
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://deb.debian.org#$APT_MIRROR#g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends libvulkan1 libegl1 libgl1 libglib2.0-0 libx11-6 \
    && rm -rf /var/lib/apt/lists/*
ENV NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute PYTHONPATH=/opt/mikasa OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
    MS_ASSET_DIR=/opt/maniskill-data MS_SKIP_ASSET_DOWNLOAD_PROMPT=1
COPY requirements.txt /opt/robosim/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 --no-deps -r /opt/robosim/requirements.txt \
    && python3 -c "import mani_skill, sapien, torch; print(mani_skill.__version__, sapien.__version__, torch.__version__)"
RUN mkdir -p /opt/mikasa && cd /opt/mikasa \
    && python3 -c "import urllib.request,shutil; r=urllib.request.urlopen('https://codeload.github.com/CognitiveAISystems/MIKASA-Robo/tar.gz/$MIKASA_COMMIT', timeout=600); shutil.copyfileobj(r, open('/opt/mikasa/src.tgz','wb'), 1<<20)" \
    && tar xzf src.tgz --strip-components=1 --wildcards "MIKASA-Robo-$MIKASA_COMMIT/LICENSE" "MIKASA-Robo-$MIKASA_COMMIT/mikasa_robo_suite/__init__.py" "MIKASA-Robo-$MIKASA_COMMIT/mikasa_robo_suite/vla/*" \
    && rm src.tgz && echo "$MIKASA_COMMIT" > /opt/mikasa/COMMIT \
    && rm -rf mikasa_robo_suite/vla/dataset_collectors mikasa_robo_suite/vla/benchmarking.py mikasa_robo_suite/vla/utils/motion_planning
# The shell-game tasks build their cups from ManiSkill's YCB pack (asset id "ycb"). The pack on the dataset's main
# branch has changed since 3.0.0b15 (its SHA-256 no longer matches the record in mani_skill/utils/assets/data.py), so
# fetch the revision with the recorded hash and keep its index files plus the one model the tasks use (025_mug)
ARG YCB_REV=a164560945e6613d12da51e62c154532011bc852
ARG YCB_SHA256=174001ba1003cc0c5adda6453f4433f55ec7e804f0f0da22d015d525d02262fb
RUN mkdir -p /opt/maniskill-data/assets && cd /opt/maniskill-data/assets \
    && python3 -c "import urllib.request,shutil; r=urllib.request.urlopen('https://huggingface.co/datasets/haosulab/ManiSkill2/resolve/$YCB_REV/data/mani_skill2_ycb.zip', timeout=600); shutil.copyfileobj(r, open('ycb.zip','wb'), 1<<20)" \
    && echo "$YCB_SHA256  ycb.zip" | sha256sum -c - \
    && python3 -c "import zipfile; z=zipfile.ZipFile('ycb.zip'); [z.extract(n) for n in z.namelist() if '/models/' not in n or n.startswith('mani_skill2_ycb/models/025_mug/')]" \
    && rm ycb.zip && ls mani_skill2_ycb mani_skill2_ycb/models && du -sh /opt/maniskill-data
# SAPIEN finds the NVIDIA Vulkan driver through these ICD files (the container toolkit mounts the libraries)
RUN mkdir -p /usr/share/vulkan/icd.d /usr/share/glvnd/egl_vendor.d \
    && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' > /usr/share/vulkan/icd.d/nvidia_icd.json \
    && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
RUN python3 -c "import mikasa_robo_suite.vla.memory_envs, gymnasium as gym; print(len([k for k in gym.registry if k.endswith('-VLA-v0')]), 'VLA envs registered')"
COPY server.py base.py motion.py check_tasks.py episode.py /opt/robosim/
RUN mkdir -p /var/log/robosim
EXPOSE 18765
CMD ["python3", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
