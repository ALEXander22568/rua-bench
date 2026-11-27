# RoboWild install (github xlang-ai/RoboWild, Apache-2.0), following its scripts/install_simulator.sh step by step:
# CUDA 12.8 base pinned by digest, RoboWild, RoboWild-Harness, cuRobo, Isaac Lab and viser at fixed commits, with
# RoboWild's own patches. Isaac Sim is installed from pypi.nvidia.com at build time and is not redistributed;
# building the image accepts the NVIDIA Omniverse License (OMNI_KIT_ACCEPT_EULA below).
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04@sha256:ad6d59a3bbf3e82c1c849c9ac09cfc2a3e0bbb8655042fd899be6681b3fe2a85

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    CUDA_HOME=/usr/local/cuda \
    OMNI_KIT_ACCEPT_EULA=YES \
    ACCEPT_EULA=Y \
    PRIVACY_CONSENT=N \
    PYTHONNOUSERSITE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_CACHE_DIR=/root/.cache/uv \
    UV_HTTP_TIMEOUT=600 \
    UV_HTTP_RETRIES=5 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"

RUN apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config git git-lfs wget curl ca-certificates ffmpeg sudo \
        python3 python3-pip \
        libgl1 libglu1-mesa libglib2.0-0 libx11-6 libxext6 libxrender1 libsm6 libice6 libxrandr2 libxi6 \
        libxcursor1 libxinerama1 libxt6 libegl1 libvulkan1 vulkan-tools mesa-utils \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /usr/share/glvnd/egl_vendor.d /usr/share/vulkan/icd.d && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.242"}}' > /usr/share/vulkan/icd.d/nvidia_icd.json
RUN /usr/bin/python3 -m pip install --no-cache-dir uv==0.9.7

# ---- RoboWild, RoboWild-Harness and cuRobo at the commits RoboWild records ----
ARG ROBOWILD_COMMIT=c947884b3b449db225cb0afc76ffa8876c41cdda
ARG HARNESS_COMMIT=1d899e3638b7da35004d804b424b66201b69ca43
ARG CUROBO_COMMIT=78fd485fa82d9b9a063fb4985e371814587e666a
ARG ISAACLAB_COMMIT=354168560f6fd25a3983126fab05f632d858c5d1
ARG VISER_TAG=v1.1.1
RUN mkdir -p /opt/robowild && cd /opt/robowild && \
    fetch() { git init -q "$1" && git -C "$1" remote add origin "$2" && \
        for i in 1 2 3; do git -C "$1" fetch -q --depth 1 origin "$3" && break; [ $i = 3 ] && return 1; sleep 10; done && \
        git -C "$1" checkout -q FETCH_HEAD; } && \
    GIT_LFS_SKIP_SMUDGE=1 fetch RoboWild https://github.com/xlang-ai/RoboWild.git "$ROBOWILD_COMMIT" && \
    fetch RoboWild/robowild-harness https://github.com/xlang-ai/RoboWild-Harness.git "$HARNESS_COMMIT" && \
    fetch RoboWild/robowild-harness/third_party/curobo https://github.com/NVlabs/curobo.git "$CUROBO_COMMIT" && \
    test "$(git -C RoboWild ls-tree HEAD robowild-harness | awk '{print $3}')" = "$HARNESS_COMMIT" && \
    test "$(git -C RoboWild/robowild-harness ls-tree HEAD third_party/curobo | awk '{print $3}')" = "$CUROBO_COMMIT" && \
    mkdir ws && fetch ws/IsaacLab https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_COMMIT" && \
    fetch ws/viser https://github.com/viser-project/viser.git "refs/tags/$VISER_TAG" && \
    git -C ws/IsaacLab apply /opt/robowild/RoboWild/patches/isaaclab-6.0.1.patch && \
    git -C ws/viser apply /opt/robowild/RoboWild/patches/viser-websockets12.patch && \
    git -C RoboWild/robowild-harness/third_party/curobo apply /opt/robowild/RoboWild/robowild-harness/patches/curobo-78fd485-polygons.patch

# ---- Python 3.12 venv and the packages of install_simulator.sh, in its order ----
ENV SIM_PY=/opt/robowild/ws/.venv/bin/python
RUN uv venv --python 3.12 --seed /opt/robowild/ws/.venv && \
    uv pip install --python $SIM_PY --upgrade pip && \
    uv pip install --python $SIM_PY 'isaacsim[all,extscache]==6.0.1.0' \
        --extra-index-url https://pypi.nvidia.com --index-strategy=unsafe-best-match --prerelease=allow && \
    rm -rf /root/.cache/uv
RUN uv pip install --python $SIM_PY torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cu128 && rm -rf /root/.cache/uv
RUN cd /opt/robowild/ws && source .venv/bin/activate && \
    uv pip install --python $SIM_PY -e ./viser nodeenv==1.9.1 'rerun-sdk==0.29.0' 'isaacsim[all,extscache]==6.0.1.0' && \
    (test -f viser/src/viser/client/build/index.html || .venv/bin/viser-build-client --out-dir viser/src/viser/client/build) && \
    (cd IsaacLab && ./isaaclab.sh --install 'newton,visualizer[all]') && \
    uv pip install --python $SIM_PY -e /opt/robowild/RoboWild -e /opt/robowild/RoboWild/robowild-harness \
        'isaacsim[all,extscache]==6.0.1.0' && \
    uv pip install --python $SIM_PY setuptools_scm==8.3.1 wheel==0.45.1 && \
    rm -rf /root/.cache/uv /root/.cache/pip
RUN cd /opt/robowild/ws && source .venv/bin/activate && \
    uv pip install --python $SIM_PY --no-build-isolation \
        -e "/opt/robowild/RoboWild/robowild-harness/third_party/curobo[cu12]" 'isaacsim[all,extscache]==6.0.1.0' && \
    $SIM_PY -m pip check && rm -rf /root/.cache/uv /root/.cache/pip

# ---- the benchmark assets: the RoboWild HF dataset (all scenes, every robot) at a fixed revision, about 18 GB ----
# Anonymous downloads from Hugging Face are rate limited per IP; the download resumes after each limit.
# Set HF_TOKEN before the build to download as your account (it is passed as a build secret, not stored).
RUN --mount=type=secret,id=hf_token,required=false \
    /usr/bin/python3 -m pip install --no-cache-dir huggingface_hub==0.26.2 && \
    HF_HUB_DISABLE_TELEMETRY=1 /usr/bin/python3 - <<'PY'
import os, time
from huggingface_hub import snapshot_download
path = "/run/secrets/hf_token"
token = (open(path).read().strip() if os.path.exists(path) else "") or None
for attempt in range(60):
    try:
        snapshot_download(repo_id="xlangai/RoboWild", repo_type="dataset",
                          revision="40a24c8f22fe567da47de49a8cddba7c51ae5560", local_dir="/opt/robowild/assets-full",
                          max_workers=4, ignore_patterns=["RoboWild.pdf"], token=token)
        break
    except Exception as e:
        print("download interrupted (%s), resuming in 5 min" % type(e).__name__, flush=True)
        time.sleep(300)
else:
    raise SystemExit("could not download the RoboWild assets")
PY
RUN rm -rf /opt/robowild/assets-full/.cache /root/.cache/huggingface && \
    /usr/bin/python3 -m pip uninstall -y huggingface_hub && \
    test -f /opt/robowild/assets-full/scenes/scene05/scene_split.yaml

# ---- the simulator server ----
ENV ISAACLAB_PATH=/opt/robowild/ws/IsaacLab \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 \
    ROBOWILD_HARNESS_RESULTS_ROOT=/var/lib/robowild/results \
    ROBOWILD_ASSETS=/opt/robowild/assets-full \
    PYTHONUNBUFFERED=1
COPY server.py base.py motion.py episode.py check_tasks.py /opt/robosim/
RUN mkdir -p /var/log/robosim /var/lib/robowild
WORKDIR /opt/robowild/RoboWild
EXPOSE 18765
# The simulator runs in the RoboWild venv (Python 3.12, Isaac Sim); the system python3 only serves the health check.
# The first start compiles the RTX shaders (several minutes).
CMD ["/opt/robowild/ws/.venv/bin/python", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
