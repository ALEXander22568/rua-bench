# RoboDojo install (github RoboDojo-Benchmark/RoboDojo, MIT), following its own Dockerfile and
# scripts/requirements.txt: CUDA 12.8 base pinned by digest, RoboDojo with its submodules XPolicyLab, Isaac Lab and
# cuRobo at the commits RoboDojo records, Python 3.11 with the same packages at pinned versions. Isaac Sim is
# installed from pypi.nvidia.com at build time and is not redistributed; building the image accepts the NVIDIA
# Omniverse License (OMNI_KIT_ACCEPT_EULA below).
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
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"

RUN apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config git git-lfs wget curl ca-certificates ffmpeg \
        python3 python3-pip \
        libgl1 libglu1-mesa libglib2.0-0 libx11-6 libxext6 libxrender1 libsm6 libice6 libxrandr2 libxi6 \
        libxcursor1 libxinerama1 libxt6 libegl1 libvulkan1 vulkan-tools mesa-utils \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /usr/share/glvnd/egl_vendor.d /usr/share/vulkan/icd.d && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.242"}}' > /usr/share/vulkan/icd.d/nvidia_icd.json

# ---- RoboDojo source and its submodules at the commits RoboDojo records ----
ARG ROBODOJO_COMMIT=f57e1633ffed59761bc8e568cfe7530c4b33381c
ARG XPOLICYLAB_COMMIT=5d0be1499634d3176258c8f2e31f5fe816497b0a
ARG ISAACLAB_COMMIT=afca7b09d60d8beb9c1cb28b43066499940b969b
ARG CUROBO_COMMIT=d17b54ce32cba095c0b000c4c58777075d11de0e
RUN mkdir -p /opt/robodojo && cd /opt/robodojo && \
    fetch() { git init -q "$1" && git -C "$1" remote add origin "$2" && \
        for i in 1 2 3; do git -C "$1" fetch -q --depth 1 origin "$3" && break; [ $i = 3 ] && return 1; sleep 10; done && \
        git -C "$1" checkout -q FETCH_HEAD; } && \
    fetch RoboDojo https://github.com/RoboDojo-Benchmark/RoboDojo.git "$ROBODOJO_COMMIT" && \
    fetch RoboDojo/XPolicyLab https://github.com/XPolicyLab/XPolicyLab.git "$XPOLICYLAB_COMMIT" && \
    fetch RoboDojo/third_party/IsaacLab https://github.com/yuechen0614/IsaacLab.git "$ISAACLAB_COMMIT" && \
    fetch RoboDojo/third_party/curobo https://github.com/yuechen0614/curobo.git "$CUROBO_COMMIT" && \
    test "$(git -C RoboDojo ls-tree HEAD XPolicyLab third_party/IsaacLab third_party/curobo | awk '{print $3}' | tr '\n' ' ')" = \
         "$XPOLICYLAB_COMMIT $ISAACLAB_COMMIT $CUROBO_COMMIT "

# ---- Python 3.11 env, the same packages and pins as RoboDojo's Dockerfile ----
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py311_25.3.1-1-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    echo "6239d42dacc169e290ac37516b2eb6751763edbd977b237e9688884c7b4ea706  /tmp/miniconda.sh" | sha256sum -c - && \
    bash /tmp/miniconda.sh -b -p /opt/robodojo/conda && rm -f /tmp/miniconda.sh
ENV PATH=/opt/robodojo/conda/bin:$PATH
RUN conda create -y -p /opt/robodojo/conda/envs/RoboDojo --override-channels -c conda-forge python=3.11 && conda clean -afy
ENV RD_PY=/opt/robodojo/conda/envs/RoboDojo/bin/python
WORKDIR /opt/robodojo/RoboDojo
# RoboDojo's scripts/requirements.txt with versions pinned (its lint tools ruff and pre-commit left out)
RUN $RD_PY -m pip install --no-cache-dir --upgrade pip==25.1.1 && \
    $RD_PY -m pip install --no-cache-dir huggingface_hub==0.36.2 transforms3d==0.4.2 ffmpeg==1.4 open3d==0.20.0 msgpack-numpy==0.4.8 && \
    $RD_PY -m pip install --no-cache-dir opencv-python-headless==4.11.0.86 pillow==11.3.0 matplotlib==3.10.3 "scipy==1.15.3" scikit-learn==1.9.1 numpy==1.26.0
RUN $RD_PY -m pip install --no-cache-dir "numpy==1.26.0" "typing_extensions==4.12.2" "filelock==3.13.1" && \
    $RD_PY -m pip install --no-cache-dir torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128 && \
    $RD_PY -m pip install --no-cache-dir "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
RUN export PATH=/opt/robodojo/conda/envs/RoboDojo/bin:$PATH && cd third_party/IsaacLab && ./isaaclab.sh --install none
RUN export PATH=/opt/robodojo/conda/envs/RoboDojo/bin:$PATH && cd third_party/curobo && \
    (python -m pip uninstall -y nvidia-curobo curobo 2>/dev/null || true) && \
    python -m pip install --no-cache-dir -e "/opt/robodojo/RoboDojo/third_party/curobo[cu12]" --no-build-isolation
RUN $RD_PY -m pip install --no-cache-dir "numpy==1.26.0" "packaging==23.0" "typing_extensions==4.12.2" "filelock==3.13.1" \
        "websockets==12.0" "scipy==1.15.3" "warp-lang==1.11.0" && \
    find /opt/robodojo/RoboDojo -name .git -prune -exec rm -rf {} +
