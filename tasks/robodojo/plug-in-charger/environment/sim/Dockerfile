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

# ---- the benchmark assets: the part of the RoboDojo HF dataset (Apache-2.0) that the 54 tasks load, at a fixed
# revision, with the seed 0 evaluation layouts ----
# Anonymous downloads from Hugging Face are rate limited per IP; the download resumes after each limit.
# Set HF_TOKEN before the build to download as your account (it is passed as a build secret, not stored).
COPY assets.txt /opt/robodojo/build/
RUN --mount=type=secret,id=hf_token,required=false \
    /usr/bin/python3 -m pip install --no-cache-dir huggingface_hub==0.26.2 && \
    HF_HUB_DISABLE_TELEMETRY=1 /usr/bin/python3 - <<'PY'
import os, shutil, time
from huggingface_hub import snapshot_download
conf, patterns = {}, []
for line in open("/opt/robodojo/build/assets.txt").read().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    if " = " in line:
        key, value = line.split(" = ", 1)
        conf[key] = value
    else:
        patterns.append(line)
path = "/run/secrets/hf_token"
token = (open(path).read().strip() if os.path.exists(path) else "") or None
for attempt in range(60):
    try:
        snapshot_download(repo_id=conf["repo"], repo_type="dataset", revision=conf["revision"],
                          allow_patterns=patterns, local_dir="/opt/robodojo/RoboDojo", max_workers=8, token=token)
        shutil.rmtree("/opt/robodojo/RoboDojo/.cache", ignore_errors=True)
        break
    except Exception as e:
        print("download interrupted (%s), resuming in 5 min" % type(e).__name__, flush=True)
        time.sleep(300)
else:
    raise SystemExit("could not download the RoboDojo assets")
PY
RUN rm -rf /opt/robodojo/build /root/.cache/huggingface && \
    /usr/bin/python3 -m pip uninstall -y huggingface_hub && \
    test "$(ls /opt/robodojo/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0 | wc -l)" = 54 && \
    cd /opt/robodojo/RoboDojo && /usr/bin/python3 utils/update_embodiment_config_path.py < /dev/null && \
    test -f Assets/Robots/x5/curobo.yml

# ---- the camera stand model takes three NVIDIA base materials from a URL; fetch them now and point the model
# at the local copies, so that the simulator loads them offline ----
RUN /usr/bin/python3 -m pip install --no-cache-dir --target /opt/robodojo/usd usd-core==25.5.1 && \
    PYTHONPATH=/opt/robodojo/usd /usr/bin/python3 - <<'PY' && rm -rf /opt/robodojo/usd
import hashlib, os, urllib.request
from pxr import Sdf, UsdUtils
stand = "/opt/robodojo/RoboDojo/Assets/Object/RoboDojo/Geometry/camera_stand/00000"
url = "https://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/"
files = {
    "Metals/Aluminum_Anodized.mdl": "5469bfef01fbd8c4b1784ed90884a29d93eb68ce6f27a8ae61803411ea3fb713",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_BaseColor.png": "d1d042502d7d94bca13cee10c63ab5b3801fb0a46e26d79169e13f5b9c7b5a31",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_Normal.png": "6dc1cb1b23a9abd766188a85ccbad1a2639d0a9a334f284e359c6c5d4438608e",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_ORM.png": "768f2dbb4f702a9624b912b431efd1a6a8e0ff3e93744cf54f3866ef8f7986e9",
    "Metals/Aluminum_Cast.mdl": "78c3edb2398c7a48618ebe011a9a9d09802e56e1af041ea7797b115f934bce53",
    "Metals/Aluminum_Cast/Aluminum_Cast_BaseColor.png": "03ab7494d37e1f6551a26894628c5fe03a65b4d85a09ed11337e184852a580b3",
    "Metals/Aluminum_Cast/Aluminum_Cast_N.png": "812c0161ea14abc581cb35c47b33dc6005c089f8e82dca6cb4dd4832deb0556c",
    "Metals/Aluminum_Cast/Aluminum_Cast_ORM.png": "571eba5a99da444b681609a722a29914490c6dae45d230dac471a45875211a4c",
    "Plastics/Plastic_ABS.mdl": "996caa235e62010e15fcf8c820ffdf502a3c276fc416d3f95298e325adf44616",
}
for name, digest in files.items():
    data = urllib.request.urlopen(url + name, timeout=120).read()
    assert hashlib.sha256(data).hexdigest() == digest, name
    out = os.path.join(stand, "Materials", name.split("/", 1)[1])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "wb").write(data)
layer = Sdf.Layer.FindOrOpen(stand + "/object.usd")
UsdUtils.ModifyAssetPaths(layer, lambda path: "./Materials/" + path.rsplit("/", 1)[1]
                          if "omniverse-content-production" in path else path)
layer.Save()
left = []
UsdUtils.ModifyAssetPaths(Sdf.Layer.FindOrOpen(stand + "/object.usd"), lambda path: left.append(path) or path)
assert not [path for path in left if "://" in path], left
PY

# ---- Kit extensions the local install lacks (Isaac Lab pins isaacsim.asset.importer.urdf 2.4.31, the wheel has
# 2.4.30): start Isaac Lab's app once, as the server does, so that Kit fetches them from NVIDIA's registry into the
# cache the server reads offline. There is no GPU at build time, so the app may stop after the dependency solve. ----
RUN C=/opt/robodojo/simcache && \
    XDG_CACHE_HOME=$C/cache XDG_DATA_HOME=$C/data XDG_CONFIG_HOME=$C/config XDG_STATE_HOME=$C/state \
    NVIDIA_USER_CACHE_PATH=$C/nv OMNI_USER_CONFIG_PATH=$C/omniverse $RD_PY -u - <<'PY'
from isaaclab.app import AppLauncher
try:
    AppLauncher(headless=True, enable_cameras=True,
                kit_args="--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera").app.close()
except BaseException as error:
    print("app stopped: %s: %s" % (type(error).__name__, error))
PY
RUN C=/opt/robodojo/simcache && ls -d $C/data/ov/data/exts/v2/isaacsim.asset.importer.urdf-2.4.31+* && \
    rm -rf $C/cache $C/state $C/nv /opt/robodojo/conda/envs/RoboDojo/lib/python3.11/site-packages/isaacsim/kit/logs

# ---- the simulator server ----
ENV HF_HUB_OFFLINE=1 PIP_NO_INDEX=1 PYTHONUNBUFFERED=1
COPY server.py base.py motion.py episode.py check_tasks.py /opt/robosim/
RUN mkdir -p /var/log/robosim /var/lib/robodojo
EXPOSE 18765
# The server runs in the RoboDojo env (Python 3.11, Isaac Sim 5.1). The first start compiles the RTX shaders.
CMD ["/opt/robodojo/conda/envs/RoboDojo/bin/python", "/opt/robosim/server.py"]

# ---- this task's episode (last, so all tasks of the bench share the layers above) ----
COPY task.json pool.json /opt/robosim/
