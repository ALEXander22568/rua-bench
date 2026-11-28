# @include _robodojo_prelude.Dockerfile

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
