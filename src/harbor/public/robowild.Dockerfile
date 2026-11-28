# @include _robowild_prelude.Dockerfile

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
