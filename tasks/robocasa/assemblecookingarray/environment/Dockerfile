# The agent's container: a slim Python image with the robot client only. The simulator runs in the `sim` service
# (environment/sim/, on an internal network); this image has no simulator, no scene data and no episode list.
FROM python:3.12.13-slim@sha256:cab2dbf575e971934a81e4622f5aba17aa7929719bd7e31033a3a83b97fd0464
RUN pip install --no-cache-dir --retries 10 --timeout 120 numpy==2.1.3 pillow==11.0.0
COPY robo/ /opt/rua/robo/
ENV PYTHONPATH=/opt/rua ROBOSIM=http://sim:18765 ROBO_OBS=/app/obs PYTHONUNBUFFERED=1
RUN printf '#!/bin/sh\nexec python3 -m robo.cli "$@"\n' > /usr/local/bin/robo && chmod 755 /usr/local/bin/robo \
    && chmod -R a+rX /opt/rua \
    && useradd -m -u 1000 -s /bin/bash agent && mkdir -p /app/obs && chown -R agent:agent /app
WORKDIR /app
