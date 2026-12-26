# TrackDeform3D core trackers (DLO, BDLO, fabric, T-shirt), CPU only.
#
# Build:
#   docker build -t osrr/roahmlab__trackdeform3d-core-tracking:demo .
# Sample data (9.9 GB, authors' Google Drive):
#   docker/fetch_data.sh "$PWD/input_data"
# Run (all four trackers, then the metrics; results in ./output):
#   mkdir -p output && docker run --rm --init --user "$(id -u):$(id -g)" \
#     -v "$PWD/input_data:/app/input_data:ro" -v "$PWD/datasets:/app/datasets:ro" \
#     -v "$PWD/output:/app/output" osrr/roahmlab__trackdeform3d-core-tracking:demo
# Clips of 5 s, as in datasets/, and comparison with the shipped clips:
#   add  -e CLIP_SECONDS=5
# Which depth pixels the shipped keypoints come from (see docker/check_shipped.py):
#   append  python docker/check_shipped.py  to the run command
# The hand-held application (deform_with_hands/) needs HaMeR and the licensed
# MANO model and is not included.
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY docker/requirements.lock /app/docker/requirements.lock
RUN pip install --no-cache-dir -r docker/requirements.lock
COPY . /app

ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl HOME=/tmp
RUN useradd --create-home demo && mkdir -p input_data output datasets && chown demo output
USER demo
CMD ["bash", "docker/run_demo.sh"]
