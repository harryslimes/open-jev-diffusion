#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
image='vllm/vllm-openai@sha256:31a59e7704a9c2fcd967b84f649442c7d8bd5884805c734dcdbb7b3794a822b3'
container='openjev-doom-research'
# HF cache location is an explicit user choice on a fresh machine.
cache_dir="${DOOM_HF_CACHE:-$HOME/.cache/huggingface}"
if ! docker inspect "$container" >/dev/null 2>&1; then
  docker run -d --name "$container" --gpus all --ipc=host \
    -v "$PWD:/workspace" -v "$cache_dir:/root/.cache/huggingface" -w /workspace \
    --entrypoint sleep "$image" infinity
else
  docker start "$container"
fi
docker exec "$container" pip install vizdoom==1.3.0 imageio==2.37.4 imageio-ffmpeg==0.6.0 psutil==7.2.2 matplotlib==3.11.2
docker exec "$container" pip install --target /opt/diffusion-legacy --no-deps \
  transformers==4.51.3 tokenizers==0.21.4 huggingface-hub==0.36.2 \
  timm==1.0.29 einops-exts==0.0.4 ftfy==6.3.1 open_clip_torch==3.3.0
python scripts/fetch_sources.py
python scripts/fetch_repositories.py
