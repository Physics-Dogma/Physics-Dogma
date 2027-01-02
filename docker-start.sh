#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="${IMAGE_NAME:-physics-dogma:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-physics-dogma}"
PORT="${PORT:-8501}"

# Build the image automatically if it does not exist yet
if ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
    docker build -t "${IMAGE_NAME}" "${SCRIPT_DIR}"
fi

# Prefer NVIDIA GPU when Docker GPU passthrough works; otherwise fall back to CPU
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    if docker run --rm --gpus all --entrypoint true "${IMAGE_NAME}" >/dev/null 2>&1; then
        GPU_FLAGS=(--gpus all -e "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics")
    elif docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all --entrypoint true "${IMAGE_NAME}" >/dev/null 2>&1; then
        GPU_FLAGS=(--runtime=nvidia -e "NVIDIA_VISIBLE_DEVICES=all" -e "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics")
    else
        echo "Warning: NVIDIA GPU found on host, but Docker GPU passthrough is unavailable (install/configure nvidia-container-toolkit); falling back to CPU mode." >&2
        GPU_FLAGS=(-e "NVIDIA_VISIBLE_DEVICES=void" -e "LIBGL_ALWAYS_SOFTWARE=1")
    fi
else
    GPU_FLAGS=(-e "NVIDIA_VISIBLE_DEVICES=void" -e "LIBGL_ALWAYS_SOFTWARE=1")
fi

TTY_FLAGS=()
if [[ -t 0 && -t 1 ]]; then
    TTY_FLAGS=(-it)
fi

if [[ $# -gt 0 ]]; then
    exec docker run --rm "${TTY_FLAGS[@]}" --init --shm-size=2g \
        -v physics-dogma-cache:/root/.cache \
        "${GPU_FLAGS[@]}" \
        "${IMAGE_NAME}" "$@"
fi

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
echo "Starting Physics Dogma at http://localhost:${PORT}"
exec docker run --rm "${TTY_FLAGS[@]}" --init --shm-size=2g \
    --name "${CONTAINER_NAME}" \
    -p "${PORT}:8501" \
    -v physics-dogma-cache:/root/.cache \
    "${GPU_FLAGS[@]}" \
    "${IMAGE_NAME}"
