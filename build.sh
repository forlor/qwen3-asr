#!/usr/bin/env bash
# GPU (CUDA 13.0): ./build.sh -> quantatrisk/asrserve:gpu
# GPU (CUDA 12.9): TARGET=cu129 ./build.sh -> quantatrisk/asrserve:gpu
# CPU for this host's architecture: TARGET=cpu ./build.sh -> quantatrisk/asrserve:cpu
# Extra arguments go to buildx, e.g. TARGET=cpu ./build.sh --platform linux/arm64
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [ "${TARGET:-gpu}" = cpu ]; then
  exec docker buildx build --load \
    -f Dockerfile.cpu -t quantatrisk/asrserve:cpu "$@" .
fi
if [ "${TARGET:-gpu}" = cu129 ]; then
  exec docker buildx build --platform linux/amd64 --load \
    -f Dockerfile.gpu.cu129 -t quantatrisk/asrserve:gpu "$@" .
fi
exec docker buildx build --platform linux/amd64 --load \
  -f Dockerfile.gpu -t quantatrisk/asrserve:gpu "$@" .
