#!/usr/bin/env bash
# Runs robocasa_check.py in Ai2's RoboCasa365 image, on this machine's CPU.
#
#   bash docs_analysis/scripts/robocasa_check.sh                # about an hour
#   bash docs_analysis/scripts/robocasa_check.sh --minutes 15   # shorter
#
# Needs x86-64 Linux and Docker. Results go to robocasa-check/ in the current directory. The container gets this
# repository read-only, that directory, and no network.
set -euo pipefail

image=ghcr.io/allenai/vla-evaluation-harness/robocasa365:latest
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
out=$PWD/robocasa-check

[ "$(uname -sm)" = "Linux x86_64" ] || { echo "The image only runs on x86-64 Linux; this is $(uname -sm)."; exit 1; }
command -v docker >/dev/null || { echo "Docker is not installed."; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker is not running, or needs sudo: try  sudo bash $0"; exit 1; }
if ! docker image inspect "$image" >/dev/null 2>&1; then
    free=$(df --output=avail -BG "$(docker info -f '{{.DockerRootDir}}')" 2>/dev/null | tail -1 | tr -dc 0-9 || true)
    echo "Downloading the image, well over 10 GB. Free where Docker stores images: ${free:-unknown} GB"
    docker pull "$image"
fi

mkdir -p "$out"
docker run --rm --network none \
    -v "$repo:/sepa:ro" -v "$out:/out" \
    -e PYTHONPATH=/sepa/src -e PYTHONDONTWRITEBYTECODE=1 \
    -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -e LIBGL_ALWAYS_SOFTWARE=1 \
    --entrypoint conda "$image" run --no-capture-output -n robocasa365 \
    python /sepa/docs_analysis/scripts/robocasa_check.py --out /out "$@" 2>"$out/log.txt" ||
    { tail -20 "$out/log.txt"; exit 1; }

tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
echo
echo "Done. Send back the summary above, or better this file: $out.tar.gz"
