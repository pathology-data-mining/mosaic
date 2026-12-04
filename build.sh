#!/bin/bash
set -e

# Enable BuildKit
export DOCKER_BUILDKIT=1

# Usage: ./build.sh [image:tag]   (default mskmind/mosaic:latest)
docker build -t "${1:-mskmind/mosaic:latest}" .
