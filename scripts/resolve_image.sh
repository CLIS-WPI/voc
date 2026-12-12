#!/usr/bin/env bash
set -euo pipefail
docker buildx imagetools inspect nvidia/cuda:13.0.0-devel-ubuntu22.04
