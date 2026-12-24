#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
exec /home/alamgir/cluster-codes/build_multi_os.sh "$ROOT" cluster-vram
