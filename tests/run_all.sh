#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CL="/media/alamgir-zk/debian13-hdd/alamgir-zk/Cluster-Family/cluster-lang/bin/cl"
BIN="$ROOT/bin/cluster-vram"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[1/6] Checking --version and info..."
"$BIN" --version | grep -q "cluster-vram 1.0.0"
"$BIN" info

echo "[2/6] Building & running examples/import_demo.cl..."
"$CL" build "$ROOT/examples/import_demo.cl" -o "$TMP/import_demo" --llvm -O2 --static-rt --no-cache >/dev/null
"$TMP/import_demo"

echo "[3/6] Running vsearch..."
"$BIN" vsearch 2000 32 3 | grep -q "score=1"

echo "[4/6] Running GPU DFT..."
"$BIN" dft 64 | grep -q "DFT(64)"

echo "[5/6] Running raytracer & fractal renderers..."
"$BIN" ray 64 48 -o "$TMP/ray.ppm"
"$BIN" fractal 64 48 -o "$TMP/frac.ppm"
test -s "$TMP/ray.ppm"
test -s "$TMP/frac.ppm"

echo "[6/7] Running shader emitter & hash check..."
"$BIN" shader glsl sobel | grep -q "#version 430 core"
"$BIN" shader glsl crc32 | grep -q "0xEDB88320u"
"$BIN" hash "$ROOT/LICENSE" | grep -q "CRC32"

echo "[7/7] Running DB scan & worker swarm..."
"$BIN" db-scan 2000 16 | grep -q "matching rows"
"$BIN" swarm-bench --rows 2000 --cols 32 --queries 8 | grep -q "CPU swarm"

echo "ALL CLUSTER-VRAM TESTS PASSED!"
