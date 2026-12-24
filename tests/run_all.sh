#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CL="/media/alamgir-zk/debian13-hdd/alamgir-zk/Cluster-Family/cluster-lang/bin/cl"
BIN="$ROOT/bin/cluster-vram"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[1/6] Checking --version and info..."
"$BIN" --version | grep -q "cluster-vram 1.1.0"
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

echo "[6/9] Running shader emitter & hash check..."
"$BIN" shader glsl sobel | grep -q "#version 430 core"
"$BIN" shader glsl crc32 | grep -q "0xEDB88320u"
"$BIN" shader glsl vm | grep -q "gl_GlobalInvocationID"
"$BIN" hash "$ROOT/LICENSE" | grep -q "CRC32"

echo "[7/9] Running DB scan & worker swarms..."
"$BIN" db-scan 2000 16 | grep -q "matching rows"
"$BIN" swarm-bench --rows 2000 --cols 32 --queries 8 | grep -q "CPU swarm"
"$BIN" swarm-nl | grep -q "Non-Linear Swarm"

echo "[8/9] Running Q4 compressed search & CSV loader..."
"$BIN" vsearch-q4 2000 32 3 | grep -q "VRAM size"
printf "a,b,c,d\n1.0,2.0,3.0,4.0\n0.5,1.0,1.5,2.0\n9.0,0.0,0.0,1.0\n" > "$TMP/test.csv"
"$BIN" load-csv "$TMP/test.csv" 2 | grep -q "row=0"

echo "[9/9] Running persistent serve daemon via Python..."
python3 - "$BIN" << 'PY'
import subprocess, sys, json
p = subprocess.Popen([sys.argv[1], "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
ready = json.loads(p.stdout.readline())
assert ready["status"] == "ready"
p.stdin.write("PING\nVDB_DEMO 1000 8\nDB_LOAD 500 4\nDB_QUERY 0.25,0.25,0.25,0.25\nQUIT\n")
p.stdin.flush()
pong = json.loads(p.stdout.readline()); assert pong["pong"] == 1
vdb = json.loads(p.stdout.readline()); assert vdb["vdb_rows"] == 1000
dbl = json.loads(p.stdout.readline()); assert dbl["rows"] == 500
dbq = json.loads(p.stdout.readline()); assert dbq["count"] == 500
bye = json.loads(p.stdout.readline()); assert bye["bye"] == 1
p.wait(timeout=5)
assert p.returncode == 0
print("Python persistent serve test OK (GPU=" + str(ready["gpu"]) + ")")
PY

echo "ALL CLUSTER-VRAM TESTS PASSED!"
