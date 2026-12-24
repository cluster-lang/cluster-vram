# `cluster-vram` — Reusable GPU & VRAM Compute Library, Vector Search, Columnar DB & Worker Swarm

> **Status:** This project is under active development — new features will be continuously added over time, and it is **ready for testing and real-world use**.

`cluster-vram` lets any Cluster project (`cluster-ai`, `cluster-sql`, `cluster-crypt`, `cluster-archiver`, graphics tools, or user apps) import and use your **GPU & dedicated VRAM** through **OpenGL 4.3 SSBO Compute Shaders** — including legacy GPUs like the **NVIDIA GeForce GT 610 (GF119 / Mesa Nouveau)**, as well as modern NVIDIA, AMD, Intel, and Apple GPUs — with automatic CPU fallback when no GPU is present.

---

## Modules You Can Import in Any Cluster Project

Copy or reference `src/` from any `.cl` project:

| Module | Purpose |
| :--- | :--- |
| [gpu_core.cl](src/gpu_core.cl) | GPU hardware probe (`gpu_open`, `gpu_print_info`), VRAM allocation (`gpu_alloc_f32`, `gpu_alloc_bytes`), upload/download, and tracked `GpuPool` |
| [gpu_linalg.cl](src/gpu_linalg.cl) | Dense `gpu_matmul`, VRAM-cached `gpu_matmul_cached`, `gpu_vec_add_bias`, `gpu_rmsnorm`, and GPU-accelerated `gpu_dft_magnitude` (DFT via GEMM) |
| [gpu_vdb.cl](src/gpu_vdb.cl) | VRAM-resident Vector Similarity Search (`vdb_create`, `vdb_search`, `vdb_free`) and numeric column dot-product (`gpu_col_dot`) |
| [gpu_gfx.cl](src/gpu_gfx.cl) | Raytraced scene PPM renderer (`gpu_ray_render_ppm`), Mandelbrot renderer (`gpu_mandelbrot_ppm`), and GLSL 4.30 / PTX (`sm_21`) / WGSL shader emitters (`gemm`, `rmsnorm`, `sobel`, `crc32`) |
| [gpu_hash.cl](src/gpu_hash.cl) | `gpu_crc32_bytes`, 4 KB block fingerprinting (`gpu_fnv1a_block_hashes`), and Shannon entropy (`gpu_shannon_entropy`) |
| [gpu_worker.cl](src/gpu_worker.cl) | OS-less GPU worker swarm (`gpu_swarm_run_steps`, `gpu_swarm_run_nonlinear` with `GEMM→RMSNorm→SwiGLU`) & VRAM-resident columnar DB (`gpu_table_create`, `gpu_table_query_batch`) |
| [gpu_io.cl](src/gpu_io.cl) | Numeric CSV loader (`io_load_csv_matrix`) & binary `.cvdb` persistence (`io_save_cvdb`, `io_load_cvdb`) |

See [examples/import_demo.cl](examples/import_demo.cl) for a complete working example.

---

## CLI Usage

```bash
./bin/cluster-vram info
./bin/cluster-vram bench --size 256
./bin/cluster-vram swarm-bench --rows 20000 --cols 64 --queries 32
./bin/cluster-vram swarm-nl
./bin/cluster-vram db-scan 10000 32
./bin/cluster-vram vsearch 20000 64 5
./bin/cluster-vram vsearch-q4 20000 64 5
./bin/cluster-vram load-csv data.csv 5
./bin/cluster-vram serve [--device 0]
./bin/cluster-vram dft 128
./bin/cluster-vram ray 320 240 -o scene.ppm
./bin/cluster-vram fractal 320 240 -o mandelbrot.ppm
./bin/cluster-vram shader glsl vm
./bin/cluster-vram shader glsl crc32
./bin/cluster-vram hash LICENSE
```

---

## Verified Hardware & Benchmark Results

Tested on **NVIDIA GeForce GT 610 (GF119 / Mesa 25.0.7 NVD9)** with `1631 MB free / 2039 MB total` VRAM over OpenGL 4.3 SSBO:

| Workload | CPU Time | GT 610 GPU Time | Notes |
| :--- | :---: | :---: | :--- |
| Dense GEMM (`256x256 * 256x256`) | `27 ms` | `29 ms` | Max error `7.8392e-07` |
| Vector Search (`20,000 x 64`, top-5) | `3 ms` | `27 ms` (+`15 ms` one-time VRAM load) | Both return exact `top1 id=42` |
| Columnar DB Multi-Query (`20,000 x 64 x 32 queries`) | `66 ms` | **`60 ms`** (+`12 ms` one-time VRAM load) | **GPU faster**, max error `7.00951e-07` |
| OS-Less Worker Swarm (`2,048 workers x 64 x 8 ticks`) | `122 ms` | **`91 ms`** | **GPU 25% faster**, ping-pong VRAM, max error `8.91084e-11` |
| Raytraced Scene (`64x48` PPM) | `4 ms` | — | `9,229` bytes PPM |
| Mandelbrot (`64x48` PPM) | `1 ms` | — | `9,229` bytes PPM |

---

## Build & Test

```bash
./build_all.sh        # Builds Linux (bin/cluster-vram), Windows (bin/cluster-vram.exe), macOS (bin/cluster-vram-macos-arm64)
bash tests/run_all.sh # Runs full CLI + import_demo verification
```

---

## License

Cluster VRAM — Non-Commercial License — see [LICENSE](LICENSE).
For benchmark details, see [benchmark.md](benchmark.md).
