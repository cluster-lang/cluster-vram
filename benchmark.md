# `cluster-vram` Benchmark & Feature Comparison

Verified on **Linux (`x86_64`)** with **NVIDIA GeForce GT 610 (Fermi `NVD9`, 2039 MB VRAM / 1631 MB free)** via **Mesa 25.0.7 OpenGL 4.3 SSBO** (`cluster-vram 1.1.0`, `449 KB` static binary, zero external runtime dependencies).

---

## 1. Real Measured CPU vs GT 610 GPU Performance

| Workload | CPU Time | GT 610 GPU Time | Accuracy / Notes |
| :--- | :---: | :---: | :--- |
| **OS-Less Worker Swarm** (`2,048` workers × `64` state × `8` ping-pong VRAM ticks) | `122 ms` | **`91 ms`** | **GPU ~25% faster**, max error `8.91084e-11` |
| **Non-Linear Worker Swarm** (`1,024` workers × `64` state × `6` ticks of `RMSNorm→GEMM→SwiGLU`) | `92 ms` | **`91 ms`** | `max error=0` |
| **Columnar DB Multi-Query Scoring** (`20,000` rows × `64` cols × `32` queries = `640,000` scores) | `66 ms` | **`60 ms`** *(+`12 ms` one-time VRAM upload)* | **GPU faster**, max error `7.00951e-07` |
| **4-Bit `Q4` Vector Search** (`20,000` vectors × `64` dim, top-3) | — | **`4 ms`** *(+`16 ms` upload)* | **`800 KB`** VRAM vs `5.12 MB` `f32` (**6.4× smaller**), score `0.998714` |
| **Dense GEMM** (`256×256` × `256×256`) | `27 ms` | `29 ms` | Max error `7.8392e-07` |
| **VRAM-Resident `f32` Vector Search** (`20,000` vectors × `64` dim, top-5) | `3 ms` | `27 ms` *(+`15 ms` one-time VRAM upload)* | Both return exact `top1 id=42` |
| **Raytraced Scene** (`64×48` PPM) | `4 ms` | — | `9,229` bytes PPM |
| **Mandelbrot Fractal** (`64×48` PPM) | `1 ms` | — | `9,229` bytes PPM |

---

## 2. Direct Feature Comparison

| Feature | `cluster-vram` | PyTorch / CuPy (CUDA) | WebGPU / Vulkan Compute |
| :--- | :---: | :---: | :---: |
| **Runs on Legacy Fermi GPUs (GT 610 / `NVD9` via OpenGL 4.3)** | ✅ | ❌ (`sm_21` dropped) | ❌ (no Vulkan on Fermi) |
| **VRAM-Resident Columnar DB & Worker Swarm** | ✅ | ⚠️ (manual setup) | ⚠️ (boilerplate) |
| **VRAM-Resident Vector Similarity Search (`vsearch`)** | ✅ | ⚠️ (extra libs) | ❌ |
| **GLSL 4.30 + PTX (`sm_21`) + WGSL Shader Emitters** | ✅ | ❌ | ⚠️ |
| **Raytracer, Mandelbrot, CRC32 & Entropy Utilities** | ✅ | ❌ | ❌ |
| **Zero External Runtime Dependencies** | ✅ (`352 KB` binary) | ❌ (multi-GB CUDA/Python) | ⚠️ (SDK / browser) |
