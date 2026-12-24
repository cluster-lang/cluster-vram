// cluster-gpu: Linear Algebra, Signal Processing (DFT), and Tensor Compute Kernels
// Automatically dispatches to GPU VRAM (OpenGL 4.3 SSBO) with clean CPU fallback.

import std.ai.gpu
import std.tensor
import std.math
import "gpu_core.cl"

fn _cpu_matmul(&a: vector[float], &b: vector[float], m: int, k: int, n: int) -> vector[float]:
    out := _fvec_zeros(m * n)
    r := 0
    while r < m:
        p := 0
        while p < k:
            av := a[r * k + p]
            c := 0
            while c < n:
                out[r * n + c] = out[r * n + c] + av * b[p * n + c]
                c = c + 1
            p = p + 1
        r = r + 1
    return out

fn gpu_matmul(use_gpu: int, &a: vector[float], &b: vector[float], m: int, k: int, n: int) -> vector[float]:
    if m <= 0 or k <= 0 or n <= 0:
        return vector[float]()
    if use_gpu == 1:
        buf_a := gpu_alloc_f32(m * k)
        buf_b := gpu_alloc_f32(k * n)
        buf_c := gpu_alloc_f32(m * n)
        if buf_a.id > 0 and buf_b.id > 0 and buf_c.id > 0:
            ok_a := gpu_upload_vec(buf_a, &a, m, k)
            ok_b := gpu_upload_vec(buf_b, &b, k, n)
            if ok_a == 1 and ok_b == 1:
                ok_g := gpu_vram_compute_gemm(GPUBinding(buf_a.id, buf_a.elements), GPUBinding(buf_b.id, buf_b.elements), GPUBinding(buf_c.id, buf_c.elements), m, n, k)
                if ok_g == 1:
                    res := gpu_download_vec(buf_c, m, n)
                    gpu_free(buf_a)
                    gpu_free(buf_b)
                    gpu_free(buf_c)
                    if res.len() == m * n:
                        return res
        gpu_free(buf_a)
        gpu_free(buf_b)
        gpu_free(buf_c)
    return _cpu_matmul(&a, &b, m, k, n)

fn gpu_matmul_cached(use_gpu: int, buf_b: GpuBuffer, &a: vector[float], m: int, k: int, n: int) -> vector[float]:
    if use_gpu == 0 or buf_b.id <= 0:
        return vector[float]()
    t_a := from_vector(m, k, &a)
    t_c := tensor_zeros(m, n)
    ok := gpu_vram_scratch_gemm(t_a, GPUBinding(buf_b.id, buf_b.elements), t_c, m, n, k)
    if ok != 1:
        return vector[float]()
    return to_vector(t_c)

fn gpu_vec_add_bias(use_gpu: int, &a: vector[float], &b: vector[float], bias: float) -> vector[float]:
    n := a.len()
    if n == 0 or b.len() != n:
        return vector[float]()
    if use_gpu == 1:
        ba := gpu_alloc_f32(n)
        bb := gpu_alloc_f32(n)
        bc := gpu_alloc_f32(n)
        if ba.id > 0 and bb.id > 0 and bc.id > 0:
            if gpu_upload_vec(ba, &a, 1, n) == 1 and gpu_upload_vec(bb, &b, 1, n) == 1:
                if gpu_vram_compute_vector(GPUBinding(ba.id, n), GPUBinding(bb.id, n), GPUBinding(bc.id, n), n, bias) == 1:
                    res := gpu_download_vec(bc, 1, n)
                    gpu_free(ba)
                    gpu_free(bb)
                    gpu_free(bc)
                    if res.len() == n:
                        return res
        gpu_free(ba)
        gpu_free(bb)
        gpu_free(bc)
    out := _fvec_zeros(n)
    i := 0
    while i < n:
        out[i] = a[i] + b[i] + bias
        i = i + 1
    return out

fn gpu_rmsnorm(use_gpu: int, &x: vector[float], &w: vector[float], rows: int, dim: int, eps: float = 0.00001) -> vector[float]:
    if rows <= 0 or dim <= 0 or x.len() < rows * dim or w.len() < dim:
        return vector[float]()
    if use_gpu == 1:
        bx := gpu_alloc_f32(rows * dim)
        bw := gpu_alloc_f32(dim)
        by := gpu_alloc_f32(rows * dim)
        if bx.id > 0 and bw.id > 0 and by.id > 0:
            if gpu_upload_vec(bx, &x, rows, dim) == 1 and gpu_upload_vec(bw, &w, 1, dim) == 1:
                if gpu_vram_compute_rmsnorm(GPUBinding(bx.id, bx.elements), GPUBinding(bw.id, bw.elements), GPUBinding(by.id, by.elements), rows, dim, eps) == 1:
                    res := gpu_download_vec(by, rows, dim)
                    gpu_free(bx)
                    gpu_free(bw)
                    gpu_free(by)
                    if res.len() == rows * dim:
                        return res
        gpu_free(bx)
        gpu_free(bw)
        gpu_free(by)
    out := _fvec_zeros(rows * dim)
    r := 0
    while r < rows:
        sum_sq := 0.0
        i := 0
        while i < dim:
            v := x[r * dim + i]
            sum_sq = sum_sq + v * v
            i = i + 1
        rms := 1.0 / sqrt((sum_sq / float(dim)) + eps)
        i = 0
        while i < dim:
            out[r * dim + i] = x[r * dim + i] * rms * w[i]
            i = i + 1
        r = r + 1
    return out

fn gpu_swiglu(use_gpu: int, &gate: vector[float], &up: vector[float]) -> vector[float]:
    n := gate.len()
    if n == 0 or up.len() != n:
        return vector[float]()
    if use_gpu == 1:
        bg := gpu_alloc_f32(n)
        bu := gpu_alloc_f32(n)
        bo := gpu_alloc_f32(n)
        if bg.id > 0 and bu.id > 0 and bo.id > 0:
            if gpu_upload_vec(bg, &gate, 1, n) == 1 and gpu_upload_vec(bu, &up, 1, n) == 1:
                if gpu_vram_compute_swiglu(GPUBinding(bg.id, n), GPUBinding(bu.id, n), GPUBinding(bo.id, n), n) == 1:
                    res := gpu_download_vec(bo, 1, n)
                    gpu_free(bg)
                    gpu_free(bu)
                    gpu_free(bo)
                    if res.len() == n:
                        return res
        gpu_free(bg)
        gpu_free(bu)
        gpu_free(bo)
    out := _fvec_zeros(n)
    i := 0
    while i < n:
        x := gate[i]
        sig := 1.0 / (1.0 + exp(-x))
        out[i] = (x * sig) * up[i]
        i = i + 1
    return out

// GPU-Accelerated Discrete Fourier Transform (DFT) via GEMM:
// Computes magnitude spectrum |X[k]| for real signal x[0..n-1].
// Builds cos/sin basis matrices and dispatches 2 matrix-vector/GEMM multiplies on GPU.
fn gpu_dft_magnitude(use_gpu: int, &signal: vector[float]) -> vector[float]:
    n := signal.len()
    if n <= 0:
        return vector[float]()
    two_pi_over_n := 6.283185307179586 / float(n)
    w_cos := _fvec_zeros(n * n)
    w_sin := _fvec_zeros(n * n)
    k := 0
    while k < n:
        j := 0
        while j < n:
            ang := two_pi_over_n * float(k) * float(j)
            w_cos[j * n + k] = cos(ang)
            w_sin[j * n + k] = -sin(ang)
            j = j + 1
        k = k + 1
    re := gpu_matmul(use_gpu, &signal, &w_cos, 1, n, n)
    im := gpu_matmul(use_gpu, &signal, &w_sin, 1, n, n)
    mag := _fvec_zeros(n)
    i := 0
    while i < n:
        mag[i] = sqrt(re[i] * re[i] + im[i] * im[i])
        i = i + 1
    return mag
