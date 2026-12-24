// cluster-gpu: Core GPU Hardware Probe, Context & VRAM Buffer Pool
// Works across NVIDIA (including legacy Fermi GT 610 via Mesa Nouveau), AMD, Intel, and Apple.

import std.ai.gpu
import std.tensor
import std.binpack

struct GpuContext:
    enabled: int
    vendor: string
    renderer: string
    total_mb: int
    avail_mb: int
    device_count: int
    has_cublas: int

struct GpuBuffer:
    id: int
    elements: int
    byte_size: int
    is_bytes: int

struct GpuPool:
    buf_ids: vector[int]
    total_bytes: int

fn _fvec_zeros(n: int) -> vector[float]:
    v := vector[float]()
    i := 0
    while i < n:
        v.push(0.0)
        i = i + 1
    return v

fn _ivec_zeros(n: int) -> vector[int]:
    v := vector[int]()
    i := 0
    while i < n:
        v.push(0)
        i = i + 1
    return v

fn gpu_open(enable: int = 1, device_idx: int = 0) -> GpuContext:
    if enable == 0:
        return GpuContext(0, "CPU", "Software Fallback", 0, 0, 0, 0)
    if device_idx > 0:
        gpu_vram_set_device(device_idx)
    ok := gpu_vram_init()
    if ok != 1:
        return GpuContext(0, "CPU", "Unavailable (CPU Fallback)", 0, 0, 0, 0)
    total_mb := gpu_vram_total_memory_mb()
    avail_mb := gpu_vram_available_memory_mb()
    vendor := gpu_vram_query_vendor()
    renderer := gpu_vram_query_renderer()
    ndev := gpu_vram_device_count()
    cb := gpu_vram_cublas_init()
    return GpuContext(1, vendor, renderer, total_mb, avail_mb, ndev, cb)

fn gpu_print_info(&ctx: GpuContext):
    if ctx.enabled == 0:
        println("[cluster-vram] Status: Disabled / Unavailable (" + ctx.renderer + ")")
        return
    println("[cluster-vram] GPU Active   : " + ctx.vendor + " | " + ctx.renderer)
    println("[cluster-vram] VRAM         : " + str(ctx.avail_mb) + " MB free / " + str(ctx.total_mb) + " MB total")
    println("[cluster-vram] Devices      : " + str(ctx.device_count) + " | cuBLAS: " + str(ctx.has_cublas))
    println("[cluster-vram] Compute API  : OpenGL 4.3 SSBO (GLSL 4.30)")

fn gpu_alloc_f32(elements: int) -> GpuBuffer:
    if elements <= 0:
        return GpuBuffer(0, 0, 0, 0)
    b := gpu_vram_allocate(elements)
    if b.buf_id <= 0:
        return GpuBuffer(0, 0, 0, 0)
    return GpuBuffer(b.buf_id, elements, elements * 4, 0)

fn gpu_alloc_bytes(byte_count: int) -> GpuBuffer:
    if byte_count <= 0:
        return GpuBuffer(0, 0, 0, 1)
    b := gpu_vram_allocate_bytes(byte_count)
    if b.buf_id <= 0:
        return GpuBuffer(0, 0, 0, 1)
    return GpuBuffer(b.buf_id, byte_count, byte_count, 1)

fn gpu_free(buf: GpuBuffer):
    if buf.id > 0:
        gpu_vram_release(GPUBinding(buf.id, buf.elements))

fn gpu_upload_vec(buf: GpuBuffer, &data: vector[float], rows: int, cols: int) -> int:
    if buf.id <= 0 or rows <= 0 or cols <= 0:
        return 0
    if data.len() < rows * cols:
        return 0
    t := from_vector(rows, cols, &data)
    return gpu_vram_upload_tensor(GPUBinding(buf.id, buf.elements), t)

fn gpu_download_vec(buf: GpuBuffer, rows: int, cols: int) -> vector[float]:
    if buf.id <= 0 or rows <= 0 or cols <= 0:
        return vector[float]()
    t := tensor_zeros(rows, cols)
    ok := gpu_vram_download_tensor(GPUBinding(buf.id, buf.elements), t)
    if ok != 1:
        return vector[float]()
    return to_vector(t)

fn gpu_upload_raw_bytes(buf: GpuBuffer, &raw: vector[int]) -> int:
    if buf.id <= 0 or raw.len() <= 0:
        return 0
    n := raw.len()
    bb := binbuf_new(n)
    i := 0
    while i < n:
        binbuf_push_u8(&bb, raw[i] & 255)
        i = i + 1
    ok := gpu_vram_upload_bytes(GPUBinding(buf.id, buf.elements), bb.buf, n)
    binbuf_free(bb)
    return ok

fn gpu_load_file_vram(path: string) -> GpuBuffer:
    b := gpu_vram_load_file(path)
    if b.buf_id <= 0:
        return GpuBuffer(0, 0, 0, 1)
    return GpuBuffer(b.buf_id, b.num_elements, b.num_elements, 1)

fn gpu_sample_hex(buf: GpuBuffer, num_bytes: int) -> string:
    if buf.id <= 0:
        return ""
    return gpu_vram_sample_hex(GPUBinding(buf.id, buf.elements), num_bytes)

fn gpu_pool_new() -> GpuPool:
    return GpuPool(vector[int](), 0)

fn gpu_pool_track(&pool: GpuPool, buf: GpuBuffer) -> GpuBuffer:
    if buf.id > 0:
        pool.buf_ids.push(buf.id)
        pool.total_bytes = pool.total_bytes + buf.byte_size
    return buf

fn gpu_pool_free_all(&pool: GpuPool):
    i := 0
    while i < pool.buf_ids.len():
        id := pool.buf_ids[i]
        if id > 0:
            gpu_vram_release(GPUBinding(id, 0))
        i = i + 1
    pool.buf_ids = vector[int]()
    pool.total_bytes = 0
