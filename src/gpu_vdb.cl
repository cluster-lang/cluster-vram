// cluster-gpu: VRAM-Resident Vector Search Engine (cluster-vdb) & Numeric Analytics
// Stores normalized vector matrices inside GPU VRAM and runs parallel similarity search.

import std.math
import "gpu_core.cl"
import "gpu_linalg.cl"

struct GpuVectorIndex:
    buf_id: int
    num_vecs: int
    dim: int
    use_gpu: int
    cpu_copy: vector[float]

fn _normalize_vec(&v: vector[float]) -> vector[float]:
    n := v.len()
    ss := 0.0
    i := 0
    while i < n:
        ss = ss + v[i] * v[i]
        i = i + 1
    inv := 1.0
    if ss > 0.000000000001:
        inv = 1.0 / sqrt(ss)
    out := _fvec_zeros(n)
    i = 0
    while i < n:
        out[i] = v[i] * inv
        i = i + 1
    return out

// Build a VRAM-resident vector index from flat row-major vectors [num_vecs * dim].
// Transposes into [dim * num_vecs] in VRAM so query [1 x dim] * DB^T [dim x num_vecs]
// computes all cosine similarities in a single GPU GEMM dispatch.
fn vdb_create(use_gpu: int, &vectors: vector[float], num_vecs: int, dim: int) -> GpuVectorIndex:
    if num_vecs <= 0 or dim <= 0 or vectors.len() < num_vecs * dim:
        return GpuVectorIndex(0, 0, 0, 0, vector[float]())
    db_t := _fvec_zeros(dim * num_vecs)
    r := 0
    while r < num_vecs:
        ss := 0.0
        c := 0
        while c < dim:
            val := vectors[r * dim + c]
            ss = ss + val * val
            c = c + 1
        inv := 1.0
        if ss > 0.000000000001:
            inv = 1.0 / sqrt(ss)
        c = 0
        while c < dim:
            db_t[c * num_vecs + r] = vectors[r * dim + c] * inv
            c = c + 1
        r = r + 1

    buf_id := 0
    actual_gpu := 0
    if use_gpu == 1:
        buf := gpu_alloc_f32(dim * num_vecs)
        if buf.id > 0:
            if gpu_upload_vec(buf, &db_t, dim, num_vecs) == 1:
                buf_id = buf.id
                actual_gpu = 1
            else:
                gpu_free(buf)
    if actual_gpu == 1:
        return GpuVectorIndex(buf_id, num_vecs, dim, 1, vector[float]())
    return GpuVectorIndex(0, num_vecs, dim, 0, db_t)

fn vdb_free(&idx: GpuVectorIndex):
    if idx.buf_id > 0:
        gpu_free(GpuBuffer(idx.buf_id, idx.dim * idx.num_vecs, idx.dim * idx.num_vecs * 4, 0))
    idx.buf_id = 0
    idx.cpu_copy = vector[float]()

struct SearchHit:
    index: int
    score: float

fn vdb_search(&idx: GpuVectorIndex, &query: vector[float], top_k: int) -> vector[SearchHit]:
    if idx.num_vecs <= 0 or query.len() != idx.dim or top_k <= 0:
        return vector[SearchHit]()
    qn := _normalize_vec(&query)
    scores := vector[float]()
    if idx.use_gpu == 1 and idx.buf_id > 0:
        scores = gpu_matmul_cached(1, GpuBuffer(idx.buf_id, idx.dim * idx.num_vecs, idx.dim * idx.num_vecs * 4, 0), &qn, 1, idx.dim, idx.num_vecs)
    if scores.len() != idx.num_vecs:
        // CPU fallback if GPU unavailable or failed
        if idx.cpu_copy.len() == idx.dim * idx.num_vecs:
            scores = _cpu_matmul(&qn, &idx.cpu_copy, 1, idx.dim, idx.num_vecs)
        else:
            return vector[SearchHit]()

    k := top_k
    if k > idx.num_vecs:
        k = idx.num_vecs
    used := _ivec_zeros(idx.num_vecs)
    hits := vector[SearchHit]()
    step := 0
    while step < k:
        best_i := -1
        best_s := -999999.0
        i := 0
        while i < idx.num_vecs:
            if used[i] == 0 and scores[i] > best_s:
                best_s = scores[i]
                best_i = i
            i = i + 1
        if best_i >= 0:
            used[best_i] = 1
            hits.push(SearchHit(best_i, best_s))
        step = step + 1
    return hits

// Numeric column dot-product sum (useful for cluster-sql SUM(a * b) / projections)
fn gpu_col_dot(use_gpu: int, &col_a: vector[float], &col_b: vector[float]) -> float:
    n := col_a.len()
    if n == 0 or col_b.len() != n:
        return 0.0
    res := gpu_matmul(use_gpu, &col_a, &col_b, 1, n, 1)
    if res.len() == 1:
        return res[0]
    return 0.0
