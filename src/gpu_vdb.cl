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

// ============================================================================
// 4-Bit Q4 Quantized Vector Index (~6.4x smaller VRAM footprint!)
// Block size = 32 elements, symmetric signed nibble [-8..7] stored as (q + 8).
// ============================================================================

struct GpuVectorIndexQ4:
    buf_q_id: int
    buf_s_id: int
    num_vecs: int
    dim: int
    use_gpu: int
    qbytes: vector[int]
    qscales: vector[float]

fn _quantize_q4_flat(&src: vector[float], &qbytes_out: vector[int], &qscales_out: vector[float]):
    n := src.len()
    i := 0
    while i < n:
        bend := i + 32
        if bend > n: bend = n
        amax := 0.0
        j := i
        while j < bend:
            av := src[j]
            if av < 0.0: av = -av
            if av > amax: amax = av
            j = j + 1
        sc := amax / 7.0
        if sc < 0.0000001: sc = 0.0000001
        qscales_out.push(sc)
        inv_sc := 1.0 / sc
        j = i
        while j < i + 32:
            q0 := 0
            q1 := 0
            if j < bend:
                v0 := src[j] * inv_sc
                if v0 >= 0.0: q0 = int(v0 + 0.5)
                else: q0 = int(v0 - 0.5)
                if q0 > 7: q0 = 7
                if q0 < -8: q0 = -8
            if j + 1 < bend:
                v1 := src[j + 1] * inv_sc
                if v1 >= 0.0: q1 = int(v1 + 0.5)
                else: q1 = int(v1 - 0.5)
                if q1 > 7: q1 = 7
                if q1 < -8: q1 = -8
            packed := ((q0 + 8) & 15) | (((q1 + 8) & 15) << 4)
            qbytes_out.push(packed)
            j = j + 2
        i = i + 32

fn vdb_create_q4(use_gpu: int, &vectors: vector[float], num_vecs: int, dim: int) -> GpuVectorIndexQ4:
    if num_vecs <= 0 or dim <= 0 or vectors.len() < num_vecs * dim:
        return GpuVectorIndexQ4(0, 0, 0, 0, 0, vector[int](), vector[float]())
    db_t := _fvec_zeros(dim * num_vecs)
    r := 0
    while r < num_vecs:
        ss := 0.0
        c := 0
        while c < dim:
            v := vectors[r * dim + c]
            ss = ss + v * v
            c = c + 1
        inv := 1.0
        if ss > 0.000000000001: inv = 1.0 / sqrt(ss)
        c = 0
        while c < dim:
            db_t[c * num_vecs + r] = vectors[r * dim + c] * inv
            c = c + 1
        r = r + 1

    qb := vector[int]()
    qs := vector[float]()
    _quantize_q4_flat(&db_t, &qb, &qs)

    if use_gpu == 1:
        bq := gpu_alloc_bytes(qb.len())
        bs := gpu_alloc_f32(qs.len())
        if bq.id > 0 and bs.id > 0:
            ok_q := gpu_upload_raw_bytes(bq, &qb)
            ok_s := gpu_upload_vec(bs, &qs, 1, qs.len())
            if ok_q == 1 and ok_s == 1:
                return GpuVectorIndexQ4(bq.id, bs.id, num_vecs, dim, 1, qb, qs)
        gpu_free(bq)
        gpu_free(bs)
    return GpuVectorIndexQ4(0, 0, num_vecs, dim, 0, qb, qs)

fn vdb_free_q4(&idx: GpuVectorIndexQ4):
    if idx.buf_q_id > 0:
        gpu_free(GpuBuffer(idx.buf_q_id, 0, 0, 1))
    if idx.buf_s_id > 0:
        gpu_free(GpuBuffer(idx.buf_s_id, 0, 0, 0))
    idx.buf_q_id = 0
    idx.buf_s_id = 0
    idx.qbytes = vector[int]()
    idx.qscales = vector[float]()

fn vdb_search_q4(&idx: GpuVectorIndexQ4, &query: vector[float], top_k: int) -> vector[SearchHit]:
    if idx.num_vecs <= 0 or query.len() != idx.dim or top_k <= 0:
        return vector[SearchHit]()
    qn := _normalize_vec(&query)
    scores := vector[float]()
    if idx.use_gpu == 1 and idx.buf_q_id > 0 and idx.buf_s_id > 0:
        t_a := from_vector(1, idx.dim, &qn)
        t_c := tensor_zeros(1, idx.num_vecs)
        if gpu_vram_scratch_gemm_q4(t_a, GPUBinding(idx.buf_q_id, 0), GPUBinding(idx.buf_s_id, 0), t_c, 1, idx.num_vecs, idx.dim, 0) == 1:
            scores = to_vector(t_c)
    if scores.len() != idx.num_vecs:
        // CPU dequantize dot fallback
        scores = _fvec_zeros(idx.num_vecs)
        c := 0
        while c < idx.dim:
            qv := qn[c]
            r := 0
            while r < idx.num_vecs:
                flat_idx := c * idx.num_vecs + r
                blk := flat_idx / 32
                off := flat_idx % 32
                b := idx.qbytes[blk * 16 + (off / 2)]
                nib := b & 15
                if (off % 2) == 1: nib = (b >> 4) & 15
                val := float(nib - 8) * idx.qscales[blk]
                scores[r] = scores[r] + qv * val
                r = r + 1
            c = c + 1

    k := top_k
    if k > idx.num_vecs: k = idx.num_vecs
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
