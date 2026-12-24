// cluster-vram: OS-Less GPU Worker Swarm & Columnar Database Backend
// Keeps numeric tables and worker states resident in GPU VRAM and executes
// multi-row/multi-query projections and multi-step worker ticks in parallel.

import std.ai.gpu
import std.tensor
import "gpu_core.cl"
import "gpu_linalg.cl"

struct GpuTable:
    buf_id: int
    num_rows: int
    num_cols: int
    use_gpu: int
    cpu_data: vector[float]

// Upload a columnar/row-major numeric table [num_rows x num_cols] into VRAM once.
// Transposes to [num_cols x num_rows] in VRAM so multi-query projections run as one GEMM.
fn gpu_table_create(use_gpu: int, &rows_flat: vector[float], num_rows: int, num_cols: int) -> GpuTable:
    if num_rows <= 0 or num_cols <= 0 or rows_flat.len() < num_rows * num_cols:
        return GpuTable(0, 0, 0, 0, vector[float]())
    t_data := _fvec_zeros(num_cols * num_rows)
    r := 0
    while r < num_rows:
        c := 0
        while c < num_cols:
            t_data[c * num_rows + r] = rows_flat[r * num_cols + c]
            c = c + 1
        r = r + 1

    if use_gpu == 1:
        buf := gpu_alloc_f32(num_cols * num_rows)
        if buf.id > 0:
            if gpu_upload_vec(buf, &t_data, num_cols, num_rows) == 1:
                return GpuTable(buf.id, num_rows, num_cols, 1, vector[float]())
            gpu_free(buf)
    return GpuTable(0, num_rows, num_cols, 0, t_data)

fn gpu_table_free(&tbl: GpuTable):
    if tbl.buf_id > 0:
        gpu_free(GpuBuffer(tbl.buf_id, tbl.num_cols * tbl.num_rows, tbl.num_cols * tbl.num_rows * 4, 0))
    tbl.buf_id = 0
    tbl.cpu_data = vector[float]()

// Evaluate Q concurrent linear projections / scoring queries across all rows in VRAM:
// queries_flat is [num_queries x num_cols]; returns [num_queries x num_rows].
fn gpu_table_query_batch(&tbl: GpuTable, &queries_flat: vector[float], num_queries: int) -> vector[float]:
    if tbl.num_rows <= 0 or num_queries <= 0 or queries_flat.len() < num_queries * tbl.num_cols:
        return vector[float]()
    if tbl.use_gpu == 1 and tbl.buf_id > 0:
        res := gpu_matmul_cached(1, GpuBuffer(tbl.buf_id, tbl.num_cols * tbl.num_rows, tbl.num_cols * tbl.num_rows * 4, 0), &queries_flat, num_queries, tbl.num_cols, tbl.num_rows)
        if res.len() == num_queries * tbl.num_rows:
            return res
    return _cpu_matmul(&queries_flat, &tbl.cpu_data, num_queries, tbl.num_cols, tbl.num_rows)

// OS-less Parallel Worker Swarm:
// Runs `steps` ticks on `num_workers` independent workers (each with `dim` state values)
// completely inside GPU VRAM using ping-pong SSBO buffers without CPU round-trips.
fn gpu_swarm_run_steps(use_gpu: int, &init_states: vector[float], &rule_weights: vector[float], num_workers: int, dim: int, steps: int) -> vector[float]:
    if num_workers <= 0 or dim <= 0 or steps <= 0:
        return vector[float]()
    if init_states.len() < num_workers * dim or rule_weights.len() < dim * dim:
        return vector[float]()

    if use_gpu == 1:
        b_a := gpu_alloc_f32(num_workers * dim)
        b_b := gpu_alloc_f32(num_workers * dim)
        b_w := gpu_alloc_f32(dim * dim)
        if b_a.id > 0 and b_b.id > 0 and b_w.id > 0:
            ok1 := gpu_upload_vec(b_a, &init_states, num_workers, dim)
            ok2 := gpu_upload_vec(b_w, &rule_weights, dim, dim)
            if ok1 == 1 and ok2 == 1:
                cur_a := b_a
                cur_b := b_b
                s := 0
                ok_all := 1
                while s < steps and ok_all == 1:
                    ok_g := gpu_vram_compute_gemm(GPUBinding(cur_a.id, cur_a.elements), GPUBinding(b_w.id, b_w.elements), GPUBinding(cur_b.id, cur_b.elements), num_workers, dim, dim)
                    if ok_g != 1:
                        ok_all = 0
                    tmp := cur_a
                    cur_a = cur_b
                    cur_b = tmp
                    s = s + 1
                if ok_all == 1:
                    out := gpu_download_vec(cur_a, num_workers, dim)
                    gpu_free(b_a)
                    gpu_free(b_b)
                    gpu_free(b_w)
                    if out.len() == num_workers * dim:
                        return out
        gpu_free(b_a)
        gpu_free(b_b)
        gpu_free(b_w)

    // CPU fallback
    cur := init_states
    s := 0
    while s < steps:
        cur = _cpu_matmul(&cur, &rule_weights, num_workers, dim, dim)
        s = s + 1
    return cur
