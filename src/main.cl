// cluster-gpu v1.0.0 - Universal GPU Compute, VRAM Vector Search, Raytracing & Shader Toolkit

import std.sys
import std.sysutil
import std.fs
import std.strings
import "gpu_core.cl"
import "gpu_linalg.cl"
import "gpu_vdb.cl"
import "gpu_gfx.cl"
import "gpu_hash.cl"
import "gpu_worker.cl"
import "gpu_io.cl"

const CLUSTER_GPU_VERSION: string = "1.1.0"

fn _now_ms() -> int:
    return sys_monotonic_ns() / 1000000

fn _parse_int(s: string) -> int:
    n := str_len(s)
    if n == 0:
        return 0
    p := str_cstr(s)
    sign := 1
    i := 0
    if ptr_read_u8(p) == 45:
        sign = -1
        i = 1
    val := 0
    while i < n:
        c := ptr_read_u8(ptr_add(p, i))
        if c >= 48 and c <= 57:
            val = val * 10 + (c - 48)
        i = i + 1
    return val * sign

fn _print_usage():
    println("cluster-vram " + CLUSTER_GPU_VERSION + " - Reusable GPU & VRAM Compute Library + CLI (Pure Cluster)")
    println("")
    println("Usage:")
    println("  cluster-vram info")
    println("  cluster-vram bench [--size N]                 Benchmark CPU vs GPU (GEMM, VDB Search, DFT)")
    println("  cluster-vram swarm-bench [--rows R --cols C --queries Q]  Benchmark DB batch & worker swarm")
    println("  cluster-vram swarm-nl                         Benchmark non-linear GEMM->RMSNorm->SwiGLU swarm")
    println("  cluster-vram db-scan <rows> <cols>            VRAM columnar scoring & filter count")
    println("  cluster-vram vsearch <num_vecs> <dim> <topk>  Run VRAM-resident cosine similarity search")
    println("  cluster-vram vsearch-q4 <n> <dim> <topk>      Run 4-bit Q4 quantized VRAM similarity search")
    println("  cluster-vram load-csv <file.csv> [topk]       Load numeric CSV into VRAM & search top-K")
    println("  cluster-vram serve [--device N]               Persistent stdin/stdout pipe server for Python/apps")
    println("  cluster-vram dft <n>                          Run GPU-accelerated Discrete Fourier Transform")
    println("  cluster-vram ray <w> <h> -o <out.ppm>         Render raytraced sphere scene to PPM")
    println("  cluster-vram fractal <w> <h> -o <out.ppm>     Render Mandelbrot fractal to PPM")
    println("  cluster-vram shader <glsl|ptx|wgsl> <kernel>  Emit compute shader (gemm|rmsnorm|sobel|crc32|vm)")
    println("  cluster-vram hash <file>                      Compute CRC32, block hashes & Shannon entropy")
    println("  cluster-vram --version | --help")

extern fn fopen(path: ptr, mode: ptr) -> ptr
extern fn fwrite(buf: ptr, size: int, count: int, fp: ptr) -> int
extern fn fclose(fp: ptr) -> int
extern fn fflush(fp: ptr) -> int
extern fn getchar() -> i32

fn _write_bytes_file(path: string, &bytes: vector[int]) -> int:
    fp := fopen(str_cstr(path), str_cstr("wb"))
    if fp == null:
        return 0
    n := bytes.len()
    if n > 0:
        buf := mem_alloc(n + 4)
        i := 0
        while i < n:
            ptr_write_u8(ptr_add(buf, i), bytes[i] & 255)
            i = i + 1
        fwrite(buf, 1, n, fp)
        mem_free(buf)
    fclose(fp)
    return 1

fn _cmd_info() -> int:
    ctx := gpu_open(1)
    gpu_print_info(&ctx)
    return 0

fn _cmd_bench(size: int) -> int:
    ctx := gpu_open(1)
    gpu_print_info(&ctx)
    println("")
    m := size
    k := size
    n := size
    println("=== [1] Dense Matrix Multiply (" + str(m) + "x" + str(k) + " * " + str(k) + "x" + str(n) + ") ===")
    a := _fvec_zeros(m * k)
    b := _fvec_zeros(k * n)
    i := 0
    while i < m * k:
        a[i] = float((i % 17) + 1) * 0.01
        i = i + 1
    i = 0
    while i < k * n:
        b[i] = float((i % 13) + 1) * 0.01
        i = i + 1

    t0 := _now_ms()
    c_cpu := _cpu_matmul(&a, &b, m, k, n)
    t1 := _now_ms()
    cpu_ms := t1 - t0

    gpu_ms := -1
    max_diff := 0.0
    if ctx.enabled == 1:
        t2 := _now_ms()
        c_gpu := gpu_matmul(1, &a, &b, m, k, n)
        t3 := _now_ms()
        gpu_ms = t3 - t2
        i = 0
        while i < c_cpu.len() and i < c_gpu.len():
            d := c_cpu[i] - c_gpu[i]
            if d < 0.0: d = -d
            if d > max_diff: max_diff = d
            i = i + 1

    println("CPU time : " + str(cpu_ms) + " ms")
    if ctx.enabled == 1:
        println("GPU time : " + str(gpu_ms) + " ms (max error: " + str(max_diff) + ")")
    else:
        println("GPU time : skipped (no OpenGL 4.3 compute context)")

    println("")
    println("=== [2] VRAM-Resident Vector Search (20000 vectors x 64 dim, top-5) ===")
    nv := 20000
    dim := 64
    vecs := _fvec_zeros(nv * dim)
    i = 0
    while i < nv * dim:
        vecs[i] = float(((i * 37) % 101) - 50) * 0.02
        i = i + 1
    q := _fvec_zeros(dim)
    i = 0
    while i < dim:
        q[i] = vecs[42 * dim + i]
        i = i + 1

    idx_cpu := vdb_create(0, &vecs, nv, dim)
    tc0 := _now_ms()
    hits_cpu := vdb_search(&idx_cpu, &q, 5)
    tc1 := _now_ms()
    vdb_free(&idx_cpu)
    println("CPU VDB search : " + str(tc1 - tc0) + " ms | top1 id=" + str(hits_cpu[0].index))

    if ctx.enabled == 1:
        tu0 := _now_ms()
        idx_gpu := vdb_create(1, &vecs, nv, dim)
        tu1 := _now_ms()
        tg0 := _now_ms()
        hits_gpu := vdb_search(&idx_gpu, &q, 5)
        tg1 := _now_ms()
        vdb_free(&idx_gpu)
        println("GPU VRAM load  : " + str(tu1 - tu0) + " ms (one-time upload)")
        println("GPU VDB search : " + str(tg1 - tg0) + " ms | top1 id=" + str(hits_gpu[0].index))
    return 0

fn _cmd_vsearch(num_vecs: int, dim: int, topk: int) -> int:
    ctx := gpu_open(1)
    vecs := _fvec_zeros(num_vecs * dim)
    i := 0
    while i < num_vecs * dim:
        vecs[i] = float(((i * 19 + 7) % 97) - 48) * 0.02
        i = i + 1
    target_id := num_vecs / 3
    q := _fvec_zeros(dim)
    i = 0
    while i < dim:
        q[i] = vecs[target_id * dim + i]
        i = i + 1
    t0 := _now_ms()
    idx := vdb_create(ctx.enabled, &vecs, num_vecs, dim)
    t1 := _now_ms()
    hits := vdb_search(&idx, &q, topk)
    t2 := _now_ms()
    println("Indexed " + str(num_vecs) + " x " + str(dim) + " vectors (GPU=" + str(idx.use_gpu) + ") in " + str(t1 - t0) + " ms")
    println("Query finished in " + str(t2 - t1) + " ms (expected match id=" + str(target_id) + "):")
    i = 0
    while i < hits.len():
        println("  #" + str(i + 1) + " id=" + str(hits[i].index) + " score=" + str(hits[i].score))
        i = i + 1
    vdb_free(&idx)
    return 0

fn _cmd_dft(n: int) -> int:
    ctx := gpu_open(1)
    sig := _fvec_zeros(n)
    i := 0
    while i < n:
        // 2-tone test signal at bin 3 and bin 7
        sig[i] = sin(6.283185307179586 * 3.0 * float(i) / float(n)) + 0.5 * cos(6.283185307179586 * 7.0 * float(i) / float(n))
        i = i + 1
    t0 := _now_ms()
    mag := gpu_dft_magnitude(ctx.enabled, &sig)
    t1 := _now_ms()
    println("DFT(" + str(n) + ") GPU=" + str(ctx.enabled) + " completed in " + str(t1 - t0) + " ms")
    println("  bin[0]=" + str(mag[0]) + " bin[3]=" + str(mag[3]) + " bin[7]=" + str(mag[7]))
    return 0

fn _cmd_hash(path: string) -> int:
    if path_exists(path) == 0:
        println("Error: file not found: " + path)
        return 1
    txt := read_text(path)
    raw := vector[int]()
    n := str_len(txt)
    p := str_cstr(txt)
    i := 0
    while i < n:
        raw.push(ptr_read_u8(ptr_add(p, i)))
        i = i + 1
    crc := gpu_crc32_bytes(&raw)
    blocks := gpu_fnv1a_block_hashes(&raw, 4096)
    ent := gpu_shannon_entropy(&raw)
    println("File    : " + path + " (" + str(raw.len()) + " bytes)")
    println("CRC32   : " + str(crc))
    println("Blocks  : " + str(blocks.len()) + " (4096-byte FNV-1a chunks)")
    println("Entropy : " + str(ent) + " bits/byte")
    return 0

fn _cmd_swarm_bench(rows: int, cols: int, queries: int) -> int:
    ctx := gpu_open(1)
    gpu_print_info(&ctx)
    println("")
    println("=== [A] Columnar DB Multi-Query Scoring (" + str(rows) + " rows x " + str(cols) + " cols x " + str(queries) + " queries) ===")
    tbl_data := _fvec_zeros(rows * cols)
    i := 0
    while i < rows * cols:
        tbl_data[i] = float(((i * 29 + 3) % 53) - 26) * 0.01
        i = i + 1
    q_data := _fvec_zeros(queries * cols)
    i = 0
    while i < queries * cols:
        q_data[i] = float(((i * 11 + 5) % 31) - 15) * 0.05
        i = i + 1

    tbl_cpu := gpu_table_create(0, &tbl_data, rows, cols)
    tc0 := _now_ms()
    res_cpu := gpu_table_query_batch(&tbl_cpu, &q_data, queries)
    tc1 := _now_ms()
    gpu_table_free(&tbl_cpu)
    println("CPU DB batch : " + str(tc1 - tc0) + " ms (results=" + str(res_cpu.len()) + ")")

    if ctx.enabled == 1:
        tu0 := _now_ms()
        tbl_gpu := gpu_table_create(1, &tbl_data, rows, cols)
        tu1 := _now_ms()
        tg0 := _now_ms()
        res_gpu := gpu_table_query_batch(&tbl_gpu, &q_data, queries)
        tg1 := _now_ms()
        gpu_table_free(&tbl_gpu)
        max_d := 0.0
        i = 0
        while i < res_cpu.len() and i < res_gpu.len():
            d := res_cpu[i] - res_gpu[i]
            if d < 0.0: d = -d
            if d > max_d: max_d = d
            i = i + 1
        println("GPU VRAM load: " + str(tu1 - tu0) + " ms (one-time upload)")
        println("GPU DB batch : " + str(tg1 - tg0) + " ms (max error=" + str(max_d) + ")")

    println("")
    nw := 2048
    dim := 64
    steps := 8
    println("=== [B] OS-Less Worker Swarm (" + str(nw) + " workers x " + str(dim) + " state x " + str(steps) + " VRAM ticks) ===")
    init_s := _fvec_zeros(nw * dim)
    i = 0
    while i < nw * dim:
        init_s[i] = float((i % 19) + 1) * 0.01
        i = i + 1
    rules := _fvec_zeros(dim * dim)
    i = 0
    while i < dim * dim:
        rules[i] = float(((i * 7) % 13) - 6) * 0.005
        i = i + 1

    sc0 := _now_ms()
    out_cpu := gpu_swarm_run_steps(0, &init_s, &rules, nw, dim, steps)
    sc1 := _now_ms()
    println("CPU swarm    : " + str(sc1 - sc0) + " ms")

    if ctx.enabled == 1:
        sg0 := _now_ms()
        out_gpu := gpu_swarm_run_steps(1, &init_s, &rules, nw, dim, steps)
        sg1 := _now_ms()
        max_sd := 0.0
        i = 0
        while i < out_cpu.len() and i < out_gpu.len():
            d := out_cpu[i] - out_gpu[i]
            if d < 0.0: d = -d
            if d > max_sd: max_sd = d
            i = i + 1
        println("GPU swarm    : " + str(sg1 - sg0) + " ms (max error=" + str(max_sd) + ")")
    return 0

fn _cmd_db_scan(rows: int, cols: int) -> int:
    ctx := gpu_open(1)
    tbl_data := _fvec_zeros(rows * cols)
    i := 0
    while i < rows * cols:
        tbl_data[i] = float((i % 23) + 1) * 0.1
        i = i + 1
    w := _fvec_zeros(cols)
    i = 0
    while i < cols:
        w[i] = 1.0 / float(cols)
        i = i + 1
    t0 := _now_ms()
    tbl := gpu_table_create(ctx.enabled, &tbl_data, rows, cols)
    scores := gpu_table_query_batch(&tbl, &w, 1)
    hits := 0
    i = 0
    while i < scores.len():
        if scores[i] > 1.2:
            hits = hits + 1
        i = i + 1
    gpu_table_free(&tbl)
    t1 := _now_ms()
    println("DB Scan (" + str(rows) + " x " + str(cols) + ", GPU=" + str(tbl.use_gpu) + "): " + str(hits) + " matching rows (> 1.2) in " + str(t1 - t0) + " ms")
    return 0

fn _cmd_vsearch_q4(num_vecs: int, dim: int, topk: int) -> int:
    ctx := gpu_open(1)
    vecs := _fvec_zeros(num_vecs * dim)
    i := 0
    while i < num_vecs * dim:
        vecs[i] = float(((i * 19 + 7) % 97) - 48) * 0.02
        i = i + 1
    target_id := num_vecs / 3
    q := _fvec_zeros(dim)
    i = 0
    while i < dim:
        q[i] = vecs[target_id * dim + i]
        i = i + 1

    f32_bytes := num_vecs * dim * 4
    q4_bytes := ((num_vecs * dim + 31) / 32) * 20
    t0 := _now_ms()
    idx := vdb_create_q4(ctx.enabled, &vecs, num_vecs, dim)
    t1 := _now_ms()
    hits := vdb_search_q4(&idx, &q, topk)
    t2 := _now_ms()
    println("Q4 Indexed " + str(num_vecs) + " x " + str(dim) + " vectors (GPU=" + str(idx.use_gpu) + ") in " + str(t1 - t0) + " ms")
    println("VRAM size  : " + str(q4_bytes) + " bytes (vs " + str(f32_bytes) + " bytes f32)")
    println("Q4 Query   : " + str(t2 - t1) + " ms (expected match id=" + str(target_id) + "):")
    i = 0
    while i < hits.len():
        println("  #" + str(i + 1) + " id=" + str(hits[i].index) + " score=" + str(hits[i].score))
        i = i + 1
    vdb_free_q4(&idx)
    return 0

fn _cmd_load_csv(path: string, topk: int) -> int:
    ctx := gpu_open(1)
    lm := io_load_csv_matrix(path, 1)
    if lm.ok == 0:
        println("Error: failed to load numeric CSV: " + path)
        return 1
    q := _fvec_zeros(lm.cols)
    c := 0
    while c < lm.cols:
        q[c] = lm.data[c]
        c = c + 1
    t0 := _now_ms()
    idx := vdb_create(ctx.enabled, &lm.data, lm.rows, lm.cols)
    hits := vdb_search(&idx, &q, topk)
    t1 := _now_ms()
    println("Loaded CSV " + path + " (" + str(lm.rows) + " x " + str(lm.cols) + ", GPU=" + str(idx.use_gpu) + ") & queried row 0 in " + str(t1 - t0) + " ms:")
    i := 0
    while i < hits.len():
        println("  #" + str(i + 1) + " row=" + str(hits[i].index) + " score=" + str(hits[i].score))
        i = i + 1
    vdb_free(&idx)
    return 0

fn _cmd_swarm_nl() -> int:
    ctx := gpu_open(1)
    gpu_print_info(&ctx)
    nw := 1024
    dim := 64
    steps := 6
    init_s := _fvec_zeros(nw * dim)
    i := 0
    while i < nw * dim:
        init_s[i] = float((i % 17) + 1) * 0.02
        i = i + 1
    wg := _fvec_zeros(dim * dim)
    wu := _fvec_zeros(dim * dim)
    i = 0
    while i < dim * dim:
        wg[i] = float(((i * 5) % 11) - 5) * 0.01
        wu[i] = float(((i * 7) % 13) - 6) * 0.01
        i = i + 1
    nw_vec := _fvec_zeros(dim)
    i = 0
    while i < dim:
        nw_vec[i] = 1.0
        i = i + 1

    tc0 := _now_ms()
    out_cpu := gpu_swarm_run_nonlinear(0, &init_s, &wg, &wu, &nw_vec, nw, dim, steps)
    tc1 := _now_ms()
    println("CPU Non-Linear Swarm (" + str(nw) + " x " + str(dim) + " x " + str(steps) + " ticks): " + str(tc1 - tc0) + " ms")
    if ctx.enabled == 1:
        tg0 := _now_ms()
        out_gpu := gpu_swarm_run_nonlinear(1, &init_s, &wg, &wu, &nw_vec, nw, dim, steps)
        tg1 := _now_ms()
        max_d := 0.0
        i = 0
        while i < out_cpu.len() and i < out_gpu.len():
            d := out_cpu[i] - out_gpu[i]
            if d < 0.0: d = -d
            if d > max_d: max_d = d
            i = i + 1
        println("GPU Non-Linear Swarm (" + str(nw) + " x " + str(dim) + " x " + str(steps) + " ticks): " + str(tg1 - tg0) + " ms (max error=" + str(max_d) + ")")
    return 0

fn _serve_reply(s: string):
    msg := s + "\n"
    sys_write(1, str_cstr(msg), str_len(msg))
fn _stdin_readline() -> string:
    cap := 8192
    buf := mem_alloc(cap)
    n := 0
    while n < cap - 1:
        ch := int(getchar())
        if ch < 0:
            break
        ptr_write_u8(ptr_add(buf, n), ch & 255)
        n = n + 1
        if ch == 10:
            break
    ptr_write_u8(ptr_add(buf, n), 0)
    s := cstr_to_str(buf)
    mem_free(buf)
    return s

fn _split_ws(line: string) -> vector[string]:
    out := vector[string]()
    n := str_len(line)
    p := str_cstr(line)
    cur := ""
    i := 0
    while i <= n:
        ws := 0
        if i == n:
            ws = 1
        else:
            c := ptr_read_u8(ptr_add(p, i))
            if c == 32 or c == 9 or c == 10 or c == 13:
                ws = 1
        if ws == 1:
            if str_len(cur) > 0:
                out.push(cur)
                cur = ""
        else:
            cur = cur + str_char_at(line, i)
        i = i + 1
    return out

fn _cmd_serve(dev_idx: int) -> int:
    ctx := gpu_open(1, dev_idx)
    _serve_reply("{\"status\":\"ready\",\"gpu\":" + str(ctx.enabled) + ",\"renderer\":\"" + ctx.renderer + "\",\"avail_mb\":" + str(ctx.avail_mb) + "}")
    mut vdb := GpuVectorIndex(0, 0, 0, 0, vector[float]())
    mut tbl := GpuTable(0, 0, 0, 0, vector[float]())
    while true:
        line := _stdin_readline()
        if str_len(line) == 0:
            break
        toks := _split_ws(line)
        if toks.len() == 0:
            continue
        op := toks[0]
        if op == "QUIT" or op == "EXIT":
            _serve_reply("{\"ok\":1,\"bye\":1}")
            break
        elif op == "PING":
            _serve_reply("{\"ok\":1,\"pong\":1,\"gpu\":" + str(ctx.enabled) + "}")
        elif op == "INFO":
            _serve_reply("{\"ok\":1,\"gpu\":" + str(ctx.enabled) + ",\"vendor\":\"" + ctx.vendor + "\",\"renderer\":\"" + ctx.renderer + "\",\"avail_mb\":" + str(ctx.avail_mb) + "}")
        elif op == "VDB_DEMO" and toks.len() >= 3:
            nv := _parse_int(toks[1])
            dim := _parse_int(toks[2])
            vdb_free(&vdb)
            vecs := _fvec_zeros(nv * dim)
            i := 0
            while i < nv * dim:
                vecs[i] = float(((i * 19 + 7) % 97) - 48) * 0.02
                i = i + 1
            vdb = vdb_create(ctx.enabled, &vecs, nv, dim)
            _serve_reply("{\"ok\":1,\"vdb_rows\":" + str(vdb.num_vecs) + ",\"dim\":" + str(vdb.dim) + ",\"gpu\":" + str(vdb.use_gpu) + "}")
        elif op == "VDB_SEARCH" and toks.len() >= 3:
            topk := _parse_int(toks[1])
            q := _split_csv_floats(toks[2])
            hits := vdb_search(&vdb, &q, topk)
            resp := "{\"ok\":1,\"hits\":["
            i := 0
            while i < hits.len():
                if i > 0: resp = resp + ","
                resp = resp + "{\"id\":" + str(hits[i].index) + ",\"score\":" + str(hits[i].score) + "}"
                i = i + 1
            resp = resp + "]}"
            _serve_reply(resp)
        elif op == "DB_LOAD" and toks.len() >= 3:
            rows := _parse_int(toks[1])
            cols := _parse_int(toks[2])
            gpu_table_free(&tbl)
            td := _fvec_zeros(rows * cols)
            i := 0
            while i < rows * cols:
                td[i] = float((i % 23) + 1) * 0.1
                i = i + 1
            tbl = gpu_table_create(ctx.enabled, &td, rows, cols)
            _serve_reply("{\"ok\":1,\"rows\":" + str(tbl.num_rows) + ",\"cols\":" + str(tbl.num_cols) + ",\"gpu\":" + str(tbl.use_gpu) + "}")
        elif op == "DB_QUERY" and toks.len() >= 2:
            w := _split_csv_floats(toks[1])
            scores := gpu_table_query_batch(&tbl, &w, 1)
            _serve_reply("{\"ok\":1,\"count\":" + str(scores.len()) + ",\"first\":" + str(scores[0]) + "}")
        else:
            _serve_reply("{\"ok\":0,\"error\":\"unknown command: " + op + "\"}")
    vdb_free(&vdb)
    gpu_table_free(&tbl)
    return 0

fn main() -> int:
    argc := sys_argc()
    if argc < 1:
        _print_usage()
        return 0
    cmd := sys_arg(0)
    if cmd == "--version" or cmd == "-v":
        println("cluster-vram " + CLUSTER_GPU_VERSION)
        return 0
    if cmd == "--help" or cmd == "-h":
        _print_usage()
        return 0
    if cmd == "info":
        return _cmd_info()
    if cmd == "bench":
        sz := 256
        if argc >= 3 and sys_arg(1) == "--size":
            sz = _parse_int(sys_arg(2))
        return _cmd_bench(sz)
    if cmd == "swarm-bench":
        rows := 20000
        cols := 64
        queries := 32
        i := 1
        while i + 1 < argc:
            if sys_arg(i) == "--rows": rows = _parse_int(sys_arg(i + 1))
            if sys_arg(i) == "--cols": cols = _parse_int(sys_arg(i + 1))
            if sys_arg(i) == "--queries": queries = _parse_int(sys_arg(i + 1))
            i = i + 2
        return _cmd_swarm_bench(rows, cols, queries)
    if cmd == "swarm-nl":
        return _cmd_swarm_nl()
    if cmd == "db-scan":
        rows := 10000
        cols := 32
        if argc >= 2: rows = _parse_int(sys_arg(1))
        if argc >= 3: cols = _parse_int(sys_arg(2))
        return _cmd_db_scan(rows, cols)
    if cmd == "vsearch":
        nv := 5000
        dim := 64
        topk := 5
        if argc >= 2: nv = _parse_int(sys_arg(1))
        if argc >= 3: dim = _parse_int(sys_arg(2))
        if argc >= 4: topk = _parse_int(sys_arg(3))
        return _cmd_vsearch(nv, dim, topk)
    if cmd == "vsearch-q4":
        nv := 5000
        dim := 64
        topk := 5
        if argc >= 2: nv = _parse_int(sys_arg(1))
        if argc >= 3: dim = _parse_int(sys_arg(2))
        if argc >= 4: topk = _parse_int(sys_arg(3))
        return _cmd_vsearch_q4(nv, dim, topk)
    if cmd == "load-csv":
        if argc < 2:
            println("Usage: cluster-vram load-csv <file.csv> [topk]")
            return 1
        topk := 5
        if argc >= 3: topk = _parse_int(sys_arg(2))
        return _cmd_load_csv(sys_arg(1), topk)
    if cmd == "serve":
        dev := 0
        if argc >= 3 and sys_arg(1) == "--device":
            dev = _parse_int(sys_arg(2))
        return _cmd_serve(dev)
    if cmd == "dft":
        n := 128
        if argc >= 2: n = _parse_int(sys_arg(1))
        return _cmd_dft(n)
    if cmd == "ray":
        w := 160
        h := 120
        out := "ray_out.ppm"
        if argc >= 2: w = _parse_int(sys_arg(1))
        if argc >= 3: h = _parse_int(sys_arg(2))
        if argc >= 5 and sys_arg(3) == "-o": out = sys_arg(4)
        t0 := _now_ms()
        ppm := gpu_ray_render_ppm(w, h)
        _write_bytes_file(out, &ppm)
        t1 := _now_ms()
        println("Rendered " + str(w) + "x" + str(h) + " raytraced scene -> " + out + " (" + str(ppm.len()) + " bytes, " + str(t1 - t0) + " ms)")
        return 0
    if cmd == "fractal":
        w := 320
        h := 240
        out := "fractal_out.ppm"
        if argc >= 2: w = _parse_int(sys_arg(1))
        if argc >= 3: h = _parse_int(sys_arg(2))
        if argc >= 5 and sys_arg(3) == "-o": out = sys_arg(4)
        t0 := _now_ms()
        ppm := gpu_mandelbrot_ppm(w, h, 64)
        _write_bytes_file(out, &ppm)
        t1 := _now_ms()
        println("Rendered " + str(w) + "x" + str(h) + " Mandelbrot -> " + out + " (" + str(ppm.len()) + " bytes, " + str(t1 - t0) + " ms)")
        return 0
    if cmd == "shader":
        target := "glsl"
        kernel := "gemm"
        if argc >= 2: target = sys_arg(1)
        if argc >= 3: kernel = sys_arg(2)
        println(gpu_emit_shader(target, kernel))
        return 0
    if cmd == "hash":
        if argc < 2:
            println("Usage: cluster-vram hash <file>")
            return 1
        return _cmd_hash(sys_arg(1))

    println("Unknown command: " + cmd)
    _print_usage()
    return 1
