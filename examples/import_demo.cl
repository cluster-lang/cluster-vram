// Example: How ANY Cluster project can import cluster-gpu and use GPU VRAM + Compute
import "../src/gpu_core.cl"
import "../src/gpu_linalg.cl"
import "../src/gpu_vdb.cl"

fn main() -> int:
    // 1. Initialize GPU (falls back cleanly to CPU if unavailable)
    ctx := gpu_open(1)
    gpu_print_info(&ctx)

    // 2. Upload 1000 x 16-dim vectors to VRAM once and search top-3
    vecs := _fvec_zeros(1000 * 16)
    i := 0
    while i < 1000 * 16:
        vecs[i] = float(((i * 13) % 41) - 20) * 0.05
        i = i + 1

    idx := vdb_create(ctx.enabled, &vecs, 1000, 16)
    query := _fvec_zeros(16)
    i = 0
    while i < 16:
        query[i] = vecs[77 * 16 + i]
        i = i + 1

    hits := vdb_search(&idx, &query, 3)
    println("Top match id=" + str(hits[0].index) + " score=" + str(hits[0].score))
    vdb_free(&idx)

    // 3. Run GPU Matrix Multiply (or CPU fallback)
    a := [1.0, 2.0, 3.0, 4.0]
    b := [5.0, 6.0, 7.0, 8.0]
    c := gpu_matmul(ctx.enabled, &a, &b, 2, 2, 2)
    println("GEMM C[0]=" + str(c[0]) + " C[3]=" + str(c[3]))
    return 0
