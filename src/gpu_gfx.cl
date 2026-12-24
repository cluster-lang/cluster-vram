// cluster-gpu: Graphics, Raytracing, Fractal Rendering & Compute Shader Codegen
// Includes GLSL 4.30 (GT 610 / OpenGL 4.3), PTX (CUDA), and WGSL (WebGPU) emitters.

import std.gfx
import std.ai.gpu
import std.math
import std.strings

fn gpu_ray_render_ppm(width: int, height: int) -> vector[int]:
    sc := rt_scene_new()
    rt_add_sphere(&sc, 0.0, -100.5, -1.0, 100.0, 0.25, 0.35, 0.45, 0.15)
    rt_add_sphere(&sc, 0.0, 0.0, -1.2, 0.5, 0.90, 0.25, 0.20, 0.45)
    rt_add_sphere(&sc, -1.1, 0.05, -1.5, 0.5, 0.20, 0.80, 0.95, 0.60)
    rt_add_sphere(&sc, 1.1, 0.10, -1.4, 0.5, 0.95, 0.80, 0.25, 0.50)
    return rt_render_ppm_bytes(&sc, width, height)

fn _append_str_bytes(&out: vector[int], s: string):
    i := 0
    n := str_len(s)
    p := str_cstr(s)
    while i < n:
        out.push(ptr_read_u8(ptr_add(p, i)))
        i = i + 1

fn gpu_mandelbrot_ppm(width: int, height: int, max_iter: int = 64) -> vector[int]:
    out := vector[int]()
    _append_str_bytes(&out, "P6\n" + str(width) + " " + str(height) + "\n255\n")
    y := 0
    while y < height:
        ci := (float(y) / float(height)) * 2.4 - 1.2
        x := 0
        while x < width:
            cr := (float(x) / float(width)) * 3.5 - 2.5
            zr := 0.0
            zi := 0.0
            it := 0
            while it < max_iter and (zr * zr + zi * zi) <= 4.0:
                nz := zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = nz
                it = it + 1
            if it == max_iter:
                out.push(10)
                out.push(12)
                out.push(18)
            else:
                t := float(it) / float(max_iter)
                r := int(9.0 * (1.0 - t) * t * t * t * 255.0)
                g := int(15.0 * (1.0 - t) * (1.0 - t) * t * t * 255.0)
                b := int(8.5 * (1.0 - t) * (1.0 - t) * (1.0 - t) * t * 255.0)
                if r > 255: r = 255
                if g > 255: g = 255
                if b > 255: b = 255
                out.push(r)
                out.push(g)
                out.push(b)
            x = x + 1
        y = y + 1
    return out

fn glsl_emit_sobel() -> string:
    return ("#version 430 core\n" +
            "layout (local_size_x = 16, local_size_y = 16) in;\n\n" +
            "layout(std430, binding = 0) buffer InPixels  { uint src[]; };\n" +
            "layout(std430, binding = 1) buffer OutPixels { uint dst[]; };\n" +
            "uniform uint width;\nuniform uint height;\n\n" +
            "float luma(uint px) {\n" +
            "    float r = float((px >> 16) & 255u);\n" +
            "    float g = float((px >> 8) & 255u);\n" +
            "    float b = float(px & 255u);\n" +
            "    return 0.299 * r + 0.587 * g + 0.114 * b;\n}\n\n" +
            "void main() {\n" +
            "    uint x = gl_GlobalInvocationID.x;\n" +
            "    uint y = gl_GlobalInvocationID.y;\n" +
            "    if (x == 0u || y == 0u || x + 1u >= width || y + 1u >= height) return;\n" +
            "    float gx = -luma(src[(y-1u)*width + (x-1u)]) + luma(src[(y-1u)*width + (x+1u)])\n" +
            "               -2.0*luma(src[y*width + (x-1u)]) + 2.0*luma(src[y*width + (x+1u)])\n" +
            "               -luma(src[(y+1u)*width + (x-1u)]) + luma(src[(y+1u)*width + (x+1u)]);\n" +
            "    float gy = -luma(src[(y-1u)*width + (x-1u)]) - 2.0*luma(src[(y-1u)*width + x]) - luma(src[(y-1u)*width + (x+1u)])\n" +
            "               +luma(src[(y+1u)*width + (x-1u)]) + 2.0*luma(src[(y+1u)*width + x]) + luma(src[(y+1u)*width + (x+1u)]);\n" +
            "    uint mag = clamp(uint(sqrt(gx*gx + gy*gy)), 0u, 255u);\n" +
            "    dst[y*width + x] = (255u << 24) | (mag << 16) | (mag << 8) | mag;\n}\n")

fn glsl_emit_crc32_batch() -> string:
    return ("#version 430 core\n" +
            "layout (local_size_x = 256) in;\n\n" +
            "layout(std430, binding = 0) buffer InWords  { uint words[]; };\n" +
            "layout(std430, binding = 1) buffer OutCrc   { uint crcs[]; };\n" +
            "uniform uint block_words;\nuniform uint num_blocks;\n\n" +
            "void main() {\n" +
            "    uint bid = gl_GlobalInvocationID.x;\n" +
            "    if (bid >= num_blocks) return;\n" +
            "    uint crc = 0xFFFFFFFFu;\n" +
            "    uint base = bid * block_words;\n" +
            "    for (uint i = 0u; i < block_words; ++i) {\n" +
            "        uint w = words[base + i];\n" +
            "        for (uint b = 0u; b < 4u; ++b) {\n" +
            "            crc ^= (w >> (b * 8u)) & 255u;\n" +
            "            for (uint k = 0u; k < 8u; ++k) {\n" +
            "                uint mask = -(crc & 1u);\n" +
            "                crc = (crc >> 1u) ^ (0xEDB88320u & mask);\n" +
            "            }\n" +
            "        }\n" +
            "    }\n" +
            "    crcs[bid] = ~crc;\n}\n")

fn glsl_emit_vm_swarm() -> string:
    return ("#version 430 core\n" +
            "layout (local_size_x = 128) in;\n\n" +
            "layout(std430, binding = 0) buffer Program { uint code[]; };\n" +
            "layout(std430, binding = 1) buffer States  { int regs[]; };\n" +
            "uniform uint code_len;\nuniform uint num_vms;\nuniform uint stride;\n\n" +
            "void main() {\n" +
            "    uint vid = gl_GlobalInvocationID.x;\n" +
            "    if (vid >= num_vms) return;\n" +
            "    uint base = vid * stride;\n" +
            "    uint pc = 0u;\n" +
            "    uint steps = 0u;\n" +
            "    while (pc < code_len && steps < 4096u) {\n" +
            "        uint ins = code[pc++];\n" +
            "        uint op = ins & 0xFFu;\n" +
            "        uint rd = (ins >> 8u) & 7u;\n" +
            "        uint rs = (ins >> 16u) & 7u;\n" +
            "        int imm = int(ins >> 24u);\n" +
            "        if (op == 0u) break;\n" +
            "        else if (op == 1u) regs[base + rd] = imm;\n" +
            "        else if (op == 2u) regs[base + rd] += regs[base + rs];\n" +
            "        else if (op == 3u) regs[base + rd] -= regs[base + rs];\n" +
            "        else if (op == 4u) regs[base + rd] *= regs[base + rs];\n" +
            "        else if (op == 5u) regs[base + rd] ^= regs[base + rs];\n" +
            "        else if (op == 6u) pc = uint(imm);\n" +
            "        else if (op == 7u && regs[base + rd] == 0) pc = uint(imm);\n" +
            "        steps++;\n" +
            "    }\n}\n")

fn gpu_emit_shader(target: string, kernel: string) -> string:
    if target == "glsl":
        if kernel == "gemm":
            return glsl_emit_gemm()
        if kernel == "rmsnorm":
            return glsl_emit_rmsnorm()
        if kernel == "sobel":
            return glsl_emit_sobel()
        if kernel == "crc32":
            return glsl_emit_crc32_batch()
        if kernel == "vm":
            return glsl_emit_vm_swarm()
        return "// Unknown GLSL kernel: " + kernel
    if target == "ptx":
        m := ptx_module_with_target("cluster_gpu", "sm_21")
        if kernel == "gemm":
            return ptx_emit_gemm_tile(m, "cluster_gemm", 16)
        if kernel == "rmsnorm":
            return ptx_emit_rmsnorm(m, "cluster_rmsnorm")
        return ptx_emit_vector_add(m, "cluster_vec_add")
    if target == "wgsl":
        wm := wgsl_module_new("cluster_gpu", 16, 16)
        if kernel == "rmsnorm":
            return wgsl_emit_rmsnorm(wm)
        return wgsl_emit_gemm(wm)
    return "// Unknown target: " + target + " (expected glsl, ptx, or wgsl)"
