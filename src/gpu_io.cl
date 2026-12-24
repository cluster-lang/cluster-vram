// cluster-vram: Real Dataset Ingestion (CSV, JSONL) & Binary .cvdb Index Persistence

import std.fs
import std.strings
import std.binpack
import "gpu_core.cl"

extern fn fopen(path: ptr, mode: ptr) -> ptr
extern fn fread(buf: ptr, size: int, count: int, fp: ptr) -> int
extern fn fwrite(buf: ptr, size: int, count: int, fp: ptr) -> int
extern fn fclose(fp: ptr) -> int

struct LoadedMatrix:
    data: vector[float]
    rows: int
    cols: int
    ok: int

fn _parse_float_ptr(p: ptr, start: int, end: int) -> float:
    i := start
    while i < end and (ptr_read_u8(ptr_add(p, i)) == 32 or ptr_read_u8(ptr_add(p, i)) == 9):
        i = i + 1
    if i >= end: return 0.0
    sign := 1.0
    c0 := ptr_read_u8(ptr_add(p, i))
    if c0 == 45:
        sign = -1.0
        i = i + 1
    elif c0 == 43:
        i = i + 1
    whole := 0.0
    while i < end:
        c := ptr_read_u8(ptr_add(p, i))
        if c >= 48 and c <= 57:
            whole = whole * 10.0 + float(c - 48)
            i = i + 1
        else:
            break
    frac := 0.0
    div := 1.0
    if i < end and ptr_read_u8(ptr_add(p, i)) == 46:
        i = i + 1
        while i < end:
            c := ptr_read_u8(ptr_add(p, i))
            if c >= 48 and c <= 57:
                frac = frac * 10.0 + float(c - 48)
                div = div * 10.0
                i = i + 1
            else:
                break
    return sign * (whole + (frac / div))

fn _split_csv_floats_range(p: ptr, line_start: int, line_end: int) -> vector[float]:
    out := vector[float]()
    start := line_start
    i := line_start
    while i <= line_end:
        is_sep := 0
        if i == line_end:
            is_sep = 1
        else:
            c := ptr_read_u8(ptr_add(p, i))
            if c == 44 or c == 9 or c == 13:
                is_sep = 1
        if is_sep == 1:
            if i > start:
                out.push(_parse_float_ptr(p, start, i))
            start = i + 1
        i = i + 1
    return out

fn _split_csv_floats(line: string) -> vector[float]:
    return _split_csv_floats_range(str_cstr(line), 0, str_len(line))

// Load a numeric CSV file into row-major float matrix. Set skip_header=1 to skip line 1.
fn io_load_csv_matrix(path: string, skip_header: int = 1) -> LoadedMatrix:
    if path_exists(path) == 0:
        return LoadedMatrix(vector[float](), 0, 0, 0)
    txt := read_text(path)
    n := str_len(txt)
    p := str_cstr(txt)
    data := vector[float]()
    rows := 0
    cols := 0
    line_no := 0
    start := 0
    i := 0
    while i <= n:
        eol := 0
        if i == n:
            eol = 1
        elif ptr_read_u8(ptr_add(p, i)) == 10:
            eol = 1
        if eol == 1:
            if i > start:
                if !(skip_header == 1 and line_no == 0):
                    vals := _split_csv_floats_range(p, start, i)
                    if vals.len() > 0:
                        if cols == 0:
                            cols = vals.len()
                        if vals.len() == cols:
                            j := 0
                            while j < cols:
                                data.push(vals[j])
                                j = j + 1
                            rows = rows + 1
                line_no = line_no + 1
            start = i + 1
        i = i + 1
    ok := 0
    if rows > 0 and cols > 0: ok = 1
    return LoadedMatrix(data, rows, cols, ok)

// Save raw float32 matrix/vectors to binary .cvdb file: [magic "CVDB", u32 rows, u32 cols, f32 data...]
fn io_save_cvdb(path: string, &data: vector[float], rows: int, cols: int) -> int:
    total := rows * cols
    if rows <= 0 or cols <= 0 or data.len() < total:
        return 0
    bb := binbuf_new(16 + total * 4)
    binbuf_push_u8(&bb, 67) // C
    binbuf_push_u8(&bb, 86) // V
    binbuf_push_u8(&bb, 68) // D
    binbuf_push_u8(&bb, 66) // B
    binbuf_push_u32_le(&bb, rows)
    binbuf_push_u32_le(&bb, cols)
    i := 0
    while i < total:
        binbuf_push_f32_le(&bb, data[i])
        i = i + 1
    fp := fopen(str_cstr(path), str_cstr("wb"))
    if fp == null:
        binbuf_free(bb)
        return 0
    fwrite(bb.buf, 1, bb.len, fp)
    fclose(fp)
    binbuf_free(bb)
    return 1

fn io_load_cvdb(path: string) -> LoadedMatrix:
    if path_exists(path) == 0:
        return LoadedMatrix(vector[float](), 0, 0, 0)
    txt := read_text(path)
    sz := str_len(txt)
    if sz < 12:
        return LoadedMatrix(vector[float](), 0, 0, 0)
    p := str_cstr(txt)
    if ptr_read_u8(p) != 67 or ptr_read_u8(ptr_add(p, 1)) != 86 or ptr_read_u8(ptr_add(p, 2)) != 68 or ptr_read_u8(ptr_add(p, 3)) != 66:
        return LoadedMatrix(vector[float](), 0, 0, 0)
    rows := bin_read_u32_le(p, 4)
    cols := bin_read_u32_le(p, 8)
    total := rows * cols
    if total <= 0 or sz < 12 + total * 4:
        return LoadedMatrix(vector[float](), 0, 0, 0)
    data := vector[float]()
    i := 0
    while i < total:
        data.push(bin_read_f32_le(p, 12 + i * 4))
        i = i + 1
    return LoadedMatrix(data, rows, cols, 1)
