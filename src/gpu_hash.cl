// cluster-gpu: Parallel Block Hashing, CRC32 & Entropy Analysis
// Useful for cluster-crypt, cluster-archiver deduplication, and integrity checks.

import std.math

fn gpu_crc32_bytes(&data: vector[int]) -> int:
    crc := 4294967295
    i := 0
    n := data.len()
    while i < n:
        b := data[i] & 255
        crc = crc ^ b
        k := 0
        while k < 8:
            if (crc & 1) == 1:
                crc = ((crc >> 1) & 2147483647) ^ 3988292384
            else:
                crc = (crc >> 1) & 2147483647
            k = k + 1
        i = i + 1
    return (crc ^ 4294967295) & 4294967295

fn gpu_fnv1a_block_hashes(&data: vector[int], block_size: int) -> vector[int]:
    hashes := vector[int]()
    if block_size <= 0:
        return hashes
    n := data.len()
    pos := 0
    while pos < n:
        end := pos + block_size
        if end > n:
            end = n
        h := 2166136261
        i := pos
        while i < end:
            h = h ^ (data[i] & 255)
            h = (h * 16777619) & 4294967295
            i = i + 1
        hashes.push(h)
        pos = end
    return hashes

fn gpu_shannon_entropy(&data: vector[int]) -> float:
    n := data.len()
    if n == 0:
        return 0.0
    counts := vector[int]()
    i := 0
    while i < 256:
        counts.push(0)
        i = i + 1
    i = 0
    while i < n:
        b := data[i] & 255
        counts[(b)] = counts[(b)] + 1
        i = i + 1
    ent := 0.0
    total_f := float(n)
    b := 0
    while b < 256:
        c := counts[b]
        if c > 0:
            p := float(c) / total_f
            ent = ent - p * (log(p) / 0.6931471805599453)
        b = b + 1
    return ent
