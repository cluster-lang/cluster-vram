// cluster-gpu: Parallel Block Hashing, CRC32 & Entropy Analysis
// Useful for cluster-crypt, cluster-archiver deduplication, and integrity checks.

import std.math

fn gpu_crc32_bytes(&data: vector[int]) -> int:
    mut crc := 4294967295
    for i in 0..data.len():
        b := data[i] & 255
        crc = crc ^ b
        for k in 0..8:
            if (crc & 1) == 1:
                crc = ((crc >> 1) & 2147483647) ^ 3988292384
            else:
                crc = (crc >> 1) & 2147483647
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
    for _ in 0..256:
        counts.push(0)
    for i in 0..n:
        b := data[i] & 255
        counts[(b)] = counts[(b)] + 1
    mut ent := 0.0
    total_f := float(n)
    for b in 0..256:
        c := counts[b]
        if c > 0:
            p := float(c) / total_f
            ent = ent - p * (log(p) / 0.6931471805599453)
    return ent
