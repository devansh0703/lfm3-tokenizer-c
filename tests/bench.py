#!/usr/bin/env python3
"""Benchmark: C+AVX2 tokenizer vs the reference tokenizers (Rust) implementation.

Measures encode throughput on the same texts. The C side is timed in-process by
`lfm-tok bench`; the reference is timed in Python around `Tokenizer.encode`.
"""
import subprocess
import sys
import time

BIN = '/home/devansh/tokenizer/src/lfm-tok'
MODEL = '/home/devansh/tokenizer/model/tokenizer.json'
REPS = 9


def bench_reference(tok, text):
    times = []
    for _ in range(REPS + 1):
        t0 = time.perf_counter()
        enc = tok.encode(text, add_special_tokens=False)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    times = sorted(times[1:])
    med = times[len(times) // 2]
    return med, len(enc.ids)


def bench_c(path):
    out = subprocess.run([BIN, 'bench', path, str(REPS)], stdout=subprocess.PIPE,
                         check=True, text=True).stdout
    med = float(out.split('median=')[1].split('s')[0])
    best = float(out.split('best=')[1].split('s')[0])
    tokens = int(out.split('tokens=')[1].split()[0])
    nbytes = int(out.split('bytes=')[1].split()[0])
    return med, best, tokens, nbytes


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(MODEL)
    print(f'{"corpus":<22} {"bytes":>8} {"tokens":>8} {"C MB/s":>8} {"Rust MB/s":>10} {"speedup":>8}')
    for path in sys.argv[1:]:
        with open(path, 'rb') as f:
            raw = f.read()
        text = raw.decode('utf-8', 'surrogateescape')
        c_med, c_best, tokens, nbytes = bench_c(path)
        r_med, r_tokens = bench_reference(tok, text)
        c_mbs = nbytes / c_med / 1e6
        r_mbs = len(text.encode('utf-8', 'surrogateescape')) / r_med / 1e6
        print(f'{path.split("/")[-1]:<22} {nbytes:>8} {tokens:>8} {c_mbs:>8.1f} {r_mbs:>10.1f} {c_mbs / r_mbs:>7.2f}x')


if __name__ == '__main__':
    main()
