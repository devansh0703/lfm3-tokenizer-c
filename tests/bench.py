#!/usr/bin/env python3
"""Benchmark: C+AVX2 tokenizer vs the HuggingFace tokenizers (Rust core).

Baseline: HuggingFace tokenizers - the Rust core called through its Python
binding. The binding's per-call overhead is measured and reported so the
comparison is honest (it is tiny for corpus-sized inputs).

The C side is timed in-process by `lfm-tok bench` (median of REPS runs after
a warmup); the reference is timed around `Tokenizer.encode` in this process.
"""
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get('LFM_TOK_BIN', os.path.join(ROOT, 'build', 'lfm-tok'))
MODEL = os.environ.get('LFM_MODEL', os.path.join(ROOT, 'model', 'tokenizer.json'))
REPS = 9


def cpu_name():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def bench_reference(tok, text):
    times = []
    for _ in range(REPS + 1):
        t0 = time.perf_counter()
        enc = tok.encode(text, add_special_tokens=False)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    times = sorted(times[1:])
    return times[len(times) // 2], len(enc.ids)


def bench_c(path):
    out = subprocess.run([BIN, 'bench', path, str(REPS)], stdout=subprocess.PIPE,
                         check=True, text=True).stdout
    med = float(out.split('median=')[1].split('s')[0])
    tokens = int(out.split('tokens=')[1].split()[0])
    nbytes = int(out.split('bytes=')[1].split()[0])
    return med, tokens, nbytes


def main():
    from tokenizers import Tokenizer
    import tokenizers

    tok = Tokenizer.from_file(MODEL)

    # per-call overhead of the Python binding
    n = 20000
    t0 = time.perf_counter()
    for _ in range(n):
        tok.encode('a', add_special_tokens=False)
    t1 = time.perf_counter()
    overhead = (t1 - t0) / n

    cc = subprocess.run(['cc', '--version'], capture_output=True, text=True).stdout
    print(f'CPU:      {cpu_name()}')
    print(f'Compiler: {cc.splitlines()[0] if cc else "unknown"}')
    print(f'Reference: HuggingFace tokenizers {tokenizers.__version__} (Rust core, Python binding)')
    print(f'Python binding per-call overhead: {overhead * 1e6:.1f} us')
    print()
    hdr = (f'{"corpus":<22} {"bytes":>8} {"tokens":>8} {"C MB/s":>8} {"ref MB/s":>9} '
           f'{"C ns/tok":>9} {"ref ns/tok":>10} {"speedup":>8}')
    print(hdr)
    print('-' * len(hdr))
    paths = sys.argv[1:] or [os.path.join(ROOT, 'bench', f) for f in
                            ('corpus_english.txt', 'corpus_code.txt', 'corpus_mixed.txt')]
    for path in paths:
        with open(path, 'rb') as f:
            raw = f.read()
        text = raw.decode('utf-8', 'surrogateescape')
        c_med, tokens, nbytes = bench_c(path)
        r_med, r_tokens = bench_reference(tok, text)
        c_mbs = nbytes / c_med / 1e6
        r_mbs = nbytes / r_med / 1e6
        print(f'{os.path.basename(path):<22} {nbytes:>8} {tokens:>8} {c_mbs:>8.1f} {r_mbs:>9.2f} '
              f'{c_med / tokens * 1e9:>9.1f} {r_med / r_tokens * 1e9:>10.1f} {c_mbs / r_mbs:>7.2f}x')


if __name__ == '__main__':
    main()
