#!/usr/bin/env python3
"""Benchmark C tokenizer vs Rust tokenizers on the HF tokbench corpora.

Uses huggingface/tokbench-corpora, the corpus set behind HF's tokenizer
benchmark, so the numbers are comparable to how tokenizers are benchmarked
in the wild.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get('LFM_TOK_BIN', os.path.join(ROOT, 'build', 'lfm-tok'))
MODEL = os.environ.get('LFM_MODEL', os.path.join(ROOT, 'model', 'tokenizer.json'))
CORPORA_DIR = os.path.join(ROOT, 'bench', 'tokbench')
REPS = 5
MAX_BYTES = int(os.environ.get('MAX_BYTES', '400000'))


def download_corpora():
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq
    os.makedirs(CORPORA_DIR, exist_ok=True)
    files = list_repo_files('huggingface/tokbench-corpora', repo_type='dataset')
    names = sorted(set(f.split('/')[1] for f in files if f.startswith('data/')))
    for name in names:
        out = os.path.join(CORPORA_DIR, name + '.txt')
        if os.path.exists(out):
            continue
        fname = f'data/{name}/train-00000-of-00001.parquet'
        path = hf_hub_download('huggingface/tokbench-corpora', filename=fname, repo_type='dataset')
        table = pq.read_table(path).to_pandas()
        col = 'text' if 'text' in table.columns else table.columns[-1]
        text = '\n'.join(str(t) for t in table[col].tolist())
        with open(out, 'w', encoding='utf-8') as f:
            f.write(text)
    return names


def bench_c(path):
    out = subprocess.run([BIN, 'bench', path, str(REPS)], stdout=subprocess.PIPE,
                         check=True, text=True).stdout
    med = float(out.split('median=')[1].split('s')[0])
    tokens = int(out.split('tokens=')[1].split()[0])
    nbytes = int(out.split('bytes=')[1].split()[0])
    return med, tokens, nbytes


def bench_rust(tok, text):
    times = []
    for _ in range(REPS + 1):
        t0 = time.perf_counter()
        enc = tok.encode(text, add_special_tokens=False)
        times.append(time.perf_counter() - t0)
    times = sorted(times[1:])
    return times[len(times) // 2], len(enc.ids)


RUST_REF = os.path.join(ROOT, 'bench', 'rust_ref', 'target', 'release', 'rust_ref')


def bench_rust_core(path):
    """Time the pure-Rust core (no Python) via the rust_ref harness."""
    out = subprocess.run([RUST_REF, MODEL, path, str(REPS)], stdout=subprocess.PIPE,
                         check=True, text=True).stdout
    med = float(out.split('median=')[1].split('s')[0])
    tokens = int(out.split('tokens=')[1].split()[0])
    return med, tokens


def main():
    from tokenizers import Tokenizer
    names = download_corpora()
    tok = Tokenizer.from_file(MODEL)
    print(f'{"corpus":<22} {"bytes":>8} {"tokens":>8} {"C MB/s":>8} {"Rust MB/s":>9} '
          f'{"C ns/tok":>9} {"Rust ns/tok":>11} {"speedup":>8}')
    print('-' * 95)
    tot_c = tot_r = tot_b = tot_t = 0.0
    rows = []
    for name in names:
        path = os.path.join(CORPORA_DIR, name + '.txt')
        with open(path, 'rb') as f:
            raw = f.read(MAX_BYTES)
        text = raw.decode('utf-8', 'ignore')
        raw = text.encode('utf-8')
        tmp = path + '.slice'
        with open(tmp, 'wb') as f:
            f.write(raw)
        c_med, tokens, nbytes = bench_c(tmp)
        r_med, r_tokens = bench_rust_core(tmp)
        assert tokens == r_tokens, (name, tokens, r_tokens)
        c_mbs = nbytes / c_med / 1e6
        r_mbs = nbytes / r_med / 1e6
        rows.append((name, nbytes, tokens, c_mbs, r_mbs, c_med / tokens * 1e9, r_med / r_tokens * 1e9))
        tot_c += c_med
        tot_r += r_med
        tot_b += nbytes
        tot_t += tokens
        os.remove(tmp)
    for name, nbytes, tokens, c_mbs, r_mbs, c_ns, r_ns in rows:
        print(f'{name:<22} {nbytes:>8} {tokens:>8} {c_mbs:>8.1f} {r_mbs:>9.2f} '
              f'{c_ns:>9.1f} {r_ns:>11.1f} {c_mbs / r_mbs:>7.2f}x')
    print('-' * 95)
    print(f'{"weighted total":<22} {int(tot_b):>8} {int(tot_t):>8} '
          f'{tot_b / tot_c / 1e6:>8.1f} {tot_b / tot_r / 1e6:>9.2f} '
          f'{tot_c / tot_t * 1e9:>9.1f} {tot_r / tot_t * 1e9:>11.1f} '
          f'{(tot_b / tot_c) / (tot_b / tot_r):>7.2f}x')


if __name__ == '__main__':
    main()
