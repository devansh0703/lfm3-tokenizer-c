# LFM3-1.7B BPE Tokenizer in Pure C + AVX2

A standalone, portable C11 + AVX2 implementation of the LFM3-1.7B BPE tokenizer
(LiquidAI). The tokenizer tables are generated from `model/tokenizer.json` into a
single data blob (`build/data.bin`), and the whole tokenizer compiles to one
binary, `lfm-tok`.

## Quick start

```bash
# 1. Python deps (only for table generation / verification)
pip install tokenizers transformers

# 2. Download the tokenizer JSON from HuggingFace
hf download LiquidAI/LFM3-1.7B --include tokenizer.json --local-dir model

# 3. Generate the data blob
make data

# 4. Compile
make

# 5. Encode / decode
./lfm-tok encode "hello world"
# 52071 1530
printf '52071 1530' | ./lfm-tok decode
# hello world

# 6. Verify and benchmark
make verify
make bench
```

## Files

- `src/lfm_tok.c` / `src/lfm_tok.h` - tokenizer core: pre-tokenizer regex,
  byte-level map, BPE (hash table + min-heap + word cache), AVX2 ASCII runs
- `src/main.c` - CLI (`encode`, `decode`, `batch`, `bench`)
- `gen_tables.py` - generates `build/data.bin` from `model/tokenizer.json`
- `tests/verify.py` - differential verifier vs `tokenizers` (Rust)
- `tests/crosscheck.py` - three-way check: C vs `tokenizers` (Rust) vs `transformers` (fast)
- `tests/bench.py` - throughput benchmark
- `bench/rust_ref/` - pure Rust benchmark harness (uses the `tokenizers` crate
  directly, no Python in the loop)

## Performance

Measured on Intel i7-13620H (16 threads, AVX2), gcc 16.2, `-O3 -mavx2 -march=native`.
Both sides are the **native core only** - the Rust column comes from
`bench/rust_ref` (Rust `tokenizers` crate, no Python), the C column from
`lfm-tok bench` (in-process).

| Corpus | Rust core | C core | Speedup |
|---|---|---|---|
| corpus_english (35 KB) | 8.2 MB/s (553 ns/tok) | 202.2 MB/s (22.5 ns/tok) | 24.7x |
| corpus_code (33 KB) | 6.0 MB/s (486 ns/tok) | 65.2 MB/s (45.1 ns/tok) | 10.9x |
| corpus_mixed (92 KB) | 6.1 MB/s (580 ns/tok) | 122.7 MB/s (28.8 ns/tok) | 20.1x |
| corpus_1mb (1.1 MB) | 6.3 MB/s (563 ns/tok) | 128.8 MB/s (27.4 ns/tok) | 20.4x |

Median of 9 runs after a warmup. The code corpus is the worst case for the C
implementation because it has many short pieces and few repeated words, so the
word cache helps less.

AVX2 is required for the fast path; a scalar SSE2 build still works and is
~2 ns/token slower.

## Verification

Differential fuzzing against the reference implementations:

- 83,001 cases (real files, random Unicode, control chars, added tokens,
  pathological runs): C equals `tokenizers` (Rust) equals `transformers` (fast),
  id for id.
- Pre-tokenizer pieces compared string for string.
- Encode -> decode roundtrip equals the input (byte-level BPE property).
- Golden hash of the complete id stream pinned in `tests/crosscheck.py`.

One documented nuance: the reference is nondeterministic for the added tokens
`' thinking'` and `''` (Aho-Corasick tie-breaking depends on HashMap iteration
order across processes). This implementation always matches all 140 added tokens
deterministically, which is the documented intent.

## License

MIT. The generated data blob is derived from LiquidAI's LFM3-1.7B tokenizer on
HuggingFace and used under their license.
