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

### On the HF tokbench corpora

`huggingface/tokbench-corpora` is the corpus set behind HuggingFace's own
tokenizer benchmark. 400 KB per corpus, median of 5 runs:

| corpus | C MB/s | Rust core MB/s | C ns/tok | Rust ns/tok | speedup |
|---|---|---|---|---|---|
| added-normalized-dense | 295.4 | 10.83 | 8.2 | 223.3 | 27.28x |
| added-normalized-sparse | 260.2 | 9.67 | 13.1 | 354.0 | 26.92x |
| added-special-dense | 30.3 | 4.84 | 61.4 | 385.0 | 6.27x |
| added-special-sparse | 62.6 | 6.30 | 49.0 | 487.2 | 9.95x |
| agentic-swe | 142.7 | 6.30 | 24.3 | 549.2 | 22.64x |
| amharic | 66.0 | 7.17 | 41.1 | 377.8 | 9.20x |
| arabic | 67.9 | 7.57 | 82.8 | 743.1 | 8.97x |
| bengali | 141.3 | 6.87 | 31.9 | 656.7 | 20.58x |
| chat-chatml | 161.0 | 6.41 | 30.4 | 763.1 | 25.12x |
| chat-deepseek | 170.4 | 7.06 | 27.6 | 666.1 | 24.12x |
| chat-llama3 | 149.8 | 7.02 | 31.1 | 663.5 | 21.35x |
| chat-mistral | 172.5 | 6.75 | 27.8 | 710.4 | 25.54x |
| chinese | 31.7 | 8.74 | 106.0 | 383.7 | 3.62x |
| english | 139.2 | 6.27 | 31.1 | 691.0 | 22.19x |
| georgian | 70.5 | 11.38 | 64.8 | 401.4 | 6.20x |
| greek | 62.7 | 8.02 | 57.1 | 446.2 | 7.81x |
| hebrew | 61.1 | 6.97 | 53.7 | 470.8 | 8.76x |
| hindi | 141.6 | 6.43 | 34.7 | 765.3 | 22.03x |
| japanese | 31.0 | 11.36 | 145.1 | 396.2 | 2.73x |
| korean | 42.3 | 6.39 | 92.5 | 612.1 | 6.62x |
| math-latex | 133.6 | 6.18 | 28.6 | 619.6 | 21.63x |
| russian | 53.0 | 7.78 | 103.8 | 707.0 | 6.81x |
| tamil | 155.8 | 7.48 | 30.8 | 640.9 | 20.83x |
| thai | 55.4 | 8.90 | 112.5 | 700.0 | 6.22x |
| **weighted total** | **74.6** | **7.32** | **55.3** | **564.2** | **10.19x** |

Reproduce: `python3 tests/bench_tokbench.py` (needs `bench/rust_ref` built:
`cargo build --release --manifest-path bench/rust_ref/Cargo.toml`).

Worst cases are CJK scripts (multi-byte codepoints need per-codepoint
classification) and added-special corpora; Latin-script, Indic and chat
templates are 20-27x.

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
