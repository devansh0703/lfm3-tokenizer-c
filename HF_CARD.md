---
license: mit
language:
  - en
tags:
  - tokenizer
  - bpe
  - avx2
  - lfm3
  - tokenizers
library_name: lfm-tok
---

# LFM3-1.7B Tokenizer - Pure C + AVX2

Exact C11+AVX2 reimplementation of the LFM3-1.7B BPE tokenizer, verified
token-for-token against the reference HuggingFace `tokenizers` implementation.

- Source: https://github.com/devansh0703/lfm3-tokenizer-c
- Generated tables: `build/data.bin` (in this repo)
- Original tokenizer config: `tokenizer.json` (in this repo)

## Performance (native core vs native core, no Python)

Intel i7-13620H, gcc 16.2, `-O3 -mavx2 -march=native`; Rust column is the
`tokenizers` crate driven by a pure Rust harness, C column is `lfm-tok bench`.

On the HF tokbench corpora (400 KB each, weighted total over 24 corpora):
**C 74.8 MB/s vs Rust 3.91 MB/s -> 19.1x**. Full table:
https://github.com/devansh0703/lfm3-tokenizer-c/blob/main/bench/tokbench_results.txt

| Corpus | Rust core | C core | Speedup |
|---|---|---|---|
| corpus_english (35 KB) | 8.2 MB/s (553 ns/tok) | 202.2 MB/s (22.5 ns/tok) | 24.7x |
| corpus_code (33 KB) | 6.0 MB/s (486 ns/tok) | 65.2 MB/s (45.1 ns/tok) | 10.9x |
| corpus_mixed (92 KB) | 6.1 MB/s (580 ns/tok) | 122.7 MB/s (28.8 ns/tok) | 20.1x |
| corpus_1mb (1.1 MB) | 6.3 MB/s (563 ns/tok) | 128.8 MB/s (27.4 ns/tok) | 20.4x |

CJK scripts are the weakest case (6.6-11.8x); English, chat templates and
math are the strongest (40-46x).

## Verification

83,001 differential cases: C == `tokenizers` (Rust) == `transformers` (fast),
id for id; pre-tokenizer pieces equal; encode-decode roundtrip is the identity.
Golden SHA-256 of the full id stream is pinned in the repo's `tests/crosscheck.py`.

Known nuance: the reference is nondeterministic for the added tokens
`' thinking'` and `''` across processes (HashMap-ordered Aho-Corasick
tie-breaking). This implementation matches all 140 added tokens deterministically.

## Usage

```bash
git clone https://github.com/devansh0703/lfm3-tokenizer-c
cd lfm3-tokenizer-c
hf download devansh0703/LFM3-1.7B-tokenizer-c --local-dir hf_data
make data LFM_MODEL=hf_data/tokenizer.json
make
./build/lfm-tok encode "hello world"
```
