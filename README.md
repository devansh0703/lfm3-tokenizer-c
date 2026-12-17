# LFM3-1.7B BPE Tokenizer in Pure C + AVX2

This project provides a standalone, portable C implementation of the LFM3-1.7B tokenizer
from LiquidAI. The tokenizer is encoded as a generated data blob (`build/data.bin`) from
`model/tokenizer.json`, and compiled as a single binary `lfm-tok`.

## Quick start

```bash
# 1. Install Python deps (for gen_tables.py)
pip install tokenizers

# 2. Download the tokenizer JSON from HuggingFace
hf download LiquidAI/LFM3-1.7B --include tokenizer.json --local-dir model

# 3. Generate the data blob
make data

# 4. Compile the binary
make

# 5. Encode some text
./lfm-tok encode "hello world"
# → 52071 (reference: [52071])

# 6. Benchmark throughput
make bench
```

## Files

- `src/lfm_tok.c` / `src/lfm_tok.h` — full tokenizer implementation (BPE merge, pre-tokenizer regex, byte-level map, AVX2)
- `src/main.c` — CLI (`encode`, `decode`, `batch`, `bench`)
- `gen_tables.py` — generates `build/data.bin` from `model/tokenizer.json`
- `model/tokenizer.json` — model vocab/merges/pre-tokenizer config from HuggingFace
- `build/data.bin` — generated binary blob mmap'd at runtime (~5.2 MB)
- `tests/verify.py` — differential verification against the Rust reference tokenizer
- `tests/bench.py` — throughput benchmark vs Python reference

## Performance

- **Throughput**: ~120–130 MB/s (≈30M tokens/s, 27–28 ns/token) on a 1 MB corpus
- **Speedup vs Python reference**: ~25–35×
- **AVX2**: Required; builds without `-mavx2` fall back to scalar SSE2

## Verification

39,466 test cases (random English, code, unicode scripts, control chars, added tokens) all pass:
encode, pre-tokenizer pieces, and decode all match the reference tokenizer exactly.

## License

MIT — use freely, modify, redistribute. Generated data blob `build/data.bin` is derived from
LiquidAI's `LFM3-1.7B` model on HuggingFace, used under their license.