CC      ?= gcc
CFLAGS  ?= -O3 -mavx2 -march=native -finline-functions -fomit-frame-pointer -Wall -Wextra
LDFLAGS ?=
PYTHON  ?= python3

BIN  := build/lfm-tok
SRCS := src/lfm_tok.c src/main.c
HDRS := src/lfm_tok.h

.PHONY: all clean data verify bench

all: $(BIN)

$(BIN): $(SRCS) $(HDRS) build/data.bin
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $(SRCS)

# generated tokenizer tables, needs model/tokenizer.json (hf download LiquidAI/LFM3-1.7B tokenizer.json)
build/data.bin: gen_tables.py model/tokenizer.json
	@mkdir -p build
	$(PYTHON) gen_tables.py

data: build/data.bin

verify: $(BIN)
	$(PYTHON) tests/verify.py

bench: $(BIN)
	$(PYTHON) tests/bench.py bench/corpus_english.txt bench/corpus_code.txt bench/corpus_mixed.txt

clean:
	rm -rf build
