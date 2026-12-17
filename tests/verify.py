#!/usr/bin/env python3
"""Differential verifier: C tokenizer vs the reference tokenizers (Rust).

Feeds strings to `lfm-tok batch` over the binary protocol and compares
both the produced ids and the pre-tokenizer piece strings.
"""
import json
import os
import random
import struct
import subprocess
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get('LFM_TOK_BIN', os.path.join(ROOT, 'build', 'lfm-tok'))
MODEL = os.environ.get('LFM_MODEL', os.path.join(ROOT, 'model', 'tokenizer.json'))
MAX_FAIL_SHOW = 10


def run_batch(strings):
    payload = struct.pack('<I', len(strings))
    for s in strings:
        b = s.encode('utf-8')
        payload += struct.pack('<I', len(b)) + b
    out = subprocess.run([BIN, 'batch'], input=payload, stdout=subprocess.PIPE,
                         check=True).stdout
    res = []
    off = 0
    for _ in strings:
        (n_ids,) = struct.unpack_from('<I', out, off)
        off += 4
        ids = list(struct.unpack_from('<%dI' % n_ids, out, off))
        off += 4 * n_ids
        (dec_len,) = struct.unpack_from('<I', out, off)
        off += 4
        dec = out[off:off + dec_len]
        off += dec_len
        (n_pieces,) = struct.unpack_from('<I', out, off)
        off += 4
        pieces = []
        for _ in range(n_pieces):
            (plen,) = struct.unpack_from('<I', out, off)
            off += 4
            pieces.append(out[off:off + plen].decode('utf-8', 'surrogateescape'))
            off += plen
        res.append((ids, dec, pieces))
    assert off == len(out), 'protocol desync'
    return res


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(MODEL)

    cases = []

    # 1. regex / BPE edge cases
    cases += ["", "a", " ", "\n", "\r\n", "  \n  ", " \n", "\n ", "a  b", "a   b",
              "it's", "IT'S", "don't", "I'm", "they're", "you'll", "we've", "I'd",
              "abc123def", "123456789", "１２３", "٣٤٥٦", "hello\r\nworld", "  foo  ",
              "/* comment */", "fn(main) { return 1; }", "<|im_start|>hi",
              "hi<|im_end|>", "<|startoftext|>", "x\n\n\ny", "\t\t\t", "\x00\x01\x02",
              "\u00a0", "a\u00a0b", "e\u0301", "\u0301", " \u0301a", "🙂🙂", "東京",
              "مرحبا بالعالم", "नमस्ते दुनिया", "Привет, мир!", "ĊĠč", "'''", "''",
              "1.5", "1,000,000", "-42", "3.14159e10"]

    # 2. real files
    for path in [os.path.join(ROOT, 'model', 'chat_template.jinja'),
                 '/usr/share/common-licenses/GPL-3',
                 os.path.join(ROOT, 'gen_tables.py'),
                 os.path.join(ROOT, 'src', 'lfm_tok.c')]:
        with open(path, encoding='utf-8', errors='replace') as f:
            cases.append(f.read())

    # 3. random unicode fuzz
    rng = random.Random(1234)
    alphabet = ('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                " .,;:!?'\"()[]{}<>/\\|-_=+*&^%$#@~`\t\r\n"
                'éüñÅß東京は日本語مرحباहिन्दी한국어Кириллица'
                '\u0301\u200b\u200d\u00a0\u2028\u2029\u3000\ufe0f🙂🚀')
    for _ in range(60000):
        n = rng.randint(0, 60)
        cases.append(''.join(rng.choice(alphabet) for _ in range(n)))

    # 4. random codepoints (valid UTF-8, no surrogates)
    for _ in range(20000):
        cps = []
        for _ in range(rng.randint(1, 16)):
            while True:
                cp = rng.randint(1, 0x10FFFF)
                if not 0xD800 <= cp <= 0xDFFF:
                    break
            cps.append(cp)
        cases.append(''.join(map(chr, cps)))

    # 4b. random ASCII control/whitespace mixtures
    ctrl = ' \t\r\n\v\f' + ''.join(chr(c) for c in range(0, 32)) + '\x7f'
    for _ in range(5000):
        cases.append(''.join(rng.choice(ctrl) for _ in range(rng.randint(1, 30))))

    # 5. long pathological runs
    cases += [' ' * 1000, '\n' * 1000, 'a' * 5000, '1' * 5000, '.' * 3000,
              '\t \n' * 500, 'ab ' * 2000]

    # dedupe, keep order
    seen = set()
    uniq = []
    for c in cases:
        if c not in seen:
            seen.add(c)
            uniq.append(c)

    results = run_batch(uniq)
    fails = 0
    for s, (ids, dec, pieces) in zip(uniq, results):
        ref = tok.encode(s, add_special_tokens=False)
        ref_pieces = [p for p, _ in tok.pre_tokenizer.pre_tokenize_str(s)]
        ref_dec = tok.decode(ref.ids, skip_special_tokens=True).encode()
        if ids != ref.ids or pieces != ref_pieces or dec != ref_dec:
            fails += 1
            if fails <= MAX_FAIL_SHOW:
                print(f'FAIL {s[:80]!r}')
                if dec != ref_dec:
                    print(f'  decode differ: got {dec!r} want {ref_dec!r}')
                if ids != ref.ids:
                    for i, (a, b) in enumerate(zip(ids, ref.ids)):
                        if a != b:
                            print(f'  ids differ at {i}: got {a} want {b}')
                            print(f'  got  {ids[max(0, i-3):i+5]}')
                            print(f'  want {ref.ids[max(0, i-3):i+5]}')
                            break
                    else:
                        print(f'  length: got {len(ids)} want {len(ref.ids)}')
                if pieces != ref_pieces:
                    for i, (a, b) in enumerate(zip(pieces, ref_pieces)):
                        if a != b:
                            print(f'  piece differ at {i}: got {a!r} want {b!r}')
                            break
                    else:
                        print(f'  piece count: got {len(pieces)} want {len(ref_pieces)}')

    print(f'{len(uniq)} cases, {fails} failures')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
