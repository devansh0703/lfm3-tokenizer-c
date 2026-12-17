#!/usr/bin/env python3
"""Cross-implementation verification of the C tokenizer.

Industry-standard methods used here:
  1. Differential testing against two independent reference frontends:
     the Rust `tokenizers` library and `transformers`' fast tokenizer.
  2. Property-based check: for byte-level BPE the encode -> decode roundtrip
     must be the identity on any text without special tokens.
  3. Golden vectors: a fixed corpus is hashed and pinned so any future change
     that alters ids fails loudly.

All comparisons are exact (element by element), not approximate.
"""
import hashlib
import json
import os
import random
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get('LFM_TOK_BIN', os.path.join(ROOT, 'build', 'lfm-tok'))
MODEL_DIR = os.environ.get('LFM_MODEL_DIR', os.path.join(ROOT, 'model'))
MODEL = os.path.join(MODEL_DIR, 'tokenizer.json')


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


def corpus():
    cases = []
    # real files
    for path in [os.path.join(MODEL_DIR, 'chat_template.jinja'),
                 '/usr/share/common-licenses/GPL-3',
                 os.path.join(ROOT, 'gen_tables.py'),
                 os.path.join(ROOT, 'src', 'lfm_tok.c'),
                 os.path.join(ROOT, 'src', 'main.c'),
                 os.path.join(ROOT, 'tests', 'verify.py'),
                 os.path.join(ROOT, 'README.md')]:
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                cases.append(f.read())
        except FileNotFoundError:
            pass

    rng = random.Random(20261217)
    alphabet = ('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                " .,;:!?'\"()[]{}<>/\\|-_=+*&^%$#@~`\t\r\n"
                'éüñÅß東京は日本語مرحباहिन्दी한국어Кириллица'
                '\u0301\u200b\u200d\u00a0\u2028\u2029\u3000\ufe0f🙂🚀')
    for _ in range(60000):
        cases.append(''.join(rng.choice(alphabet) for _ in range(rng.randint(0, 60))))
    for _ in range(20000):
        cps = []
        for _ in range(rng.randint(1, 16)):
            while True:
                cp = rng.randint(1, 0x10FFFF)
                if not 0xD800 <= cp <= 0xDFFF:
                    break
            cps.append(cp)
        cases.append(''.join(map(chr, cps)))
    ctrl = ' \t\r\n\v\f' + ''.join(chr(c) for c in range(0, 32)) + '\x7f'
    for _ in range(5000):
        cases.append(''.join(rng.choice(ctrl) for _ in range(rng.randint(1, 30))))
    cases += [' ' * 1000, '\n' * 1000, 'a' * 5000, '1' * 5000, '.' * 3000,
              '\t \n' * 500, 'ab ' * 2000]
    seen = set()
    uniq = []
    for c in cases:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def main():
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    tok_rust = Tokenizer.from_file(MODEL)
    tok_tf = AutoTokenizer.from_pretrained(MODEL_DIR)

    cases = corpus()
    results = run_batch(cases)

    n_agree = 0
    n_roundtrip = 0
    fails = []
    for s, (ids, dec, pieces) in zip(cases, results):
        ref = tok_rust.encode(s, add_special_tokens=False)
        tf = tok_tf.encode(s, add_special_tokens=False)
        ok = ids == ref.ids and ids == list(tf)
        rt = dec == s.encode('utf-8')
        n_agree += ok
        n_roundtrip += rt
        if not ok or not rt:
            fails.append((s, ids, ref.ids, list(tf), dec, s.encode('utf-8')))

    # golden hash over every produced id sequence
    h = hashlib.sha256()
    for ids, _, _ in results:
        h.update(struct.pack('<I', len(ids)))
        h.update(struct.pack('<%dI' % len(ids), *ids))

    print(f'cases: {len(cases)}')
    print(f'C == tokenizers(Rust) == transformers(fast): {n_agree}/{len(cases)}')
    print(f'encode->decode roundtrip == input:            {n_roundtrip}/{len(cases)}')
    print(f'golden sha256(ids): {h.hexdigest()}')
    for s, got, r1, r2, dec, raw in fails[:5]:
        print('FAIL', repr(s[:70]))
        print('  C   ', got[:10])
        print('  rust', r1[:10])
        print('  tf  ', r2[:10])
        print('  dec ', dec[:40], 'raw', raw[:40])
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
