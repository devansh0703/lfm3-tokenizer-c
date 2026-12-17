#!/usr/bin/env python3
"""Find the smallest piece whose C encode differs from the reference.

Takes the reference pre-tokenizer's pieces of a file (raw slices of the
original text), then encodes each piece independently with both pipelines.
"""
import os
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get('LFM_TOK_BIN', os.path.join(ROOT, 'build', 'lfm-tok'))
MODEL = os.environ.get('LFM_MODEL', os.path.join(ROOT, 'model', 'tokenizer.json'))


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
        (n_pieces,) = struct.unpack_from('<I', out, off)
        off += 4
        pieces = []
        for _ in range(n_pieces):
            (plen,) = struct.unpack_from('<I', out, off)
            off += 4
            pieces.append(out[off:off + plen].decode('utf-8', 'surrogateescape'))
            off += plen
        res.append((ids, pieces))
    return res


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(MODEL)
    path = sys.argv[1]
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
    added = [t['content'] for t in json.load(open(MODEL))['added_tokens']]
    pieces = []
    for p, (s, e) in tok.pre_tokenizer.pre_tokenize_str(text):
        raw = text[s:e]
        if any(a in raw for a in added):
            continue  # added-token split happens before the pretokenizer
        pieces.append(raw)
    results = run_batch(pieces)
    bad = 0
    for raw, (ids, _) in zip(pieces, results):
        want = tok.encode(raw, add_special_tokens=False).ids
        if ids != want:
            bad += 1
            if bad <= 5:
                print(f'PIECE {raw!r} hex={raw.encode().hex()}')
                print(f'  got  {ids}')
                print(f'  want {want}')
    print(f'{len(pieces)} pieces, {bad} bad')


if __name__ == '__main__':
    main()
