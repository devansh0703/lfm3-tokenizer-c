#!/usr/bin/env python3
"""Generate build/data.bin for the C tokenizer from model/tokenizer.json.

Layout: a 24*u32 header followed by 4-byte aligned sections (see HDR_* in
src/lfm_tok.h). Unicode classes for the pre-tokenizer regex are probed from the
reference tokenizers implementation so the tables match it exactly (UCD
version differences included).
"""
import json
import os
import struct
import sys

MODEL = os.environ.get('LFM_MODEL', '/home/devansh/tokenizer/model/tokenizer.json')
OUT = os.environ.get('LFM_DATA_OUT', '/home/devansh/tokenizer/build/data.bin')

MAGIC = 0x4C464D31  # 'LFM1'
VERSION = 1

CLS_OTHER, CLS_LETTER, CLS_NUMBER, CLS_SPACE = 0, 1, 2, 3


def bytes_to_unicode():
    bs = (list(range(ord('!'), ord('~') + 1)) + list(range(ord('\xa1'), ord('\xac') + 1))
          + list(range(ord('\xae'), ord('\xff') + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, cs))


def unicode_classes(tok_ref):
    """Probe the reference pre-tokenizer for its per-codepoint class."""
    probe = tok_ref.pre_tokenizer.pre_tokenize_str
    cls = bytearray(0x110000)

    def classify(cp):
        if 0xD800 <= cp <= 0xDFFF:
            return CLS_OTHER
        ch = chr(cp)
        # 'X X' is a single whitespace piece iff X is whitespace.
        if len(probe(ch + ' ' + ch)) == 1:
            return CLS_SPACE
        # 'aXa' stays one letter run iff X is a letter.
        if len(probe('a' + ch + 'a')) == 1:
            return CLS_LETTER
        # 'X1 x': the first piece covers both chars iff X is a number.
        if probe(ch + '1 x')[0][1][1] == 2:
            return CLS_NUMBER
        return CLS_OTHER

    for cp in range(0x110000):
        cls[cp] = classify(cp)
        if cp % 0x20000 == 0:
            print(f'  unicode probe {cp:#x}', file=sys.stderr)
    return bytes(cls)


def two_stage(cls):
    """Deduplicate 256-entry blocks for a compact class lookup."""
    blocks = {}
    stage1 = []
    stage2 = bytearray()
    for blk in range(0x1100):
        chunk = cls[blk * 256:(blk + 1) * 256]
        if chunk not in blocks:
            blocks[chunk] = len(blocks)
            stage2 += chunk
        stage1.append(blocks[chunk])
    assert len(blocks) < 0x10000
    return struct.pack('<%dH' % len(stage1), *stage1), bytes(stage2), len(blocks)


class Blob:
    def __init__(self):
        self.buf = bytearray(b'\0' * (24 * 4))  # header placeholder

    def add(self, data):
        while len(self.buf) % 4:
            self.buf += b'\0'
        off = len(self.buf)
        self.buf += data
        return off

    def header(self, values):
        assert len(values) == 24
        self.buf[0:96] = struct.pack('<24I', *values)


def main():
    with open(MODEL) as f:
        tj = json.load(f)
    m = tj['model']
    assert m['type'] == 'BPE'
    vocab = dict(m['vocab'])
    for t in tj['added_tokens']:
        assert t['content'] not in vocab or vocab[t['content']] == t['id']
        vocab[t['content']] = t['id']
    max_id = max(vocab.values())
    id2str = [''] * (max_id + 1)
    for s, i in vocab.items():
        id2str[i] = s
    assert all(id2str), 'vocab has holes'

    # Merges: pairs in priority order; merged id = id of the concatenation.
    merges = m['merges']
    pairs = []
    seen = set()
    for a, b in merges:
        key = (vocab[a], vocab[b])
        assert key not in seen, f'duplicate merge {a!r}+{b!r}'
        seen.add(key)
        merged = vocab[a + b]
        pairs.append((key[0], key[1], merged))

    # All added tokens are matched in text; only `special` ones are skipped by decode.
    specials = [(t['id'], t['content'], 1 if t['special'] else 0) for t in tj['added_tokens']]

    b2u = bytes_to_unicode()
    byte_id = [vocab[chr(b2u[b])] for b in range(256)]
    byte_cp = [b2u[b] for b in range(256)]

    from tokenizers import Tokenizer
    tok_ref = Tokenizer.from_file(MODEL)
    print('probing unicode classes from reference pre-tokenizer...', file=sys.stderr)
    cls = unicode_classes(tok_ref)
    stage1, stage2, n_blocks = two_stage(cls)
    ascii_tbl = cls[:0x80]
    counts = [cls.count(c) for c in range(4)]
    print(f'classes: other={counts[0]} letter={counts[1]} number={counts[2]} space={counts[3]}',
          file=sys.stderr)

    blob = Blob()
    vocab_off_arr = bytearray()
    vocab_str = bytearray()
    for s in id2str:
        vocab_off_arr += struct.pack('<I', len(vocab_str))
        vocab_str += s.encode('utf-8')
    vocab_off_arr += struct.pack('<I', len(vocab_str))

    vocab_off = blob.add(bytes(vocab_off_arr))
    vocab_str_off = blob.add(bytes(vocab_str))
    merges_off = blob.add(b''.join(struct.pack('<III', a, b, c) for a, b, c in pairs))

    special_off_arr = bytearray()
    special_str = bytearray()
    for sid, s, is_special in specials:
        special_off_arr += struct.pack('<III', sid, len(special_str), is_special)
        special_str += s.encode('utf-8') + b'\0'
    special_off = blob.add(bytes(special_off_arr))
    special_str_off = blob.add(bytes(special_str))

    stage1_off = blob.add(stage1)
    stage2_off = blob.add(stage2)
    ascii_off = blob.add(ascii_tbl)
    byte_id_off = blob.add(struct.pack('<256I', *byte_id))
    byte_cp_off = blob.add(struct.pack('<256I', *byte_cp))

    total = len(blob.buf)
    while len(blob.buf) % 4:
        blob.buf += b'\0'
    blob.header([MAGIC, VERSION, len(id2str), vocab_off, vocab_str_off, len(pairs),
                 merges_off, len(specials), special_off, special_str_off, stage1_off,
                 n_blocks, stage2_off, ascii_off, byte_id_off, byte_cp_off, max_id,
                 len(blob.buf), 0 if not m.get('ignore_merges') else 1, 0, 0, 0, 0, 0])
    with open(OUT, 'wb') as f:
        f.write(blob.buf)
    print(f'wrote {OUT}: {len(blob.buf)} bytes, vocab={len(id2str)} merges={len(pairs)} '
          f'specials={len(specials)} stage2_blocks={n_blocks}', file=sys.stderr)


if __name__ == '__main__':
    main()
