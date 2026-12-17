/* LFM3 BPE tokenizer: pure C11 + AVX2.
 *
 * Pipeline: added-token scan (leftmost-longest) -> Split pre-tokenizer (the
 * Unicode regex from tokenizer.json, hand-coded) -> ByteLevel map -> BPE with
 * a pair hash table, min-heap merge queue and a word cache.
 *
 * AVX2 is used where it measurably helps: ASCII run classification in the
 * pre-tokenizer (32 bytes per iteration) and the identity fast path of the
 * byte-level map.
 */
#include "lfm_tok.h"

#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NIL 0xFFFFFFFFu
#define MAX_CACHE_KEY 64u

/* Header indices of the data blob; must match gen_tables.py. */
enum {
    H_MAGIC = 0, H_VERSION, H_NVOCAB, H_VOCAB_OFF, H_VOCAB_STR_OFF,
    H_NMERGE, H_MERGES_OFF, H_NSPECIAL, H_SPECIAL_OFF, H_SPECIAL_STR_OFF,
    H_STAGE1_OFF, H_NSTAGE2, H_STAGE2_OFF, H_ASCII_OFF, H_BYTEID_OFF,
    H_BYTECP_OFF, H_MAXID, H_TOTAL, H_IGNORE_MERGES
};
#define BLOB_MAGIC 0x4C464D31u
#define BLOB_VERSION 1u

enum { CLS_OTHER = 0, CLS_LETTER = 1, CLS_NUMBER = 2, CLS_SPACE = 3 };

typedef struct {
    uint64_t key;      /* (a << 32) | b, UINT64_MAX = empty */
    uint32_t merged;
    uint32_t rank;
} merge_slot;

typedef struct {
    uint64_t hash;
    uint32_t key_off, key_len, ids_off, n_ids;
} cache_ent;

typedef struct {
    uint64_t hash;
    uint32_t off, len, id;
} vocab_slot;

typedef struct {
    uint32_t rank, pos, gen;
} heap_ent;

/* BPE merge order: lowest rank first, then leftmost pair. */
static inline int heap_less(const heap_ent *a, const heap_ent *b)
{
    if (a->rank != b->rank)
        return a->rank < b->rank;
    return a->pos < b->pos;
}

struct lfm_tok {
    /* blob sections */
    uint32_t n_vocab, max_id;
    const unsigned char *blob;
    const unsigned char *vocab_off;   /* u32[n_vocab + 1] */
    const char *vocab_str;
    uint32_t n_merge;
    const unsigned char *merges;      /* u32[3] per merge, rank order */
    uint32_t n_special;
    const unsigned char *special_tab; /* {u32 id, u32 str_off} */
    const char *special_str_blob;
    const unsigned char *stage1;      /* u16[0x1100] */
    const unsigned char *stage2;      /* u8[n_stage2 * 256] */
    const unsigned char *ascii_cls;   /* u8[128] */
    const unsigned char *byte_id;     /* u32[256] */
    const unsigned char *byte_cp;     /* u32[256] */

    /* runtime tables */
    merge_slot *mh;
    uint32_t mh_mask, mh_bits;

    /* vocab string -> id (for ignore_merges) */
    int ignore_merges;
    vocab_slot *vh;
    uint32_t vh_mask, vh_bits;
    unsigned char *vh_arena;

    unsigned char special_first[32];  /* bitmap of first bytes */
    unsigned char *special_flag;      /* per token id */
    uint32_t *sp_id;
    const char **sp_str;
    uint32_t *sp_len;

    uint16_t cp2byte[324];

    /* BPE word scratch */
    uint32_t *sym, *prev, *next, *gen;
    heap_ent *heap;
    size_t word_cap;

    /* word cache */
    cache_ent *cache;
    uint32_t cache_mask;
    unsigned char *arena;
    size_t arena_cap, arena_used;
};

/* ---------- blob readers ---------- */

static inline uint32_t rd32(const unsigned char *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint16_t rd16(const unsigned char *p)
{
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) {
        fprintf(stderr, "lfm_tok: out of memory\n");
        abort();
    }
    return p;
}

static void *xrealloc(void *p, size_t n)
{
    void *q = realloc(p, n);
    if (!q) {
        fprintf(stderr, "lfm_tok: out of memory\n");
        abort();
    }
    return q;
}

/* ---------- unicode classification ---------- */

static inline unsigned cls_of_cp(const lfm_tok *t, uint32_t cp)
{
    if (cp < 0x80)
        return t->ascii_cls[cp];
    if (cp >= 0x110000)
        return CLS_OTHER;
    unsigned blk = rd16(t->stage1 + 2 * (cp >> 8));
    return t->stage2[(blk << 8) | (cp & 0xFF)];
}

/* Decode one UTF-8 sequence; returns length (>= 1). Invalid bytes decode as
 * themselves with length 1. */
static inline size_t utf8_next(const unsigned char *s, size_t i, size_t n, uint32_t *cp)
{
    unsigned char c = s[i];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    size_t len = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
    if (!len || i + len > n) {
        *cp = c;
        return 1;
    }
    uint32_t v = c & (0x7F >> len);
    for (size_t k = 1; k < len; k++) {
        if ((s[i + k] & 0xC0) != 0x80) {
            *cp = c;
            return 1;
        }
        v = (v << 6) | (s[i + k] & 0x3F);
    }
    *cp = v;
    return len;
}

/* ---------- AVX2 ASCII masks ---------- */

/* ASCII letter / digit / whitespace mask for 32 bytes (all must be < 0x80). */
#if defined(__AVX2__)
static inline uint32_t ascii_mask(const unsigned char *p, int want)
{
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i lower = _mm256_or_si256(v, _mm256_set1_epi8(0x20));
    __m256i letter = _mm256_and_si256(
        _mm256_cmpgt_epi8(lower, _mm256_set1_epi8('a' - 1)),
        _mm256_cmpgt_epi8(_mm256_set1_epi8('z' + 1), lower));
    __m256i digit = _mm256_and_si256(
        _mm256_cmpgt_epi8(v, _mm256_set1_epi8('0' - 1)),
        _mm256_cmpgt_epi8(_mm256_set1_epi8('9' + 1), v));
    /* ASCII whitespace: ' ' or \t..\r */
    __m256i space = _mm256_or_si256(
        _mm256_cmpeq_epi8(v, _mm256_set1_epi8(' ')),
        _mm256_and_si256(_mm256_cmpgt_epi8(v, _mm256_set1_epi8('\t' - 1)),
                         _mm256_cmpgt_epi8(_mm256_set1_epi8('\r' + 1), v)));
    __m256i m;
    switch (want) {
    case CLS_LETTER:
        m = letter;
        break;
    case CLS_NUMBER:
        m = digit;
        break;
    case CLS_SPACE:
        m = space;
        break;
    default:
        m = _mm256_andnot_si256(_mm256_or_si256(_mm256_or_si256(letter, digit), space),
                               _mm256_set1_epi8(-1));
        break;
    }
    return (uint32_t)_mm256_movemask_epi8(m);
}
#endif

/* Length of the run of codepoints of class `want` starting at i.
 * AVX2 fast path while 32 ASCII bytes are available, scalar for the rest. */
static size_t run_cls(const lfm_tok *t, const unsigned char *s, size_t i, size_t n,
                      unsigned want)
{
    size_t start = i;
#if defined(__AVX2__)
    while (i + 32 <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(s + i));
        if (_mm256_movemask_epi8(v) != 0) /* any byte >= 0x80: scalar from here */
            break;
        uint32_t z = ~ascii_mask(s + i, want);
        if (z) {
            i += (size_t)__builtin_ctz(z);
            return i - start;
        }
        i += 32;
    }
#endif
    while (i < n) {
        unsigned char c = s[i];
        if (c < 0x80) {
            if (cls_of_cp(t, c) != want)
                break;
            i++;
            continue;
        }
        uint32_t cp;
        size_t len = utf8_next(s, i, n, &cp);
        if (cls_of_cp(t, cp) != want)
            break;
        i += len;
    }
    return i - start;
}

/* [\r\n]* run length. */
static size_t run_crlf(const unsigned char *s, size_t i, size_t n)
{
    size_t start = i;
    while (i < n && (s[i] == '\r' || s[i] == '\n'))
        i++;
    return i - start;
}

/* ---------- pre-tokenizer regex ---------- */
/*
 * (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
 *  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 */

static inline int is_crlf(unsigned char c)
{
    return c == '\r' || c == '\n';
}

/* Case-insensitive match of one of the contraction suffixes at i. */
static size_t match_contraction(const unsigned char *s, size_t i, size_t n)
{
    if (i + 1 >= n || s[i] != '\'')
        return 0;
    switch (s[i + 1] | 0x20) {
    case 's': case 't': case 'm': case 'd':
        return 2;
    case 'r':
    case 'v':
        if (i + 2 < n && (s[i + 2] | 0x20) == 'e')
            return 3;
        return 0;
    case 'l':
        if (i + 2 < n && (s[i + 2] | 0x20) == 'l')
            return 3;
        return 0;
    }
    return 0;
}

/* Length of the regex match starting at i (always > 0 for any input). */
static size_t match_alt(const lfm_tok *t, const unsigned char *s, size_t i, size_t n)
{
    size_t len;

    /* 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if ((len = match_contraction(s, i, n)))
        return len;

    /* 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
    {
        uint32_t cp;
        size_t l = utf8_next(s, i, n, &cp);
        unsigned cls = cls_of_cp(t, cp);
        if (!is_crlf(s[i]) && cls != CLS_LETTER && cls != CLS_NUMBER) {
            size_t r = run_cls(t, s, i + l, n, CLS_LETTER);
            if (r)
                return l + r;
        }
        size_t r = run_cls(t, s, i, n, CLS_LETTER);
        if (r)
            return r;
    }

    /* 3: \p{N}{1,3} */
    if ((len = run_cls(t, s, i, n, CLS_NUMBER))) {
        /* at most three codepoints, not bytes */
        size_t l = 0, cnt = 0;
        while (l < len && cnt < 3) {
            uint32_t cp;
            l += utf8_next(s, i + l, n, &cp);
            cnt++;
        }
        return l;
    }

    /* 4: ' ?[^\s\p{L}\p{N}]+[\r\n]*' */
    {
        size_t j = i;
        if (s[i] == ' ')
            j++;
        size_t r = run_cls(t, s, j, n, CLS_OTHER);
        if (r)
            return (j - i) + r + run_crlf(s, j + r, n);
        r = run_cls(t, s, i, n, CLS_OTHER);
        if (r)
            return r + run_crlf(s, i + r, n);
    }

    /* 5: \s*[\r\n]+ -> whitespace run up to and including its last CR/LF */
    {
        size_t w = run_cls(t, s, i, n, CLS_SPACE);
        size_t last = 0;
        for (size_t k = w; k > 0; k--) {
            if (is_crlf(s[i + k - 1])) {
                last = k;
                break;
            }
        }
        if (last)
            return last;
        /* 6: \s+(?!\S) -> leave the last whitespace codepoint before a non-space */
        if (w) {
            if (i + w == n)
                return w;
            if (w >= 2) {
                size_t k = i + w;
                while (k > i && (s[k - 1] & 0xC0) == 0x80)
                    k--;
                if (k > i)
                    k--; /* start of the last codepoint */
                if (k > i)
                    return k - i;
            }
        }
        /* 7: \s+ */
        if (w)
            return w;
    }
    /* Unreachable for valid UTF-8: every codepoint is L, N, space or other. */
    return 1;
}

/* ---------- BPE ---------- */

static inline const merge_slot *merge_find(const lfm_tok *t, uint32_t a, uint32_t b)
{
    uint64_t key = ((uint64_t)a << 32) | b;
    uint32_t i = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> (64 - t->mh_bits));
    for (;;) {
        const merge_slot *slot = &t->mh[i];
        if (slot->key == key)
            return slot;
        if (slot->key == UINT64_MAX)
            return NULL;
        i = (i + 1) & t->mh_mask;
    }
}

static void heap_push(lfm_tok *t, size_t *heap_n, uint32_t rank, uint32_t pos, uint32_t gen)
{
    size_t i = (*heap_n)++;
    t->heap[i].rank = rank;
    t->heap[i].pos = pos;
    t->heap[i].gen = gen;
    while (i) {
        size_t parent = (i - 1) / 2;
        if (heap_less(&t->heap[parent], &t->heap[i]))
            break;
        heap_ent tmp = t->heap[parent];
        t->heap[parent] = t->heap[i];
        t->heap[i] = tmp;
        i = parent;
    }
}

static heap_ent heap_pop(lfm_tok *t, size_t *heap_n)
{
    heap_ent top = t->heap[0];
    t->heap[0] = t->heap[--(*heap_n)];
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < *heap_n && heap_less(&t->heap[l], &t->heap[m]))
            m = l;
        if (r < *heap_n && heap_less(&t->heap[r], &t->heap[m]))
            m = r;
        if (m == i)
            break;
        heap_ent tmp = t->heap[m];
        t->heap[m] = t->heap[i];
        t->heap[i] = tmp;
        i = m;
    }
    return top;
}

static void push_pair(lfm_tok *t, size_t *heap_n, uint32_t pos)
{
    if (pos == NIL || t->next[pos] == NIL)
        return;
    const merge_slot *slot = merge_find(t, t->sym[pos], t->sym[t->next[pos]]);
    if (slot)
        heap_push(t, heap_n, slot->rank, pos, t->gen[pos]);
}

static uint64_t hash_bytes(const void *p, size_t n)
{
    const unsigned char *s = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        h ^= s[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static void cache_clear(lfm_tok *t)
{
    memset(t->cache, 0, ((size_t)t->cache_mask + 1) * sizeof(cache_ent));
    t->arena_used = 0;
}

typedef struct {
    uint32_t *ids;
    size_t n, cap;
} idvec;

/* Byte-level map: b -> byte_cp[b], written as UTF-8. Most bytes map to a
 * single codepoint < 0x144. Returns bytes written (max 4 per input byte). */
static size_t byte_map(const lfm_tok *t, const unsigned char *in, size_t len,
                       unsigned char *out)
{
    size_t o = 0;
    for (size_t i = 0; i < len; i++) {
        uint32_t cp = rd32(t->byte_cp + 4 * in[i]);
        if (cp < 0x80) {
            out[o++] = (unsigned char)cp;
        } else if (cp < 0x800) {
            out[o++] = (unsigned char)(0xC0 | (cp >> 6));
            out[o++] = (unsigned char)(0x80 | (cp & 0x3F));
        } else {
            out[o++] = (unsigned char)(0xE0 | (cp >> 12));
            out[o++] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
            out[o++] = (unsigned char)(0x80 | (cp & 0x3F));
        }
    }
    return o;
}

/* BPE one pre-token piece; appends ids. */
static void bpe_piece(lfm_tok *t, const unsigned char *piece, size_t len, idvec *out)
{
    /* ignore_merges: a piece that is already a vocab token is emitted whole */
    if (t->ignore_merges) {
        uint64_t hv = hash_bytes(piece, len);
        uint32_t i = (uint32_t)((hv * 0x9E3779B97F4A7C15ull) >> (64 - t->vh_bits));
        while (t->vh[i].len) {
            if (t->vh[i].hash == hv && t->vh[i].len == len &&
                memcmp(t->vh_arena + t->vh[i].off, piece, len) == 0) {
                if (out->n == out->cap) {
                    out->cap *= 2;
                    out->ids = xrealloc(out->ids, out->cap * sizeof(uint32_t));
                }
                out->ids[out->n++] = t->vh[i].id;
                return;
            }
            i = (i + 1) & t->vh_mask;
        }
    }

    uint64_t h = 0;
    cache_ent *ce = NULL;
    if (len <= MAX_CACHE_KEY) {
        h = hash_bytes(piece, len);
        ce = &t->cache[h & t->cache_mask];
        if (ce->key_len == len && ce->hash == h &&
            memcmp(t->arena + ce->key_off, piece, len) == 0) {
            size_t n_ids = ce->n_ids;
            const uint32_t *ids = (const uint32_t *)(t->arena + ce->ids_off);
            if (out->n + n_ids > out->cap) {
                while (out->n + n_ids > out->cap)
                    out->cap *= 2;
                out->ids = xrealloc(out->ids, out->cap * sizeof(uint32_t));
            }
            memcpy(out->ids + out->n, ids, n_ids * sizeof(uint32_t));
            out->n += n_ids;
            return;
        }
    }

    if (len > t->word_cap) {
        size_t cap = t->word_cap ? t->word_cap : 64;
        while (cap < len)
            cap *= 2;
        free(t->sym);
        free(t->prev);
        free(t->heap);
        t->sym = xmalloc(cap * 4 * sizeof(uint32_t));
        t->prev = xmalloc(cap * 4 * sizeof(uint32_t));
        t->heap = xmalloc(cap * 3 * sizeof(heap_ent));
        t->next = t->sym + cap;
        t->gen = t->prev + cap;
        t->word_cap = cap;
    }

    for (size_t i = 0; i < len; i++) {
        t->sym[i] = rd32(t->byte_id + 4 * piece[i]);
        t->prev[i] = i ? (uint32_t)i - 1 : NIL;
        t->next[i] = i + 1 < len ? (uint32_t)i + 1 : NIL;
        t->gen[i] = 0;
    }
    size_t heap_n = 0;
    for (size_t i = 0; i + 1 < len; i++)
        push_pair(t, &heap_n, (uint32_t)i);

    while (heap_n) {
        heap_ent e = heap_pop(t, &heap_n);
        uint32_t p = e.pos;
        if (t->gen[p] != e.gen || t->next[p] == NIL)
            continue;
        const merge_slot *slot = merge_find(t, t->sym[p], t->sym[t->next[p]]);
        if (!slot || slot->rank != e.rank)
            continue;
        uint32_t b = t->next[p];
        t->sym[p] = slot->merged;
        t->next[p] = t->next[b];
        if (t->next[b] != NIL)
            t->prev[t->next[b]] = p;
        t->gen[p]++;
        t->gen[b]++;
        push_pair(t, &heap_n, t->prev[p]);
        push_pair(t, &heap_n, p);
    }

    size_t start = out->n;
    for (uint32_t i = 0; i != NIL; i = t->next[i]) {
        if (out->n == out->cap) {
            out->cap *= 2;
            out->ids = xrealloc(out->ids, out->cap * sizeof(uint32_t));
        }
        out->ids[out->n++] = t->sym[i];
    }

    if (ce && len <= MAX_CACHE_KEY) {
        size_t n_ids = out->n - start;
        size_t need = len + n_ids * 4 + 8;
        if (t->arena_used + need > t->arena_cap)
            cache_clear(t);
        ce = &t->cache[h & t->cache_mask];
        memcpy(t->arena + t->arena_used, piece, len);
        uint32_t key_off = (uint32_t)t->arena_used;
        t->arena_used += len;
        t->arena_used = (t->arena_used + 3) & ~(size_t)3;
        memcpy(t->arena + t->arena_used, out->ids + start, n_ids * 4);
        ce->hash = h;
        ce->key_off = key_off;
        ce->key_len = (uint32_t)len;
        ce->ids_off = (uint32_t)t->arena_used;
        ce->n_ids = (uint32_t)n_ids;
        t->arena_used += n_ids * 4;
    }
}

/* ---------- public API ---------- */

lfm_tok *lfm_tok_open(const unsigned char *blob, size_t len)
{
    if (len < 24 * 4 || rd32(blob) != BLOB_MAGIC || rd32(blob + 4) != BLOB_VERSION) {
        fprintf(stderr, "lfm_tok: bad data blob\n");
        return NULL;
    }
    lfm_tok *t = calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    t->blob = blob;
    t->n_vocab = rd32(blob + 4 * H_NVOCAB);
    t->vocab_off = blob + rd32(blob + 4 * H_VOCAB_OFF);
    t->vocab_str = (const char *)blob + rd32(blob + 4 * H_VOCAB_STR_OFF);
    t->n_merge = rd32(blob + 4 * H_NMERGE);
    t->merges = blob + rd32(blob + 4 * H_MERGES_OFF);
    t->n_special = rd32(blob + 4 * H_NSPECIAL);
    t->special_tab = blob + rd32(blob + 4 * H_SPECIAL_OFF);
    t->special_str_blob = (const char *)blob + rd32(blob + 4 * H_SPECIAL_STR_OFF);
    t->stage1 = blob + rd32(blob + 4 * H_STAGE1_OFF);
    t->stage2 = blob + rd32(blob + 4 * H_STAGE2_OFF);
    t->ascii_cls = blob + rd32(blob + 4 * H_ASCII_OFF);
    t->byte_id = blob + rd32(blob + 4 * H_BYTEID_OFF);
    t->byte_cp = blob + rd32(blob + 4 * H_BYTECP_OFF);
    t->max_id = rd32(blob + 4 * H_MAXID);
    t->ignore_merges = rd32(blob + 4 * H_IGNORE_MERGES);

    /* merge hash table */
    t->mh_bits = 10;
    while ((1u << t->mh_bits) < t->n_merge * 2)
        t->mh_bits++;
    t->mh_mask = (1u << t->mh_bits) - 1;
    t->mh = xmalloc(((size_t)t->mh_mask + 1) * sizeof(merge_slot));
    memset(t->mh, 0xFF, ((size_t)t->mh_mask + 1) * sizeof(merge_slot));
    for (uint32_t r = 0; r < t->n_merge; r++) {
        const unsigned char *e = t->merges + (size_t)r * 12;
        uint64_t key = ((uint64_t)rd32(e) << 32) | rd32(e + 4);
        uint32_t i = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> (64 - t->mh_bits));
        while (t->mh[i].key != UINT64_MAX)
            i = (i + 1) & t->mh_mask;
        t->mh[i].key = key;
        t->mh[i].merged = rd32(e + 8);
        t->mh[i].rank = r;
    }

    /* byte-level inverse map for decoding */
    for (size_t i = 0; i < 324; i++)
        t->cp2byte[i] = 0xFFFF;
    for (uint32_t b = 0; b < 256; b++)
        t->cp2byte[rd32(t->byte_cp + 4 * b)] = (uint16_t)b;

    /* vocab string -> id table (only needed for ignore_merges).
     * Keyed by the RAW bytes of the piece: the byte-level map is injective, so
     * comparing raw bytes is equivalent to comparing the mapped strings. */
    if (t->ignore_merges) {
        t->vh_bits = 10;
        while ((1u << t->vh_bits) < t->n_vocab * 2)
            t->vh_bits++;
        t->vh_mask = (1u << t->vh_bits) - 1;
        t->vh = xmalloc(((size_t)t->vh_mask + 1) * sizeof(vocab_slot));
        memset(t->vh, 0, ((size_t)t->vh_mask + 1) * sizeof(vocab_slot));
        size_t arena_cap = rd32(t->vocab_off + 4 * t->n_vocab);
        unsigned char *arena = xmalloc(arena_cap + 4);
        size_t used = 0;
        for (uint32_t id = 0; id < t->n_vocab; id++) {
            uint32_t off = rd32(t->vocab_off + 4 * id);
            uint32_t end = rd32(t->vocab_off + 4 * (id + 1));
            const unsigned char *str = (const unsigned char *)t->vocab_str + off;
            size_t slen = end - off, i = 0, o = used;
            int ok = 1;
            while (i < slen) {
                uint32_t cp;
                size_t l = utf8_next(str, i, slen, &cp);
                if (cp >= 324 || t->cp2byte[cp] == 0xFFFF) {
                    ok = 0; /* not reachable through the byte-level map */
                    break;
                }
                arena[o++] = (unsigned char)t->cp2byte[cp];
                i += l;
            }
            if (!ok)
                continue;
            size_t klen = o - used;
            uint64_t h = hash_bytes(arena + used, klen);
            uint32_t j = (uint32_t)((h * 0x9E3779B97F4A7C15ull) >> (64 - t->vh_bits));
            while (t->vh[j].len)
                j = (j + 1) & t->vh_mask;
            t->vh[j].hash = h;
            t->vh[j].off = (uint32_t)used;
            t->vh[j].len = (uint32_t)klen;
            t->vh[j].id = id;
            used += klen;
        }
        t->vh_arena = arena;
    }

    /* special tokens */
    t->special_flag = calloc((size_t)t->max_id / 8 + 1, 1);
    t->sp_id = xmalloc(t->n_special * sizeof(uint32_t));
    t->sp_str = xmalloc(t->n_special * sizeof(char *));
    t->sp_len = xmalloc(t->n_special * sizeof(uint32_t));
    for (uint32_t k = 0; k < t->n_special; k++) {
        const unsigned char *e = t->special_tab + (size_t)k * 12;
        uint32_t id = rd32(e), off = rd32(e + 4), is_special = rd32(e + 8);
        const char *str = t->special_str_blob + off;
        size_t slen = strlen(str);
        t->sp_id[k] = id;
        t->sp_str[k] = str;
        t->sp_len[k] = (uint32_t)slen;
        t->special_first[(unsigned char)str[0] >> 3] |= (unsigned char)(1u << (str[0] & 7));
        if (is_special)
            t->special_flag[id >> 3] |= (unsigned char)(1u << (id & 7));
    }

    t->cache_mask = (1u << 14) - 1;
    t->cache = xmalloc(((size_t)t->cache_mask + 1) * sizeof(cache_ent));
    memset(t->cache, 0, ((size_t)t->cache_mask + 1) * sizeof(cache_ent));
    t->arena_cap = 4u << 20;
    t->arena = xmalloc(t->arena_cap);

    return t;
}

void lfm_tok_free(lfm_tok *t)
{
    if (!t)
        return;
    free(t->mh);
    free(t->vh);
    free(t->vh_arena);
    free(t->special_flag);
    free(t->sp_id);
    free(t->sp_str);
    free(t->sp_len);
    free(t->sym);
    free(t->prev);
    free(t->heap);
    free(t->cache);
    free(t->arena);
    free(t);
}

/* Longest special token starting at i, or 0. */
static size_t match_special(const lfm_tok *t, const unsigned char *s, size_t i, size_t n)
{
    unsigned char c = s[i];
    if (!(t->special_first[c >> 3] & (1u << (c & 7))))
        return 0;
    size_t best = 0;
    for (uint32_t k = 0; k < t->n_special; k++) {
        uint32_t slen = t->sp_len[k];
        if (slen <= best || slen > n - i)
            continue;
        if (memcmp(s + i, t->sp_str[k], slen) == 0)
            best = slen;
    }
    return best;
}

typedef struct {
    idvec vec;
} bpe_ctx;

static void split_pieces(const lfm_tok *t, const unsigned char *s, size_t n,
                         void (*cb)(void *, const unsigned char *, size_t), void *ud)
{
    size_t i = 0;
    while (i < n) {
        size_t len = match_alt(t, s, i, n);
        cb(ud, s + i, len);
        i += len;
    }
}

/* encode context: tokenizer + accumulating id vector */
typedef struct {
    lfm_tok *t;
    idvec vec;
} enc_ctx;

static void enc_piece_cb(void *ud, const unsigned char *piece, size_t len)
{
    enc_ctx *c = ud;
    bpe_piece(c->t, piece, len, &c->vec);
}

uint32_t *lfm_tok_encode(lfm_tok *t, const char *text, size_t len, size_t *n_out)
{
    const unsigned char *s = (const unsigned char *)text;
    enc_ctx ctx;
    ctx.t = t;
    ctx.vec.n = 0;
    ctx.vec.cap = len + 16;
    ctx.vec.ids = xmalloc(ctx.vec.cap * sizeof(uint32_t));

    size_t pos = 0, seg = 0;
    while (pos < len) {
        size_t m = match_special(t, s, pos, len);
        if (!m) {
            pos++;
            continue;
        }
        if (pos > seg)
            split_pieces(t, s + seg, pos - seg, enc_piece_cb, &ctx);
        uint32_t id = 0;
        for (uint32_t k = 0; k < t->n_special; k++) {
            if (t->sp_len[k] == m && memcmp(t->sp_str[k], s + pos, m) == 0) {
                id = t->sp_id[k];
                break;
            }
        }
        if (ctx.vec.n == ctx.vec.cap) {
            ctx.vec.cap *= 2;
            ctx.vec.ids = xrealloc(ctx.vec.ids, ctx.vec.cap * sizeof(uint32_t));
        }
        ctx.vec.ids[ctx.vec.n++] = id;
        pos += m;
        seg = pos;
    }
    if (pos > seg)
        split_pieces(t, s + seg, pos - seg, enc_piece_cb, &ctx);
    *n_out = ctx.vec.n;
    return ctx.vec.ids;
}

void lfm_tok_pretok(lfm_tok *t, const char *text, size_t len,
                    void (*cb)(void *ud, const char *piece, size_t plen), void *ud)
{
    const unsigned char *s = (const unsigned char *)text;
    size_t cap = 4096;
    unsigned char *mapped = xmalloc(cap);
    size_t i = 0;
    while (i < len) {
        size_t l = match_alt(t, s, i, len);
        if (4 * l + 4 > cap) {
            while (4 * l + 4 > cap)
                cap *= 2;
            mapped = xrealloc(mapped, cap);
        }
        size_t o = byte_map(t, s + i, l, mapped);
        cb(ud, (const char *)mapped, o);
        i += l;
    }
    free(mapped);
}

char *lfm_tok_decode(lfm_tok *t, const uint32_t *ids, size_t n, int skip_special,
                     size_t *len_out)
{
    size_t cap = 64, len = 0;
    char *out = xmalloc(cap);
    for (size_t k = 0; k < n; k++) {
        uint32_t id = ids[k];
        if (id > t->max_id)
            continue;
        if (skip_special && (t->special_flag[id >> 3] & (1u << (id & 7))))
            continue;
        uint32_t off = rd32(t->vocab_off + 4 * id);
        uint32_t end = rd32(t->vocab_off + 4 * (id + 1));
        const unsigned char *str = (const unsigned char *)t->vocab_str + off;
        size_t slen = end - off;
        if (len + slen + 4 > cap) {
            while (len + slen + 4 > cap)
                cap *= 2;
            out = xrealloc(out, cap);
        }
        size_t i = 0;
        while (i < slen) {
            uint32_t cp;
            size_t l = utf8_next(str, i, slen, &cp);
            if (cp < 324 && t->cp2byte[cp] != 0xFFFF) {
                out[len++] = (char)t->cp2byte[cp];
            } else {
                memcpy(out + len, str + i, l);
                len += l;
            }
            i += l;
        }
    }
    if (len + 1 > cap)
        out = xrealloc(out, len + 1);
    out[len] = '\0';
    if (len_out)
        *len_out = len;
    return out;
}
