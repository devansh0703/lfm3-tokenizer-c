/* CLI for the LFM3 C tokenizer.
 *
 *   lfm-tok encode [FILE]        text -> ids
 *   lfm-tok decode [FILE]        ids -> text
 *   lfm-tok batch                binary protocol for the verifier
 *   lfm-tok bench FILE [REPS]    encode throughput
 */
#include "lfm_tok.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void die(const char *msg)
{
    fprintf(stderr, "lfm-tok: %s\n", msg);
    exit(1);
}

static char *read_all(FILE *f, size_t *n)
{
    size_t cap = 1 << 20, len = 0;
    char *buf = malloc(cap);
    if (!buf)
        die("out of memory");
    for (;;) {
        if (len == cap) {
            cap *= 2;
            buf = realloc(buf, cap);
            if (!buf)
                die("out of memory");
        }
        size_t r = fread(buf + len, 1, cap - len, f);
        len += r;
        if (r == 0)
            break;
    }
    *n = len;
    return buf;
}

static int read_u32(FILE *f, uint32_t *v)
{
    return fread(v, sizeof *v, 1, f) == 1;
}

static void write_u32(FILE *f, uint32_t v)
{
    fwrite(&v, sizeof v, 1, f);
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    char *buf;
    size_t n, cap;
    size_t count;
} bytebuf;

static void bb_append(bytebuf *b, const void *p, size_t n)
{
    if (b->n + n > b->cap) {
        while (b->n + n > b->cap)
            b->cap = b->cap ? b->cap * 2 : 1024;
        b->buf = realloc(b->buf, b->cap);
        if (!b->buf)
            die("out of memory");
    }
    memcpy(b->buf + b->n, p, n);
    b->n += n;
}

static void piece_cb(void *ud, const char *piece, size_t len)
{
    bytebuf *b = ud;
    uint32_t l = (uint32_t)len;
    bb_append(b, &l, 4);
    bb_append(b, piece, len);
    b->count++;
}

/* Binary protocol: [u32 count] then count x [u32 len][bytes].
 * Answer per string: [u32 n_ids][ids...][pieces as u32 len + bytes]. */
static int cmd_batch(lfm_tok *t)
{
    uint32_t count;
    if (!read_u32(stdin, &count))
        die("batch: missing count");
    bytebuf pieces = { 0 };
    for (uint32_t k = 0; k < count; k++) {
        uint32_t len;
        if (!read_u32(stdin, &len))
            die("batch: truncated input");
        char *text = malloc(len + 1);
        if (!text || fread(text, 1, len, stdin) != len)
            die("batch: truncated input");
        size_t n_ids;
        uint32_t *ids = lfm_tok_encode(t, text, len, &n_ids);
        write_u32(stdout, (uint32_t)n_ids);
        fwrite(ids, sizeof *ids, n_ids, stdout);
        size_t dec_len;
        char *dec = lfm_tok_decode(t, ids, n_ids, 1, &dec_len);
        write_u32(stdout, (uint32_t)dec_len);
        fwrite(dec, 1, dec_len, stdout);
        free(dec);
        free(ids);
        pieces.n = 0;
        pieces.count = 0;
        lfm_tok_pretok(t, text, len, piece_cb, &pieces);
        write_u32(stdout, (uint32_t)pieces.count);
        fwrite(pieces.buf, 1, pieces.n, stdout);
        free(text);
    }
    free(pieces.buf);
    return 0;
}

static int cmd_encode(lfm_tok *t, FILE *f)
{
    size_t n;
    char *text = read_all(f, &n);
    size_t n_ids;
    uint32_t *ids = lfm_tok_encode(t, text, n, &n_ids);
    for (size_t i = 0; i < n_ids; i++)
        printf(i ? " %u" : "%u", ids[i]);
    printf("\n");
    free(ids);
    free(text);
    return 0;
}

static int cmd_decode(lfm_tok *t, FILE *f)
{
    size_t n;
    char *text = read_all(f, &n);
    size_t cap = n / 2 + 1, cnt = 0;
    uint32_t *ids = malloc(cap * sizeof *ids);
    char *p = text;
    while (p < text + n && cnt < cap) {
        char *end;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p)
            break;
        ids[cnt++] = (uint32_t)v;
        p = end;
    }
    size_t out_len;
    char *out = lfm_tok_decode(t, ids, cnt, 1, &out_len);
    fwrite(out, 1, out_len, stdout);
    free(out);
    free(ids);
    free(text);
    return 0;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static int cmd_bench(lfm_tok *t, const char *path, int reps)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        die("bench: cannot open file");
    size_t n;
    char *text = read_all(f, &n);
    fclose(f);

    double times[64];
    size_t n_ids = 0;
    for (int r = 0; r < reps + 1; r++) { /* first run is warmup */
        double t0 = now_s();
        uint32_t *ids = lfm_tok_encode(t, text, n, &n_ids);
        double t1 = now_s();
        free(ids);
        if (r)
            times[r - 1] = t1 - t0;
    }
    qsort(times, reps, sizeof(double), cmp_double);
    double med = times[reps / 2], best = times[0];
    printf("bytes=%zu tokens=%zu reps=%d best=%.6fs median=%.6fs\n", n, n_ids, reps, best, med);
    printf("median: %.1f MB/s  %.0f tokens/s  %.1f ns/token\n",
           (double)n / med / 1e6, (double)n_ids / med, med / (double)n_ids * 1e9);
    printf("best:   %.1f MB/s  %.0f tokens/s  %.1f ns/token\n",
           (double)n / best / 1e6, (double)n_ids / best, best / (double)n_ids * 1e9);
    free(text);
    return 0;
}

int main(int argc, char **argv)
{
    /* data blob: $LFM_TOK_DATA, else build/data.bin relative to the cwd */
    const char *data_path = getenv("LFM_TOK_DATA");
    if (!data_path)
        data_path = "build/data.bin";
    FILE *fp = fopen(data_path, "rb");
    if (!fp)
        die("cannot open tokenizer data blob (set $LFM_TOK_DATA)");
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    unsigned char *blob = malloc(sz);
    if (!blob)
        die("out of memory");
    if (fread(blob, 1, sz, fp) != (size_t)sz)
        die("short read of data blob");
    fclose(fp);

    lfm_tok *t = lfm_tok_open(blob, sz);
    if (!t)
        die("failed to load tokenizer");
    int rc = 0;
    if (argc < 2)
        die("usage: lfm-tok encode|decode|batch|bench");
    if (strcmp(argv[1], "batch") == 0) {
        rc = cmd_batch(t);
    } else if (strcmp(argv[1], "encode") == 0) {
        FILE *f = argc > 2 ? fopen(argv[2], "rb") : stdin;
        if (!f)
            die("cannot open input");
        rc = cmd_encode(t, f);
    } else if (strcmp(argv[1], "decode") == 0) {
        FILE *f = argc > 2 ? fopen(argv[2], "rb") : stdin;
        if (!f)
            die("cannot open input");
        rc = cmd_decode(t, f);
    } else if (strcmp(argv[1], "bench") == 0) {
        if (argc < 3)
            die("bench needs a file");
        rc = cmd_bench(t, argv[2], argc > 3 ? atoi(argv[3]) : 5);
    } else {
        die("unknown command");
    }
    lfm_tok_free(t);
    return rc;
}
