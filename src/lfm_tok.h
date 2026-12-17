#ifndef LFM_TOK_H
#define LFM_TOK_H

#include <stddef.h>
#include <stdint.h>

typedef struct lfm_tok lfm_tok;

/* Load a tokenizer from the generated data blob (see gen_tables.py). */
lfm_tok *lfm_tok_open(const unsigned char *blob, size_t len);
void lfm_tok_free(lfm_tok *t);

/* Encode UTF-8 text to token ids. Returns a malloc'd array (caller frees). */
uint32_t *lfm_tok_encode(lfm_tok *t, const char *text, size_t len, size_t *n_out);

/* Decode ids to UTF-8 text. Returns a malloc'd NUL-terminated string. */
char *lfm_tok_decode(lfm_tok *t, const uint32_t *ids, size_t n, int skip_special,
                     size_t *len_out);

/* Pre-tokenize: call cb once per piece (pieces are byte-level mapped UTF-8). */
void lfm_tok_pretok(lfm_tok *t, const char *text, size_t len,
                    void (*cb)(void *ud, const char *piece, size_t plen), void *ud);

#endif
