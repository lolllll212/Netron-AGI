#ifndef NETRON_HASH_H
#define NETRON_HASH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NETRON_SHA256_DIGEST_SIZE 32
#define NETRON_SHA256_HEX_SIZE 65

typedef struct netron_sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} netron_sha256_ctx;

/* Streaming SHA-256 (FIPS 180-4), with no external dependencies. */
void netron_sha256_init(netron_sha256_ctx *ctx);
void netron_sha256_update(netron_sha256_ctx *ctx, const uint8_t *data, size_t len);
void netron_sha256_final(netron_sha256_ctx *ctx, uint8_t out[NETRON_SHA256_DIGEST_SIZE]);

/* One-shot SHA-256. ``out`` must have room for 64 hex characters plus NUL. */
void netron_sha256_hex(const uint8_t *data, size_t len,
                       char out[NETRON_SHA256_HEX_SIZE]);

/*
 * Canonical byte kernel: rewrite CRLF pairs to LF, leaving every other byte
 * untouched. Source and destination may alias; returns the canonical length.
 */
size_t netron_canonicalize_crlf(const uint8_t *src, size_t len, uint8_t *dst);

/* One-shot SHA-256 over the CRLF-normalized bytes. */
void netron_sha256_hex_canonical(const uint8_t *data, size_t len,
                                 char out[NETRON_SHA256_HEX_SIZE]);

#ifdef __cplusplus
}
#endif

#endif /* NETRON_HASH_H */
