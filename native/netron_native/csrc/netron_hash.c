#include "netron_hash.h"

#include <string.h>

static const uint32_t netron_sha256_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static uint32_t netron_rotr(uint32_t value, unsigned int amount) {
    return (value >> amount) | (value << (32U - amount));
}

static void netron_sha256_transform(netron_sha256_ctx *ctx,
                                    const uint8_t block[64]) {
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    uint32_t s0, s1, choice, majority, temp1, temp2;
    size_t i;

    for (i = 0; i < 16; i++) {
        size_t j = i * 4;
        w[i] = ((uint32_t)block[j] << 24) |
               ((uint32_t)block[j + 1] << 16) |
               ((uint32_t)block[j + 2] << 8) |
               (uint32_t)block[j + 3];
    }
    for (i = 16; i < 64; i++) {
        s0 = netron_rotr(w[i - 15], 7) ^
             netron_rotr(w[i - 15], 18) ^
             (w[i - 15] >> 3);
        s1 = netron_rotr(w[i - 2], 17) ^
             netron_rotr(w[i - 2], 19) ^
             (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    a = ctx->state[0];
    b = ctx->state[1];
    c = ctx->state[2];
    d = ctx->state[3];
    e = ctx->state[4];
    f = ctx->state[5];
    g = ctx->state[6];
    h = ctx->state[7];

    for (i = 0; i < 64; i++) {
        s1 = netron_rotr(e, 6) ^ netron_rotr(e, 11) ^ netron_rotr(e, 25);
        choice = (e & f) ^ ((~e) & g);
        temp1 = h + s1 + choice + netron_sha256_k[i] + w[i];
        s0 = netron_rotr(a, 2) ^ netron_rotr(a, 13) ^ netron_rotr(a, 22);
        majority = (a & b) ^ (a & c) ^ (b & c);
        temp2 = s0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

void netron_sha256_init(netron_sha256_ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667U;
    ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U;
    ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU;
    ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU;
    ctx->state[7] = 0x5be0cd19U;
}

void netron_sha256_update(netron_sha256_ctx *ctx, const uint8_t *data,
                          size_t len) {
    size_t i = 0;

    ctx->bitlen += (uint64_t)len * 8U;
    while (i < len) {
        size_t take = 64U - ctx->datalen;
        if (take > len - i) {
            take = len - i;
        }
        memcpy(ctx->data + ctx->datalen, data + i, take);
        ctx->datalen += take;
        i += take;
        if (ctx->datalen == 64U) {
            netron_sha256_transform(ctx, ctx->data);
            ctx->datalen = 0;
        }
    }
}

void netron_sha256_final(netron_sha256_ctx *ctx,
                         uint8_t out[NETRON_SHA256_DIGEST_SIZE]) {
    uint64_t bitlen = ctx->bitlen;
    size_t i;

    ctx->data[ctx->datalen++] = 0x80U;
    if (ctx->datalen > 56U) {
        while (ctx->datalen < 64U) {
            ctx->data[ctx->datalen++] = 0U;
        }
        netron_sha256_transform(ctx, ctx->data);
        ctx->datalen = 0;
    }
    while (ctx->datalen < 56U) {
        ctx->data[ctx->datalen++] = 0U;
    }
    for (i = 0; i < 8U; i++) {
        ctx->data[56U + i] = (uint8_t)(bitlen >> (56U - i * 8U));
    }
    netron_sha256_transform(ctx, ctx->data);
    ctx->datalen = 0;

    for (i = 0; i < 8U; i++) {
        out[i * 4U] = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4U + 1U] = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4U + 2U] = (uint8_t)(ctx->state[i] >> 8);
        out[i * 4U + 3U] = (uint8_t)ctx->state[i];
    }
}

static void netron_hex_encode(const uint8_t digest[NETRON_SHA256_DIGEST_SIZE],
                              char out[NETRON_SHA256_HEX_SIZE]) {
    static const char hex[] = "0123456789abcdef";
    size_t i;

    for (i = 0; i < NETRON_SHA256_DIGEST_SIZE; i++) {
        out[i * 2U] = hex[digest[i] >> 4];
        out[i * 2U + 1U] = hex[digest[i] & 0x0fU];
    }
    out[64] = '\0';
}

void netron_sha256_hex(const uint8_t *data, size_t len,
                       char out[NETRON_SHA256_HEX_SIZE]) {
    netron_sha256_ctx ctx;
    uint8_t digest[NETRON_SHA256_DIGEST_SIZE];

    netron_sha256_init(&ctx);
    netron_sha256_update(&ctx, data, len);
    netron_sha256_final(&ctx, digest);
    netron_hex_encode(digest, out);
}

size_t netron_canonicalize_crlf(const uint8_t *src, size_t len, uint8_t *dst) {
    size_t read_at = 0;
    size_t write_at = 0;

    while (read_at < len) {
        if (src[read_at] == (uint8_t)'\r' &&
            read_at + 1U < len &&
            src[read_at + 1U] == (uint8_t)'\n') {
            dst[write_at++] = (uint8_t)'\n';
            read_at += 2U;
        } else {
            dst[write_at++] = src[read_at++];
        }
    }
    return write_at;
}

void netron_sha256_hex_canonical(const uint8_t *data, size_t len,
                                 char out[NETRON_SHA256_HEX_SIZE]) {
    netron_sha256_ctx ctx;
    uint8_t digest[NETRON_SHA256_DIGEST_SIZE];
    uint8_t normalized[4096];
    size_t read_at = 0;
    int pending_cr = 0;

    netron_sha256_init(&ctx);
    while (read_at < len) {
        size_t chunk_len;
        size_t write_at = 0;
        size_t i;

        /*
         * Resolve a CR held from the previous chunk before reserving output
         * space. Otherwise a full following chunk could append the held CR on
         * top of 4096 freshly normalized bytes.
         */
        if (pending_cr) {
            if (data[read_at] == (uint8_t)'\n') {
                normalized[write_at++] = (uint8_t)'\n';
                read_at += 1U;
            } else {
                normalized[write_at++] = (uint8_t)'\r';
            }
            pending_cr = 0;
        }
        chunk_len = len - read_at;
        if (chunk_len > sizeof(normalized) - write_at) {
            chunk_len = sizeof(normalized) - write_at;
        }
        for (i = 0; i < chunk_len; i++) {
            uint8_t byte = data[read_at + i];
            if (pending_cr) {
                if (byte == (uint8_t)'\n') {
                    normalized[write_at++] = (uint8_t)'\n';
                    pending_cr = 0;
                    continue;
                }
                normalized[write_at++] = (uint8_t)'\r';
                pending_cr = 0;
            }
            if (byte == (uint8_t)'\r') {
                pending_cr = 1;
            } else {
                normalized[write_at++] = byte;
            }
        }
        read_at += chunk_len;
        netron_sha256_update(&ctx, normalized, write_at);
    }
    if (pending_cr) {
        normalized[0] = (uint8_t)'\r';
        netron_sha256_update(&ctx, normalized, 1);
    }
    netron_sha256_final(&ctx, digest);
    netron_hex_encode(digest, out);
}
