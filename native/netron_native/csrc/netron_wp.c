#include "netron_wp.h"

#include <math.h>
#include <string.h>

#include "netron_hash.h"

static void set_top(netron_wp_interval_t *out) {
    if (!out) return;
    out->lo = -INFINITY;
    out->hi = INFINITY;
    out->bottom = 0;
}

static void set_bottom(netron_wp_interval_t *out) {
    if (!out) return;
    out->lo = 0.0;
    out->hi = 0.0;
    out->bottom = 1;
}

static double round_down(double value) {
    if (!isfinite(value)) return value;
    return nextafter(value, -INFINITY);
}

static double round_up(double value) {
    if (!isfinite(value)) return value;
    return nextafter(value, INFINITY);
}

static int invalid_interval(const netron_wp_interval_t *value) {
    if (!value) return 1;
    if (isnan(value->lo) || isnan(value->hi)) return 1;
    return !value->bottom && value->lo > value->hi;
}

static int finish_interval(double lo, double hi, netron_wp_interval_t *out) {
    if (!out) return 1;
    if (isnan(lo) || isnan(hi) || lo > hi) {
        set_top(out);
        return 1;
    }
    out->lo = lo;
    out->hi = hi;
    out->bottom = 0;
    return 0;
}

int netron_wp_interval_add(
    const netron_wp_interval_t *left,
    const netron_wp_interval_t *right,
    netron_wp_interval_t *out
) {
    if (!left || !right || !out) return 1;
    if (left->bottom || right->bottom) {
        set_bottom(out);
        return 0;
    }
    if (invalid_interval(left) || invalid_interval(right)) {
        set_top(out);
        return 1;
    }
    return finish_interval(
        round_down(left->lo + right->lo),
        round_up(left->hi + right->hi),
        out
    );
}

int netron_wp_interval_sub(
    const netron_wp_interval_t *left,
    const netron_wp_interval_t *right,
    netron_wp_interval_t *out
) {
    if (!left || !right || !out) return 1;
    if (left->bottom || right->bottom) {
        set_bottom(out);
        return 0;
    }
    if (invalid_interval(left) || invalid_interval(right)) {
        set_top(out);
        return 1;
    }
    return finish_interval(
        round_down(left->lo - right->hi),
        round_up(left->hi - right->lo),
        out
    );
}

int netron_wp_interval_mul(
    const netron_wp_interval_t *left,
    const netron_wp_interval_t *right,
    netron_wp_interval_t *out
) {
    double products[4];
    double lo;
    double hi;
    int index;
    int found = 0;

    if (!left || !right || !out) return 1;
    if (left->bottom || right->bottom) {
        set_bottom(out);
        return 0;
    }
    if (invalid_interval(left) || invalid_interval(right)) {
        set_top(out);
        return 1;
    }
    products[0] = left->lo * right->lo;
    products[1] = left->lo * right->hi;
    products[2] = left->hi * right->lo;
    products[3] = left->hi * right->hi;
    lo = 0.0;
    hi = 0.0;
    for (index = 0; index < 4; ++index) {
        if (isnan(products[index])) continue;
        if (!found) {
            lo = products[index];
            hi = products[index];
            found = 1;
        } else {
            if (products[index] < lo) lo = products[index];
            if (products[index] > hi) hi = products[index];
        }
    }
    if (!found) {
        set_top(out);
        return 1;
    }
    return finish_interval(round_down(lo), round_up(hi), out);
}

int netron_wp_interval_div(
    const netron_wp_interval_t *left,
    const netron_wp_interval_t *right,
    netron_wp_interval_t *out
) {
    double quotients[4];
    double lo;
    double hi;
    int index;
    int found = 0;

    if (!left || !right || !out) return 1;
    if (left->bottom || right->bottom) {
        set_bottom(out);
        return 0;
    }
    if (invalid_interval(left) || invalid_interval(right)) {
        set_top(out);
        return 1;
    }
    /* Division by an interval that straddles zero is deliberately top:
     * proving anything stronger would require a path constraint. */
    if (right->lo <= 0.0 && right->hi >= 0.0) {
        set_top(out);
        return 0;
    }
    quotients[0] = left->lo / right->lo;
    quotients[1] = left->lo / right->hi;
    quotients[2] = left->hi / right->lo;
    quotients[3] = left->hi / right->hi;
    lo = 0.0;
    hi = 0.0;
    for (index = 0; index < 4; ++index) {
        if (isnan(quotients[index])) continue;
        if (!found) {
            lo = quotients[index];
            hi = quotients[index];
            found = 1;
        } else {
            if (quotients[index] < lo) lo = quotients[index];
            if (quotients[index] > hi) hi = quotients[index];
        }
    }
    if (!found) {
        set_top(out);
        return 1;
    }
    return finish_interval(round_down(lo), round_up(hi), out);
}

int netron_wp_interval_arith(
    const char *op,
    double left_lo,
    double left_hi,
    double right_lo,
    double right_hi,
    double *out_lo,
    double *out_hi,
    int *out_bottom
) {
    netron_wp_interval_t left;
    netron_wp_interval_t right;
    netron_wp_interval_t result;
    int status;

    if (!out_lo || !out_hi || !out_bottom) return 1;
    left.lo = left_lo;
    left.hi = left_hi;
    left.bottom = 0;
    right.lo = right_lo;
    right.hi = right_hi;
    right.bottom = 0;
    set_top(&result);

    if (op && strcmp(op, "add") == 0) {
        status = netron_wp_interval_add(&left, &right, &result);
    } else if (op && strcmp(op, "sub") == 0) {
        status = netron_wp_interval_sub(&left, &right, &result);
    } else if (op && strcmp(op, "mul") == 0) {
        status = netron_wp_interval_mul(&left, &right, &result);
    } else if (op && strcmp(op, "div") == 0) {
        status = netron_wp_interval_div(&left, &right, &result);
    } else {
        set_top(&result);
        status = 1;
    }
    *out_lo = result.lo;
    *out_hi = result.hi;
    *out_bottom = result.bottom;
    return status;
}

int netron_wp_div_guard(double divisor_lo, double divisor_hi) {
    if (isnan(divisor_lo) || isnan(divisor_hi) || divisor_lo > divisor_hi) {
        return NETRON_WP_UNKNOWN;
    }
    if (divisor_lo <= 0.0 && divisor_hi >= 0.0) {
        if (divisor_lo == 0.0 && divisor_hi == 0.0) {
            return NETRON_WP_REFUTED;
        }
        return NETRON_WP_UNKNOWN;
    }
    return NETRON_WP_PROVED;
}

int netron_wp_index_guard(double index_lo, double index_hi, long long length) {
    long double lo;
    long double hi;
    long double size;

    if (isnan(index_lo) || isnan(index_hi) || length < 0) {
        return NETRON_WP_UNKNOWN;
    }
    if (index_lo > index_hi) return NETRON_WP_UNKNOWN;
    if (length == 0) return NETRON_WP_REFUTED;
    lo = (long double)index_lo;
    hi = (long double)index_hi;
    size = (long double)length;
    if (hi < -size || lo >= size) return NETRON_WP_REFUTED;
    if (lo >= -size && hi < size) return NETRON_WP_PROVED;
    return NETRON_WP_UNKNOWN;
}

int netron_wp_none_guard(int definitely_none, int possibly_none) {
    if (definitely_none) return NETRON_WP_REFUTED;
    if (possibly_none) return NETRON_WP_UNKNOWN;
    return NETRON_WP_PROVED;
}

int netron_wp_commit_guard(
    int status,
    size_t proved,
    size_t refuted,
    size_t unknown,
    int v6_validated
) {
    if (status != NETRON_WP_PROVED) return 0;
    if (refuted > 0 || proved == 0) return 0;
    if (unknown > 0 && !v6_validated) return 0;
    return 1;
}

static void update_u64(netron_sha256_ctx *ctx, uint64_t value) {
    uint8_t bytes[8];
    int index;
    for (index = 7; index >= 0; --index) {
        bytes[index] = (uint8_t)(value & 0xffu);
        value >>= 8;
    }
    netron_sha256_update(ctx, bytes, sizeof(bytes));
}

static void update_field(netron_sha256_ctx *ctx, const char *text) {
    size_t length = text ? strlen(text) : 0u;
    update_u64(ctx, (uint64_t)length);
    if (length > 0u) {
        netron_sha256_update(ctx, (const uint8_t *)text, length);
    }
}

void netron_wp_obligation_digest(
    const char *kind,
    const char *subject,
    const char *detail,
    int status,
    char out[65]
) {
    netron_sha256_ctx ctx;
    uint8_t status_byte;
    uint8_t digest[NETRON_SHA256_DIGEST_SIZE];
    static const char hex[] = "0123456789abcdef";
    size_t index;

    if (!out) return;
    netron_sha256_init(&ctx);
    update_field(&ctx, kind);
    update_field(&ctx, subject);
    update_field(&ctx, detail);
    status_byte = (uint8_t)(status & 0xff);
    netron_sha256_update(&ctx, &status_byte, 1u);
    netron_sha256_final(&ctx, digest);
    for (index = 0; index < NETRON_SHA256_DIGEST_SIZE; ++index) {
        out[index * 2u] = hex[(digest[index] >> 4) & 0x0fu];
        out[index * 2u + 1u] = hex[digest[index] & 0x0fu];
    }
    out[64] = '\0';
}
