#ifndef NETRON_WP_H
#define NETRON_WP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Tri-state verification results.  The numeric values are intentionally not
 * Python's enum values: callers map them explicitly, which keeps the kernel
 * usable from C tests and other host languages.
 */
#define NETRON_WP_UNKNOWN 0
#define NETRON_WP_PROVED 1
#define NETRON_WP_REFUTED 2

typedef struct netron_wp_interval {
    double lo;
    double hi;
    int bottom; /* 1 = empty/unreachable interval */
} netron_wp_interval_t;

/*
 * Outward-rounded float interval arithmetic.  These kernels are the native
 * counterpart of ``early_agi.verify.abstract_wp.Interval``.  All operations
 * write a result even when they return non-zero; on a domain error the result
 * is the conservative top interval.  Return 0 on success, 1 on invalid input
 * or an unsupported operation.
 */
int netron_wp_interval_add(
    const netron_wp_interval_t *left,
    const netron_wp_interval_t *right,
    netron_wp_interval_t *out
);
int netron_wp_interval_sub(
    const netron_wp_interval_t *left,
    const netron_wp_interval_t *right,
    netron_wp_interval_t *out
);
int netron_wp_interval_mul(
    const netron_wp_interval_t *left,
    const netron_wp_interval_t *right,
    netron_wp_interval_t *out
);
int netron_wp_interval_div(
    const netron_wp_interval_t *left,
    const netron_wp_interval_t *right,
    netron_wp_interval_t *out
);

/*
 * Flat entry point used by the PyO3 bridge:
 *   op in {"add", "sub", "mul", "div"}.
 * Returns 0 on success, 1 on an unknown op/null output.  ``out_bottom`` is
 * always written (1 for an empty/unreachable interval).
 */
int netron_wp_interval_arith(
    const char *op,
    double left_lo,
    double left_hi,
    double right_lo,
    double right_hi,
    double *out_lo,
    double *out_hi,
    int *out_bottom
);

/*
 * Guard kernels.  Each returns NETRON_WP_PROVED, NETRON_WP_REFUTED, or
 * NETRON_WP_UNKNOWN.  NaN and malformed intervals are always UNKNOWN so a
 * hostile input can never manufacture a proof.
 */
int netron_wp_div_guard(double divisor_lo, double divisor_hi);
int netron_wp_index_guard(double index_lo, double index_hi, long long length);
int netron_wp_none_guard(int definitely_none, int possibly_none);

/*
 * Certificate commit gate.  Mirrors ``can_commit``:
 *   status must be PROVED (1), at least one obligation, no refutations,
 *   and every UNKNOWN obligation is covered by a passing V6 witness.
 * Returns 1 when the certificate may commit, 0 otherwise.
 */
int netron_wp_commit_guard(
    int status,
    size_t proved,
    size_t refuted,
    size_t unknown,
    int v6_validated
);

/*
 * Length-prefixed SHA-256 commitment over one obligation.  ``out`` must hold
 * 64 hex characters plus NUL.  Null strings are treated as empty.
 */
void netron_wp_obligation_digest(
    const char *kind,
    const char *subject,
    const char *detail,
    int status,
    char out[65]
);

#ifdef __cplusplus
}
#endif

#endif /* NETRON_WP_H */
