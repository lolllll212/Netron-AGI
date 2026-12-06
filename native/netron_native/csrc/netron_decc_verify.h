#ifndef NETRON_DECC_VERIFY_H
#define NETRON_DECC_VERIFY_H

#include "netron_decc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NETRON_DECC_VERIFY_OK 0u
#define NETRON_DECC_VERIFY_NULL_GRAPH 1u
#define NETRON_DECC_VERIFY_NULL_ARRAY 2u
#define NETRON_DECC_VERIFY_SIZE 3u
#define NETRON_DECC_VERIFY_ROW_PTR 4u
#define NETRON_DECC_VERIFY_COL_DST 5u
#define NETRON_DECC_VERIFY_NOT_FINITE 6u
#define NETRON_DECC_VERIFY_CONDUCTANCE 7u
#define NETRON_DECC_VERIFY_TEMPERATURE 8u
#define NETRON_DECC_VERIFY_ELIGIBILITY 9u
#define NETRON_DECC_VERIFY_IMPORTANCE 10u
#define NETRON_DECC_VERIFY_ENTROPY 11u
#define NETRON_DECC_VERIFY_LAST_CANCELLED 12u
#define NETRON_DECC_VERIFY_FLAGS 13u
#define NETRON_DECC_VERIFY_CONFIG 14u
#define NETRON_DECC_VERIFY_NODE_RANGE 15u
#define NETRON_DECC_VERIFY_ALLOC 16u
#define NETRON_DECC_VERIFY_KERNEL 17u
#define NETRON_DECC_VERIFY_SIMPLEX 18u

/* Bit flags for netron_decc_verify_graph(). */
#define NETRON_DECC_VERIFY_STRICT 1u

typedef struct netron_decc_verify_report {
    uint32_t checks;
    uint32_t failures;
    uint32_t first_failure;
    uint32_t first_node;
    uint32_t first_edge;
    double worst_error;
} netron_decc_verify_report_t;

void netron_decc_verify_report_init(netron_decc_verify_report_t *report);

/*
 * Read-only structural/numerical invariant audit.  ``flags`` is a bitmask;
 * zero runs the default checks and NETRON_DECC_VERIFY_STRICT additionally
 * checks the scratch-capacity invariant.  Returns the number of failures.
 */
uint32_t netron_decc_verify_graph(
    const netron_decc_graph_t *graph,
    uint32_t flags,
    netron_decc_verify_report_t *report
);

/*
 * Read-only probability-simplex audit for one node.  The production kernel is
 * run on a deep copy so the caller's graph (including scratch) is untouched.
 * Returns the number of failures.
 */
uint32_t netron_decc_verify_node_probs(
    const netron_decc_graph_t *graph,
    uint32_t node,
    float trunc_err,
    netron_decc_verify_report_t *report
);

#ifdef __cplusplus
}
#endif

#endif /* NETRON_DECC_VERIFY_H */
