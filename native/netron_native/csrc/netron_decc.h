#ifndef NETRON_DECC_H
#define NETRON_DECC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NETRON_DECC_FLAG_NEED_BIRTH 1u
#define NETRON_DECC_FLAG_NEED_SHIFT 2u
#define NETRON_DECC_FLAG_CRYSTALLIZED 4u

typedef struct netron_decc_config {
    float T_min;
    float T_warm;
    float T_max;
    float lambda_0;
    float gamma_0;
    float beta_prior;
    float c_floor;
    float c_max;
    float kappa_T;
    float tau;
    float alpha_cancel;
    float tau_floor;
    float rho_reopen;
    float eta_learn;
    float eta_cond;
    float lambda_elig;
    float theta_prune;
    float gamma_protect;
    float theta_cryst;
    float theta_shift;
    int couple_entanglement;
} netron_decc_config_t;

typedef struct netron_decc_exported_edge {
    uint32_t src;
    uint32_t dst;
    float logit;
    float conductance;
    float importance;
} netron_decc_exported_edge_t;

typedef struct netron_decc_rollout_stats {
    uint64_t steps;
    uint64_t successes;
    uint64_t cancellations;
    uint64_t crystallizations;
    uint64_t shift_requests;
    uint64_t birth_requests;
    double mean_entropy;
    double max_abs_mean_z;
    double elapsed_us;
} netron_decc_rollout_stats_t;

typedef struct netron_decc_graph {
    size_t n_nodes;
    size_t n_edges;
    size_t edge_cap;
    uint32_t *row_ptr;
    uint32_t *col_dst;
    float *logit;
    float *conductance;
    float *importance;
    float *eligibility;
    float *node_temp;
    float *node_entropy;
    int32_t *node_last_cancelled;
    uint32_t *node_flags;
    float *scratch;
    size_t scratch_cap;
    netron_decc_config_t cfg;
} netron_decc_graph_t;

void netron_decc_default_config(netron_decc_config_t *cfg);

/* Status codes: 0 success, 1 invalid args/overflow, 2 allocation failure. */
int netron_decc_init(
    netron_decc_graph_t *g,
    size_t n_nodes,
    size_t n_edges,
    const uint32_t *row_ptr,
    const uint32_t *col_dst,
    const float *logit,
    const float *conductance,
    const float *importance,
    const float *eligibility,
    const float *node_temp,
    const netron_decc_config_t *cfg
);

void netron_decc_free(netron_decc_graph_t *g);
size_t netron_decc_memory_bytes(const netron_decc_graph_t *g);
int netron_decc_recenter_node(netron_decc_graph_t *g, uint32_t node);

int netron_decc_node_probs(
    netron_decc_graph_t *g,
    uint32_t node,
    float trunc_err,
    float *out_probs,
    float *out_h_norm
);

int netron_decc_step(
    netron_decc_graph_t *g,
    uint32_t node,
    uint32_t local_edge_idx,
    float reward,
    float surprise,
    float trunc_err,
    uint32_t *out_next_local,
    float *out_h_norm,
    uint32_t *out_flags
);

int netron_decc_step_batch(
    netron_decc_graph_t *g,
    size_t batch_len,
    const uint32_t *nodes,
    const uint32_t *edge_offsets,
    const float *rewards,
    const float *surprises,
    const float *trunc_errs,
    uint32_t *out_next_local,
    float *out_h_norm,
    uint32_t *out_flags
);

int netron_decc_rollout_episodes(
    netron_decc_graph_t *g,
    size_t n_episodes,
    const uint32_t *nodes,
    const uint32_t *target_local_edges,
    const float *trunc_errs,
    uint64_t seed,
    netron_decc_rollout_stats_t *out_stats
);

int netron_decc_consolidate_prune_export(
    netron_decc_graph_t *g,
    netron_decc_exported_edge_t *out_exported,
    size_t max_export,
    size_t *out_exported_count
);

int netron_decc_upsert_edges(
    netron_decc_graph_t *g,
    size_t count,
    const netron_decc_exported_edge_t *edges
);

#ifdef __cplusplus
}
#endif

#endif /* NETRON_DECC_H */
