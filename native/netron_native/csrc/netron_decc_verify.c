#include "netron_decc_verify.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NETRON_DECC_KNOWN_FLAGS \
    (NETRON_DECC_FLAG_NEED_BIRTH | NETRON_DECC_FLAG_NEED_SHIFT | NETRON_DECC_FLAG_CRYSTALLIZED)

static void record_failure(
    netron_decc_verify_report_t *report,
    uint32_t code,
    uint32_t node,
    uint32_t edge,
    double error
) {
    if (!report) return;
    report->checks += 1u;
    report->failures += 1u;
    if (report->first_failure == NETRON_DECC_VERIFY_OK) {
        report->first_failure = code;
        report->first_node = node;
        report->first_edge = edge;
    }
    if (isfinite(error) && fabs(error) > report->worst_error) {
        report->worst_error = fabs(error);
    }
}

static void record_ok(netron_decc_verify_report_t *report) {
    if (report) report->checks += 1u;
}

static int config_is_finite(const netron_decc_config_t *cfg) {
    return cfg && isfinite(cfg->T_min) && isfinite(cfg->T_warm) && isfinite(cfg->T_max) &&
           isfinite(cfg->lambda_0) && isfinite(cfg->gamma_0) && isfinite(cfg->beta_prior) &&
           isfinite(cfg->c_floor) && isfinite(cfg->c_max) && isfinite(cfg->kappa_T) &&
           isfinite(cfg->tau) && isfinite(cfg->alpha_cancel) && isfinite(cfg->tau_floor) &&
           isfinite(cfg->rho_reopen) && isfinite(cfg->eta_learn) && isfinite(cfg->eta_cond) &&
           isfinite(cfg->lambda_elig) && isfinite(cfg->theta_prune) && isfinite(cfg->gamma_protect) &&
           isfinite(cfg->theta_cryst) && isfinite(cfg->theta_shift);
}

static int config_is_ordered(const netron_decc_config_t *cfg) {
    return cfg && cfg->T_min > 0.0f && cfg->T_max >= cfg->T_min && cfg->T_warm >= cfg->T_min &&
           cfg->T_warm <= cfg->T_max && cfg->c_floor >= 0.0f && cfg->c_max >= cfg->c_floor &&
           cfg->tau >= 0.0f && cfg->tau_floor >= 0.0f && cfg->beta_prior >= 0.0f;
}

void netron_decc_verify_report_init(netron_decc_verify_report_t *report) {
    if (!report) return;
    memset(report, 0, sizeof(*report));
    report->first_failure = NETRON_DECC_VERIFY_OK;
}

uint32_t netron_decc_verify_graph(
    const netron_decc_graph_t *graph,
    uint32_t flags,
    netron_decc_verify_report_t *report
) {
    size_t node;
    size_t edge;
    size_t max_degree = 0;

    if (!report) return 1u;
    netron_decc_verify_report_init(report);
    if (!graph) {
        record_failure(report, NETRON_DECC_VERIFY_NULL_GRAPH, 0u, 0u, 0.0);
        return report->failures;
    }
    if (!config_is_finite(&graph->cfg)) {
        record_failure(report, NETRON_DECC_VERIFY_CONFIG, 0u, 0u, 0.0);
    } else if (!config_is_ordered(&graph->cfg)) {
        record_failure(report, NETRON_DECC_VERIFY_CONFIG, 0u, 0u, 0.0);
    } else {
        record_ok(report);
    }

    if (!graph->row_ptr || (graph->n_nodes > 0u && !graph->node_temp) ||
        (graph->n_nodes > 0u && !graph->node_entropy) ||
        (graph->n_nodes > 0u && !graph->node_last_cancelled) ||
        (graph->n_nodes > 0u && !graph->node_flags) ||
        (graph->n_edges > 0u &&
         (!graph->col_dst || !graph->logit || !graph->conductance || !graph->importance ||
          !graph->eligibility))) {
        record_failure(report, NETRON_DECC_VERIFY_NULL_ARRAY, 0u, 0u, 0.0);
        return report->failures;
    }
    if (graph->edge_cap < graph->n_edges) {
        record_failure(report, NETRON_DECC_VERIFY_SIZE, 0u, 0u, 0.0);
    } else {
        record_ok(report);
    }
    if (graph->row_ptr[0] != 0u || (size_t)graph->row_ptr[graph->n_nodes] != graph->n_edges) {
        record_failure(report, NETRON_DECC_VERIFY_ROW_PTR, 0u, 0u, 0.0);
    } else {
        record_ok(report);
    }
    for (node = 0; node < graph->n_nodes; ++node) {
        size_t degree;
        if (graph->row_ptr[node + 1u] < graph->row_ptr[node]) {
            record_failure(report, NETRON_DECC_VERIFY_ROW_PTR, (uint32_t)node, 0u, 0.0);
            continue;
        }
        degree = (size_t)(graph->row_ptr[node + 1u] - graph->row_ptr[node]);
        if (degree > max_degree) max_degree = degree;
        record_ok(report);
    }

    if ((flags & NETRON_DECC_VERIFY_STRICT) && graph->scratch_cap < max_degree * 2u) {
        record_failure(report, NETRON_DECC_VERIFY_SIZE, 0u, 0u, 0.0);
    }

    for (edge = 0; edge < graph->n_edges; ++edge) {
        double conductance = (double)graph->conductance[edge];
        double importance = (double)graph->importance[edge];
        double eligibility = (double)graph->eligibility[edge];
        if (graph->col_dst[edge] >= graph->n_nodes) {
            record_failure(report, NETRON_DECC_VERIFY_COL_DST, 0u, (uint32_t)edge, 0.0);
        } else {
            record_ok(report);
        }
        if (!isfinite(graph->logit[edge]) || !isfinite(graph->conductance[edge]) ||
            !isfinite(graph->importance[edge]) || !isfinite(graph->eligibility[edge])) {
            record_failure(report, NETRON_DECC_VERIFY_NOT_FINITE, 0u, (uint32_t)edge, 0.0);
            continue;
        }
        record_ok(report);
        if (conductance < (double)graph->cfg.c_floor ||
            conductance > (double)graph->cfg.c_max) {
            double error = conductance < (double)graph->cfg.c_floor
                               ? (double)graph->cfg.c_floor - conductance
                               : conductance - (double)graph->cfg.c_max;
            record_failure(report, NETRON_DECC_VERIFY_CONDUCTANCE, 0u, (uint32_t)edge, error);
        } else {
            record_ok(report);
        }
        if (eligibility < 0.0 || eligibility > 10.0) {
            record_failure(report, NETRON_DECC_VERIFY_ELIGIBILITY, 0u, (uint32_t)edge, eligibility);
        } else {
            record_ok(report);
        }
        if (importance < 0.0 || importance > 1e6) {
            record_failure(report, NETRON_DECC_VERIFY_IMPORTANCE, 0u, (uint32_t)edge, importance);
        } else {
            record_ok(report);
        }
    }

    for (node = 0; node < graph->n_nodes; ++node) {
        double temperature = (double)graph->node_temp[node];
        double entropy = (double)graph->node_entropy[node];
        if (!isfinite(graph->node_temp[node]) || !isfinite(graph->node_entropy[node])) {
            record_failure(report, NETRON_DECC_VERIFY_NOT_FINITE, (uint32_t)node, 0u, 0.0);
            continue;
        }
        record_ok(report);
        if (temperature < (double)graph->cfg.T_min ||
            temperature > (double)graph->cfg.T_max) {
            double error = temperature < (double)graph->cfg.T_min
                               ? (double)graph->cfg.T_min - temperature
                               : temperature - (double)graph->cfg.T_max;
            record_failure(report, NETRON_DECC_VERIFY_TEMPERATURE, (uint32_t)node, 0u, error);
        } else {
            record_ok(report);
        }
        if (entropy < -1e-6 || entropy > 1.0 + 1e-4) {
            double error = entropy < 0.0 ? -entropy : entropy - 1.0;
            record_failure(report, NETRON_DECC_VERIFY_ENTROPY, (uint32_t)node, 0u, error);
        } else {
            record_ok(report);
        }
        if (graph->node_last_cancelled[node] < -1) {
            record_failure(
                report,
                NETRON_DECC_VERIFY_LAST_CANCELLED,
                (uint32_t)node,
                0u,
                (double)graph->node_last_cancelled[node]
            );
        } else {
            record_ok(report);
        }
        if ((graph->node_flags[node] & ~(uint32_t)NETRON_DECC_KNOWN_FLAGS) != 0u) {
            record_failure(
                report,
                NETRON_DECC_VERIFY_FLAGS,
                (uint32_t)node,
                0u,
                (double)graph->node_flags[node]
            );
        } else {
            record_ok(report);
        }
    }
    return report->failures;
}

static netron_decc_graph_t *clone_graph(const netron_decc_graph_t *graph) {
    netron_decc_graph_t *copy;
    uint32_t *row_ptr = NULL;
    uint32_t *col_dst = NULL;
    float *logit = NULL;
    float *conductance = NULL;
    float *importance = NULL;
    float *eligibility = NULL;
    float *node_temp = NULL;
    size_t nodes = graph->n_nodes;
    size_t edges = graph->n_edges;
    int status;

    copy = (netron_decc_graph_t *)calloc(1u, sizeof(*copy));
    if (!copy) return NULL;
    row_ptr = (uint32_t *)calloc(nodes + 1u, sizeof(uint32_t));
    if (!row_ptr) {
        free(copy);
        return NULL;
    }
    memcpy(row_ptr, graph->row_ptr, (nodes + 1u) * sizeof(uint32_t));
    if (edges > 0u) {
        col_dst = (uint32_t *)calloc(edges, sizeof(uint32_t));
        logit = (float *)calloc(edges, sizeof(float));
        conductance = (float *)calloc(edges, sizeof(float));
        importance = (float *)calloc(edges, sizeof(float));
        eligibility = (float *)calloc(edges, sizeof(float));
        if (!col_dst || !logit || !conductance || !importance || !eligibility) {
            goto cleanup;
        }
        memcpy(col_dst, graph->col_dst, edges * sizeof(uint32_t));
        memcpy(logit, graph->logit, edges * sizeof(float));
        memcpy(conductance, graph->conductance, edges * sizeof(float));
        memcpy(importance, graph->importance, edges * sizeof(float));
        memcpy(eligibility, graph->eligibility, edges * sizeof(float));
    }
    if (nodes > 0u) {
        node_temp = (float *)calloc(nodes, sizeof(float));
        if (!node_temp) goto cleanup;
        memcpy(node_temp, graph->node_temp, nodes * sizeof(float));
    }
    status = netron_decc_init(
        copy,
        nodes,
        edges,
        row_ptr,
        col_dst,
        logit,
        conductance,
        importance,
        eligibility,
        node_temp,
        &graph->cfg
    );
    if (status != 0) goto cleanup;
    free(row_ptr);
    free(col_dst);
    free(logit);
    free(conductance);
    free(importance);
    free(eligibility);
    free(node_temp);
    return copy;

cleanup:
    netron_decc_free(copy);
    free(copy);
    free(row_ptr);
    free(col_dst);
    free(logit);
    free(conductance);
    free(importance);
    free(eligibility);
    free(node_temp);
    return NULL;
}

uint32_t netron_decc_verify_node_probs(
    const netron_decc_graph_t *graph,
    uint32_t node,
    float trunc_err,
    netron_decc_verify_report_t *report
) {
    netron_decc_graph_t *copy;
    float *probs = NULL;
    float entropy = 0.0f;
    size_t degree;
    size_t index;
    double sum = 0.0;
    int status;

    if (!report) return 1u;
    netron_decc_verify_report_init(report);
    if (!graph) {
        record_failure(report, NETRON_DECC_VERIFY_NULL_GRAPH, node, 0u, 0.0);
        return report->failures;
    }
    if (node >= graph->n_nodes || !graph->row_ptr) {
        record_failure(report, NETRON_DECC_VERIFY_NODE_RANGE, node, 0u, 0.0);
        return report->failures;
    }
    degree = (size_t)(graph->row_ptr[node + 1u] - graph->row_ptr[node]);
    if (degree == 0u) {
        record_ok(report);
        return report->failures;
    }
    probs = (float *)calloc(degree, sizeof(float));
    if (!probs) {
        record_failure(report, NETRON_DECC_VERIFY_ALLOC, node, 0u, 0.0);
        return report->failures;
    }
    copy = clone_graph(graph);
    if (!copy) {
        free(probs);
        record_failure(report, NETRON_DECC_VERIFY_ALLOC, node, 0u, 0.0);
        return report->failures;
    }
    status = netron_decc_node_probs(copy, node, trunc_err, probs, &entropy);
    netron_decc_free(copy);
    free(copy);
    if (status != 0) {
        free(probs);
        record_failure(report, NETRON_DECC_VERIFY_KERNEL, node, 0u, (double)status);
        return report->failures;
    }
    record_ok(report);
    for (index = 0; index < degree; ++index) {
        if (!isfinite(probs[index]) || probs[index] < -1e-6f || probs[index] > 1.0f + 1e-4f) {
            record_failure(
                report,
                NETRON_DECC_VERIFY_SIMPLEX,
                node,
                (uint32_t)(graph->row_ptr[node] + (uint32_t)index),
                (double)probs[index]
            );
        } else {
            record_ok(report);
            sum += (double)probs[index];
        }
    }
    if (fabs(sum - 1.0) > 1e-4) {
        record_failure(report, NETRON_DECC_VERIFY_SIMPLEX, node, 0u, sum - 1.0);
    } else {
        record_ok(report);
    }
    if (!isfinite(entropy) || entropy < -1e-6f || entropy > 1.0f + 1e-4f) {
        double error = entropy < 0.0f ? -(double)entropy : (double)entropy - 1.0;
        record_failure(report, NETRON_DECC_VERIFY_ENTROPY, node, 0u, error);
    } else {
        record_ok(report);
    }
    free(probs);
    return report->failures;
}
