#include "netron_decc.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static double clampd(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

void netron_decc_default_config(netron_decc_config_t *cfg) {
    if (!cfg) return;
    cfg->T_min = 0.15f;
    cfg->T_warm = 1.00f;
    cfg->T_max = 2.50f;
    cfg->lambda_0 = 0.05f;
    cfg->gamma_0 = 1.00f;
    cfg->beta_prior = 0.50f;
    cfg->c_floor = 1e-4f;
    cfg->c_max = 1.00f;
    cfg->kappa_T = 3.00f;
    cfg->tau = 0.15f;
    cfg->alpha_cancel = 0.80f;
    cfg->tau_floor = 1e-3f;
    cfg->rho_reopen = 0.50f;
    cfg->eta_learn = 0.35f;
    cfg->eta_cond = 0.05f;
    cfg->lambda_elig = 0.85f;
    cfg->theta_prune = 0.15f;
    cfg->gamma_protect = 0.85f;
    cfg->theta_cryst = 0.15f;
    cfg->theta_shift = 0.60f;
    cfg->couple_entanglement = 1;
}

static int ensure_scratch(netron_decc_graph_t *g, size_t need) {
    float *buf;
    if (need <= g->scratch_cap) return 0;
    if (need > SIZE_MAX / sizeof(float)) return 1;
    buf = (float *)realloc(g->scratch, need * sizeof(float));
    if (!buf) return 2;
    g->scratch = buf;
    g->scratch_cap = need;
    return 0;
}

static size_t max_degree_in_row_ptr(const uint32_t *row_ptr, size_t n_nodes) {
    size_t i, best = 0;
    for (i = 0; i < n_nodes; ++i) {
        size_t d = (size_t)(row_ptr[i + 1] - row_ptr[i]);
        if (d > best) best = d;
    }
    return best;
}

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
) {
    size_t i, max_deg, cap;
    if (!g || !row_ptr) return 1;
    if (n_nodes > SIZE_MAX - 1) return 1;
    if (row_ptr[0] != 0 || (size_t)row_ptr[n_nodes] != n_edges) return 1;
    for (i = 0; i < n_nodes; ++i) {
        if (row_ptr[i + 1] < row_ptr[i]) return 1;
    }
    if (n_edges > 0 && (!col_dst || !logit || !conductance)) return 1;
    for (i = 0; i < n_edges; ++i) {
        if (!isfinite(logit[i]) || !isfinite(conductance[i])) return 1;
        if (importance && !isfinite(importance[i])) return 1;
        if (eligibility && !isfinite(eligibility[i])) return 1;
    }
    if (node_temp) {
        for (i = 0; i < n_nodes; ++i) {
            if (!isfinite(node_temp[i])) return 1;
        }
    }

    memset(g, 0, sizeof(*g));
    if (cfg) {
        g->cfg = *cfg;
    } else {
        netron_decc_default_config(&g->cfg);
    }
    if (g->cfg.T_min <= 0.0f) g->cfg.T_min = 0.01f;
    if (g->cfg.T_warm <= g->cfg.T_min) g->cfg.T_warm = g->cfg.T_min + 0.1f;
    if (g->cfg.T_max < g->cfg.T_warm) g->cfg.T_max = g->cfg.T_warm;
    if (g->cfg.c_floor <= 0.0f) g->cfg.c_floor = 1e-4f;
    if (g->cfg.c_max <= g->cfg.c_floor) g->cfg.c_max = 1.0f;

    cap = n_edges > 0 ? n_edges : 1;
    max_deg = max_degree_in_row_ptr(row_ptr, n_nodes);
    if (max_deg < 4) max_deg = 4;

    g->n_nodes = n_nodes;
    g->n_edges = n_edges;
    g->edge_cap = cap;

    g->row_ptr = (uint32_t *)calloc(n_nodes + 1, sizeof(uint32_t));
    g->col_dst = (uint32_t *)calloc(cap, sizeof(uint32_t));
    g->logit = (float *)calloc(cap, sizeof(float));
    g->conductance = (float *)calloc(cap, sizeof(float));
    g->importance = (float *)calloc(cap, sizeof(float));
    g->eligibility = (float *)calloc(cap, sizeof(float));
    g->node_temp = (float *)calloc(n_nodes > 0 ? n_nodes : 1, sizeof(float));
    g->node_entropy = (float *)calloc(n_nodes > 0 ? n_nodes : 1, sizeof(float));
    g->node_last_cancelled = (int32_t *)calloc(n_nodes > 0 ? n_nodes : 1, sizeof(int32_t));
    g->node_flags = (uint32_t *)calloc(n_nodes > 0 ? n_nodes : 1, sizeof(uint32_t));
    g->scratch = (float *)calloc(max_deg * 2, sizeof(float));
    g->scratch_cap = max_deg * 2;

    if (!g->row_ptr || !g->col_dst || !g->logit || !g->conductance || !g->importance ||
        !g->eligibility || !g->node_temp || !g->node_entropy || !g->node_last_cancelled ||
        !g->node_flags || !g->scratch) {
        netron_decc_free(g);
        return 2;
    }

    memcpy(g->row_ptr, row_ptr, (n_nodes + 1) * sizeof(uint32_t));
    if (n_edges > 0) {
        memcpy(g->col_dst, col_dst, n_edges * sizeof(uint32_t));
        memcpy(g->logit, logit, n_edges * sizeof(float));
        for (i = 0; i < n_edges; ++i) {
            g->conductance[i] = clampf(conductance[i], g->cfg.c_floor, g->cfg.c_max);
        }
        if (importance) {
            for (i = 0; i < n_edges; ++i) {
                g->importance[i] = importance[i] > 0.0f ? importance[i] : 0.0f;
            }
        }
        if (eligibility) {
            memcpy(g->eligibility, eligibility, n_edges * sizeof(float));
        }
    }
    for (i = 0; i < n_nodes; ++i) {
        float t = node_temp ? node_temp[i] : 0.5f;
        g->node_temp[i] = clampf(t, g->cfg.T_min, g->cfg.T_max);
        g->node_last_cancelled[i] = -1;
        netron_decc_recenter_node(g, (uint32_t)i);
        netron_decc_node_probs(g, (uint32_t)i, 0.0f, NULL, NULL);
    }
    return 0;
}

void netron_decc_free(netron_decc_graph_t *g) {
    if (!g) return;
    free(g->row_ptr);
    free(g->col_dst);
    free(g->logit);
    free(g->conductance);
    free(g->importance);
    free(g->eligibility);
    free(g->node_temp);
    free(g->node_entropy);
    free(g->node_last_cancelled);
    free(g->node_flags);
    free(g->scratch);
    memset(g, 0, sizeof(*g));
}

size_t netron_decc_memory_bytes(const netron_decc_graph_t *g) {
    size_t nodes_mem, edges_mem;
    if (!g) return 0;
    nodes_mem = (g->n_nodes + 1) * sizeof(uint32_t) +
                g->n_nodes * (sizeof(float) * 2 + sizeof(int32_t) + sizeof(uint32_t));
    edges_mem = g->n_edges * (sizeof(uint32_t) + sizeof(float) * 4);
    return nodes_mem + edges_mem;
}

int netron_decc_recenter_node(netron_decc_graph_t *g, uint32_t node) {
    uint32_t start, end, k, deg;
    double sum = 0.0, mean;
    if (!g || (size_t)node >= g->n_nodes) return 1;
    start = g->row_ptr[node];
    end = g->row_ptr[node + 1];
    deg = end - start;
    if (deg == 0) return 0;
    if (deg == 1) {
        g->logit[start] = 0.0f;
        return 0;
    }
    for (k = start; k < end; ++k) {
        sum += (double)g->logit[k];
    }
    mean = sum / (double)deg;
    for (k = start; k < end; ++k) {
        g->logit[k] = (float)((double)g->logit[k] - mean);
    }
    return 0;
}

static float effective_temp(const netron_decc_graph_t *g, uint32_t node, float trunc_err) {
    float t = g->node_temp[node];
    if (g->cfg.couple_entanglement && trunc_err > g->cfg.tau) {
        t = t * (1.0f + g->cfg.kappa_T * (trunc_err - g->cfg.tau));
    }
    return clampf(t, g->cfg.T_min, g->cfg.T_max);
}

int netron_decc_node_probs(
    netron_decc_graph_t *g,
    uint32_t node,
    float trunc_err,
    float *out_probs,
    float *out_h_norm
) {
    uint32_t start, end, deg, k;
    int32_t last_c;
    double t_eff, lam_eff, gamma_eff, u_max, sum_w, sum_pi, h, h_norm;
    float *probs, *pi_buf;
    int status;

    if (!g || (size_t)node >= g->n_nodes) return 1;
    if (!isfinite(trunc_err)) trunc_err = 0.0f;
    start = g->row_ptr[node];
    end = g->row_ptr[node + 1];
    deg = end - start;

    if (deg == 0) {
        g->node_entropy[node] = 0.0f;
        g->node_flags[node] |= NETRON_DECC_FLAG_NEED_BIRTH;
        if (out_h_norm) *out_h_norm = 0.0f;
        return 0;
    }
    if (deg == 1) {
        if (out_probs) out_probs[0] = 1.0f;
        g->node_entropy[node] = 0.0f;
        if (g->conductance[start] >= g->cfg.theta_prune) {
            g->node_flags[node] |= NETRON_DECC_FLAG_CRYSTALLIZED;
        } else {
            g->node_flags[node] |= NETRON_DECC_FLAG_NEED_BIRTH;
        }
        if (out_h_norm) *out_h_norm = 0.0f;
        return 0;
    }

    status = ensure_scratch(g, (size_t)deg * 2);
    if (status != 0) return status;
    probs = g->scratch;
    pi_buf = g->scratch + deg;

    t_eff = (double)effective_temp(g, node, trunc_err);
    {
        double denom_t = (double)(g->cfg.T_warm - g->cfg.T_min);
        double ratio = denom_t > 1e-9 ? clampd((t_eff - (double)g->cfg.T_min) / denom_t, 0.0, 1.0) : 0.0;
        lam_eff = (double)g->cfg.lambda_0 * ratio;
        gamma_eff = (double)g->cfg.gamma_0 * (1.0 - ratio);
    }

    u_max = -DBL_MAX;
    for (k = 0; k < deg; ++k) {
        uint32_t e = start + k;
        double c = (double)clampf(g->conductance[e], g->cfg.c_floor, g->cfg.c_max);
        double u = (double)g->logit[e] / t_eff + gamma_eff * log(c);
        probs[k] = (float)u;
        if (u > u_max) u_max = u;
    }

    sum_w = 0.0;
    for (k = 0; k < deg; ++k) {
        uint32_t e = start + k;
        double c = (double)clampf(g->conductance[e], g->cfg.c_floor, g->cfg.c_max);
        double u = (double)g->logit[e] / t_eff + gamma_eff * log(c);
        double w = exp(u - u_max);
        probs[k] = (float)w;
        sum_w += w;
    }

    last_c = g->node_last_cancelled[node];
    sum_pi = 0.0;
    for (k = 0; k < deg; ++k) {
        uint32_t e = start + k;
        double rp;
        if ((int32_t)e == last_c) {
            rp = 0.0;
        } else {
            double c = (double)clampf(g->conductance[e], g->cfg.c_floor, g->cfg.c_max);
            rp = pow(c, (double)g->cfg.beta_prior);
        }
        pi_buf[k] = (float)rp;
        sum_pi += rp;
    }
    if (sum_pi <= 1e-30) {
        for (k = 0; k < deg; ++k) {
            pi_buf[k] = (float)(1.0 / (double)deg);
        }
        sum_pi = 1.0;
    }

    h = 0.0;
    for (k = 0; k < deg; ++k) {
        double q = sum_w > 1e-30 ? ((double)probs[k] / sum_w) : (1.0 / (double)deg);
        double pi = (double)pi_buf[k] / sum_pi;
        double p = (1.0 - lam_eff) * q + lam_eff * pi;
        double p_safe = p > 1e-15 ? p : 1e-15;
        probs[k] = (float)p;
        h -= p * log(p_safe);
    }

    h_norm = h / log((double)deg);
    if (h_norm < 0.0) h_norm = 0.0;
    if (h_norm > 1.0) h_norm = 1.0;
    g->node_entropy[node] = (float)h_norm;

    if (out_probs) {
        memcpy(out_probs, probs, (size_t)deg * sizeof(float));
    }
    if (out_h_norm) {
        *out_h_norm = (float)h_norm;
    }
    return 0;
}

static uint32_t argmax_prob(const float *probs, uint32_t deg) {
    uint32_t k, best = 0;
    float best_val = -1.0f;
    for (k = 0; k < deg; ++k) {
        if (probs[k] > best_val) {
            best_val = probs[k];
            best = k;
        }
    }
    return best;
}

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
) {
    uint32_t start, end, deg, k, chosen_e, flags = 0u;
    float h_norm = 0.0f;
    float *probs, *reopen_w;
    int status;
    float p_chosen;

    if (!g || (size_t)node >= g->n_nodes) return 1;
    start = g->row_ptr[node];
    end = g->row_ptr[node + 1];
    deg = end - start;
    if (deg == 0) {
        g->node_flags[node] = NETRON_DECC_FLAG_NEED_BIRTH;
        if (out_next_local) *out_next_local = 0u;
        if (out_h_norm) *out_h_norm = 0.0f;
        if (out_flags) *out_flags = NETRON_DECC_FLAG_NEED_BIRTH;
        return 0;
    }
    if (local_edge_idx >= deg) return 1;
    if (!isfinite(reward)) reward = 0.0f;
    if (!isfinite(surprise)) surprise = 0.0f;
    if (!isfinite(trunc_err)) trunc_err = 0.0f;

    status = ensure_scratch(g, (size_t)deg * 3);
    if (status != 0) return status;
    probs = g->scratch + (size_t)deg * 2; /* Keep g->scratch[0..2*deg) free for node_probs! */
    status = netron_decc_node_probs(g, node, trunc_err, probs, &h_norm);
    if (status != 0) return status;

    chosen_e = start + local_edge_idx;
    p_chosen = probs[local_edge_idx];

    /* Three-factor differential eligibility trace update. */
    for (k = 0; k < deg; ++k) {
        uint32_t e = start + k;
        float act = (k == local_edge_idx) ? 1.0f : 0.0f;
        float elig = g->cfg.lambda_elig * g->eligibility[e] + (1.0f - probs[k]) * act;
        g->eligibility[e] = clampf(elig, 0.0f, 10.0f);
    }

    if (surprise > 0.0f || reward <= 0.0f) {
        float delta = surprise > (1.0f - reward) ? surprise : (1.0f - reward);
        if (delta < 0.0f) delta = 0.0f;
        g->node_last_cancelled[node] = (int32_t)chosen_e;

        /* Decay conductance on the failed edge to break mirror-trap reopening. */
        {
            float c_old = g->conductance[chosen_e];
            float c_new = c_old * (1.0f - g->cfg.eta_cond * delta) - 0.5f * g->cfg.eta_cond * delta * p_chosen;
            g->conductance[chosen_e] = clampf(c_new, g->cfg.c_floor, g->cfg.c_max);
        }

        if (deg <= 1u) {
            /* Degree-1 safety: cannot reopen siblings; attenuate and request birth/shift. */
            g->logit[chosen_e] = 0.0f;
            g->node_temp[node] = g->cfg.T_warm;
            flags |= NETRON_DECC_FLAG_NEED_BIRTH | NETRON_DECC_FLAG_NEED_SHIFT;
        } else {
            double hit = (double)g->cfg.alpha_cancel * (double)delta * (double)p_chosen;
            double sum_w = 0.0;
            reopen_w = g->scratch; /* reuse scratch[0..deg) after node_probs finished */
            for (k = 0; k < deg; ++k) {
                uint32_t e = start + k;
                if (k == local_edge_idx) {
                    reopen_w[k] = 0.0f;
                    continue;
                }
                {
                    double c_tilde = (double)g->conductance[e];
                    double pm = (double)probs[k];
                    double w;
                    if (c_tilde < (double)g->cfg.theta_prune) {
                        c_tilde *= 0.1;
                    }
                    w = c_tilde * pow(pm + (double)g->cfg.tau_floor, (double)g->cfg.rho_reopen) * (1.0 - pm);
                    reopen_w[k] = (float)w;
                    sum_w += w;
                }
            }
            if (sum_w <= 1e-30) {
                double uni = 1.0 / (double)(deg - 1u);
                for (k = 0; k < deg; ++k) {
                    reopen_w[k] = (k == local_edge_idx) ? 0.0f : (float)uni;
                }
                sum_w = 1.0;
            }
            g->logit[chosen_e] = (float)((double)g->logit[chosen_e] - hit);
            for (k = 0; k < deg; ++k) {
                if (k != local_edge_idx) {
                    uint32_t e = start + k;
                    double w_norm = (double)reopen_w[k] / sum_w;
                    g->logit[e] = (float)((double)g->logit[e] + hit * w_norm);
                }
            }
            netron_decc_recenter_node(g, node);

            /* Thermal kick, amplified by entanglement truncation_error when coupled. */
            {
                float t_mult = 1.0f;
                float t_boost;
                if (g->cfg.couple_entanglement && trunc_err > g->cfg.tau) {
                    t_mult += g->cfg.kappa_T * (trunc_err - g->cfg.tau);
                }
                t_boost = 0.15f * delta * p_chosen * t_mult;
                g->node_temp[node] = clampf(g->node_temp[node] + t_boost, g->cfg.T_min, g->cfg.T_max);
            }
        }
    } else {
        /* Verified positive episode: reinforce edge, bound conductance, accumulate EWC Fisher. */
        float c_old = g->conductance[chosen_e];
        float gain = g->cfg.eta_learn * reward * (1.0f - p_chosen);
        float c_safe = c_old > g->cfg.c_floor ? c_old : g->cfg.c_floor;
        float fisher_step = (p_chosen / c_safe);
        fisher_step = fisher_step * fisher_step * reward * 0.01f;

        g->node_last_cancelled[node] = -1;
        g->logit[chosen_e] += gain;
        g->conductance[chosen_e] = clampf(
            c_old + g->cfg.eta_cond * reward * (1.0f - c_old / g->cfg.c_max),
            g->cfg.c_floor,
            g->cfg.c_max
        );
        g->importance[chosen_e] = clampf(g->importance[chosen_e] + fisher_step, 0.0f, 1e6f);

        netron_decc_recenter_node(g, node);
        g->node_temp[node] = clampf(g->node_temp[node] * 0.92f, g->cfg.T_min, g->cfg.T_max);
    }

    /* Re-evaluate post-update probs/entropy & flags cleanly. */
    status = netron_decc_node_probs(g, node, trunc_err, probs, &h_norm);
    if (status != 0) return status;

    if (g->cfg.couple_entanglement && trunc_err > g->cfg.tau && h_norm > g->cfg.theta_shift) {
        flags |= NETRON_DECC_FLAG_NEED_SHIFT;
    }
    if (h_norm < g->cfg.theta_cryst && (!g->cfg.couple_entanglement || trunc_err <= g->cfg.tau)) {
        flags |= NETRON_DECC_FLAG_CRYSTALLIZED;
    }
    if (deg <= 1u) {
        flags |= NETRON_DECC_FLAG_NEED_BIRTH;
    }
    g->node_flags[node] = flags;

    if (out_next_local) *out_next_local = argmax_prob(probs, deg);
    if (out_h_norm) *out_h_norm = h_norm;
    if (out_flags) *out_flags = flags;
    return 0;
}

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
) {
    size_t b;
    if (!g) return 1;
    if (batch_len == 0) return 0;
    if (!nodes || !edge_offsets || !rewards || !surprises || !trunc_errs) return 1;

    for (b = 0; b < batch_len; ++b) {
        int st = netron_decc_step(
            g,
            nodes[b],
            edge_offsets[b],
            rewards[b],
            surprises[b],
            trunc_errs[b],
            out_next_local ? &out_next_local[b] : NULL,
            out_h_norm ? &out_h_norm[b] : NULL,
            out_flags ? &out_flags[b] : NULL
        );
        if (st != 0) return st;
    }
    return 0;
}

static uint64_t xorshift64star(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static uint32_t sample_categorical(const float *probs, uint32_t deg, uint64_t *rng_state) {
    double u = (double)(xorshift64star(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    double acc = 0.0;
    uint32_t k;
    for (k = 0; k + 1 < deg; ++k) {
        acc += (double)probs[k];
        if (u <= acc) return k;
    }
    return deg - 1u;
}

int netron_decc_rollout_episodes(
    netron_decc_graph_t *g,
    size_t n_episodes,
    const uint32_t *nodes,
    const uint32_t *target_local_edges,
    const float *trunc_errs,
    uint64_t seed,
    netron_decc_rollout_stats_t *out_stats
) {
    size_t ep, i;
    uint64_t rng = seed ? seed : 17ULL;
    double sum_h = 0.0, max_mean_z = 0.0;

    if (!g || !out_stats) return 1;
    memset(out_stats, 0, sizeof(*out_stats));
    if (n_episodes == 0) return 0;
    if (!nodes || !target_local_edges || !trunc_errs) return 1;

    for (ep = 0; ep < n_episodes; ++ep) {
        uint32_t node = nodes[ep];
        uint32_t start, end, deg, choice, flags = 0u;
        float h_norm = 0.0f;
        float *probs;
        int st;
        float reward, surprise;

        if ((size_t)node >= g->n_nodes) return 1;
        start = g->row_ptr[node];
        end = g->row_ptr[node + 1];
        deg = end - start;
        if (deg == 0) {
            out_stats->birth_requests += 1u;
            continue;
        }
        st = ensure_scratch(g, (size_t)deg * 3);
        if (st != 0) return st;
        probs = g->scratch + (size_t)deg * 2;
        st = netron_decc_node_probs(g, node, trunc_errs[ep], probs, &h_norm);
        if (st != 0) return st;

        choice = sample_categorical(probs, deg, &rng);
        if (choice == target_local_edges[ep]) {
            reward = 1.0f;
            surprise = 0.0f;
            out_stats->successes += 1u;
        } else {
            reward = 0.0f;
            surprise = 1.0f;
            out_stats->cancellations += 1u;
        }
        st = netron_decc_step(g, node, choice, reward, surprise, trunc_errs[ep], NULL, &h_norm, &flags);
        if (st != 0) return st;

        out_stats->steps += 1u;
        sum_h += (double)h_norm;
        if (flags & NETRON_DECC_FLAG_CRYSTALLIZED) out_stats->crystallizations += 1u;
        if (flags & NETRON_DECC_FLAG_NEED_SHIFT) out_stats->shift_requests += 1u;
        if (flags & NETRON_DECC_FLAG_NEED_BIRTH) out_stats->birth_requests += 1u;
    }

    for (i = 0; i < g->n_nodes; ++i) {
        uint32_t s = g->row_ptr[i], e = g->row_ptr[i + 1], k;
        if (e > s) {
            double m = 0.0;
            for (k = s; k < e; ++k) m += (double)g->logit[k];
            m = fabs(m / (double)(e - s));
            if (m > max_mean_z) max_mean_z = m;
        }
    }
    out_stats->mean_entropy = out_stats->steps ? (sum_h / (double)out_stats->steps) : 0.0;
    out_stats->max_abs_mean_z = max_mean_z;
    return 0;
}

int netron_decc_consolidate_prune_export(
    netron_decc_graph_t *g,
    netron_decc_exported_edge_t *out_exported,
    size_t max_export,
    size_t *out_exported_count
) {
    size_t i, write_pos = 0, exp_count = 0;
    double max_imp = 0.0;

    if (!g || !out_exported_count) return 1;
    *out_exported_count = 0;
    for (i = 0; i < g->n_edges; ++i) {
        if ((double)g->importance[i] > max_imp) max_imp = (double)g->importance[i];
    }
    if (max_imp < 1e-8) max_imp = 1e-8;

    for (i = 0; i < g->n_nodes; ++i) {
        uint32_t old_start = g->row_ptr[i];
        uint32_t old_end = g->row_ptr[i + 1];
        uint32_t k;
        g->row_ptr[i] = (uint32_t)write_pos;
        for (k = old_start; k < old_end; ++k) {
            double imp_norm = (double)g->importance[k] / max_imp;
            double theta_eff = (double)g->cfg.theta_prune * (1.0 - (double)g->cfg.gamma_protect * imp_norm);
            if ((double)g->conductance[k] < theta_eff) {
                if (out_exported && exp_count < max_export) {
                    out_exported[exp_count].src = (uint32_t)i;
                    out_exported[exp_count].dst = g->col_dst[k];
                    out_exported[exp_count].logit = g->logit[k];
                    out_exported[exp_count].conductance = g->conductance[k];
                    out_exported[exp_count].importance = g->importance[k];
                }
                exp_count += 1u;
                continue;
            }
            if (write_pos != k) {
                g->col_dst[write_pos] = g->col_dst[k];
                g->logit[write_pos] = g->logit[k];
                g->conductance[write_pos] = g->conductance[k];
                g->importance[write_pos] = g->importance[k];
                g->eligibility[write_pos] = g->eligibility[k];
            }
            write_pos += 1u;
        }
        g->node_last_cancelled[i] = -1;
    }
    g->row_ptr[g->n_nodes] = (uint32_t)write_pos;
    g->n_edges = write_pos;
    for (i = 0; i < g->n_nodes; ++i) {
        netron_decc_recenter_node(g, (uint32_t)i);
        netron_decc_node_probs(g, (uint32_t)i, 0.0f, NULL, NULL);
    }
    *out_exported_count = exp_count;
    return 0;
}

int netron_decc_upsert_edges(
    netron_decc_graph_t *g,
    size_t count,
    const netron_decc_exported_edge_t *edges
) {
    size_t idx, i, new_total, write_pos, max_deg = 4;
    uint32_t *new_row = NULL, *new_dst = NULL;
    float *new_z = NULL, *new_c = NULL, *new_imp = NULL, *new_elig = NULL;
    uint32_t *counts = NULL;
    int *updated = NULL;

    if (!g) return 1;
    if (count == 0) return 0;
    if (!edges) return 1;

    for (idx = 0; idx < count; ++idx) {
        if ((size_t)edges[idx].src >= g->n_nodes) return 1;
        if (!isfinite(edges[idx].logit) || !isfinite(edges[idx].conductance) || !isfinite(edges[idx].importance)) {
            return 1;
        }
    }

    counts = (uint32_t *)calloc(g->n_nodes, sizeof(uint32_t));
    updated = (int *)calloc(count, sizeof(int));
    if (!counts || !updated) {
        free(counts);
        free(updated);
        return 2;
    }

    /* Update existing edges in-place and count genuinely new insertions. */
    for (i = 0; i < g->n_nodes; ++i) {
        counts[i] = g->row_ptr[i + 1] - g->row_ptr[i];
    }
    new_total = g->n_edges;
    for (idx = 0; idx < count; ++idx) {
        uint32_t s = edges[idx].src;
        uint32_t d = edges[idx].dst;
        uint32_t start = g->row_ptr[s], end = g->row_ptr[s + 1], k;
        int found = 0;
        for (k = start; k < end; ++k) {
            if (g->col_dst[k] == d) {
                g->logit[k] = edges[idx].logit;
                g->conductance[k] = clampf(edges[idx].conductance, g->cfg.c_floor, g->cfg.c_max);
                if (edges[idx].importance > g->importance[k]) {
                    g->importance[k] = edges[idx].importance;
                }
                updated[idx] = 1;
                found = 1;
                break;
            }
        }
        if (!found) {
            /* Also check earlier newly queued additions with the same (src, dst). */
            size_t prev;
            for (prev = 0; prev < idx; ++prev) {
                if (!updated[prev] && edges[prev].src == s && edges[prev].dst == d) {
                    updated[idx] = 1;
                    found = 1;
                    break;
                }
            }
            if (!found) {
                counts[s] += 1u;
                new_total += 1u;
            }
        }
    }

    if (new_total == g->n_edges) {
        for (i = 0; i < g->n_nodes; ++i) {
            g->node_last_cancelled[i] = -1;
            netron_decc_recenter_node(g, (uint32_t)i);
            netron_decc_node_probs(g, (uint32_t)i, 0.0f, NULL, NULL);
        }
        free(counts);
        free(updated);
        return 0;
    }

    {
        size_t cap = new_total > 0 ? new_total : 1;
        new_row = (uint32_t *)calloc(g->n_nodes + 1, sizeof(uint32_t));
        new_dst = (uint32_t *)calloc(cap, sizeof(uint32_t));
        new_z = (float *)calloc(cap, sizeof(float));
        new_c = (float *)calloc(cap, sizeof(float));
        new_imp = (float *)calloc(cap, sizeof(float));
        new_elig = (float *)calloc(cap, sizeof(float));
        if (!new_row || !new_dst || !new_z || !new_c || !new_imp || !new_elig) {
            free(counts);
            free(updated);
            free(new_row);
            free(new_dst);
            free(new_z);
            free(new_c);
            free(new_imp);
            free(new_elig);
            return 2;
        }

        write_pos = 0;
        for (i = 0; i < g->n_nodes; ++i) {
            uint32_t old_s = g->row_ptr[i], old_e = g->row_ptr[i + 1], k;
            new_row[i] = (uint32_t)write_pos;
            for (k = old_s; k < old_e; ++k) {
                new_dst[write_pos] = g->col_dst[k];
                new_z[write_pos] = g->logit[k];
                new_c[write_pos] = g->conductance[k];
                new_imp[write_pos] = g->importance[k];
                new_elig[write_pos] = g->eligibility[k];
                write_pos += 1u;
            }
            for (idx = 0; idx < count; ++idx) {
                if (!updated[idx] && edges[idx].src == (uint32_t)i) {
                    new_dst[write_pos] = edges[idx].dst;
                    new_z[write_pos] = edges[idx].logit;
                    new_c[write_pos] = clampf(edges[idx].conductance, g->cfg.c_floor, g->cfg.c_max);
                    new_imp[write_pos] = edges[idx].importance > 0.0f ? edges[idx].importance : 0.0f;
                    new_elig[write_pos] = 0.0f;
                    write_pos += 1u;
                }
            }
            if ((size_t)counts[i] > max_deg) max_deg = counts[i];
        }
        new_row[g->n_nodes] = (uint32_t)write_pos;

        free(g->row_ptr);
        free(g->col_dst);
        free(g->logit);
        free(g->conductance);
        free(g->importance);
        free(g->eligibility);
        g->row_ptr = new_row;
        g->col_dst = new_dst;
        g->logit = new_z;
        g->conductance = new_c;
        g->importance = new_imp;
        g->eligibility = new_elig;
        g->n_edges = write_pos;
        g->edge_cap = cap;
        ensure_scratch(g, max_deg * 3);
    }

    for (i = 0; i < g->n_nodes; ++i) {
        g->node_last_cancelled[i] = -1;
        netron_decc_recenter_node(g, (uint32_t)i);
        netron_decc_node_probs(g, (uint32_t)i, 0.0f, NULL, NULL);
    }
    free(counts);
    free(updated);
    return 0;
}
