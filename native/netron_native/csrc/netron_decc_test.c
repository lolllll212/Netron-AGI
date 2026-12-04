#include "netron_decc.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void test_degree_zero_and_one_safety(void) {
    uint32_t row_ptr[] = {0, 0, 1};
    uint32_t col_dst[] = {1};
    float logit[] = {2.5f};
    float cond[] = {0.5f};
    netron_decc_graph_t g;
    uint32_t next_e = 99u, flags = 0u;
    float h = -1.0f;

    assert(netron_decc_init(&g, 2, 1, row_ptr, col_dst, logit, cond, NULL, NULL, NULL, NULL) == 0);
    /* Node 0 has degree 0 -> NEED_BIRTH */
    assert(netron_decc_step(&g, 0, 0, 0.0f, 1.0f, 0.0f, &next_e, &h, &flags) == 0);
    assert((flags & NETRON_DECC_FLAG_NEED_BIRTH) != 0u);
    /* Node 1 has degree 1 -> no div-by-zero, requests birth/shift, z recentered to 0 */
    assert(netron_decc_step(&g, 1, 0, 0.0f, 1.0f, 0.0f, &next_e, &h, &flags) == 0);
    assert((flags & NETRON_DECC_FLAG_NEED_BIRTH) != 0u);
    assert((flags & NETRON_DECC_FLAG_NEED_SHIFT) != 0u);
    assert(fabsf(g.logit[0]) < 1e-6f);
    assert(isfinite(h) && h == 0.0f);
    netron_decc_free(&g);
}

static void test_zero_drift_over_1000_updates(void) {
    uint32_t row_ptr[] = {0, 16};
    uint32_t col_dst[16];
    float logit[16], cond[16];
    netron_decc_graph_t g;
    uint32_t k, step;
    double mean_z = 0.0;

    for (k = 0; k < 16; ++k) {
        col_dst[k] = k;
        logit[k] = (k == 0) ? 4.0f : 0.0f;
        cond[k] = 0.5f;
    }
    assert(netron_decc_init(&g, 1, 16, row_ptr, col_dst, logit, cond, NULL, NULL, NULL, NULL) == 0);
    for (step = 0; step < 1000; ++step) {
        uint32_t edge = step % 16;
        float reward = (edge == 1) ? 1.0f : 0.0f;
        float surprise = (edge == 1) ? 0.0f : 1.0f;
        assert(netron_decc_step(&g, 0, edge, reward, surprise, 0.0f, NULL, NULL, NULL) == 0);
    }
    for (k = 0; k < 16; ++k) {
        assert(isfinite(g.logit[k]));
        mean_z += (double)g.logit[k];
    }
    mean_z /= 16.0;
    assert(fabs(mean_z) < 1e-5);
    netron_decc_free(&g);
}

static void test_ewc_prune_export_and_memory_budget(void) {
    enum { N = 5000, D = 32, E = N * D };
    uint32_t *row_ptr = (uint32_t *)calloc(N + 1, sizeof(uint32_t));
    uint32_t *col_dst = (uint32_t *)calloc(E, sizeof(uint32_t));
    float *logit = (float *)calloc(E, sizeof(float));
    float *cond = (float *)calloc(E, sizeof(float));
    float *imp = (float *)calloc(E, sizeof(float));
    netron_decc_exported_edge_t exported[16];
    netron_decc_graph_t g;
    size_t i, j, exp_cnt = 0;

    assert(row_ptr && col_dst && logit && cond && imp);
    for (i = 0; i <= N; ++i) row_ptr[i] = (uint32_t)(i * D);
    for (i = 0; i < N; ++i) {
        for (j = 0; j < D; ++j) {
            size_t e = i * D + j;
            col_dst[e] = (uint32_t)j;
            cond[e] = (i == 0 && j == 0) ? 0.08f : (i == 0 && j == 1) ? 0.08f : 0.6f;
            imp[e] = (i == 0 && j == 0) ? 10.0f : 0.0f;
        }
    }
    assert(netron_decc_init(&g, N, E, row_ptr, col_dst, logit, cond, imp, NULL, NULL, NULL) == 0);
    assert(netron_decc_memory_bytes(&g) < 5u * 1024u * 1024u);
    assert(netron_decc_consolidate_prune_export(&g, exported, 16, &exp_cnt) == 0);
    /* Only edge (0, 1) with imp=0.0 is pruned; (0, 0) with imp=10.0 is protected! */
    assert(exp_cnt == 1u);
    assert(exported[0].src == 0u && exported[0].dst == 1u);
    assert(g.n_edges == (size_t)(E - 1));

    /* Upsert/resurrect the exported edge cleanly. */
    exported[0].conductance = 0.4f;
    assert(netron_decc_upsert_edges(&g, 1, exported) == 0);
    assert(g.n_edges == (size_t)E);

    netron_decc_free(&g);
    free(row_ptr);
    free(col_dst);
    free(logit);
    free(cond);
    free(imp);
}

int main(void) {
    test_degree_zero_and_one_safety();
    test_zero_drift_over_1000_updates();
    test_ewc_prune_export_and_memory_budget();
    printf("netron_decc_test: OK\n");
    return 0;
}
