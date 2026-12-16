#include "netron_decc.h"
#include "netron_decc_verify.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

static void init_sample(netron_decc_graph_t *graph) {
    uint32_t row_ptr[] = {0, 3, 4};
    uint32_t col_dst[] = {1, 0, 1, 0};
    float logit[] = {0.6f, -0.2f, 0.5f, 1.2f};
    float conductance[] = {0.7f, 0.25f, 0.5f, 0.6f};
    assert(netron_decc_init(graph, 2, 4, row_ptr, col_dst, logit, conductance, NULL, NULL, NULL, NULL) == 0);
}

static void test_valid_graph_and_probs(void) {
    netron_decc_graph_t graph;
    netron_decc_verify_report_t report;
    uint32_t node;

    init_sample(&graph);
    assert(netron_decc_verify_graph(&graph, NETRON_DECC_VERIFY_STRICT, &report) == 0u);
    assert(report.checks > 0u);
    assert(report.first_failure == NETRON_DECC_VERIFY_OK);
    for (node = 0; node < graph.n_nodes; ++node) {
        assert(netron_decc_verify_node_probs(&graph, node, 0.0f, &report) == 0u);
        assert(report.checks > 0u);
    }
    netron_decc_free(&graph);
}

static void test_probe_is_read_only(void) {
    netron_decc_graph_t graph;
    netron_decc_verify_report_t report;
    float logit_before;
    float entropy_before;
    uint32_t flags_before;
    float scratch_before;

    init_sample(&graph);
    logit_before = graph.logit[0];
    entropy_before = graph.node_entropy[0];
    flags_before = graph.node_flags[0];
    scratch_before = graph.scratch[0];
    assert(netron_decc_verify_node_probs(&graph, 0, 0.25f, &report) == 0u);
    assert(graph.logit[0] == logit_before);
    assert(graph.node_entropy[0] == entropy_before);
    assert(graph.node_flags[0] == flags_before);
    assert(graph.scratch[0] == scratch_before);
    netron_decc_free(&graph);
}

static void test_corruptions_are_detected(void) {
    netron_decc_graph_t graph;
    netron_decc_verify_report_t report;

    init_sample(&graph);
    graph.conductance[0] = -1.0f;
    assert(netron_decc_verify_graph(&graph, 0u, &report) > 0u);
    assert(report.first_failure == NETRON_DECC_VERIFY_CONDUCTANCE);
    graph.conductance[0] = 0.7f;

    graph.node_temp[0] = 99.0f;
    assert(netron_decc_verify_graph(&graph, 0u, &report) > 0u);
    assert(report.first_failure == NETRON_DECC_VERIFY_TEMPERATURE);
    graph.node_temp[0] = 0.5f;

    graph.col_dst[0] = 99u;
    assert(netron_decc_verify_graph(&graph, 0u, &report) > 0u);
    assert(report.first_failure == NETRON_DECC_VERIFY_COL_DST);
    graph.col_dst[0] = 1u;

    graph.logit[0] = NAN;
    assert(netron_decc_verify_graph(&graph, 0u, &report) > 0u);
    assert(report.first_failure == NETRON_DECC_VERIFY_NOT_FINITE);
    graph.logit[0] = 0.6f;

    graph.node_flags[0] = 0x80000000u;
    assert(netron_decc_verify_graph(&graph, 0u, &report) > 0u);
    assert(report.first_failure == NETRON_DECC_VERIFY_FLAGS);

    netron_decc_free(&graph);
}

static void test_node_range(void) {
    netron_decc_graph_t graph;
    netron_decc_verify_report_t report;

    init_sample(&graph);
    assert(netron_decc_verify_node_probs(&graph, 99u, 0.0f, &report) > 0u);
    assert(report.first_failure == NETRON_DECC_VERIFY_NODE_RANGE);
    assert(netron_decc_verify_node_probs(NULL, 0u, 0.0f, &report) > 0u);
    assert(report.first_failure == NETRON_DECC_VERIFY_NULL_GRAPH);
    netron_decc_free(&graph);
}

int main(void) {
    test_valid_graph_and_probs();
    test_probe_is_read_only();
    test_corruptions_are_detected();
    test_node_range();
    puts("netron_decc_verify_test: ok");
    return 0;
}
