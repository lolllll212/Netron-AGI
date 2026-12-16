#include "netron_wp.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "netron_hash.h"

static void test_interval_arithmetic(void) {
    netron_wp_interval_t left;
    netron_wp_interval_t right;
    netron_wp_interval_t out;

    left.lo = 1.0;
    left.hi = 2.0;
    left.bottom = 0;
    right.lo = 3.0;
    right.hi = 4.0;
    right.bottom = 0;

    assert(netron_wp_interval_add(&left, &right, &out) == 0);
    assert(!out.bottom && out.lo <= 4.0 && out.hi >= 6.0);

    assert(netron_wp_interval_sub(&left, &right, &out) == 0);
    assert(!out.bottom && out.lo <= -3.0 && out.hi >= -1.0);

    assert(netron_wp_interval_mul(&left, &right, &out) == 0);
    assert(!out.bottom && out.lo <= 3.0 && out.hi >= 8.0);

    assert(netron_wp_interval_div(&left, &right, &out) == 0);
    assert(!out.bottom && out.lo <= 0.25 && out.hi >= 0.5);

    right.lo = -1.0;
    right.hi = 1.0;
    assert(netron_wp_interval_div(&left, &right, &out) == 0);
    assert(!out.bottom && isinf(out.lo) && isinf(out.hi));

    left.bottom = 1;
    assert(netron_wp_interval_add(&left, &right, &out) == 0);
    assert(out.bottom);
}

static void test_flat_arithmetic_and_invalid_input(void) {
    double lo = 0.0;
    double hi = 0.0;
    int bottom = 0;

    assert(netron_wp_interval_arith("add", 1.0, 2.0, 3.0, 4.0, &lo, &hi, &bottom) == 0);
    assert(!bottom && lo <= 4.0 && hi >= 6.0);
    assert(netron_wp_interval_arith("mul", -1.0, 2.0, 3.0, 4.0, &lo, &hi, &bottom) == 0);
    assert(!bottom && lo <= -4.0 && hi >= 8.0);
    assert(netron_wp_interval_arith("bogus", 1.0, 2.0, 3.0, 4.0, &lo, &hi, &bottom) == 1);
    assert(!bottom && isinf(lo) && lo < 0.0);
    assert(netron_wp_interval_arith("add", NAN, 2.0, 3.0, 4.0, &lo, &hi, &bottom) == 1);
    assert(!bottom && isinf(hi) && hi > 0.0);
}

static void test_guards(void) {
    assert(netron_wp_div_guard(1.0, 2.0) == NETRON_WP_PROVED);
    assert(netron_wp_div_guard(-3.0, -1.0) == NETRON_WP_PROVED);
    assert(netron_wp_div_guard(0.0, 0.0) == NETRON_WP_REFUTED);
    assert(netron_wp_div_guard(0.0, 2.0) == NETRON_WP_UNKNOWN);
    assert(netron_wp_div_guard(NAN, 2.0) == NETRON_WP_UNKNOWN);

    assert(netron_wp_index_guard(0.0, 2.0, 3) == NETRON_WP_PROVED);
    assert(netron_wp_index_guard(-3.0, -1.0, 3) == NETRON_WP_PROVED);
    assert(netron_wp_index_guard(-4.0, -4.0, 3) == NETRON_WP_REFUTED);
    assert(netron_wp_index_guard(3.0, 4.0, 3) == NETRON_WP_REFUTED);
    assert(netron_wp_index_guard(2.0, 3.0, 3) == NETRON_WP_UNKNOWN);
    assert(netron_wp_index_guard(0.0, 0.0, 0) == NETRON_WP_REFUTED);
    assert(netron_wp_index_guard(NAN, 0.0, 3) == NETRON_WP_UNKNOWN);

    assert(netron_wp_none_guard(1, 1) == NETRON_WP_REFUTED);
    assert(netron_wp_none_guard(0, 1) == NETRON_WP_UNKNOWN);
    assert(netron_wp_none_guard(0, 0) == NETRON_WP_PROVED);
}

static void test_commit_guard(void) {
    assert(netron_wp_commit_guard(NETRON_WP_PROVED, 3, 0, 0, 0) == 1);
    assert(netron_wp_commit_guard(NETRON_WP_PROVED, 2, 0, 1, 1) == 1);
    assert(netron_wp_commit_guard(NETRON_WP_PROVED, 2, 0, 1, 0) == 0);
    assert(netron_wp_commit_guard(NETRON_WP_PROVED, 2, 1, 0, 1) == 0);
    assert(netron_wp_commit_guard(NETRON_WP_UNKNOWN, 2, 0, 1, 1) == 0);
    assert(netron_wp_commit_guard(NETRON_WP_REFUTED, 0, 1, 0, 1) == 0);
    assert(netron_wp_commit_guard(NETRON_WP_PROVED, 0, 0, 0, 1) == 0);
}

static int is_hex_digest(const char *text) {
    size_t index;
    if (!text || strlen(text) != 64u) return 0;
    for (index = 0; index < 64u; ++index) {
        char ch = text[index];
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return 0;
    }
    return 1;
}

static void test_obligation_digest(void) {
    char first[65];
    char second[65];
    char third[65];

    netron_wp_obligation_digest("div_by_zero", "m.py:f", "10 // x", NETRON_WP_UNKNOWN, first);
    netron_wp_obligation_digest("div_by_zero", "m.py:f", "10 // x", NETRON_WP_UNKNOWN, second);
    netron_wp_obligation_digest("div_by_zero", "m.py:f", "10 // x", NETRON_WP_REFUTED, third);
    assert(is_hex_digest(first));
    assert(strcmp(first, second) == 0);
    assert(strcmp(first, third) != 0);
    netron_wp_obligation_digest(NULL, NULL, NULL, NETRON_WP_PROVED, first);
    assert(is_hex_digest(first));
}

int main(void) {
    test_interval_arithmetic();
    test_flat_arithmetic_and_invalid_input();
    test_guards();
    test_commit_guard();
    test_obligation_digest();
    puts("netron_wp_test: ok");
    return 0;
}
