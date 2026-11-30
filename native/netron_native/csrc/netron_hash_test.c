#include "netron_hash.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_known(const char *message, const char *expected) {
    char actual[NETRON_SHA256_HEX_SIZE];
    netron_sha256_hex((const uint8_t *)message, strlen(message), actual);
    if (strcmp(actual, expected) != 0) {
        fprintf(stderr, "known SHA failed for %s: %s != %s\n", message, actual,
                expected);
        return 1;
    }
    return 0;
}

static int check_canonical(const uint8_t *data, size_t len, const char *label) {
    uint8_t *normalized = (uint8_t *)malloc(len == 0 ? 1 : len);
    char expected[NETRON_SHA256_HEX_SIZE];
    char actual[NETRON_SHA256_HEX_SIZE];
    size_t normalized_len;
    int failed;

    if (normalized == NULL) {
        fprintf(stderr, "allocation failed for %s\n", label);
        return 1;
    }
    normalized_len = netron_canonicalize_crlf(data, len, normalized);
    netron_sha256_hex(normalized, normalized_len, expected);
    netron_sha256_hex_canonical(data, len, actual);
    failed = strcmp(expected, actual) != 0;
    if (failed) {
        fprintf(stderr, "canonical byte-stream mismatch for %s: %s != %s\n",
                label, actual, expected);
    }
    free(normalized);
    return failed;
}

int main(void) {
    const size_t boundary = 4096U;
    const size_t sizes[] = {0U, 1U, 3U, 4095U, 4096U, 4097U, 8191U, 8192U, 8193U, 10000U};
    uint8_t *data = (uint8_t *)malloc(10000U);
    size_t index;
    int failures = 0;

    if (data == NULL) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    failures += check_known("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    failures += check_known("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    for (index = 0; index < sizeof(sizes) / sizeof(sizes[0]); index++) {
        size_t len = sizes[index];
        size_t i;
        for (i = 0; i < len; i++) {
            data[i] = (uint8_t)('a' + (i % 26U));
        }
        failures += check_canonical(data, len, "alphabet");
    }

    memset(data, 'x', 10000U);
    data[boundary - 1U] = (uint8_t)'\r';
    data[boundary] = (uint8_t)'y';
    failures += check_canonical(data, 8192U, "held CR before full chunk");

    memset(data, 'x', 10000U);
    data[boundary - 1U] = (uint8_t)'\r';
    data[boundary] = (uint8_t)'\n';
    failures += check_canonical(data, 8192U, "split CRLF across chunk boundary");

    memset(data, 'x', 10000U);
    data[boundary - 2U] = (uint8_t)'\r';
    data[boundary - 1U] = (uint8_t)'\r';
    data[boundary] = (uint8_t)'y';
    failures += check_canonical(data, 8192U, "double CR across chunk boundary");

    memset(data, 'x', 10000U);
    for (index = 0; index < 10000U; index += 2U) {
        data[index] = (uint8_t)'\r';
        if (index + 1U < 10000U) {
            data[index + 1U] = (uint8_t)'\n';
        }
    }
    for (index = 0; index < sizeof(sizes) / sizeof(sizes[0]); index++) {
        failures += check_canonical(data, sizes[index], "CRLF stream");
    }

    memset(data, '\r', 10000U);
    failures += check_canonical(data, 10000U, "all CR");

    free(data);
    if (failures != 0) {
        fprintf(stderr, "%d native hash test(s) failed\n", failures);
        return 1;
    }
    printf("netron_hash C tests passed\n");
    return 0;
}
