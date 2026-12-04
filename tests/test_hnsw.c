/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/hnsw.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            (void)fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

static void test_hnsw_init_and_params(void) {
    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, 64U, NANOVEC_METRIC_L2, 32U, NULL) == NANOVEC_SUCCESS);
    CHECK(h.initialized && h.owns_mem);
    CHECK(h.dim == 64U && h.metric == NANOVEC_METRIC_L2);
    CHECK(h.m == NANOVEC_HNSW_DEFAULT_M && h.m_max0 == NANOVEC_HNSW_DEFAULT_M * 2U);
    CHECK(fabs(h.m_l - (1.0 / log((double)NANOVEC_HNSW_DEFAULT_M))) < 1e-12);
    CHECK(h.entry_point == NANOVEC_HNSW_INVALID_NODE && h.max_level == -1);
    CHECK(h.node_count == 0U && h.live_count == 0U && h.capacity >= 32U);
    CHECK(((uintptr_t)h.vectors & 63U) == 0U);
    CHECK(((uintptr_t)h.nodes & 63U) == 0U);
    CHECK(((uintptr_t)h.tombstones & 63U) == 0U);
    CHECK(((uintptr_t)h.id_map & 63U) == 0U);
    CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);
    nanovec_hnsw_destroy(&h);

    /* Hamming metric stride check (128 bits = 16 bytes). */
    CHECK(nanovec_hnsw_init(&h, 128U, NANOVEC_METRIC_HAMMING, 8U, NULL) == NANOVEC_SUCCESS);
    CHECK(h.vec_stride_bytes == 16U);
    nanovec_hnsw_destroy(&h);

    /* Invalid parameter rejections. */
    nanovec_hnsw_params_t bad_p = nanovec_hnsw_params_default();
    bad_p.m = 1U;
    CHECK(nanovec_hnsw_init(&h, 32U, NANOVEC_METRIC_L2, 8U, &bad_p) == NANOVEC_ERR_INVALID_ARG);
    bad_p.m      = 16U;
    bad_p.m_max0 = 8U; /* < M */
    CHECK(nanovec_hnsw_init(&h, 32U, NANOVEC_METRIC_L2, 8U, &bad_p) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_init(&h, 0U, NANOVEC_METRIC_L2, 8U, NULL) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_init(NULL, 32U, NANOVEC_METRIC_L2, 8U, NULL) == NANOVEC_ERR_INVALID_ARG);
}

static void test_hnsw_skiplist_topology_and_links(void) {
    nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
    p.m      = 4U;
    p.m_max0 = 8U;

    nanovec_hnsw_t h;
    /* Start with tiny capacity (4) to exercise geometric reserve/growth. */
    CHECK(nanovec_hnsw_init(&h, 16U, NANOVEC_METRIC_L2, 4U, &p) == NANOVEC_SUCCESS);

    /* Register 40 nodes across exponentially decaying levels 0..4. */
    const uint16_t levels[40] = {
        0, 0, 1, 0, 0, 0, 2, 0, 0, 1,
        0, 0, 0, 3, 0, 1, 0, 0, 0, 0,
        0, 2, 0, 0, 1, 0, 0, 0, 0, 4,
        0, 0, 1, 0, 0, 2, 0, 0, 0, 1
    };

    float vec[16];
    for (uint32_t i = 0U; i < 40U; ++i) {
        for (uint32_t d = 0U; d < 16U; ++d) {
            vec[d] = (float)(i * 16U + d) * 0.1f;
        }
        uint32_t nid = NANOVEC_HNSW_INVALID_NODE;
        CHECK(nanovec_hnsw_register_node(&h, 1000ULL + (uint64_t)i, vec, levels[i], &nid) ==
              NANOVEC_SUCCESS);
        CHECK(nid == i);
        CHECK(((uintptr_t)h.nodes[nid] & 63U) == 0U);
        CHECK(h.nodes[nid]->vid == 1000ULL + (uint64_t)i);
        CHECK(h.nodes[nid]->level == levels[i]);
    }

    /* Verify skip-list invariants: layer 0 has all 40; entry_point promoted to node 29 (level 4). */
    CHECK(h.node_count == 40U && h.live_count == 40U);
    CHECK(h.max_level == 4 && h.entry_point == 29U);
    CHECK(h.layer_counts[0] == 40U);
    CHECK(h.layer_counts[1] == 11U);
    CHECK(h.layer_counts[2] == 5U);
    CHECK(h.layer_counts[3] == 2U);
    CHECK(h.layer_counts[4] == 1U);
    CHECK(h.layer_counts[5] == 0U);

    /* Duplicate VID and out-of-range level rejected. */
    CHECK(nanovec_hnsw_register_node(&h, 1000ULL, vec, 0U, NULL) == NANOVEC_ERR_ALREADY_EXISTS);
    CHECK(nanovec_hnsw_register_node(&h, 9999ULL, vec, NANOVEC_HNSW_MAX_LEVELS, NULL) ==
          NANOVEC_ERR_INVALID_ARG);

    /* Lookup and vector storage checks. */
    CHECK(nanovec_hnsw_contains(&h, 1029ULL));
    CHECK(nanovec_hnsw_find_node(&h, 1029ULL) == 29U);
    CHECK(!nanovec_hnsw_contains(&h, 9999ULL));
    const float *v29 = (const float *)nanovec_hnsw_get_vector(&h, 29U);
    CHECK(v29 != NULL && fabsf(v29[0] - (float)(29U * 16U) * 0.1f) < 1e-5f);

    /* Link edges on layer 0 (ring) and upper layers. */
    for (uint32_t i = 0U; i < 40U; ++i) {
        CHECK(nanovec_hnsw_link_add_bidir(&h, i, (i + 1U) % 40U, 0U) == NANOVEC_SUCCESS);
    }
    /* Link level-3 nodes (13 and 29) on layers 1, 2, 3. */
    CHECK(nanovec_hnsw_link_add_bidir(&h, 13U, 29U, 1U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add_bidir(&h, 13U, 29U, 2U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add_bidir(&h, 13U, 29U, 3U) == NANOVEC_SUCCESS);
    /* Duplicate link is idempotent. */
    CHECK(nanovec_hnsw_link_add(&h, 13U, 29U, 3U) == NANOVEC_SUCCESS);
    uint16_t deg3 = 0U;
    const uint32_t *nbrs3 = nanovec_hnsw_node_neighbors(h.nodes[13], 3U, &deg3);
    CHECK(nbrs3 != NULL && deg3 == 1U && nbrs3[0] == 29U);

    /* Reject self-loop and cross-layer links where node lacks the target layer. */
    CHECK(nanovec_hnsw_link_add(&h, 13U, 13U, 0U) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_link_add(&h, 13U, 0U, 1U) == NANOVEC_ERR_INVALID_ARG); /* node 0 is level 0 */
    CHECK(nanovec_hnsw_link_add(&h, 13U, 29U, 4U) == NANOVEC_ERR_INVALID_ARG); /* node 13 is level 3 */

    /* Saturate node 29 on layer 1 (m=4: already linked to 13, add 3 more level>=1 nodes, 5th fails). */
    CHECK(nanovec_hnsw_link_add(&h, 29U, 2U, 1U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add(&h, 29U, 6U, 1U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add(&h, 29U, 9U, 1U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add(&h, 29U, 15U, 1U) == NANOVEC_ERR_FULL);

    CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);
    nanovec_hnsw_destroy(&h);
}

int main(void) {
    test_hnsw_init_and_params();
    test_hnsw_skiplist_topology_and_links();
    (void)printf("test_hnsw: Phase 56 HNSW topology tests PASSED\n");
    return 0;
}
