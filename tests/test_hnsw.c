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

static void test_hnsw_exponential_level_generator(void) {
    const size_t SAMPLES = 200000U;

    /* 1. Verify exact geometric decay P(l = k) = (1 / M^k) * (1 - 1 / M) for M=4 and M=16. */
    const uint16_t ms[2] = {4U, 16U};
    for (size_t mi = 0U; mi < 2U; ++mi) {
        uint16_t              M = ms[mi];
        nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
        p.m      = M;
        p.m_max0 = (uint16_t)(M * 2U);
        p.seed   = 0x57570000ULL + (uint64_t)M;

        nanovec_hnsw_t h;
        CHECK(nanovec_hnsw_init(&h, 16U, NANOVEC_METRIC_L2, 16U, &p) == NANOVEC_SUCCESS);

        size_t hist[NANOVEC_HNSW_MAX_LEVELS];
        memset(hist, 0, sizeof(hist));

        for (size_t i = 0U; i < SAMPLES; ++i) {
            uint16_t lvl = nanovec_hnsw_random_level(&h);
            CHECK(lvl < NANOVEC_HNSW_MAX_LEVELS);
            hist[lvl]++;
        }

        /* Check layers 0..3 against theoretical geometric probabilities within tight tolerance. */
        double inv_m = 1.0 / (double)M;
        double tail  = 1.0;
        for (uint16_t l = 0U; l < 4U; ++l) {
            double expected = tail * (1.0 - inv_m);
            double observed = (double)hist[l] / (double)SAMPLES;
            double sigma    = sqrt(expected * (1.0 - expected) / (double)SAMPLES);
            double tol      = (5.0 * sigma > 0.002) ? (5.0 * sigma) : 0.002;
            CHECK(fabs(observed - expected) <= tol);
            tail *= inv_m;
        }

        /* Verify strict monotonic decay on populated lower layers. */
        CHECK(hist[0] > hist[1] && hist[1] > hist[2] && hist[2] > hist[3]);
        nanovec_hnsw_destroy(&h);
    }

    /* 2. Determinism: identical seeds yield identical sequences across random_level & sample_level. */
    nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
    p.seed = 0x123456789ABCDEF0ULL;
    nanovec_hnsw_t h1, h2;
    CHECK(nanovec_hnsw_init(&h1, 16U, NANOVEC_METRIC_L2, 16U, &p) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_init(&h2, 16U, NANOVEC_METRIC_L2, 16U, &p) == NANOVEC_SUCCESS);
    uint64_t st = p.seed;
    for (int i = 0; i < 500; ++i) {
        uint16_t l1 = nanovec_hnsw_random_level(&h1);
        uint16_t l2 = nanovec_hnsw_random_level(&h2);
        uint16_t l3 = nanovec_hnsw_sample_level(h1.m_l, &st);
        CHECK(l1 == l2 && l2 == l3);
    }
    nanovec_hnsw_destroy(&h1);
    nanovec_hnsw_destroy(&h2);

    /* 3. Boundary & clamping safety (huge m_l, zero/negative/NaN m_l, NULL handle). */
    uint64_t rng = 0xCAFEBABEULL;
    CHECK(nanovec_hnsw_sample_level(1e6, &rng) == NANOVEC_HNSW_MAX_LEVELS - 1U);
    CHECK(nanovec_hnsw_sample_level(0.0, &rng) == 0U);
    CHECK(nanovec_hnsw_sample_level(-1.0, &rng) == 0U);
    CHECK(nanovec_hnsw_sample_level(NAN, &rng) == 0U);
    CHECK(nanovec_hnsw_sample_level(1.0, NULL) == 0U);
    CHECK(nanovec_hnsw_random_level(NULL) == 0U);

    /* 4. Integration: populate 2000 nodes with generated levels and verify topology. */
    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, 16U, NANOVEC_METRIC_L2, 64U, &p) == NANOVEC_SUCCESS);
    float vec[16];
    memset(vec, 0, sizeof(vec));
    for (uint32_t i = 0U; i < 2000U; ++i) {
        vec[0] = (float)i;
        uint16_t lvl = nanovec_hnsw_random_level(&h);
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, vec, lvl, NULL) == NANOVEC_SUCCESS);
    }
    CHECK(h.node_count == 2000U && h.max_level >= 1);
    CHECK(h.layer_counts[0] == 2000U && h.layer_counts[1] > 50U && h.layer_counts[1] < 250U);
    CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);
    nanovec_hnsw_destroy(&h);
}

static void test_hnsw_cache_node_layout_and_pool(void) {
    /* Verify 1-cache-line header and 64B-aligned neighbors[] layout. */
    CHECK(sizeof(nanovec_hnsw_node_t) == 64U);
    CHECK(offsetof(nanovec_hnsw_node_t, neighbors) == 64U);
    CHECK(nanovec_hnsw_node_bytes(16U, 32U, 0U) == 192U); /* 64B hdr + 128B L0 = 3 cache lines */
    CHECK(nanovec_hnsw_node_bytes(16U, 32U, 1U) == 256U); /* + 64B L1 = 4 cache lines */
    CHECK(nanovec_hnsw_node_bytes(16U, 32U, 2U) == 320U); /* + 64B L2 = 5 cache lines */

    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, 32U, NANOVEC_METRIC_L2, 64U, NULL) == NANOVEC_SUCCESS);

    float vec[32];
    memset(vec, 0, sizeof(vec));

    /* Register 10 consecutive level-0 nodes -> must sit physically contiguous in chunk 0. */
    for (uint32_t i = 0U; i < 10U; ++i) {
        vec[0] = (float)i;
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, vec, 0U, NULL) == NANOVEC_SUCCESS);
        CHECK(((uintptr_t)h.nodes[i] & 63U) == 0U);
        CHECK(((uintptr_t)h.nodes[i]->neighbors & 63U) == 0U);
    }
    const nanovec_hnsw_node_t *saved_node0 = h.nodes[0];
    for (uint32_t i = 0U; i < 9U; ++i) {
        uintptr_t diff = (uintptr_t)h.nodes[i + 1U] - (uintptr_t)h.nodes[i];
        CHECK(diff == 192U);
    }

    /* Register 2000 more nodes (~384+ KiB) to force multi-chunk pool expansion. */
    for (uint32_t i = 10U; i < 2010U; ++i) {
        vec[0] = (float)i;
        uint16_t lvl = nanovec_hnsw_random_level(&h);
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, vec, lvl, NULL) == NANOVEC_SUCCESS);
        CHECK(((uintptr_t)h.nodes[i] & 63U) == 0U);
    }

    /* Pointer stability: node 0 must NOT have moved after chunk expansion. */
    CHECK(h.nodes[0] == saved_node0);
    CHECK(h.nodes[0]->vid == 0ULL);

    nanovec_hnsw_layout_stats_t st;
    nanovec_hnsw_layout_stats(&h, &st);
    CHECK(st.node_header_bytes == 64U);
    CHECK(st.level0_node_bytes == 192U);
    CHECK(st.pool_chunks >= 2U);
    CHECK(st.total_node_bytes >= 2010U * 192U);
    CHECK(st.pool_allocated_bytes >= st.total_node_bytes);
    CHECK(st.total_vector_bytes == 2010U * 32U * sizeof(float));

    /* Exercise prefetch helper safely (valid + out-of-range node IDs). */
    nanovec_hnsw_prefetch_node(&h, 0U);
    nanovec_hnsw_prefetch_node(&h, 2009U);
    nanovec_hnsw_prefetch_node(&h, 999999U);

    CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);
    nanovec_hnsw_destroy(&h);
}

int main(void) {
    test_hnsw_init_and_params();
    test_hnsw_skiplist_topology_and_links();
    test_hnsw_exponential_level_generator();
    test_hnsw_cache_node_layout_and_pool();
    (void)printf("test_hnsw: Phase 56-58 HNSW topology, levels & cache layout tests PASSED\n");
    return 0;
}
