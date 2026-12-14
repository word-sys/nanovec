/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "core/alloc.h"
#include "index/flat.h"
#include "index/hnsw.h"
#include "storage/checksum.h"
#include "storage/format.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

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

static void test_hnsw_greedy_upper_routing(void) {
    /*
     * Build a deterministic 256-node skip-list manifold across layers 0..4:
     *   Layer l contains nodes i where (i % 4^l) == 0, linked sequentially on layer l.
     *   Entry point is node 0 (level 4).
     */
    const uint32_t N   = 256U;
    const uint16_t dim = 16U;

    nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
    p.m      = 4U;
    p.m_max0 = 8U;

    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, dim, NANOVEC_METRIC_L2, N, &p) == NANOVEC_SUCCESS);

    /* Empty graph check. */
    float q[16];
    memset(q, 0, sizeof(q));
    uint32_t ep   = NANOVEC_HNSW_INVALID_NODE;
    float    dist = 0.0f;
    uint32_t hops = 0U;
    CHECK(nanovec_hnsw_greedy_descend(&h, q, 1U, &ep, &dist, &hops) == NANOVEC_ERR_NOT_FOUND);

    float vec[16];
    memset(vec, 0, sizeof(vec));
    for (uint32_t i = 0U; i < N; ++i) {
        vec[0] = (float)i;
        uint16_t lvl = 0U;
        if (i == 0U) {
            lvl = 4U;
        } else if ((i % 64U) == 0U) {
            lvl = 3U;
        } else if ((i % 16U) == 0U) {
            lvl = 2U;
        } else if ((i % 4U) == 0U) {
            lvl = 1U;
        }
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, vec, lvl, NULL) == NANOVEC_SUCCESS);
    }
    CHECK(h.entry_point == 0U && h.max_level == 4);

    /* Link consecutive nodes on each layer l = 0..3 (stride 1, 4, 16, 64). */
    for (uint16_t l = 0U; l <= 3U; ++l) {
        uint32_t stride = 1U << (2U * l);
        for (uint32_t i = 0U; i + stride < N; i += stride) {
            CHECK(nanovec_hnsw_link_add_bidir(&h, i, i + stride, l) == NANOVEC_SUCCESS);
        }
    }
    CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);

    /* Query multiple positions along the manifold; verify exact Layer-1 & Layer-0 routing. */
    const uint32_t targets[7] = {0U, 17U, 63U, 128U, 199U, 241U, 255U};
    for (size_t ti = 0U; ti < 7U; ++ti) {
        uint32_t target = targets[ti];
        q[0] = (float)target;

        /* Descend layers 4 -> 3 -> 2 -> 1 (stops at Layer 1 ready for Layer 0 beam search). */
        CHECK(nanovec_hnsw_greedy_descend(&h, q, 1U, &ep, &dist, &hops) == NANOVEC_SUCCESS);
        uint32_t expected_l1 = ((target + 2U) / 4U) * 4U;
        if (expected_l1 >= N) {
            expected_l1 = N - 4U; /* 252 */
        }
        /* For exact midpoint (e.g. target=18), either 16 or 20 is equidistant; targets above are exact. */
        CHECK(ep == expected_l1);
        CHECK(hops <= 12U); /* O(log N) hops instead of linear 255! */

        /* Descend all the way to Layer 0 -> lands on exact target node with distance 0. */
        CHECK(nanovec_hnsw_greedy_descend(&h, q, 0U, &ep, &dist, &hops) == NANOVEC_SUCCESS);
        CHECK(ep == target && fabsf(dist) < 1e-6f);
        CHECK(hops <= 15U);
    }

    /* Pairwise distance helper check. */
    CHECK(fabsf(nanovec_hnsw_pair_dist(&h, 10U, 15U) - 25.0f) < 1e-5f);
    nanovec_hnsw_destroy(&h);

    /* Plateau / equal-distance graph must terminate cleanly in 0 hops (no infinite loop). */
    CHECK(nanovec_hnsw_init(&h, dim, NANOVEC_METRIC_L2, 8U, &p) == NANOVEC_SUCCESS);
    memset(vec, 0, sizeof(vec));
    vec[0] = 1.0f;
    for (uint32_t i = 0U; i < 6U; ++i) {
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, vec, (i < 3U) ? 1U : 0U, NULL) ==
              NANOVEC_SUCCESS);
    }
    CHECK(nanovec_hnsw_link_add_bidir(&h, 0U, 1U, 1U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add_bidir(&h, 1U, 2U, 1U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add_bidir(&h, 2U, 0U, 1U) == NANOVEC_SUCCESS);
    q[0] = 5.0f;
    CHECK(nanovec_hnsw_greedy_descend(&h, q, 1U, &ep, &dist, &hops) == NANOVEC_SUCCESS);
    CHECK(ep == 0U && hops == 0U && fabsf(dist - 16.0f) < 1e-5f);
    nanovec_hnsw_destroy(&h);

    /* Level-0-only graph: target_level=1 performs 0 hops and returns entry_point. */
    CHECK(nanovec_hnsw_init(&h, dim, NANOVEC_METRIC_L2, 8U, &p) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_register_node(&h, 42ULL, vec, 0U, NULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_greedy_descend(&h, q, 1U, &ep, &dist, &hops) == NANOVEC_SUCCESS);
    CHECK(ep == 0U && hops == 0U);
    nanovec_hnsw_destroy(&h);

    /* Hamming metric greedy routing smoke test. */
    CHECK(nanovec_hnsw_init(&h, 128U, NANOVEC_METRIC_HAMMING, 8U, &p) == NANOVEC_SUCCESS);
    uint64_t b0[2] = {0x0000000000000000ULL, 0x0000000000000000ULL};
    uint64_t b1[2] = {0x00000000FFFFFFFFULL, 0x0000000000000000ULL};
    uint64_t b2[2] = {0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL};
    uint64_t bq[2] = {0xFFFFFFFFFFFFFFFFULL, 0x0000000000000001ULL};
    CHECK(nanovec_hnsw_register_node(&h, 1ULL, b0, 1U, NULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_register_node(&h, 2ULL, b1, 1U, NULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_register_node(&h, 3ULL, b2, 1U, NULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add_bidir(&h, 0U, 1U, 1U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_link_add_bidir(&h, 1U, 2U, 1U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_greedy_descend(&h, bq, 1U, &ep, &dist, &hops) == NANOVEC_SUCCESS);
    CHECK(ep == 2U && dist == 1.0f && hops == 2U);

    /* Invalid-arg checks. */
    CHECK(nanovec_hnsw_greedy_descend(NULL, bq, 1U, &ep, NULL, NULL) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_greedy_descend(&h, NULL, 1U, &ep, NULL, NULL) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_greedy_descend(&h, bq, NANOVEC_HNSW_MAX_LEVELS, &ep, NULL, NULL) ==
          NANOVEC_ERR_INVALID_ARG);
    nanovec_hnsw_destroy(&h);
}

static void test_hnsw_layer0_beam_search(void) {
    /*
     * Build a 16x16 2D lattice (256 nodes) with dense cycles on Layer 0,
     * plus a 4x4 coarse grid on Layer 1 and a single top entry node on Layer 2.
     */
    const uint32_t SIDE = 16U;
    const uint32_t N    = SIDE * SIDE;
    const uint16_t dim  = 8U;

    nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
    p.m         = 8U;
    p.m_max0    = 16U;
    p.ef_search = 32U;

    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, dim, NANOVEC_METRIC_L2, N, &p) == NANOVEC_SUCCESS);

    float    *vecs = (float *)calloc(N * (size_t)dim, sizeof(float));
    uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
    CHECK(vecs != NULL && vids != NULL);

    for (uint32_t y = 0U; y < SIDE; ++y) {
        for (uint32_t x = 0U; x < SIDE; ++x) {
            uint32_t id = y * SIDE + x;
            vids[id] = 5000ULL + (uint64_t)id;
            vecs[id * dim + 0U] = (float)x;
            vecs[id * dim + 1U] = (float)y;
            uint16_t lvl = 0U;
            if (x == 0U && y == 0U) {
                lvl = 2U;
            } else if ((x % 4U) == 0U && (y % 4U) == 0U) {
                lvl = 1U;
            }
            CHECK(nanovec_hnsw_register_node(&h, vids[id], vecs + id * dim, lvl, NULL) ==
                  NANOVEC_SUCCESS);
        }
    }

    /* Connect 4-neighbor + diagonal lattice edges on Layer 0 (creates abundant cycles). */
    for (uint32_t y = 0U; y < SIDE; ++y) {
        for (uint32_t x = 0U; x < SIDE; ++x) {
            uint32_t u = y * SIDE + x;
            if (x + 1U < SIDE) {
                CHECK(nanovec_hnsw_link_add_bidir(&h, u, u + 1U, 0U) == NANOVEC_SUCCESS);
            }
            if (y + 1U < SIDE) {
                CHECK(nanovec_hnsw_link_add_bidir(&h, u, u + SIDE, 0U) == NANOVEC_SUCCESS);
            }
            if (x + 1U < SIDE && y + 1U < SIDE) {
                CHECK(nanovec_hnsw_link_add_bidir(&h, u, u + SIDE + 1U, 0U) == NANOVEC_SUCCESS);
            }
        }
    }
    /* Connect Layer 1 4x4 grid. */
    for (uint32_t y = 0U; y < SIDE; y += 4U) {
        for (uint32_t x = 0U; x < SIDE; x += 4U) {
            uint32_t u = y * SIDE + x;
            if (x + 4U < SIDE) {
                CHECK(nanovec_hnsw_link_add_bidir(&h, u, u + 4U, 1U) == NANOVEC_SUCCESS);
            }
            if (y + 4U < SIDE) {
                CHECK(nanovec_hnsw_link_add_bidir(&h, u, u + 4U * SIDE, 1U) == NANOVEC_SUCCESS);
            }
        }
    }
    CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);

    /* Query multiple coordinates and verify exact top-10 match against brute-force flat scan. */
    const float qcoords[4][2] = {
        {10.3f, 11.7f},
        {0.1f,  0.2f},
        {14.8f, 3.2f},
        {7.5f,  7.5f}
    };
    const uint32_t K = 10U;

    for (size_t qi = 0U; qi < 4U; ++qi) {
        float q[8];
        memset(q, 0, sizeof(q));
        q[0] = qcoords[qi][0];
        q[1] = qcoords[qi][1];

        nanovec_result_t            truth[10], got[10];
        size_t                      tn = 0U, gn = 0U;
        nanovec_hnsw_search_stats_t st;

        CHECK(nanovec_flat_search(q, vecs, vids, N, dim, NANOVEC_METRIC_L2, K, truth, &tn) ==
              NANOVEC_SUCCESS);
        CHECK(nanovec_hnsw_search(&h, q, K, 48U, got, &gn, &st) == NANOVEC_SUCCESS);
        CHECK(tn == K && gn == K);
        CHECK(st.layer0_hops > 0U && st.dist_evals <= N);

        for (size_t r = 0U; r < K; ++r) {
            CHECK(got[r].id == truth[r].id);
            CHECK(fabsf(got[r].distance - truth[r].distance) < 1e-5f);
        }

        /* Also exercise heap-allocated ef > NANOVEC_HNSW_STACK_EF (64). */
        CHECK(nanovec_hnsw_search(&h, q, K, 96U, got, &gn, &st) == NANOVEC_SUCCESS);
        CHECK(gn == K && got[0].id == truth[0].id);
    }

    /* Tombstone routing test: tombstone the closest node (10,12) and its L1 hub (12,12). */
    float q[8];
    memset(q, 0, sizeof(q));
    q[0] = 10.1f;
    q[1] = 11.9f;
    uint32_t dead1 = 12U * SIDE + 10U; /* Closest node to (10.1, 11.9) */
    uint32_t dead2 = 12U * SIDE + 12U; /* Nearby L1 hub */
    h.tombstones[dead1 >> 3] |= (uint8_t)(1U << (dead1 & 7U));
    h.tombstones[dead2 >> 3] |= (uint8_t)(1U << (dead2 & 7U));
    h.live_count -= 2U;

    nanovec_result_t got[10];
    size_t           gn = 0U;
    CHECK(nanovec_hnsw_search(&h, q, 10U, 48U, got, &gn, NULL) == NANOVEC_SUCCESS);
    CHECK(gn == 10U);
    for (size_t r = 0U; r < gn; ++r) {
        CHECK(got[r].id != vids[dead1] && got[r].id != vids[dead2]);
    }
    /* Next closest live node to (10.1, 11.9) is (10, 11) with dist^2 = 0.01 + 0.81 = 0.82. */
    CHECK(got[0].id == vids[11U * SIDE + 10U]);

    /* Edge cases: top_k=0, ef_search=0 (default), ef_search < top_k, NULL args. */
    CHECK(nanovec_hnsw_search(&h, q, 0U, 32U, NULL, &gn, NULL) == NANOVEC_SUCCESS);
    CHECK(gn == 0U);
    CHECK(nanovec_hnsw_search(&h, q, 5U, 0U, got, &gn, NULL) == NANOVEC_SUCCESS);
    CHECK(gn == 5U);
    CHECK(nanovec_hnsw_search(&h, q, 10U, 2U, got, &gn, NULL) == NANOVEC_SUCCESS);
    CHECK(gn == 10U);
    CHECK(nanovec_hnsw_search(NULL, q, 5U, 32U, got, &gn, NULL) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_search(&h, NULL, 5U, 32U, got, &gn, NULL) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_search(&h, q, 5U, 32U, NULL, &gn, NULL) == NANOVEC_ERR_INVALID_ARG);

    nanovec_hnsw_destroy(&h);
    free(vecs);
    free(vids);
}

static void test_hnsw_heuristic_neighbor_diversity(void) {
    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, 4U, NANOVEC_METRIC_L2, 16U, NULL) == NANOVEC_SUCCESS);

    /*
     * 2D geometric setup (in R^4 with z=w=0):
     *   0: base (0, 0)
     *   1..4: Cluster A (+X): (1.0, 0), (1.1, 0), (1.2, 0), (1.3, 0)
     *   5:    Cluster B (-X): (-2.0, 0)
     *   6:    Cluster C (+Y): (0.0, 2.5)
     */
    const float pts[7][4] = {
        { 0.0f, 0.0f, 0.0f, 0.0f},
        { 1.0f, 0.0f, 0.0f, 0.0f},
        { 1.1f, 0.0f, 0.0f, 0.0f},
        { 1.2f, 0.0f, 0.0f, 0.0f},
        { 1.3f, 0.0f, 0.0f, 0.0f},
        {-2.0f, 0.0f, 0.0f, 0.0f},
        { 0.0f, 2.5f, 0.0f, 0.0f}
    };
    for (uint32_t i = 0U; i < 7U; ++i) {
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, pts[i], 0U, NULL) == NANOVEC_SUCCESS);
    }

    /* Pass unsorted candidates including self-loop (0) and a duplicate (1). */
    nanovec_hnsw_candidate_t cands[8] = {
        {6U, 6.25f},
        {4U, 1.69f},
        {0U, 0.00f}, /* Self-loop: must be filtered */
        {2U, 1.21f},
        {1U, 1.00f},
        {5U, 4.00f},
        {3U, 1.44f},
        {1U, 1.00f}  /* Duplicate: must be deduplicated */
    };

    uint32_t sel[8];
    uint16_t sel_n = 0U;

    /* Strict diversity (keep_pruned = false, max = 3): must pick {1 (+X), 5 (-X), 6 (+Y)}. */
    CHECK(nanovec_hnsw_select_neighbors_heuristic(&h, 0U, cands, 8U, 3U, false, sel, &sel_n) ==
          NANOVEC_SUCCESS);
    CHECK(sel_n == 3U && sel[0] == 1U && sel[1] == 5U && sel[2] == 6U);

    /* Strict diversity with max = 4: still only 3 diverse directions exist -> returns 3. */
    CHECK(nanovec_hnsw_select_neighbors_heuristic(&h, 0U, cands, 8U, 4U, false, sel, &sel_n) ==
          NANOVEC_SUCCESS);
    CHECK(sel_n == 3U && sel[0] == 1U && sel[1] == 5U && sel[2] == 6U);

    /* With keep_pruned = true and max = 4: 4th slot backfilled by closest pruned node (2). */
    CHECK(nanovec_hnsw_select_neighbors_heuristic(&h, 0U, cands, 8U, 4U, true, sel, &sel_n) ==
          NANOVEC_SUCCESS);
    CHECK(sel_n == 4U && sel[0] == 1U && sel[1] == 5U && sel[2] == 6U && sel[3] == 2U);

    /* Exercise heap-allocated path (cand_count = 320 > 256 stack cap). */
    for (uint32_t i = 7U; i < 330U; ++i) {
        float v[4] = {(float)i * 0.05f, (float)(i % 13U) * 0.1f, 0.0f, 0.0f};
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, v, 0U, NULL) == NANOVEC_SUCCESS);
    }
    nanovec_hnsw_candidate_t *big_c = (nanovec_hnsw_candidate_t *)malloc(
        320U * sizeof(nanovec_hnsw_candidate_t)
    );
    CHECK(big_c != NULL);
    for (uint32_t i = 0U; i < 320U; ++i) {
        big_c[i].node_id  = i + 1U;
        big_c[i].distance = nanovec_hnsw_pair_dist(&h, 0U, i + 1U);
    }
    uint32_t big_sel[16];
    CHECK(nanovec_hnsw_select_neighbors_heuristic(&h, 0U, big_c, 320U, 16U, true, big_sel, &sel_n) ==
          NANOVEC_SUCCESS);
    CHECK(sel_n == 16U);
    for (uint16_t i = 0U; i < sel_n; ++i) {
        CHECK(big_sel[i] != 0U && big_sel[i] < h.node_count);
        for (uint16_t j = (uint16_t)(i + 1U); j < sel_n; ++j) {
            CHECK(big_sel[i] != big_sel[j]);
        }
    }
    free(big_c);

    /* Empty & invalid-arg checks. */
    CHECK(nanovec_hnsw_select_neighbors_heuristic(&h, 0U, NULL, 0U, 8U, true, sel, &sel_n) ==
          NANOVEC_SUCCESS);
    CHECK(sel_n == 0U);
    CHECK(nanovec_hnsw_select_neighbors_heuristic(NULL, 0U, cands, 8U, 4U, true, sel, &sel_n) ==
          NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_select_neighbors_heuristic(&h, 9999U, cands, 8U, 4U, true, sel, &sel_n) ==
          NANOVEC_ERR_INVALID_ARG);

    nanovec_hnsw_destroy(&h);
}

static uint64_t hnsw_test_rng(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static size_t hnsw_count_hits(
    const nanovec_result_t *got,
    size_t                  got_n,
    const nanovec_result_t *truth,
    size_t                  truth_n
) {
    size_t hits = 0U;
    for (size_t i = 0U; i < got_n; ++i) {
        for (size_t j = 0U; j < truth_n; ++j) {
            if (got[i].id == truth[j].id) {
                hits++;
                break;
            }
        }
    }
    return hits;
}

static void test_hnsw_build_st_and_concurrent_mt(void) {
    const uint16_t dim = 32U;
    const size_t   N   = 1200U;
    const size_t   Q   = 30U;
    const uint32_t K   = 10U;

    float    *vecs    = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids    = (uint64_t *)malloc(N * sizeof(uint64_t));
    float    *queries = (float *)malloc(Q * (size_t)dim * sizeof(float));
    CHECK(vecs != NULL && vids != NULL && queries != NULL);

    uint64_t rng = 0x6262484E5357424CULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 10000ULL + (uint64_t)i * 3ULL;
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = (float)raw * 0.005f;
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            queries[q * dim + d] = (float)raw * 0.005f;
        }
    }

    /* 1. Single-threaded HNSW build across L2 & COSINE. */
    const nanovec_metric_t metrics[2] = {NANOVEC_METRIC_L2, NANOVEC_METRIC_COSINE};
    for (size_t mi = 0U; mi < 2U; ++mi) {
        nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
        p.m               = 16U;
        p.m_max0          = 32U;
        p.ef_construction = 100U;
        p.ef_search       = 64U;
        p.seed            = 0x6200ULL + (uint64_t)mi;

        nanovec_hnsw_t h;
        CHECK(nanovec_hnsw_init(&h, dim, metrics[mi], 64U, &p) == NANOVEC_SUCCESS);

        for (size_t i = 0U; i < N; ++i) {
            CHECK(nanovec_hnsw_insert(&h, vids[i], vecs + i * dim) == NANOVEC_SUCCESS);
        }
        CHECK(nanovec_hnsw_insert(&h, vids[0], vecs) == NANOVEC_ERR_ALREADY_EXISTS);
        CHECK(h.node_count == N && h.live_count == N);
        CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);

        /* All per-node seq_locks must be even (unlocked) after build. */
        for (uint32_t i = 0U; i < h.node_count; ++i) {
            CHECK((h.nodes[i]->seq_lock & 1U) == 0U);
        }

        size_t hits = 0U;
        for (size_t q = 0U; q < Q; ++q) {
            nanovec_result_t truth[10], got[10];
            size_t           tn = 0U, gn = 0U;
            CHECK(nanovec_flat_search(
                      queries + q * dim, vecs, vids, N, dim, metrics[mi], K, truth, &tn
                  ) == NANOVEC_SUCCESS);
            CHECK(nanovec_hnsw_search(&h, queries + q * dim, K, 64U, got, &gn, NULL) ==
                  NANOVEC_SUCCESS);
            CHECK(tn == K && gn == K);
            hits += hnsw_count_hits(got, gn, truth, tn);
        }
        double recall = (double)hits / (double)(Q * K);
        CHECK(recall >= 0.95);
        nanovec_hnsw_destroy(&h);
    }

    /* 2. Concurrent multi-threaded HNSW build (4 threads) on N=1200 vectors. */
    nanovec_hnsw_params_t mp = nanovec_hnsw_params_default();
    mp.m               = 16U;
    mp.m_max0          = 32U;
    mp.ef_construction = 100U;
    mp.ef_search       = 64U;
    mp.seed            = 0x624D54ULL;

    nanovec_hnsw_t hmt;
    CHECK(nanovec_hnsw_init(&hmt, dim, NANOVEC_METRIC_L2, 16U, &mp) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_insert_batch_mt(&hmt, vids, vecs, N, 4U) == NANOVEC_SUCCESS);
    CHECK(hmt.node_count == N && hmt.live_count == N);
    CHECK(nanovec_hnsw_verify_topology(&hmt) == NANOVEC_SUCCESS);

    for (size_t i = 0U; i < N; ++i) {
        CHECK(nanovec_hnsw_contains(&hmt, vids[i]));
        CHECK((hmt.nodes[i]->seq_lock & 1U) == 0U);
    }

    size_t mt_hits = 0U;
    for (size_t q = 0U; q < Q; ++q) {
        nanovec_result_t truth[10], got[10];
        size_t           tn = 0U, gn = 0U;
        CHECK(nanovec_flat_search(
                  queries + q * dim, vecs, vids, N, dim, NANOVEC_METRIC_L2, K, truth, &tn
              ) == NANOVEC_SUCCESS);
        CHECK(nanovec_hnsw_search(&hmt, queries + q * dim, K, 64U, got, &gn, NULL) ==
              NANOVEC_SUCCESS);
        CHECK(tn == K && gn == K);
        mt_hits += hnsw_count_hits(got, gn, truth, tn);
    }
    double mt_recall = (double)mt_hits / (double)(Q * K);
    CHECK(mt_recall >= 0.95);

    (void)printf(
        "  [HNSW-Build MT-4T] N=%zu dim=%u M=%u | Recall@%u=%.1f%% | max_level=%d\n",
        N, dim, mp.m, K, mt_recall * 100.0, hmt.max_level
    );

    nanovec_hnsw_destroy(&hmt);
    free(vecs);
    free(vids);
    free(queries);
}

static void test_hnsw_degree_saturation_and_dynamic_pruning(void) {
    /*
     * Case A & B: Direct geometric proof that saturation re-runs heuristic diversity
     * pruning rather than naively evicting the farthest neighbor.
     */
    nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
    p.m      = 2U;
    p.m_max0 = 2U;

    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, 4U, NANOVEC_METRIC_L2, 8U, &p) == NANOVEC_SUCCESS);

    const float pts[4][4] = {
        { 0.0f, 0.0f, 0.0f, 0.0f}, /* 0: base */
        { 1.0f, 0.0f, 0.0f, 0.0f}, /* 1: +X close (d=1.0) */
        {-2.0f, 0.0f, 0.0f, 0.0f}, /* 2: -X bridge (d=4.0) */
        { 1.1f, 0.0f, 0.0f, 0.0f}  /* 3: +X redundant (d=1.21, occluded by 1) */
    };
    for (uint32_t i = 0U; i < 4U; ++i) {
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, pts[i], 0U, NULL) == NANOVEC_SUCCESS);
    }

    /* Case A: Node 0 saturated with {1, 2}. Adding closer-but-redundant 3 must preserve {1, 2}. */
    CHECK(nanovec_hnsw_connect_with_prune(&h, 0U, 1U, 0U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_connect_with_prune(&h, 0U, 2U, 0U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_connect_with_prune(&h, 0U, 3U, 0U) == NANOVEC_SUCCESS);
    uint16_t        deg  = 0U;
    const uint32_t *nbrs = nanovec_hnsw_node_neighbors(h.nodes[0], 0U, &deg);
    CHECK(deg == 2U && nbrs[0] == 1U && nbrs[1] == 2U);
    nanovec_hnsw_destroy(&h);

    /* Case B: Node 0 saturated with redundant {1, 3}. Adding farther diverse 2 must evict 3 -> {1, 2}. */
    CHECK(nanovec_hnsw_init(&h, 4U, NANOVEC_METRIC_L2, 8U, &p) == NANOVEC_SUCCESS);
    for (uint32_t i = 0U; i < 4U; ++i) {
        CHECK(nanovec_hnsw_register_node(&h, (uint64_t)i, pts[i], 0U, NULL) == NANOVEC_SUCCESS);
    }
    CHECK(nanovec_hnsw_connect_with_prune(&h, 0U, 1U, 0U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_connect_with_prune(&h, 0U, 3U, 0U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_connect_with_prune(&h, 0U, 2U, 0U) == NANOVEC_SUCCESS);
    nbrs = nanovec_hnsw_node_neighbors(h.nodes[0], 0U, &deg);
    CHECK(deg == 2U && nbrs[0] == 1U && nbrs[1] == 2U);

    /* Invalid-arg checks. */
    CHECK(nanovec_hnsw_connect_with_prune(&h, 0U, 0U, 0U) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_connect_with_prune(&h, 0U, 1U, 1U) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_connect_with_prune(NULL, 0U, 1U, 0U) == NANOVEC_ERR_INVALID_ARG);
    nanovec_hnsw_destroy(&h);

    /*
     * Case C: Clustered multi-modal stress test with tight degree cap (M=6, m_max0=12)
     * across 8 well-separated clusters (N=800): verifies heavy degree saturation triggers
     * heuristic pruning while preserving inter-cluster bridges and high Recall@10.
     */
    const uint16_t dim = 16U;
    const size_t   N   = 800U;
    const size_t   Q   = 24U;
    const uint32_t K   = 10U;

    float    *vecs    = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids    = (uint64_t *)malloc(N * sizeof(uint64_t));
    float    *queries = (float *)malloc(Q * (size_t)dim * sizeof(float));
    CHECK(vecs != NULL && vids != NULL && queries != NULL);

    uint64_t rng = 0x63635052554E45ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = (uint64_t)i;
        uint32_t c = (uint32_t)(i % 8U);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = (float)raw * 0.002f + ((d == c) ? 10.0f : 0.0f);
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        uint32_t c = (uint32_t)(q % 8U);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            queries[q * dim + d] = (float)raw * 0.002f + ((d == c) ? 10.0f : 0.0f);
        }
    }

    nanovec_hnsw_params_t tp = nanovec_hnsw_params_default();
    tp.m               = 6U;
    tp.m_max0          = 12U;
    tp.ef_construction = 80U;
    tp.ef_search       = 48U;
    tp.seed            = 0x630001ULL;

    CHECK(nanovec_hnsw_init(&h, dim, NANOVEC_METRIC_L2, N, &tp) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_insert_batch_mt(&h, vids, vecs, N, 4U) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);

    size_t hits = 0U;
    for (size_t q = 0U; q < Q; ++q) {
        nanovec_result_t truth[10], got[10];
        size_t           tn = 0U, gn = 0U;
        CHECK(nanovec_flat_search(
                  queries + q * dim, vecs, vids, N, dim, NANOVEC_METRIC_L2, K, truth, &tn
              ) == NANOVEC_SUCCESS);
        CHECK(nanovec_hnsw_search(&h, queries + q * dim, K, 48U, got, &gn, NULL) == NANOVEC_SUCCESS);
        CHECK(tn == K && gn == K);
        hits += hnsw_count_hits(got, gn, truth, tn);
    }
    double recall = (double)hits / (double)(Q * K);
    CHECK(recall >= 0.92);

    nanovec_hnsw_destroy(&h);
    free(vecs);
    free(vids);
    free(queries);
}

typedef struct hnsw_rw_writer_arg {
    nanovec_hnsw_t *hnsw;
    const float    *vecs;
    const uint64_t *vids;
    uint16_t        dim;
    size_t          start;
    size_t          count;
    nanovec_status_t status;
} hnsw_rw_writer_arg_t;

typedef struct hnsw_rw_reader_arg {
    const nanovec_hnsw_t *hnsw;
    const float          *vecs;
    const uint64_t       *vids;
    const float          *queries;
    uint16_t              dim;
    size_t                num_queries;
    size_t                total_n;
    uint64_t              base_vid;
    int                  *writers_done;
    size_t                searches_run;
    size_t                lookups_run;
    nanovec_status_t      status;
} hnsw_rw_reader_arg_t;

static void *hnsw_rw_writer_main(void *arg) {
    hnsw_rw_writer_arg_t *w = (hnsw_rw_writer_arg_t *)arg;
    for (size_t i = 0U; i < w->count; ++i) {
        size_t           idx = w->start + i;
        nanovec_status_t st  = nanovec_hnsw_insert(
            w->hnsw, w->vids[idx], w->vecs + idx * (size_t)w->dim
        );
        if (st != NANOVEC_SUCCESS) {
            w->status = st;
            return NULL;
        }
    }
    w->status = NANOVEC_SUCCESS;
    return NULL;
}

static void *hnsw_rw_reader_main(void *arg) {
    hnsw_rw_reader_arg_t *r = (hnsw_rw_reader_arg_t *)arg;
    nanovec_result_t      res[10];
    float                 fetched[32];
    uint32_t              prev_count = 0U;

    for (size_t iter = 0U;; ++iter) {
        uint32_t cur_count = nanovec_hnsw_node_count(r->hnsw);
        if (cur_count < prev_count) {
            r->status = NANOVEC_ERR_CORRUPT;
            return NULL;
        }
        prev_count = cur_count;

        const float *q  = r->queries + (iter % r->num_queries) * (size_t)r->dim;
        size_t       gn = 0U;
        nanovec_status_t st = nanovec_hnsw_search(r->hnsw, q, 10U, 48U, res, &gn, NULL);
        if (st != NANOVEC_SUCCESS) {
            r->status = st;
            return NULL;
        }
        for (size_t k = 0U; k < gn; ++k) {
            if (res[k].id < r->base_vid ||
                res[k].id >= r->base_vid + (uint64_t)r->total_n * 3ULL ||
                !isfinite(res[k].distance) || res[k].distance < 0.0f) {
                r->status = NANOVEC_ERR_CORRUPT;
                return NULL;
            }
            if (k > 0U && res[k - 1U].distance > res[k].distance) {
                r->status = NANOVEC_ERR_CORRUPT;
                return NULL;
            }
        }
        r->searches_run++;

        /* Concurrent lock-free VID lookup & vector read across growing id_map and vectors. */
        size_t   probe_idx = (iter * 17U) % r->total_n;
        uint64_t probe_vid = r->vids[probe_idx];
        if (nanovec_hnsw_contains(r->hnsw, probe_vid)) {
            st = nanovec_hnsw_get_vector_by_vid(r->hnsw, probe_vid, fetched);
            if (st != NANOVEC_SUCCESS ||
                memcmp(fetched, r->vecs + probe_idx * (size_t)r->dim, (size_t)r->dim * sizeof(float)) != 0) {
                r->status = NANOVEC_ERR_CORRUPT;
                return NULL;
            }
        }
        r->lookups_run++;

        if (__atomic_load_n(r->writers_done, __ATOMIC_ACQUIRE) != 0 && iter >= 64U) {
            break;
        }
    }

    r->status = NANOVEC_SUCCESS;
    return NULL;
}

static void test_hnsw_epoch_reclamation_and_concurrent_rw(void) {
    /* 1. Direct EBR pinning test: retired buffers stay alive until pinned reader exits. */
    const uint16_t dim = 16U;
    nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
    p.m               = 8U;
    p.m_max0          = 16U;
    p.ef_construction = 48U;
    p.ef_search       = 32U;
    p.seed            = 0x640001ULL;

    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, dim, NANOVEC_METRIC_L2, 8U, &p) == NANOVEC_SUCCESS);

    float vec[16];
    memset(vec, 0, sizeof(vec));
    for (uint32_t i = 0U; i < 8U; ++i) {
        vec[0] = (float)i;
        CHECK(nanovec_hnsw_insert(&h, 100ULL + (uint64_t)i, vec) == NANOVEC_SUCCESS);
    }

    const uint8_t *pinned_vecs = h.vectors;
    uint64_t       tok         = nanovec_hnsw_read_enter(&h);

    /* Insert 120 more nodes, forcing 8->16->32->64->128 reserve()s and map rehashes. */
    for (uint32_t i = 8U; i < 128U; ++i) {
        vec[0] = (float)i;
        CHECK(nanovec_hnsw_insert(&h, 100ULL + (uint64_t)i, vec) == NANOVEC_SUCCESS);
    }
    CHECK(h.vectors != pinned_vecs);
    CHECK(h.retired_count > 0U);
    /* Pinned reader can still safely read node 5's vector from the retired old buffer. */
    float v5 = 0.0f;
    memcpy(&v5, pinned_vecs + 5U * h.vec_stride_bytes, sizeof(float));
    CHECK(fabsf(v5 - 5.0f) < 1e-6f);

    nanovec_hnsw_read_exit(&h, tok);
    size_t freed = nanovec_hnsw_reclaim(&h);
    CHECK(freed > 0U && h.retired_count == 0U && h.retired_list == NULL);
    nanovec_hnsw_destroy(&h);

    /* 2. Full concurrent 2-writer + 4-reader stress test with dynamic growth from cap=8. */
    const uint16_t rw_dim  = 32U;
    const size_t   N       = 1600U;
    const size_t   Q       = 24U;
    const uint32_t K       = 10U;
    const uint64_t base_v  = 50000ULL;

    float    *vecs    = (float *)malloc(N * (size_t)rw_dim * sizeof(float));
    uint64_t *vids    = (uint64_t *)malloc(N * sizeof(uint64_t));
    float    *queries = (float *)malloc(Q * (size_t)rw_dim * sizeof(float));
    CHECK(vecs != NULL && vids != NULL && queries != NULL);

    uint64_t rng = 0x64644C4F434B4652ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = base_v + (uint64_t)i * 3ULL;
        for (uint16_t d = 0U; d < rw_dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            vecs[i * rw_dim + d] = (float)raw * 0.005f;
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        for (uint16_t d = 0U; d < rw_dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            queries[q * rw_dim + d] = (float)raw * 0.005f;
        }
    }

    nanovec_hnsw_params_t rwp = nanovec_hnsw_params_default();
    rwp.m               = 16U;
    rwp.m_max0          = 32U;
    rwp.ef_construction = 96U;
    rwp.ef_search       = 48U;
    rwp.seed            = 0x645257ULL;

    /* Deliberately tiny initial_capacity=8 to trigger live reallocations during search. */
    CHECK(nanovec_hnsw_init(&h, rw_dim, NANOVEC_METRIC_L2, 8U, &rwp) == NANOVEC_SUCCESS);
    /* Seed 1st node so readers immediately start traversing a live non-empty graph. */
    CHECK(nanovec_hnsw_insert(&h, vids[0], vecs) == NANOVEC_SUCCESS);

    int                  writers_done = 0;
    hnsw_rw_writer_arg_t writers[2];
    pthread_t            wthreads[2];
    size_t               rem = N - 1U;
    size_t               w0  = rem / 2U;

    writers[0].hnsw   = &h;
    writers[0].vecs   = vecs;
    writers[0].vids   = vids;
    writers[0].dim    = rw_dim;
    writers[0].start  = 1U;
    writers[0].count  = w0;
    writers[0].status = NANOVEC_SUCCESS;

    writers[1].hnsw   = &h;
    writers[1].vecs   = vecs;
    writers[1].vids   = vids;
    writers[1].dim    = rw_dim;
    writers[1].start  = 1U + w0;
    writers[1].count  = rem - w0;
    writers[1].status = NANOVEC_SUCCESS;

    hnsw_rw_reader_arg_t readers[4];
    pthread_t            rthreads[4];
    for (int r = 0; r < 4; ++r) {
        readers[r].hnsw         = &h;
        readers[r].vecs         = vecs;
        readers[r].vids         = vids;
        readers[r].queries      = queries;
        readers[r].dim          = rw_dim;
        readers[r].num_queries  = Q;
        readers[r].total_n      = N;
        readers[r].base_vid     = base_v;
        readers[r].writers_done = &writers_done;
        readers[r].searches_run = 0U;
        readers[r].lookups_run  = 0U;
        readers[r].status       = NANOVEC_SUCCESS;
        CHECK(pthread_create(&rthreads[r], NULL, hnsw_rw_reader_main, &readers[r]) == 0);
    }
    for (int w = 0; w < 2; ++w) {
        CHECK(pthread_create(&wthreads[w], NULL, hnsw_rw_writer_main, &writers[w]) == 0);
    }

    for (int w = 0; w < 2; ++w) {
        CHECK(pthread_join(wthreads[w], NULL) == 0);
        CHECK(writers[w].status == NANOVEC_SUCCESS);
    }
    __atomic_store_n(&writers_done, 1, __ATOMIC_RELEASE);

    size_t total_searches = 0U;
    for (int r = 0; r < 4; ++r) {
        CHECK(pthread_join(rthreads[r], NULL) == 0);
        CHECK(readers[r].status == NANOVEC_SUCCESS);
        CHECK(readers[r].searches_run > 0U && readers[r].lookups_run > 0U);
        total_searches += readers[r].searches_run;
    }

    /* Reclaim any remaining retired growth buffers once readers finish. */
    (void)nanovec_hnsw_reclaim(&h);
    CHECK(h.retired_count == 0U && h.retired_list == NULL);
    CHECK(nanovec_hnsw_node_count(&h) == N && nanovec_hnsw_live_count(&h) == N);
    CHECK(nanovec_hnsw_verify_topology(&h) == NANOVEC_SUCCESS);

    /* Verify every vector and check final Recall@10 >= 95%. */
    float fetched[32];
    for (size_t i = 0U; i < N; ++i) {
        CHECK(nanovec_hnsw_get_vector_by_vid(&h, vids[i], fetched) == NANOVEC_SUCCESS);
        CHECK(memcmp(fetched, vecs + i * rw_dim, (size_t)rw_dim * sizeof(float)) == 0);
    }
    CHECK(nanovec_hnsw_get_vector_by_vid(&h, 99999999ULL, fetched) == NANOVEC_ERR_NOT_FOUND);

    size_t hits = 0U;
    for (size_t q = 0U; q < Q; ++q) {
        nanovec_result_t truth[10], got[10];
        size_t           tn = 0U, gn = 0U;
        CHECK(nanovec_flat_search(
                  queries + q * rw_dim, vecs, vids, N, rw_dim, NANOVEC_METRIC_L2, K, truth, &tn
              ) == NANOVEC_SUCCESS);
        CHECK(nanovec_hnsw_search(&h, queries + q * rw_dim, K, 64U, got, &gn, NULL) ==
              NANOVEC_SUCCESS);
        CHECK(tn == K && gn == K);
        hits += hnsw_count_hits(got, gn, truth, tn);
    }
    double recall = (double)hits / (double)(Q * K);
    CHECK(recall >= 0.95);

    (void)printf(
        "  [HNSW-LockFree RW] 2W+4R cap=8->%u | %zu live searches | Recall@%u=%.1f%%\n",
        h.capacity, total_searches, K, recall * 100.0
    );

    nanovec_hnsw_destroy(&h);
    free(vecs);
    free(vids);
    free(queries);
}

static void test_hnsw_contiguous_serialization_and_nvec(void) {
    const uint16_t dim = 32U;
    const size_t   N   = 600U;
    const size_t   Q   = 16U;
    const uint32_t K   = 10U;

    float    *vecs    = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids    = (uint64_t *)malloc(N * sizeof(uint64_t));
    float    *queries = (float *)malloc(Q * (size_t)dim * sizeof(float));
    CHECK(vecs != NULL && vids != NULL && queries != NULL);

    uint64_t rng = 0x656553455249414CULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 80000ULL + (uint64_t)i * 7ULL;
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = (float)raw * 0.005f;
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            queries[q * dim + d] = (float)raw * 0.005f;
        }
    }

    nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
    p.m               = 12U;
    p.m_max0          = 24U;
    p.ef_construction = 96U;
    p.ef_search       = 48U;
    p.seed            = 0x650001ULL;

    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, dim, NANOVEC_METRIC_L2, 64U, &p) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_insert_batch_mt(&h, vids, vecs, N, 4U) == NANOVEC_SUCCESS);

    /* Mark 50 nodes tombstoned directly in the bitset + live_count to test tombstone persistence. */
    for (uint32_t i = 0U; i < 50U; ++i) {
        uint32_t nid = i * 11U;
        h.tombstones[nid >> 3] |= (uint8_t)(1U << (nid & 7U));
        h.nodes[nid]->flags    |= NANOVEC_HNSW_NODE_FLAG_TOMBSTONE;
        h.live_count--;
    }
    CHECK(h.live_count == N - 50U);

    /* 1. Self-contained contiguous block (include_vectors = true). */
    size_t sz_with_vecs = nanovec_hnsw_serialized_size(&h, true);
    size_t sz_graph_only = nanovec_hnsw_serialized_size(&h, false);
    CHECK(sz_with_vecs > sz_graph_only);
    CHECK((sz_with_vecs % NANOVEC_CACHE_LINE) == 0U);
    CHECK((sz_graph_only % NANOVEC_CACHE_LINE) == 0U);

    uint8_t *buf = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, sz_with_vecs);
    CHECK(buf != NULL);
    size_t written = 0U;
    CHECK(nanovec_hnsw_serialize(&h, true, buf, sz_with_vecs, &written) == NANOVEC_SUCCESS);
    CHECK(written == sz_with_vecs);

    /* Inspect serialized header & 64B offsets. */
    nanovec_hnsw_ser_header_t shdr;
    memcpy(&shdr, buf, sizeof(shdr));
    CHECK(nanovec_le32toh(shdr.magic) == NANOVEC_HNSW_SER_MAGIC);
    CHECK(nanovec_le32toh(shdr.node_count) == N);
    CHECK(nanovec_le32toh(shdr.live_count) == N - 50U);
    CHECK((nanovec_le64toh(shdr.vectors_offset) % NANOVEC_CACHE_LINE) == 0U);
    CHECK((nanovec_le64toh(shdr.tombstones_offset) % NANOVEC_CACHE_LINE) == 0U);
    CHECK((nanovec_le64toh(shdr.node_offsets_offset) % NANOVEC_CACHE_LINE) == 0U);
    CHECK((nanovec_le64toh(shdr.nodes_data_offset) % NANOVEC_CACHE_LINE) == 0U);

    /* Deserialize and verify structural & search equivalence. */
    nanovec_hnsw_t h2;
    CHECK(nanovec_hnsw_deserialize(buf, written, NULL, 0U, &h2) == NANOVEC_SUCCESS);
    CHECK(h2.node_count == h.node_count && h2.live_count == h.live_count);
    CHECK(h2.entry_point == h.entry_point && h2.max_level == h.max_level);
    CHECK(nanovec_hnsw_verify_topology(&h2) == NANOVEC_SUCCESS);

    for (uint32_t i = 0U; i < 50U; ++i) {
        CHECK(nanovec_hnsw_is_tombstone(&h2, i * 11U));
    }

    for (size_t q = 0U; q < Q; ++q) {
        nanovec_result_t r1[10], r2[10];
        size_t           n1 = 0U, n2 = 0U;
        CHECK(nanovec_hnsw_search(&h, queries + q * dim, K, 48U, r1, &n1, NULL) == NANOVEC_SUCCESS);
        CHECK(nanovec_hnsw_search(&h2, queries + q * dim, K, 48U, r2, &n2, NULL) == NANOVEC_SUCCESS);
        CHECK(n1 == K && n2 == K);
        for (size_t k = 0U; k < K; ++k) {
            CHECK(r1[k].id == r2[k].id && r1[k].distance == r2[k].distance);
        }
    }

    /* Post-deserialization incremental insert works cleanly. */
    float extra_vec[32];
    memset(extra_vec, 0, sizeof(extra_vec));
    extra_vec[0] = 42.0f;
    CHECK(nanovec_hnsw_insert(&h2, 999999ULL, extra_vec) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_contains(&h2, 999999ULL));
    CHECK(nanovec_hnsw_verify_topology(&h2) == NANOVEC_SUCCESS);
    nanovec_hnsw_destroy(&h2);

    /* 2. Graph-only block + external vectors. */
    uint8_t *gbuf = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, sz_graph_only);
    CHECK(gbuf != NULL);
    size_t gwritten = 0U;
    CHECK(nanovec_hnsw_serialize(&h, false, gbuf, sz_graph_only, &gwritten) == NANOVEC_SUCCESS);
    CHECK(gwritten == sz_graph_only);

    nanovec_hnsw_t h3;
    CHECK(nanovec_hnsw_deserialize(gbuf, gwritten, NULL, 0U, &h3) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_deserialize(
              gbuf, gwritten, h.vectors, (size_t)h.node_count * h.vec_stride_bytes, &h3
          ) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_verify_topology(&h3) == NANOVEC_SUCCESS);
    nanovec_result_t r1[10], r3[10];
    size_t           n1 = 0U, n3 = 0U;
    CHECK(nanovec_hnsw_search(&h, queries, K, 48U, r1, &n1, NULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_search(&h3, queries, K, 48U, r3, &n3, NULL) == NANOVEC_SUCCESS);
    for (size_t k = 0U; k < K; ++k) {
        CHECK(r1[k].id == r3[k].id && r1[k].distance == r3[k].distance);
    }
    nanovec_hnsw_destroy(&h3);
    nanovec_aligned_free(gbuf);

    /* 3. Corruption detection checks (payload CRC, header CRC, magic, truncation). */
    nanovec_hnsw_t bad_h;
    CHECK(nanovec_hnsw_deserialize(buf, written - 1U, NULL, 0U, &bad_h) == NANOVEC_ERR_CORRUPT);
    buf[written - 5U] ^= 0xFFU;
    CHECK(nanovec_hnsw_deserialize(buf, written, NULL, 0U, &bad_h) == NANOVEC_ERR_CORRUPT);
    buf[written - 5U] ^= 0xFFU;
    buf[16] ^= 0x01U; /* Corrupt header field -> header CRC mismatch */
    CHECK(nanovec_hnsw_deserialize(buf, written, NULL, 0U, &bad_h) == NANOVEC_ERR_CORRUPT);
    buf[16] ^= 0x01U;
    buf[0] ^= 0xFFU; /* Bad magic */
    CHECK(nanovec_hnsw_deserialize(buf, written, NULL, 0U, &bad_h) == NANOVEC_ERR_CORRUPT);
    nanovec_aligned_free(buf);

    /* 4. Full .nvec file save/load round-trip. */
    const char *nvec_path = "/tmp/nanovec_phase65_hnsw.nvec";
    (void)unlink(nvec_path);
    CHECK(nanovec_hnsw_save_nvec(&h, nvec_path) == NANOVEC_SUCCESS);

    nanovec_hnsw_t h_file;
    CHECK(nanovec_hnsw_load_nvec(nvec_path, &h_file) == NANOVEC_SUCCESS);
    CHECK(h_file.node_count == h.node_count && h_file.live_count == h.live_count);
    CHECK(nanovec_hnsw_verify_topology(&h_file) == NANOVEC_SUCCESS);
    for (size_t q = 0U; q < Q; ++q) {
        nanovec_result_t rf[10];
        size_t           nf = 0U;
        CHECK(nanovec_hnsw_search(&h, queries + q * dim, K, 48U, r1, &n1, NULL) == NANOVEC_SUCCESS);
        CHECK(nanovec_hnsw_search(&h_file, queries + q * dim, K, 48U, rf, &nf, NULL) ==
              NANOVEC_SUCCESS);
        CHECK(n1 == K && nf == K);
        for (size_t k = 0U; k < K; ++k) {
            CHECK(r1[k].id == rf[k].id && r1[k].distance == rf[k].distance);
        }
    }
    nanovec_hnsw_destroy(&h_file);
    (void)unlink(nvec_path);
    nanovec_hnsw_destroy(&h);

    /* 5. Empty HNSW graph serialize/deserialize round-trip. */
    nanovec_hnsw_t hempty, hempty2;
    CHECK(nanovec_hnsw_init(&hempty, dim, NANOVEC_METRIC_COSINE, 16U, &p) == NANOVEC_SUCCESS);
    size_t esz = nanovec_hnsw_serialized_size(&hempty, true);
    CHECK(esz == NANOVEC_HNSW_SER_HDR_SIZE);
    uint8_t *ebuf = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, esz);
    CHECK(ebuf != NULL);
    CHECK(nanovec_hnsw_serialize(&hempty, true, ebuf, esz, &written) == NANOVEC_SUCCESS);
    CHECK(written == esz);
    CHECK(nanovec_hnsw_deserialize(ebuf, written, NULL, 0U, &hempty2) == NANOVEC_SUCCESS);
    CHECK(hempty2.node_count == 0U && hempty2.entry_point == NANOVEC_HNSW_INVALID_NODE &&
          hempty2.max_level == -1);
    CHECK(nanovec_hnsw_verify_topology(&hempty2) == NANOVEC_SUCCESS);
    nanovec_aligned_free(ebuf);
    nanovec_hnsw_destroy(&hempty2);
    nanovec_hnsw_destroy(&hempty);

    free(vecs);
    free(vids);
    free(queries);
}

typedef struct hnsw_overlay_reader_ctx {
    const nanovec_hnsw_t   *hnsw;
    const float            *queries;
    size_t                  query_count;
    uint16_t                dim;
    uint32_t                top_k;
    uint32_t                ef_search;
    const nanovec_result_t *ref_results;
    uint32_t                iters;
    pthread_t               thread;
    nanovec_status_t        status;
} hnsw_overlay_reader_ctx_t;

static void *hnsw_overlay_reader_main(void *arg) {
    hnsw_overlay_reader_ctx_t *ctx = (hnsw_overlay_reader_ctx_t *)arg;
    nanovec_result_t           res[10];
    for (uint32_t it = 0U; it < ctx->iters; ++it) {
        size_t q = (size_t)it % ctx->query_count;
        size_t n = 0U;
        nanovec_status_t st = nanovec_hnsw_search(
            ctx->hnsw,
            ctx->queries + q * (size_t)ctx->dim,
            ctx->top_k,
            ctx->ef_search,
            res,
            &n,
            NULL
        );
        if (st != NANOVEC_SUCCESS || n != (size_t)ctx->top_k) {
            ctx->status = (st != NANOVEC_SUCCESS) ? st : NANOVEC_ERR_CORRUPT;
            return NULL;
        }
        const nanovec_result_t *ref = ctx->ref_results + q * (size_t)ctx->top_k;
        for (size_t k = 0U; k < (size_t)ctx->top_k; ++k) {
            if (res[k].id != ref[k].id || res[k].distance != ref[k].distance) {
                ctx->status = NANOVEC_ERR_CORRUPT;
                return NULL;
            }
        }
    }
    ctx->status = NANOVEC_SUCCESS;
    return NULL;
}

static double hnsw_elapsed_us(const struct timespec *t0, const struct timespec *t1) {
    double ds = (double)(t1->tv_sec - t0->tv_sec) * 1e6;
    double dn = (double)(t1->tv_nsec - t0->tv_nsec) * 1e-3;
    return ds + dn;
}

static void test_hnsw_zero_copy_mmap_overlay(void) {
    const uint16_t dim = 32U;
    const size_t   N   = 2000U;
    const size_t   Q   = 24U;
    const uint32_t K   = 10U;

    float    *vecs    = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids    = (uint64_t *)malloc(N * sizeof(uint64_t));
    float    *queries = (float *)malloc(Q * (size_t)dim * sizeof(float));
    CHECK(vecs != NULL && vids != NULL && queries != NULL);

    uint64_t rng = 0x66664D4D41504F56ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 100000ULL + (uint64_t)i * 5ULL;
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = (float)raw * 0.005f;
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(hnsw_test_rng(&rng) % 2001ULL) - 1000;
            queries[q * dim + d] = (float)raw * 0.005f;
        }
    }

    nanovec_hnsw_params_t p = nanovec_hnsw_params_default();
    p.m               = 16U;
    p.m_max0          = 32U;
    p.ef_construction = 96U;
    p.ef_search       = 64U;
    p.seed            = 0x660001ULL;

    nanovec_hnsw_t h;
    CHECK(nanovec_hnsw_init(&h, dim, NANOVEC_METRIC_L2, 64U, &p) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_insert_batch_mt(&h, vids, vecs, N, 4U) == NANOVEC_SUCCESS);

    /* Tombstone 80 nodes to verify zero-copy tombstone bitset overlay. */
    for (uint32_t i = 0U; i < 80U; ++i) {
        uint32_t nid = i * 23U;
        h.tombstones[nid >> 3] |= (uint8_t)(1U << (nid & 7U));
        h.nodes[nid]->flags    |= NANOVEC_HNSW_NODE_FLAG_TOMBSTONE;
        h.live_count--;
    }
    CHECK(h.live_count == N - 80U);

    /* Record baseline search results & stats across all Q queries. */
    nanovec_result_t            *ref_res   = (nanovec_result_t *)malloc(Q * K * sizeof(*ref_res));
    nanovec_hnsw_search_stats_t *ref_stats =
        (nanovec_hnsw_search_stats_t *)malloc(Q * sizeof(*ref_stats));
    CHECK(ref_res != NULL && ref_stats != NULL);
    for (size_t q = 0U; q < Q; ++q) {
        size_t n = 0U;
        CHECK(nanovec_hnsw_search(
                  &h, queries + q * dim, K, 64U, ref_res + q * K, &n, &ref_stats[q]
              ) == NANOVEC_SUCCESS);
        CHECK(n == K);
    }

    const char *nvec_path = "/tmp/nanovec_phase66_hnsw.nvec";
    (void)unlink(nvec_path);
    CHECK(nanovec_hnsw_save_nvec(&h, nvec_path) == NANOVEC_SUCCESS);

    /* 1. Time zero-copy open_mmap + 1st search (fast path verify_payload_crc=false). */
    nanovec_hnsw_t  h_mmap;
    nanovec_result_t first_res[10];
    size_t           first_n = 0U;
    struct timespec  t0, t1, t2;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &t0) == 0);
    CHECK(nanovec_hnsw_open_mmap(nvec_path, false, &h_mmap) == NANOVEC_SUCCESS);
    CHECK(clock_gettime(CLOCK_MONOTONIC, &t1) == 0);
    CHECK(nanovec_hnsw_search(&h_mmap, queries, K, 64U, first_res, &first_n, NULL) ==
          NANOVEC_SUCCESS);
    CHECK(clock_gettime(CLOCK_MONOTONIC, &t2) == 0);

    double open_us      = hnsw_elapsed_us(&t0, &t1);
    double open_srch_us = hnsw_elapsed_us(&t0, &t2);
    (void)printf(
        "  [HNSW-ZeroCopy mmap] N=%zu dim=%u M=%u | open=%.1f us | open+1st_search=%.1f us\n",
        N, (unsigned)dim, (unsigned)p.m, open_us, open_srch_us
    );
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    CHECK(open_us < 1000.0 && open_srch_us < 1000.0);
#endif
    CHECK(first_n == K);
    for (size_t k = 0U; k < K; ++k) {
        CHECK(first_res[k].id == ref_res[k].id && first_res[k].distance == ref_res[k].distance);
    }

    /* 2. Zero-copy ownership & alignment invariants. */
    CHECK(nanovec_hnsw_is_overlaid(&h_mmap));
    CHECK(!h_mmap.owns_mem && h_mmap.owns_mmap && h_mmap.initialized);
    CHECK(h_mmap.nodes == NULL && h_mmap.node_chunks == NULL && h_mmap.id_map == NULL);
    CHECK(h_mmap.node_count == h.node_count && h_mmap.live_count == h.live_count);
    CHECK(h_mmap.entry_point == h.entry_point && h_mmap.max_level == h.max_level);

    const uint8_t *mstart = h_mmap.mmap_handle.base;
    const uint8_t *mend   = mstart + h_mmap.mmap_handle.mapped_len;
    CHECK((const uint8_t *)h_mmap.vectors >= mstart && (const uint8_t *)h_mmap.vectors < mend);
    CHECK((const uint8_t *)h_mmap.tombstones >= mstart && (const uint8_t *)h_mmap.tombstones < mend);
    CHECK((const uint8_t *)h_mmap.flat_graph_buf >= mstart &&
          (const uint8_t *)h_mmap.flat_graph_buf < mend);
    CHECK(((uintptr_t)h_mmap.vectors & (NANOVEC_CACHE_LINE - 1U)) == 0U);
    CHECK(((uintptr_t)h_mmap.tombstones & (NANOVEC_CACHE_LINE - 1U)) == 0U);
    CHECK(((uintptr_t)h_mmap.flat_graph_buf & (NANOVEC_CACHE_LINE - 1U)) == 0U);

    for (uint32_t i = 0U; i < h_mmap.node_count; ++i) {
        const nanovec_hnsw_node_t *nd = nanovec_hnsw_get_node(&h_mmap, i);
        CHECK(nd != NULL);
        CHECK(((uintptr_t)nd & (NANOVEC_CACHE_LINE - 1U)) == 0U);
        CHECK((const uint8_t *)nd >= mstart && (const uint8_t *)nd < mend);
    }

    /* 3. Bit-for-bit search parity, stats parity, topology verify, tombstones, VID lookup. */
    CHECK(nanovec_hnsw_verify_topology(&h_mmap) == NANOVEC_SUCCESS);
    for (size_t q = 0U; q < Q; ++q) {
        nanovec_result_t            res[10];
        nanovec_hnsw_search_stats_t st;
        size_t                      n = 0U;
        CHECK(nanovec_hnsw_search(&h_mmap, queries + q * dim, K, 64U, res, &n, &st) ==
              NANOVEC_SUCCESS);
        CHECK(n == K);
        CHECK(st.upper_hops == ref_stats[q].upper_hops &&
              st.layer0_hops == ref_stats[q].layer0_hops &&
              st.dist_evals == ref_stats[q].dist_evals);
        for (size_t k = 0U; k < K; ++k) {
            CHECK(res[k].id == ref_res[q * K + k].id &&
                  res[k].distance == ref_res[q * K + k].distance);
        }
    }

    for (uint32_t i = 0U; i < 80U; ++i) {
        uint32_t nid      = i * 23U;
        uint64_t dead_vid = h.nodes[nid]->vid;
        CHECK(nanovec_hnsw_is_tombstone(&h_mmap, nid));
        CHECK(!nanovec_hnsw_contains(&h_mmap, dead_vid));
        CHECK(nanovec_hnsw_find_node(&h_mmap, dead_vid) == NANOVEC_HNSW_INVALID_NODE);
    }
    float       fetched[32];
    uint64_t    live_vid = h.nodes[1]->vid;
    const void *live_vec = nanovec_hnsw_get_vector(&h, 1U);
    CHECK(live_vec != NULL);
    CHECK(nanovec_hnsw_contains(&h_mmap, live_vid));
    CHECK(nanovec_hnsw_find_node(&h_mmap, live_vid) == 1U);
    CHECK(nanovec_hnsw_get_vector_by_vid(&h_mmap, live_vid, fetched) == NANOVEC_SUCCESS);
    CHECK(memcmp(fetched, live_vec, (size_t)dim * sizeof(float)) == 0);
    CHECK(!nanovec_hnsw_contains(&h_mmap, 0xDEADBEEFULL));
    CHECK(nanovec_hnsw_get_vector_by_vid(&h_mmap, 0xDEADBEEFULL, fetched) == NANOVEC_ERR_NOT_FOUND);

    /* 4. Read-only mutation guards must reject writes on overlaid handle. */
    CHECK(nanovec_hnsw_insert(&h_mmap, 777777ULL, vecs) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_reserve(&h_mmap, 4096U) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_link_add(&h_mmap, 0U, 1U, 0U) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_connect_with_prune(&h_mmap, 0U, 1U, 0U) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_hnsw_insert_batch_mt(&h_mmap, vids, vecs, 1U, 2U) == NANOVEC_ERR_INVALID_ARG);

    /* 5. Concurrent multi-threaded read stress on overlaid mmap handle. */
    hnsw_overlay_reader_ctx_t readers[4];
    for (int t = 0; t < 4; ++t) {
        readers[t].hnsw        = &h_mmap;
        readers[t].queries     = queries;
        readers[t].query_count = Q;
        readers[t].dim         = dim;
        readers[t].top_k       = K;
        readers[t].ef_search   = 64U;
        readers[t].ref_results = ref_res;
        readers[t].iters       = 64U;
        readers[t].status      = NANOVEC_ERR_INTERNAL;
        CHECK(pthread_create(&readers[t].thread, NULL, hnsw_overlay_reader_main, &readers[t]) == 0);
    }
    for (int t = 0; t < 4; ++t) {
        CHECK(pthread_join(readers[t].thread, NULL) == 0);
        CHECK(readers[t].status == NANOVEC_SUCCESS);
    }

    nanovec_hnsw_destroy(&h_mmap);
    CHECK(!h_mmap.initialized && h_mmap.mmap_handle.base == NULL);

    /* 6. Caller-owned mmap attachment (both verify_payload_crc=false and true). */
    nanovec_mmap_t map;
    CHECK(nanovec_mmap_open_nvec(nvec_path, NULL, 0U, true, false, &map) == NANOVEC_SUCCESS);
    for (int vpass = 0; vpass < 2; ++vpass) {
        nanovec_hnsw_t h_att;
        CHECK(nanovec_hnsw_attach_mmap(&map, vpass != 0, &h_att) == NANOVEC_SUCCESS);
        CHECK(nanovec_hnsw_is_overlaid(&h_att) && !h_att.owns_mmap && !h_att.owns_mem);
        nanovec_result_t r_att[10];
        size_t           n_att = 0U;
        CHECK(nanovec_hnsw_search(&h_att, queries, K, 64U, r_att, &n_att, NULL) == NANOVEC_SUCCESS);
        CHECK(n_att == K);
        for (size_t k = 0U; k < K; ++k) {
            CHECK(r_att[k].id == ref_res[k].id && r_att[k].distance == ref_res[k].distance);
        }
        nanovec_hnsw_destroy(&h_att);
        CHECK(map.base != NULL); /* Caller retains ownership of map. */
    }
    CHECK(nanovec_mmap_close(&map) == NANOVEC_SUCCESS);

    /* 7. Self-contained HSWG buffer overlay + alignment & corruption checks. */
    size_t   s_sz = nanovec_hnsw_serialized_size(&h, true);
    uint8_t *sbuf = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, s_sz + 64U);
    CHECK(sbuf != NULL);
    size_t written = 0U;
    CHECK(nanovec_hnsw_serialize(&h, true, sbuf, s_sz, &written) == NANOVEC_SUCCESS);
    CHECK(written == s_sz);

    /* Misaligned buffer must be rejected. */
    memmove(sbuf + 1U, sbuf, s_sz);
    nanovec_hnsw_t h_ov;
    CHECK(nanovec_hnsw_overlay(sbuf + 1U, s_sz, NULL, 0U, false, &h_ov) == NANOVEC_ERR_INVALID_ARG);
    memmove(sbuf, sbuf + 1U, s_sz);

    CHECK(nanovec_hnsw_overlay(sbuf, s_sz, NULL, 0U, true, &h_ov) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_is_overlaid(&h_ov) && !h_ov.owns_mmap && !h_ov.owns_mem);
    CHECK(nanovec_hnsw_verify_topology(&h_ov) == NANOVEC_SUCCESS);
    nanovec_result_t r_ov[10];
    size_t           n_ov = 0U;
    CHECK(nanovec_hnsw_search(&h_ov, queries, K, 64U, r_ov, &n_ov, NULL) == NANOVEC_SUCCESS);
    CHECK(n_ov == K);
    for (size_t k = 0U; k < K; ++k) {
        CHECK(r_ov[k].id == ref_res[k].id && r_ov[k].distance == ref_res[k].distance);
    }
    nanovec_hnsw_destroy(&h_ov);

    /* Payload corruption detected when verify_payload_crc=true. */
    sbuf[s_sz - 5U] ^= 0x5AU;
    CHECK(nanovec_hnsw_overlay(sbuf, s_sz, NULL, 0U, true, &h_ov) == NANOVEC_ERR_CORRUPT);
    sbuf[s_sz - 5U] ^= 0x5AU;

    /* Header corruption detected even when verify_payload_crc=false. */
    sbuf[16] ^= 0x01U;
    CHECK(nanovec_hnsw_overlay(sbuf, s_sz, NULL, 0U, false, &h_ov) == NANOVEC_ERR_CORRUPT);
    sbuf[16] ^= 0x01U;

    /* Out-of-bounds entry_point offset caught in O(1) even with verify_payload_crc=false. */
    nanovec_hnsw_ser_header_t shdr;
    memcpy(&shdr, sbuf, sizeof(shdr));
    size_t    offs_pos = (size_t)nanovec_le64toh(shdr.node_offsets_offset);
    uint64_t *off_tbl  = (uint64_t *)(void *)(sbuf + offs_pos);
    uint64_t  saved_ep_off = off_tbl[h.entry_point];
    off_tbl[h.entry_point] = nanovec_htole64((uint64_t)s_sz + 128ULL);
    CHECK(nanovec_hnsw_overlay(sbuf, s_sz, NULL, 0U, false, &h_ov) == NANOVEC_ERR_CORRUPT);
    off_tbl[h.entry_point] = saved_ep_off;
    nanovec_aligned_free(sbuf);

    /* Corrupt .nvec file header rejected by open_mmap. */
    const char *bad_path = "/tmp/nanovec_phase66_bad.nvec";
    (void)unlink(bad_path);
    CHECK(nanovec_hnsw_save_nvec(&h, bad_path) == NANOVEC_SUCCESS);
    FILE *fp = fopen(bad_path, "r+b");
    CHECK(fp != NULL);
    uint8_t zero_byte = 0U;
    CHECK(fseek(fp, 0L, SEEK_SET) == 0);
    CHECK(fwrite(&zero_byte, 1U, 1U, fp) == 1U);
    CHECK(fclose(fp) == 0);
    CHECK(nanovec_hnsw_open_mmap(bad_path, false, &h_ov) == NANOVEC_ERR_CORRUPT);
    (void)unlink(bad_path);

    /* 8. Empty graph .nvec zero-copy open_mmap round-trip. */
    const char *empty_path = "/tmp/nanovec_phase66_empty.nvec";
    (void)unlink(empty_path);
    nanovec_hnsw_t hempty, hempty_mmap;
    CHECK(nanovec_hnsw_init(&hempty, dim, NANOVEC_METRIC_COSINE, 16U, &p) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_save_nvec(&hempty, empty_path) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_open_mmap(empty_path, true, &hempty_mmap) == NANOVEC_SUCCESS);
    CHECK(nanovec_hnsw_is_overlaid(&hempty_mmap) && hempty_mmap.node_count == 0U &&
          hempty_mmap.entry_point == NANOVEC_HNSW_INVALID_NODE && hempty_mmap.max_level == -1);
    CHECK(nanovec_hnsw_verify_topology(&hempty_mmap) == NANOVEC_SUCCESS);
    size_t empty_n = 1U;
    CHECK(nanovec_hnsw_search(&hempty_mmap, queries, K, 64U, first_res, &empty_n, NULL) ==
          NANOVEC_SUCCESS);
    CHECK(empty_n == 0U);
    nanovec_hnsw_destroy(&hempty_mmap);
    nanovec_hnsw_destroy(&hempty);
    (void)unlink(empty_path);

    (void)unlink(nvec_path);
    nanovec_hnsw_destroy(&h);
    free(ref_res);
    free(ref_stats);
    free(vecs);
    free(vids);
    free(queries);
}

int main(void) {
    test_hnsw_init_and_params();
    test_hnsw_skiplist_topology_and_links();
    test_hnsw_exponential_level_generator();
    test_hnsw_cache_node_layout_and_pool();
    test_hnsw_greedy_upper_routing();
    test_hnsw_layer0_beam_search();
    test_hnsw_heuristic_neighbor_diversity();
    test_hnsw_build_st_and_concurrent_mt();
    test_hnsw_degree_saturation_and_dynamic_pruning();
    test_hnsw_epoch_reclamation_and_concurrent_rw();
    test_hnsw_contiguous_serialization_and_nvec();
    test_hnsw_zero_copy_mmap_overlay();
    (void)printf("test_hnsw: Phase 56-66 HNSW topology, concurrency, serialization & mmap overlay PASSED\n");
    return 0;
}
