/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/flat.h"
#include "index/heap.h"
#include "math/distance.h"
#include "quant/bq.h"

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

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static int cmp_item_asc(const void *pa, const void *pb) {
    const nanovec_heap_item_t *a = (const nanovec_heap_item_t *)pa;
    const nanovec_heap_item_t *b = (const nanovec_heap_item_t *)pb;
    if (a->dist < b->dist) return -1;
    if (a->dist > b->dist) return 1;
    if (a->vid < b->vid) return -1;
    if (a->vid > b->vid) return 1;
    return 0;
}

static size_t node_depth(size_t idx) {
    size_t d = 0U;
    size_t k = idx + 1U;
    while (k > 1U) {
        k >>= 1U;
        d++;
    }
    return d;
}

/* Exhaustively verifies the Atkinson Min-Max heap invariant over every node's subtree. */
static void verify_minmax_invariant(const nanovec_heap_t *h) {
    CHECK(h->mode == NANOVEC_HEAP_MIN_MAX);
    for (size_t i = 0U; i < h->size; ++i) {
        bool is_min = ((node_depth(i) & 1U) == 0U);
        for (size_t j = i + 1U; j < h->size; ++j) {
            size_t anc = j;
            while (anc > i) {
                anc = (anc - 1U) >> 1U;
                if (anc == i) {
                    const nanovec_heap_item_t *ej = &h->elems[j];
                    const nanovec_heap_item_t *ei = &h->elems[i];
                    if (is_min) {
                        CHECK(!nanovec_heap_item_lt(*ej, *ei));
                    } else {
                        CHECK(!nanovec_heap_item_lt(*ei, *ej));
                    }
                    break;
                }
            }
        }
    }
}

static void verify_max_invariant(const nanovec_heap_t *h) {
    CHECK(h->mode == NANOVEC_HEAP_MAX);
    for (size_t i = 1U; i < h->size; ++i) {
        size_t p = (i - 1U) >> 1U;
        CHECK(!nanovec_heap_item_lt(h->elems[p], h->elems[i]));
    }
}

static void verify_min_invariant(const nanovec_heap_t *h) {
    CHECK(h->mode == NANOVEC_HEAP_MIN);
    for (size_t i = 1U; i < h->size; ++i) {
        size_t p = (i - 1U) >> 1U;
        CHECK(!nanovec_heap_item_lt(h->elems[i], h->elems[p]));
    }
}

static void test_heap_alignment_and_modes(void) {
    nanovec_heap_t max_h, min_h, mm_h;
    CHECK(nanovec_heap_init(&max_h, 32U, NANOVEC_HEAP_MAX) == NANOVEC_SUCCESS);
    CHECK(nanovec_heap_init(&min_h, 32U, NANOVEC_HEAP_MIN) == NANOVEC_SUCCESS);
    CHECK(nanovec_heap_init(&mm_h, 32U, NANOVEC_HEAP_MIN_MAX) == NANOVEC_SUCCESS);

    CHECK(((uintptr_t)max_h.elems & 63U) == 0U);
    CHECK(((uintptr_t)min_h.elems & 63U) == 0U);
    CHECK(((uintptr_t)mm_h.elems & 63U) == 0U);
    CHECK(nanovec_heap_empty(&max_h));
    CHECK(!nanovec_heap_full(&max_h));
    CHECK(isinf(nanovec_heap_threshold(&max_h)) && nanovec_heap_threshold(&max_h) > 0.0f);

    /* Arena-backed heap allocation works without separate free. */
    nanovec_arena_t arena;
    CHECK(nanovec_arena_init(&arena, 4096U) == NANOVEC_SUCCESS);
    nanovec_heap_t arena_h;
    CHECK(nanovec_heap_init_arena(&arena_h, &arena, 16U, NANOVEC_HEAP_MAX) == NANOVEC_SUCCESS);
    CHECK(((uintptr_t)arena_h.elems & 63U) == 0U);
    CHECK(!arena_h.owns_mem);
    CHECK(nanovec_heap_push(&arena_h, 11ULL, 2.5f));
    CHECK(nanovec_heap_push(&arena_h, 22ULL, 1.5f));
    nanovec_result_t res[2];
    CHECK(nanovec_heap_to_results(&arena_h, res, 2U) == 2U);
    CHECK(res[0].id == 22ULL && res[0].distance == 1.5f);
    CHECK(res[1].id == 11ULL && res[1].distance == 2.5f);
    nanovec_heap_destroy(&arena_h);
    nanovec_arena_destroy(&arena);

    /* Stack/external buffer-backed heap works cleanly. */
    NANOVEC_ALIGNAS(64) nanovec_heap_item_t stack_buf[8];
    nanovec_heap_t ext_h;
    CHECK(nanovec_heap_init_buffer(&ext_h, stack_buf, 8U, NANOVEC_HEAP_MIN_MAX) == NANOVEC_SUCCESS);
    CHECK(!ext_h.owns_mem);
    CHECK(nanovec_heap_push(&ext_h, 1ULL, 9.0f));
    CHECK(nanovec_heap_push(&ext_h, 2ULL, 3.0f));
    nanovec_heap_item_t item;
    CHECK(nanovec_heap_peek_min(&ext_h, &item) && item.vid == 2ULL);
    CHECK(nanovec_heap_peek_max(&ext_h, &item) && item.vid == 1ULL);
    nanovec_heap_destroy(&ext_h);

    /* NaN rejection & invalid arg checks. */
    CHECK(!nanovec_heap_push(&max_h, 1ULL, NAN));
    CHECK(nanovec_heap_empty(&max_h));
    nanovec_heap_t bad_h;
    CHECK(nanovec_heap_init(NULL, 8U, NANOVEC_HEAP_MAX) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_heap_init(&bad_h, 8U, (nanovec_heap_mode_t)99) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_heap_init_buffer(&bad_h, NULL, 8U, NANOVEC_HEAP_MAX) == NANOVEC_ERR_INVALID_ARG);

    nanovec_heap_destroy(&max_h);
    nanovec_heap_destroy(&min_h);
    nanovec_heap_destroy(&mm_h);
}

static void test_topk_and_minmax_equivalence(void) {
    const size_t N = 5000U;
    const size_t K = 17U;

    nanovec_heap_item_t *all = (nanovec_heap_item_t *)malloc(N * sizeof(nanovec_heap_item_t));
    CHECK(all != NULL);

    nanovec_heap_t h_max, h_mm;
    CHECK(nanovec_heap_init(&h_max, K, NANOVEC_HEAP_MAX) == NANOVEC_SUCCESS);
    CHECK(nanovec_heap_init(&h_mm, K, NANOVEC_HEAP_MIN_MAX) == NANOVEC_SUCCESS);

    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0U; i < N; ++i) {
        /* Mix continuous floats with exact ties to stress tie-breaking by VID. */
        uint64_t r = rng_next(&rng);
        float    d = (i % 13U == 0U)
            ? (float)(r % 7ULL) * 0.25f
            : (float)(r & 0xFFFFFFULL) / (float)0x100000ULL;
        nanovec_vid_t vid = r ^ (uint64_t)i;
        all[i].vid  = vid;
        all[i].dist = d;
        all[i]._pad = 0U;

        if (d <= nanovec_heap_threshold(&h_max)) {
            (void)nanovec_heap_push(&h_max, vid, d);
        }
        if (d <= nanovec_heap_threshold(&h_mm)) {
            (void)nanovec_heap_push(&h_mm, vid, d);
        }

        if ((i % 250U) == 0U || i == N - 1U) {
            verify_max_invariant(&h_max);
            verify_minmax_invariant(&h_mm);
        }
    }

    qsort(all, N, sizeof(all[0]), cmp_item_asc);

    nanovec_result_t res_max[17], res_mm[17];
    CHECK(nanovec_heap_to_results(&h_max, res_max, K) == K);
    CHECK(nanovec_heap_to_results(&h_mm, res_mm, K) == K);
    for (size_t i = 0U; i < K; ++i) {
        CHECK(res_max[i].id == all[i].vid && res_max[i].distance == all[i].dist);
        CHECK(res_mm[i].id == all[i].vid && res_mm[i].distance == all[i].dist);
    }

    nanovec_heap_destroy(&h_max);
    nanovec_heap_destroy(&h_mm);
    free(all);
}

static void test_minmax_fuzz_and_duplicates(void) {
    /* Heavy interleaved push / pop_min / pop_max / bounded-replace with duplicate items. */
    const size_t CAP = 31U;
    nanovec_heap_t h_mm;
    CHECK(nanovec_heap_init(&h_mm, CAP, NANOVEC_HEAP_MIN_MAX) == NANOVEC_SUCCESS);

    uint64_t rng = 0xCAFEBABEDEADBEEFULL;
    for (int step = 0; step < 3000; ++step) {
        uint64_t r = rng_next(&rng);
        int      op = (int)(r % 5ULL);
        if (op <= 2) {
            /* Force frequent duplicate (dist, vid) pairs as well as unique values. */
            nanovec_vid_t  vid  = (r >> 4) % 12ULL;
            nanovec_dist_t dist = (float)((r >> 12) % 9ULL) * 0.5f;
            (void)nanovec_heap_push(&h_mm, vid, dist);
        } else if (op == 3 && !nanovec_heap_empty(&h_mm)) {
            nanovec_heap_item_t pmin, out;
            CHECK(nanovec_heap_peek_min(&h_mm, &pmin));
            CHECK(nanovec_heap_pop_min(&h_mm, &out));
            CHECK(pmin.vid == out.vid && pmin.dist == out.dist);
        } else if (op == 4 && !nanovec_heap_empty(&h_mm)) {
            nanovec_heap_item_t pmax, out;
            CHECK(nanovec_heap_peek_max(&h_mm, &pmax));
            CHECK(nanovec_heap_pop_max(&h_mm, &out));
            CHECK(pmax.vid == out.vid && pmax.dist == out.dist);
        }
        verify_minmax_invariant(&h_mm);
    }

    /* Check K=1, K=2, K=3 boundary capacities in MIN_MAX mode. */
    for (size_t k = 1U; k <= 3U; ++k) {
        nanovec_heap_t hk;
        CHECK(nanovec_heap_init(&hk, k, NANOVEC_HEAP_MIN_MAX) == NANOVEC_SUCCESS);
        const float vals[6] = {5.0f, 1.0f, 4.0f, 0.5f, 3.0f, 0.25f};
        for (size_t i = 0U; i < 6U; ++i) {
            (void)nanovec_heap_push(&hk, (nanovec_vid_t)(i + 1U), vals[i]);
            verify_minmax_invariant(&hk);
        }
        nanovec_heap_item_t item;
        CHECK(nanovec_heap_peek_min(&hk, &item) && item.dist == 0.25f);
        nanovec_result_t out[3];
        CHECK(nanovec_heap_to_results(&hk, out, k) == k);
        CHECK(out[0].distance == 0.25f);
        if (k >= 2U) CHECK(out[1].distance == 0.5f);
        if (k >= 3U) CHECK(out[2].distance == 1.0f);
        nanovec_heap_destroy(&hk);
    }

    nanovec_heap_destroy(&h_mm);
}

static void test_min_heap_and_merge(void) {
    nanovec_heap_t hmin;
    CHECK(nanovec_heap_init(&hmin, 200U, NANOVEC_HEAP_MIN) == NANOVEC_SUCCESS);

    uint64_t rng = 0x9988776655443322ULL;
    for (size_t i = 0U; i < 250U; ++i) {
        nanovec_dist_t d  = (float)(rng_next(&rng) % 10000ULL) * 0.01f;
        bool           ok = nanovec_heap_push(&hmin, (nanovec_vid_t)i, d);
        CHECK(ok == (i < 200U));
        if ((i % 25U) == 0U) {
            verify_min_invariant(&hmin);
        }
    }

    nanovec_heap_sort_asc(&hmin);
    CHECK(nanovec_heap_size(&hmin) == 200U);
    for (size_t i = 1U; i < 200U; ++i) {
        CHECK(!nanovec_heap_item_lt(hmin.elems[i], hmin.elems[i - 1U]));
    }
    nanovec_heap_destroy(&hmin);

    /* Simulate Phase 48 multi-thread partition merge across 4 shards into top-10 master heap. */
    const size_t   K = 10U;
    nanovec_heap_t master;
    nanovec_heap_t shards[4];
    CHECK(nanovec_heap_init(&master, K, NANOVEC_HEAP_MAX) == NANOVEC_SUCCESS);
    for (int s = 0; s < 4; ++s) {
        CHECK(nanovec_heap_init(&shards[s], K, NANOVEC_HEAP_MAX) == NANOVEC_SUCCESS);
    }

    for (uint64_t id = 0ULL; id < 400ULL; ++id) {
        float dist = (float)((id * 173ULL + 31ULL) % 400ULL) + 0.5f;
        (void)nanovec_heap_push(&shards[id % 4ULL], id, dist);
    }
    for (int s = 0; s < 4; ++s) {
        (void)nanovec_heap_merge(&master, &shards[s]);
        nanovec_heap_destroy(&shards[s]);
    }

    nanovec_result_t res[10];
    CHECK(nanovec_heap_to_results(&master, res, K) == K);
    for (size_t i = 0U; i < K; ++i) {
        CHECK(res[i].distance == (float)i + 0.5f);
    }
    nanovec_heap_destroy(&master);
}

static float ref_dist_f32(nanovec_metric_t metric, const float *a, const float *b, uint16_t dim) {
    double sum = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    for (uint16_t d = 0U; d < dim; ++d) {
        double da = (double)a[d];
        double db = (double)b[d];
        if (metric == NANOVEC_METRIC_L2) {
            double diff = da - db;
            sum += diff * diff;
        } else {
            sum += da * db;
            na  += da * da;
            nb  += db * db;
        }
    }
    if (metric == NANOVEC_METRIC_L2) {
        return (float)sum;
    }
    if (metric == NANOVEC_METRIC_DOT) {
        return (float)(-sum);
    }
    double denom = sqrt(na * nb);
    if (denom <= 0.0) {
        return 1.0f;
    }
    double cos_sim = sum / denom;
    if (cos_sim > 1.0) cos_sim = 1.0;
    if (cos_sim < -1.0) cos_sim = -1.0;
    return (float)(1.0 - cos_sim);
}

static int cmp_res_asc(const void *pa, const void *pb) {
    const nanovec_result_t *a = (const nanovec_result_t *)pa;
    const nanovec_result_t *b = (const nanovec_result_t *)pb;
    if (a->distance < b->distance) return -1;
    if (a->distance > b->distance) return 1;
    if (a->id < b->id) return -1;
    if (a->id > b->id) return 1;
    return 0;
}

static void test_flat_search_all_metrics_and_sizes(void) {
    const nanovec_metric_t metrics[3] = {
        NANOVEC_METRIC_L2,
        NANOVEC_METRIC_COSINE,
        NANOVEC_METRIC_DOT
    };
    const uint16_t dims[4] = {17U, 64U, 131U, 384U};
    const size_t   N       = 600U;
    const uint32_t K       = 10U;

    uint64_t rng = 0x5A17C0FFEE123456ULL;

    for (size_t di = 0U; di < 4U; ++di) {
        uint16_t  dim  = dims[di];
        float    *vecs = (float *)malloc(N * (size_t)dim * sizeof(float));
        float    *q    = (float *)malloc((size_t)dim * sizeof(float));
        uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
        CHECK(vecs != NULL && q != NULL && vids != NULL);

        for (size_t i = 0U; i < N; ++i) {
            vids[i] = 10000ULL + i * 7ULL;
            for (uint16_t d = 0U; d < dim; ++d) {
                int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
                vecs[i * (size_t)dim + d] = (float)raw * 0.005f;
            }
        }
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            q[d] = (float)raw * 0.005f;
        }

        for (size_t mi = 0U; mi < 3U; ++mi) {
            nanovec_metric_t metric = metrics[mi];

            nanovec_result_t *ref = (nanovec_result_t *)malloc(N * sizeof(nanovec_result_t));
            CHECK(ref != NULL);
            for (size_t i = 0U; i < N; ++i) {
                ref[i].id       = vids[i];
                ref[i].distance = ref_dist_f32(metric, q, vecs + i * (size_t)dim, dim);
                ref[i]._pad     = 0U;
            }
            qsort(ref, N, sizeof(ref[0]), cmp_res_asc);

            nanovec_result_t got[10];
            size_t           got_n = 0U;
            CHECK(nanovec_flat_search(q, vecs, vids, N, dim, metric, K, got, &got_n) == NANOVEC_SUCCESS);
            CHECK(got_n == K);
            for (size_t k = 0U; k < K; ++k) {
                CHECK(got[k].id == ref[k].id);
                float tol = 1e-5f * (1.0f + fabsf(ref[k].distance));
                CHECK(fabsf(got[k].distance - ref[k].distance) <= tol);
            }

            /* Implicit VID mode (vids == NULL) & top_k > 64 heap allocation branch. */
            nanovec_result_t *got_big = (nanovec_result_t *)malloc(100U * sizeof(nanovec_result_t));
            CHECK(got_big != NULL);
            CHECK(nanovec_flat_search(q, vecs, NULL, N, dim, metric, 100U, got_big, &got_n) == NANOVEC_SUCCESS);
            CHECK(got_n == 100U);
            for (size_t k = 0U; k < 100U; ++k) {
                uint64_t expected_vid = (ref[k].id - 10000ULL) / 7ULL;
                CHECK(got_big[k].id == expected_vid);
            }
            free(got_big);
            free(ref);
        }

        free(vecs);
        free(q);
        free(vids);
    }

    /* Sliced partition scan with id_offset + Hamming scan verification. */
    const uint16_t bdim  = 256U;
    const uint32_t words = nanovec_bq_num_words(bdim);
    uint64_t      *bvecs = (uint64_t *)malloc(N * (size_t)words * sizeof(uint64_t));
    uint64_t       bq[4];
    nanovec_result_t *bref = (nanovec_result_t *)malloc(N * sizeof(nanovec_result_t));
    CHECK(bvecs != NULL && bref != NULL);

    for (uint32_t w = 0U; w < words; ++w) bq[w] = rng_next(&rng);
    for (size_t i = 0U; i < N; ++i) {
        for (uint32_t w = 0U; w < words; ++w) {
            bvecs[i * words + w] = rng_next(&rng);
        }
        bref[i].id       = (uint64_t)i;
        bref[i].distance = (float)nanovec_dist_hamming_scalar(bq, bvecs + i * words, words);
        bref[i]._pad     = 0U;
    }
    qsort(bref, N, sizeof(bref[0]), cmp_res_asc);

    nanovec_result_t bres[10];
    size_t           bn = 0U;
    CHECK(nanovec_flat_search(bq, bvecs, NULL, N, bdim, NANOVEC_METRIC_HAMMING, K, bres, &bn) == NANOVEC_SUCCESS);
    CHECK(bn == K);
    for (size_t k = 0U; k < K; ++k) {
        CHECK(bres[k].id == bref[k].id && bres[k].distance == bref[k].distance);
    }

    /* Two-slice nanovec_flat_scan_hamming + id_offset matches single full scan. */
    nanovec_heap_t h1, h2;
    CHECK(nanovec_heap_init(&h1, K, NANOVEC_HEAP_MAX) == NANOVEC_SUCCESS);
    CHECK(nanovec_heap_init(&h2, K, NANOVEC_HEAP_MAX) == NANOVEC_SUCCESS);
    CHECK(nanovec_flat_scan_hamming(bq, bvecs, NULL, 0ULL, N / 2U, words, NULL, &h1) == NANOVEC_SUCCESS);
    CHECK(nanovec_flat_scan_hamming(
              bq, bvecs + (N / 2U) * words, NULL, (uint64_t)(N / 2U), N - (N / 2U), words, NULL, &h2
          ) == NANOVEC_SUCCESS);
    (void)nanovec_heap_merge(&h1, &h2);
    nanovec_result_t split_res[10];
    CHECK(nanovec_heap_to_results(&h1, split_res, K) == K);
    for (size_t k = 0U; k < K; ++k) {
        CHECK(split_res[k].id == bres[k].id && split_res[k].distance == bres[k].distance);
    }
    nanovec_heap_destroy(&h1);
    nanovec_heap_destroy(&h2);
    free(bvecs);
    free(bref);
}

static void test_flat_index_crud_compact_and_edge_cases(void) {
    const uint16_t       dim = 32U;
    nanovec_flat_index_t idx;
    CHECK(nanovec_flat_index_init(&idx, dim, NANOVEC_METRIC_L2, 8U) == NANOVEC_SUCCESS);
    CHECK(((uintptr_t)idx.vectors & 63U) == 0U);
    CHECK(((uintptr_t)idx.vids & 63U) == 0U);

    float    batch[80 * 32];
    uint64_t ids[80];
    for (size_t i = 0U; i < 80U; ++i) {
        ids[i] = 100ULL + i;
        for (uint16_t d = 0U; d < dim; ++d) {
            batch[i * dim + d] = (d == 0U) ? (float)i : 0.0f;
        }
    }
    CHECK(nanovec_flat_index_add_batch(&idx, ids, batch, 80U) == NANOVEC_SUCCESS);
    CHECK(idx.count == 80U && idx.live_count == 80U && idx.capacity >= 80U);
    CHECK(nanovec_flat_index_add(&idx, 100ULL, batch) == NANOVEC_ERR_ALREADY_EXISTS);

    float query[32];
    memset(query, 0, sizeof(query));
    query[0] = 5.1f;

    /* Remove closest vectors (105, 104, 106) and verify deleted tombstones are skipped. */
    CHECK(nanovec_flat_index_remove(&idx, 105ULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_flat_index_remove(&idx, 104ULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_flat_index_remove(&idx, 106ULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_flat_index_remove(&idx, 105ULL) == NANOVEC_ERR_NOT_FOUND);
    CHECK(!nanovec_flat_index_contains(&idx, 105ULL));
    CHECK(idx.live_count == 77U && idx.count == 80U);

    nanovec_result_t res[4];
    size_t           nres = 0U;
    CHECK(nanovec_flat_index_search(&idx, query, 4U, res, &nres) == NANOVEC_SUCCESS);
    CHECK(nres == 4U);
    CHECK(res[0].id == 103ULL || res[0].id == 107ULL);
    for (size_t r = 0U; r < nres; ++r) {
        CHECK(res[r].id != 104ULL && res[r].id != 105ULL && res[r].id != 106ULL);
    }

    /* Re-insert previously removed ID with new vector and verify lookup & compact. */
    float updated[32];
    memset(updated, 0, sizeof(updated));
    updated[0] = 5.1f;
    CHECK(nanovec_flat_index_add(&idx, 105ULL, updated) == NANOVEC_SUCCESS);
    float fetched[32];
    CHECK(nanovec_flat_index_get(&idx, 105ULL, fetched) == NANOVEC_SUCCESS);
    CHECK(fetched[0] == 5.1f);

    CHECK(nanovec_flat_index_compact(&idx) == NANOVEC_SUCCESS);
    CHECK(idx.count == idx.live_count && idx.count == 78U);
    CHECK(nanovec_flat_index_search(&idx, query, 2U, res, &nres) == NANOVEC_SUCCESS);
    CHECK(nres == 2U && res[0].id == 105ULL && res[0].distance < 1e-6f);
    nanovec_flat_index_destroy(&idx);

    /* Hamming flat_index mode test (packed 128-bit binary codes). */
    nanovec_flat_index_t hidx;
    CHECK(nanovec_flat_index_init(&hidx, 128U, NANOVEC_METRIC_HAMMING, 8U) == NANOVEC_SUCCESS);
    uint64_t hv0[2] = {0x0000000000000000ULL, 0x0000000000000000ULL};
    uint64_t hv1[2] = {0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL};
    uint64_t hq[2]  = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
    CHECK(nanovec_flat_index_add(&hidx, 10ULL, hv0) == NANOVEC_SUCCESS);
    CHECK(nanovec_flat_index_add(&hidx, 20ULL, hv1) == NANOVEC_SUCCESS);
    CHECK(nanovec_flat_index_search(&hidx, hq, 2U, res, &nres) == NANOVEC_SUCCESS);
    CHECK(nres == 2U && res[0].id == 20ULL && res[0].distance == 64.0f);
    CHECK(res[1].id == 10ULL && res[1].distance == 128.0f);
    nanovec_flat_index_destroy(&hidx);

    /* Empty / top_k=0 / invalid-arg boundary checks. */
    CHECK(nanovec_flat_search(query, batch, ids, 0U, dim, NANOVEC_METRIC_L2, 5U, res, &nres) == NANOVEC_SUCCESS);
    CHECK(nres == 0U);
    CHECK(nanovec_flat_search(query, batch, ids, 10U, dim, NANOVEC_METRIC_L2, 0U, NULL, &nres) == NANOVEC_SUCCESS);
    CHECK(nres == 0U);
    CHECK(nanovec_flat_search(NULL, batch, ids, 10U, dim, NANOVEC_METRIC_L2, 5U, res, &nres) == NANOVEC_ERR_INVALID_ARG);
    nanovec_flat_index_t bad_idx;
    CHECK(nanovec_flat_index_init(&bad_idx, 0U, NANOVEC_METRIC_L2, 8U) == NANOVEC_ERR_INVALID_ARG);
}

static void test_flat_mt_choose_threads(void) {
    CHECK(nanovec_flat_choose_threads(0U, 0U) == 1U);
    CHECK(nanovec_flat_choose_threads(1U, 8U) == 1U);
    CHECK(nanovec_flat_choose_threads(10000U, 1U) == 1U);
    CHECK(nanovec_flat_choose_threads(500U, 0U) == 1U);
    CHECK(nanovec_flat_choose_threads(NANOVEC_FLAT_MT_MIN_PER_THREAD, 0U) == 1U);
    CHECK(nanovec_flat_choose_threads(5U, 16U) == 5U);
    CHECK(nanovec_flat_choose_threads(100000U, 4U) == 4U);
    CHECK(nanovec_flat_choose_threads(100000U, NANOVEC_FLAT_MT_MAX_THREADS + 50U) ==
          NANOVEC_FLAT_MT_MAX_THREADS);
    uint32_t auto_n = nanovec_flat_choose_threads(100000U, 0U);
    CHECK(auto_n >= 1U && auto_n <= NANOVEC_FLAT_MT_MAX_THREADS);
}

static void test_flat_mt_exact_parity_all_metrics(void) {
    const nanovec_metric_t f32_metrics[3] = {
        NANOVEC_METRIC_L2,
        NANOVEC_METRIC_COSINE,
        NANOVEC_METRIC_DOT
    };
    const uint32_t thread_counts[7] = {0U, 1U, 2U, 3U, 4U, 7U, 19U};
    const uint16_t dim              = 67U;
    const size_t   N                = 4111U; /* Prime count to stress uneven partition splits. */
    const uint32_t K                = 25U;

    float    *vecs = (float *)malloc(N * (size_t)dim * sizeof(float));
    float    *q    = (float *)malloc((size_t)dim * sizeof(float));
    uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
    CHECK(vecs != NULL && q != NULL && vids != NULL);

    uint64_t rng = 0x48F1A75CA110BEEFULL;
    for (size_t i = 0U; i < N; ++i) {
        /* Non-monotonic VIDs to test tie-breaking across partitions. */
        vids[i] = ((uint64_t)(N - i) * 31ULL) ^ 0x55AAULL;
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * (size_t)dim + d] = (float)raw * 0.01f;
        }
    }
    for (uint16_t d = 0U; d < dim; ++d) {
        int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
        q[d] = (float)raw * 0.01f;
    }

    /* Inject exact duplicate vectors spread across different partitions to stress tie-breaking. */
    for (size_t dup = 0U; dup < 12U; ++dup) {
        size_t pos = dup * (N / 12U);
        memcpy(vecs + pos * (size_t)dim, q, (size_t)dim * sizeof(float));
    }

    nanovec_result_t ref_explicit[25];
    nanovec_result_t ref_implicit[25];
    nanovec_result_t got[25];
    size_t           ref_n = 0U;
    size_t           got_n = 0U;

    for (size_t mi = 0U; mi < 3U; ++mi) {
        nanovec_metric_t metric = f32_metrics[mi];
        CHECK(nanovec_flat_search(q, vecs, vids, N, dim, metric, K, ref_explicit, &ref_n) ==
              NANOVEC_SUCCESS);
        CHECK(ref_n == K);
        CHECK(nanovec_flat_search(q, vecs, NULL, N, dim, metric, K, ref_implicit, &ref_n) ==
              NANOVEC_SUCCESS);
        CHECK(ref_n == K);

        for (size_t ti = 0U; ti < 7U; ++ti) {
            uint32_t nt = thread_counts[ti];

            CHECK(nanovec_flat_search_mt(q, vecs, vids, N, dim, metric, K, nt, got, &got_n) ==
                  NANOVEC_SUCCESS);
            CHECK(got_n == K);
            for (size_t k = 0U; k < K; ++k) {
                CHECK(got[k].id == ref_explicit[k].id);
                CHECK(got[k].distance == ref_explicit[k].distance);
            }

            CHECK(nanovec_flat_search_mt(q, vecs, NULL, N, dim, metric, K, nt, got, &got_n) ==
                  NANOVEC_SUCCESS);
            CHECK(got_n == K);
            for (size_t k = 0U; k < K; ++k) {
                CHECK(got[k].id == ref_implicit[k].id);
                CHECK(got[k].distance == ref_implicit[k].distance);
            }
        }
    }

    /* Large top_k (> NANOVEC_FLAT_STACK_TOPK) and top_k > N edge cases. */
    const uint32_t K_big = 128U;
    nanovec_result_t *ref_big = (nanovec_result_t *)malloc(K_big * sizeof(nanovec_result_t));
    nanovec_result_t *got_big = (nanovec_result_t *)malloc(K_big * sizeof(nanovec_result_t));
    CHECK(ref_big != NULL && got_big != NULL);
    CHECK(nanovec_flat_search(q, vecs, vids, N, dim, NANOVEC_METRIC_L2, K_big, ref_big, &ref_n) ==
          NANOVEC_SUCCESS);
    CHECK(nanovec_flat_search_mt(q, vecs, vids, N, dim, NANOVEC_METRIC_L2, K_big, 5U, got_big, &got_n) ==
          NANOVEC_SUCCESS);
    CHECK(got_n == ref_n && got_n == K_big);
    for (size_t k = 0U; k < K_big; ++k) {
        CHECK(got_big[k].id == ref_big[k].id && got_big[k].distance == ref_big[k].distance);
    }

    /* Tiny dataset where requested threads > count and top_k > count. */
    CHECK(nanovec_flat_search(q, vecs, vids, 7U, dim, NANOVEC_METRIC_L2, 20U, ref_big, &ref_n) ==
          NANOVEC_SUCCESS);
    CHECK(nanovec_flat_search_mt(q, vecs, vids, 7U, dim, NANOVEC_METRIC_L2, 20U, 16U, got_big, &got_n) ==
          NANOVEC_SUCCESS);
    CHECK(got_n == 7U && ref_n == 7U);
    for (size_t k = 0U; k < 7U; ++k) {
        CHECK(got_big[k].id == ref_big[k].id && got_big[k].distance == ref_big[k].distance);
    }
    free(ref_big);
    free(got_big);

    /* Hamming multi-threaded parity test (including ties and >16 threads). */
    const uint16_t bdim  = 256U;
    const uint32_t words = nanovec_bq_num_words(bdim);
    uint64_t      *bvecs = (uint64_t *)malloc(N * (size_t)words * sizeof(uint64_t));
    uint64_t       bq[4];
    CHECK(bvecs != NULL);
    for (uint32_t w = 0U; w < words; ++w) bq[w] = rng_next(&rng);
    for (size_t i = 0U; i < N; ++i) {
        for (uint32_t w = 0U; w < words; ++w) {
            bvecs[i * (size_t)words + w] = rng_next(&rng);
        }
    }
    CHECK(nanovec_flat_search(bq, bvecs, vids, N, bdim, NANOVEC_METRIC_HAMMING, K, ref_explicit, &ref_n) ==
          NANOVEC_SUCCESS);
    CHECK(ref_n == K);
    for (size_t ti = 0U; ti < 7U; ++ti) {
        uint32_t nt = thread_counts[ti];
        CHECK(nanovec_flat_search_mt(bq, bvecs, vids, N, bdim, NANOVEC_METRIC_HAMMING, K, nt, got, &got_n) ==
              NANOVEC_SUCCESS);
        CHECK(got_n == K);
        for (size_t k = 0U; k < K; ++k) {
            CHECK(got[k].id == ref_explicit[k].id && got[k].distance == ref_explicit[k].distance);
        }
    }

    free(bvecs);
    free(vecs);
    free(q);
    free(vids);
}

static void test_flat_index_mt_tombstones_and_edge_cases(void) {
    const uint16_t dim = 48U;
    const size_t   N   = 2053U; /* Prime count; non-byte-aligned partition cuts stress tombstone offsets. */
    const uint32_t K   = 15U;

    nanovec_flat_index_t idx;
    CHECK(nanovec_flat_index_init(&idx, dim, NANOVEC_METRIC_COSINE, 64U) == NANOVEC_SUCCESS);

    float    *vecs = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
    float     query[48];
    CHECK(vecs != NULL && vids != NULL);

    uint64_t rng = 0xDEADBEEF4848ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 50000ULL + (uint64_t)i * 3ULL;
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * (size_t)dim + d] = (float)raw * 0.005f;
        }
    }
    for (uint16_t d = 0U; d < dim; ++d) {
        int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
        query[d] = (float)raw * 0.005f;
    }

    CHECK(nanovec_flat_index_add_batch(&idx, vids, vecs, N) == NANOVEC_SUCCESS);

    /* Remove ~40% of vectors including items near uneven partition boundaries. */
    for (size_t i = 0U; i < N; ++i) {
        if ((i % 5U) == 0U || (i % 7U) == 3U) {
            CHECK(nanovec_flat_index_remove(&idx, vids[i]) == NANOVEC_SUCCESS);
        }
    }

    nanovec_result_t ref[15];
    nanovec_result_t got[15];
    size_t           ref_n = 0U;
    size_t           got_n = 0U;

    CHECK(nanovec_flat_index_search(&idx, query, K, ref, &ref_n) == NANOVEC_SUCCESS);
    CHECK(ref_n == K);

    const uint32_t nts[6] = {0U, 2U, 3U, 5U, 8U, 19U};
    for (size_t ti = 0U; ti < 6U; ++ti) {
        CHECK(nanovec_flat_index_search_mt(&idx, query, K, nts[ti], got, &got_n) == NANOVEC_SUCCESS);
        CHECK(got_n == K);
        for (size_t k = 0U; k < K; ++k) {
            CHECK(got[k].id == ref[k].id && got[k].distance == ref[k].distance);
            CHECK(nanovec_flat_index_contains(&idx, got[k].id));
        }
    }

    /* Compact and verify MT parity again. */
    CHECK(nanovec_flat_index_compact(&idx) == NANOVEC_SUCCESS);
    CHECK(nanovec_flat_index_search_mt(&idx, query, K, 4U, got, &got_n) == NANOVEC_SUCCESS);
    CHECK(got_n == K);
    for (size_t k = 0U; k < K; ++k) {
        CHECK(got[k].id == ref[k].id && got[k].distance == ref[k].distance);
    }

    /* Remove every remaining vector: MT search must return 0 results cleanly. */
    for (size_t i = 0U; i < N; ++i) {
        (void)nanovec_flat_index_remove(&idx, vids[i]);
    }
    CHECK(idx.live_count == 0U);
    CHECK(nanovec_flat_index_search_mt(&idx, query, K, 4U, got, &got_n) == NANOVEC_SUCCESS);
    CHECK(got_n == 0U);

    /* Invalid-arg checks for MT APIs. */
    CHECK(nanovec_flat_index_search_mt(NULL, query, K, 4U, got, &got_n) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_flat_index_search_mt(&idx, NULL, K, 4U, got, &got_n) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_flat_search_mt(NULL, vecs, vids, N, dim, NANOVEC_METRIC_L2, K, 4U, got, &got_n) ==
          NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_flat_search_mt(query, vecs, vids, 0U, dim, NANOVEC_METRIC_L2, K, 4U, got, &got_n) ==
          NANOVEC_SUCCESS);
    CHECK(got_n == 0U);
    CHECK(nanovec_flat_search_mt(query, vecs, vids, N, dim, NANOVEC_METRIC_L2, 0U, 4U, NULL, &got_n) ==
          NANOVEC_SUCCESS);
    CHECK(got_n == 0U);

    nanovec_flat_index_destroy(&idx);
    free(vecs);
    free(vids);
}

int main(void) {
    test_heap_alignment_and_modes();
    test_topk_and_minmax_equivalence();
    test_minmax_fuzz_and_duplicates();
    test_min_heap_and_merge();
    test_flat_search_all_metrics_and_sizes();
    test_flat_index_crud_compact_and_edge_cases();
    test_flat_mt_choose_threads();
    test_flat_mt_exact_parity_all_metrics();
    test_flat_index_mt_tombstones_and_edge_cases();
    (void)printf("test_ivf: Phase 46-48 heap & flat (ST+MT) tests PASSED\n");
    return 0;
}
