/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "core/alloc.h"
#include "index/flat.h"
#include "index/gc.h"
#include "index/heap.h"
#include "index/ivf.h"
#include "index/ivf_pq.h"
#include "math/distance.h"
#include "quant/bq.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static void test_ivf_centroids_train_and_voronoi(void) {
    const uint16_t dim            = 32U;
    const uint32_t nlist          = 16U;
    const size_t   per_cluster    = 60U;
    const size_t   N              = (size_t)nlist * per_cluster;

    float    *data        = (float *)malloc(N * (size_t)dim * sizeof(float));
    float    *centers     = (float *)malloc((size_t)nlist * (size_t)dim * sizeof(float));
    uint32_t *assignments = (uint32_t *)malloc(N * sizeof(uint32_t));
    CHECK(data != NULL && centers != NULL && assignments != NULL);

    /* Generate 16 well-separated clusters in R^32. */
    uint64_t rng = 0x49564634390001ULL;
    for (uint32_t c = 0U; c < nlist; ++c) {
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            centers[(size_t)c * dim + d] = (float)raw * 0.02f;
        }
        /* Strong orthogonal anchor per cluster so Voronoi cells are cleanly separable. */
        centers[(size_t)c * dim + (c % dim)] += 12.0f;
    }

    for (uint32_t c = 0U; c < nlist; ++c) {
        for (size_t j = 0U; j < per_cluster; ++j) {
            size_t idx = (size_t)c * per_cluster + j;
            for (uint16_t d = 0U; d < dim; ++d) {
                int32_t noise = (int32_t)(rng_next(&rng) % 201ULL) - 100;
                data[idx * dim + d] = centers[(size_t)c * dim + d] + (float)noise * 0.005f;
            }
        }
    }

    /* 1. L2 Voronoi training and alignment verification. */
    nanovec_ivf_centroids_t ivf_l2;
    CHECK(nanovec_ivf_centroids_init(&ivf_l2, dim, NANOVEC_METRIC_L2, nlist) == NANOVEC_SUCCESS);
    CHECK(((uintptr_t)ivf_l2.centroids & 63U) == 0U);
    CHECK(((uintptr_t)ivf_l2.cluster_sizes & 63U) == 0U);
    CHECK(!ivf_l2.trained);

    nanovec_kmeans_result_t km_res;
    CHECK(nanovec_ivf_centroids_train(&ivf_l2, data, N, NULL, assignments, &km_res) ==
          NANOVEC_SUCCESS);
    CHECK(ivf_l2.trained);
    CHECK(km_res.iters_run > 0U);

    uint64_t total_assigned = 0ULL;
    for (uint32_t c = 0U; c < nlist; ++c) {
        CHECK(ivf_l2.cluster_sizes[c] > 0ULL);
        total_assigned += ivf_l2.cluster_sizes[c];
    }
    CHECK(total_assigned == (uint64_t)N);

    /* Each synthetic cluster's points should land in the same Voronoi cell. */
    size_t consistent = 0U;
    for (uint32_t c = 0U; c < nlist; ++c) {
        uint32_t expected_cell = assignments[(size_t)c * per_cluster];
        for (size_t j = 0U; j < per_cluster; ++j) {
            if (assignments[(size_t)c * per_cluster + j] == expected_cell) {
                consistent++;
            }
        }
    }
    CHECK(consistent * 100U >= N * 95U);

    /* Batch assignment matches single assignment and training assignments. */
    uint32_t *batch_ids   = (uint32_t *)malloc(N * sizeof(uint32_t));
    float    *batch_dists = (float *)malloc(N * sizeof(float));
    CHECK(batch_ids != NULL && batch_dists != NULL);
    CHECK(nanovec_ivf_centroids_assign_batch(&ivf_l2, data, N, batch_ids, batch_dists) ==
          NANOVEC_SUCCESS);
    for (size_t i = 0U; i < N; ++i) {
        CHECK(batch_ids[i] == assignments[i]);
        CHECK(batch_dists[i] >= 0.0f);
    }

    /* 2. COSINE spherical training with wildly varying vector scales (0.1x to 50x). */
    float *cos_data = (float *)malloc(N * (size_t)dim * sizeof(float));
    CHECK(cos_data != NULL);
    for (size_t i = 0U; i < N; ++i) {
        float scale = 0.1f + (float)(rng_next(&rng) % 500ULL) * 0.1f;
        for (uint16_t d = 0U; d < dim; ++d) {
            cos_data[i * dim + d] = data[i * dim + d] * scale;
        }
    }
    nanovec_ivf_centroids_t ivf_cos;
    CHECK(nanovec_ivf_centroids_init(&ivf_cos, dim, NANOVEC_METRIC_COSINE, nlist) == NANOVEC_SUCCESS);
    CHECK(ivf_cos.spherical);
    CHECK(nanovec_ivf_centroids_train(&ivf_cos, cos_data, N, NULL, assignments, NULL) ==
          NANOVEC_SUCCESS);
    /* Verify trained spherical centroids have unit L2 norm (~1.0). */
    for (uint32_t c = 0U; c < nlist; ++c) {
        const float *cp   = nanovec_ivf_centroid_ptr(&ivf_cos, c);
        double       norm = 0.0;
        for (uint16_t d = 0U; d < dim; ++d) {
            norm += (double)cp[d] * (double)cp[d];
        }
        CHECK(fabs(sqrt(norm) - 1.0) < 1e-4);
    }

    /* 3. DOT metric training & routing. */
    nanovec_ivf_centroids_t ivf_dot;
    CHECK(nanovec_ivf_centroids_init(&ivf_dot, dim, NANOVEC_METRIC_DOT, nlist) == NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_centroids_train(&ivf_dot, data, N, NULL, NULL, NULL) == NANOVEC_SUCCESS);
    CHECK(ivf_dot.trained);

    /* Invalid args / unsupported metric checks. */
    nanovec_ivf_centroids_t bad_ivf;
    CHECK(nanovec_ivf_centroids_init(&bad_ivf, dim, NANOVEC_METRIC_HAMMING, nlist) ==
          NANOVEC_ERR_UNSUPPORTED);
    CHECK(nanovec_ivf_centroids_init(&bad_ivf, 0U, NANOVEC_METRIC_L2, nlist) ==
          NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_ivf_centroids_init(&bad_ivf, dim, NANOVEC_METRIC_L2, 0U) ==
          NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_ivf_centroids_train(&ivf_l2, data, (size_t)nlist - 1U, NULL, NULL, NULL) ==
          NANOVEC_ERR_INVALID_ARG);

    nanovec_ivf_centroids_destroy(&ivf_l2);
    nanovec_ivf_centroids_destroy(&ivf_cos);
    nanovec_ivf_centroids_destroy(&ivf_dot);
    free(cos_data);
    free(batch_ids);
    free(batch_dists);
    free(data);
    free(centers);
    free(assignments);
}

static void test_ivf_centroids_route_and_serialize(void) {
    const uint16_t         dim        = 64U;
    const uint32_t         nlist      = 96U; /* > NANOVEC_IVF_STACK_NPROBE (64) */
    const nanovec_metric_t metrics[3] = {
        NANOVEC_METRIC_L2,
        NANOVEC_METRIC_COSINE,
        NANOVEC_METRIC_DOT
    };
    const uint32_t nprobes[5] = {0U, 1U, 8U, 72U, 128U};

    float *raw_cents = (float *)malloc((size_t)nlist * (size_t)dim * sizeof(float));
    float *query     = (float *)malloc((size_t)dim * sizeof(float));
    CHECK(raw_cents != NULL && query != NULL);

    uint64_t rng = 0x524F555445495646ULL;
    for (size_t i = 0U; i < (size_t)nlist * (size_t)dim; ++i) {
        int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
        raw_cents[i] = (float)raw * 0.01f;
    }
    for (uint16_t d = 0U; d < dim; ++d) {
        int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
        query[d] = (float)raw * 0.01f;
    }

    for (size_t mi = 0U; mi < 3U; ++mi) {
        nanovec_metric_t        metric = metrics[mi];
        nanovec_ivf_centroids_t ivf;
        CHECK(nanovec_ivf_centroids_init(&ivf, dim, metric, nlist) == NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_centroids_set(&ivf, raw_cents, nlist) == NANOVEC_SUCCESS);

        for (size_t pi = 0U; pi < 5U; ++pi) {
            uint32_t             p      = nprobes[pi];
            size_t               expect = (p < nlist) ? (size_t)p : (size_t)nlist;
            nanovec_ivf_probe_t  probes[96];
            nanovec_result_t     ref[96];
            size_t               got_n  = 0U;
            size_t               ref_n  = 0U;

            CHECK(nanovec_ivf_centroids_route(&ivf, query, p, (p > 0U) ? probes : NULL, &got_n) ==
                  NANOVEC_SUCCESS);
            CHECK(got_n == expect);

            if (expect > 0U) {
                CHECK(nanovec_flat_search(
                          query, ivf.centroids, NULL, (size_t)nlist, dim, metric,
                          (uint32_t)expect, ref, &ref_n
                      ) == NANOVEC_SUCCESS);
                CHECK(ref_n == expect);
                for (size_t k = 0U; k < expect; ++k) {
                    CHECK((uint64_t)probes[k].cluster_id == ref[k].id);
                    CHECK(probes[k].distance == ref[k].distance);
                }
            }
        }

        /* Serialize -> Deserialize & Zero-Copy 64B Overlay round-trip. */
        size_t   ser_sz  = nanovec_ivf_centroids_serialized_size(nlist, dim);
        CHECK(ser_sz >= NANOVEC_IVF_CENTROIDS_HDR_SZ + (size_t)nlist * dim * sizeof(float));
        CHECK((ser_sz % NANOVEC_CACHE_LINE) == 0U);

        uint8_t *buf = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, ser_sz);
        CHECK(buf != NULL);
        size_t written = 0U;
        CHECK(nanovec_ivf_centroids_serialize(&ivf, buf, ser_sz, &written) == NANOVEC_SUCCESS);
        CHECK(written == ser_sz);

        nanovec_ivf_centroids_t dec, ovl;
        CHECK(nanovec_ivf_centroids_deserialize(buf, written, &dec) == NANOVEC_SUCCESS);
        CHECK(dec.owns_mem && dec.trained && dec.nlist == nlist && dec.dim == dim &&
              dec.metric == metric);
        CHECK(memcmp(dec.centroids, ivf.centroids, (size_t)nlist * dim * sizeof(float)) == 0);

        CHECK(nanovec_ivf_centroids_overlay(buf, written, &ovl) == NANOVEC_SUCCESS);
        CHECK(!ovl.owns_mem && ovl.trained && ovl.nlist == nlist && ovl.dim == dim &&
              ovl.metric == metric);
        CHECK(((uintptr_t)ovl.centroids & 63U) == 0U);
        CHECK((const uint8_t *)ovl.centroids == buf + NANOVEC_IVF_CENTROIDS_HDR_SZ);

        nanovec_ivf_probe_t p_orig[8], p_ovl[8];
        size_t              n1 = 0U, n2 = 0U;
        CHECK(nanovec_ivf_centroids_route(&ivf, query, 8U, p_orig, &n1) == NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_centroids_route(&ovl, query, 8U, p_ovl, &n2) == NANOVEC_SUCCESS);
        CHECK(n1 == 8U && n2 == 8U);
        for (size_t k = 0U; k < 8U; ++k) {
            CHECK(p_orig[k].cluster_id == p_ovl[k].cluster_id &&
                  p_orig[k].distance == p_ovl[k].distance);
        }

        /* Unaligned overlay rejected; checksum & magic corruption detected. */
        nanovec_ivf_centroids_t bad;
        CHECK(nanovec_ivf_centroids_overlay(buf + 1U, written - 1U, &bad) == NANOVEC_ERR_INVALID_ARG);
        buf[NANOVEC_IVF_CENTROIDS_HDR_SZ + 7U] ^= 0xFFU;
        CHECK(nanovec_ivf_centroids_deserialize(buf, written, &bad) == NANOVEC_ERR_CORRUPT);
        CHECK(nanovec_ivf_centroids_overlay(buf, written, &bad) == NANOVEC_ERR_CORRUPT);
        buf[0] ^= 0xFFU;
        CHECK(nanovec_ivf_centroids_deserialize(buf, written, &bad) == NANOVEC_ERR_CORRUPT);

        nanovec_ivf_centroids_destroy(&ovl);
        nanovec_ivf_centroids_destroy(&dec);
        nanovec_aligned_free(buf);
        nanovec_ivf_centroids_destroy(&ivf);
    }

    free(raw_cents);
    free(query);
}

static void test_posting_list_layout_and_ops(void) {
    /* 1. Lazy init allocates nothing until first append/reserve. */
    nanovec_posting_list_t list;
    CHECK(nanovec_posting_list_init(&list, 16U * sizeof(float), 0U) == NANOVEC_SUCCESS);
    CHECK(list.count == 0U && list.live_count == 0U && list.capacity == 0U);
    CHECK(list.vids == NULL && list.vectors == NULL && list.tombstones == NULL);

    float vec[16];
    for (uint32_t i = 0U; i < 40U; ++i) {
        for (uint32_t d = 0U; d < 16U; ++d) {
            vec[d] = (float)(i * 16U + d);
        }
        uint32_t slot = UINT32_MAX;
        CHECK(nanovec_posting_list_append(&list, 1000ULL + (uint64_t)i, vec, &slot) ==
              NANOVEC_SUCCESS);
        CHECK(slot == i);
    }
    CHECK(list.count == 40U && list.live_count == 40U && list.capacity >= 40U);
    CHECK(((uintptr_t)list.vids & 63U) == 0U);
    CHECK(((uintptr_t)list.vectors & 63U) == 0U);
    CHECK(((uintptr_t)list.tombstones & 63U) == 0U);

    /* Bulk batch append on top of existing entries. */
    uint64_t batch_vids[25];
    float    batch_vecs[25 * 16];
    for (uint32_t i = 0U; i < 25U; ++i) {
        batch_vids[i] = 2000ULL + (uint64_t)i;
        for (uint32_t d = 0U; d < 16U; ++d) {
            batch_vecs[i * 16U + d] = (float)((40U + i) * 16U + d);
        }
    }
    CHECK(nanovec_posting_list_append_batch(&list, batch_vids, batch_vecs, 25U) == NANOVEC_SUCCESS);
    CHECK(list.count == 65U && list.live_count == 65U);
    CHECK(((uintptr_t)list.vids & 63U) == 0U);
    CHECK(((uintptr_t)list.vectors & 63U) == 0U);

    /* Mark deleted (including idempotent double-delete) and verify get / is_deleted. */
    for (uint32_t s = 0U; s < 65U; s += 3U) {
        CHECK(nanovec_posting_list_mark_deleted(&list, s) == NANOVEC_SUCCESS);
    }
    CHECK(nanovec_posting_list_mark_deleted(&list, 0U) == NANOVEC_SUCCESS); /* Idempotent */
    CHECK(list.live_count == 65U - 22U);
    CHECK(nanovec_posting_list_is_deleted(&list, 0U));
    CHECK(!nanovec_posting_list_is_deleted(&list, 1U));
    float fetched[16];
    CHECK(nanovec_posting_list_get(&list, 0U, fetched) == NANOVEC_ERR_NOT_FOUND);
    CHECK(nanovec_posting_list_get(&list, 1U, fetched) == NANOVEC_SUCCESS);
    CHECK(fetched[0] == 16.0f && fetched[15] == 31.0f);

    /* Compact preserves relative order and clears tombstones. */
    uint32_t reclaimed = nanovec_posting_list_compact(&list);
    CHECK(reclaimed == 22U);
    CHECK(list.count == 43U && list.live_count == 43U);
    CHECK(list.vids[0] == 1001ULL);
    CHECK(list.vids[1] == 1002ULL);
    CHECK(list.vids[2] == 1004ULL);
    for (uint32_t s = 0U; s < list.count; ++s) {
        CHECK(!nanovec_posting_list_is_deleted(&list, s));
    }

    /* Post-compaction append works cleanly. */
    CHECK(nanovec_posting_list_append(&list, 9999ULL, vec, NULL) == NANOVEC_SUCCESS);
    CHECK(list.count == 44U && list.live_count == 44U && list.vids[43] == 9999ULL);
    nanovec_posting_list_destroy(&list);

    /* 2. Stride-agnostic test (e.g. 24-byte PQ/SQ8 codes). */
    nanovec_posting_list_t pq_list;
    CHECK(nanovec_posting_list_init(&pq_list, 24U, 8U) == NANOVEC_SUCCESS);
    uint8_t code[24];
    for (uint32_t i = 0U; i < 20U; ++i) {
        memset(code, (int)(i + 1U), sizeof(code));
        CHECK(nanovec_posting_list_append(&pq_list, (uint64_t)i, code, NULL) == NANOVEC_SUCCESS);
    }
    uint8_t out_code[24];
    CHECK(nanovec_posting_list_get(&pq_list, 19U, out_code) == NANOVEC_SUCCESS);
    CHECK(out_code[0] == 20U && out_code[23] == 20U);
    nanovec_posting_list_destroy(&pq_list);
}

static void test_ivf_index_posting_lists_and_crud(void) {
    const uint16_t dim   = 32U;
    const uint32_t nlist = 16U;
    const size_t   N     = 1024U;

    nanovec_ivf_index_t idx;
    CHECK(nanovec_ivf_index_init(&idx, dim, NANOVEC_METRIC_L2, nlist) == NANOVEC_SUCCESS);
    CHECK(idx.initialized && !idx.coarse.trained);

    float    *vecs = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
    CHECK(vecs != NULL && vids != NULL);

    uint64_t rng = 0x50504956464C4953ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 10000ULL + (uint64_t)i * 5ULL;
        uint32_t grp = (uint32_t)(i % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 201ULL) - 100;
            vecs[i * dim + d] = (float)noise * 0.01f + ((d == grp) ? 8.0f : 0.0f);
        }
    }

    /* Adding before training must fail. */
    CHECK(nanovec_ivf_index_add(&idx, vids[0], vecs) == NANOVEC_ERR_INVALID_ARG);

    /* Train coarse quantizer, then bulk-add first 900 and single-add last 124. */
    CHECK(nanovec_ivf_index_train(&idx, vecs, N, NULL, NULL) == NANOVEC_SUCCESS);
    CHECK(idx.coarse.trained);
    CHECK(nanovec_ivf_index_add_batch(&idx, vids, vecs, 900U) == NANOVEC_SUCCESS);
    for (size_t i = 900U; i < N; ++i) {
        CHECK(nanovec_ivf_index_add(&idx, vids[i], vecs + i * dim) == NANOVEC_SUCCESS);
    }
    CHECK(idx.total_count == N && idx.live_count == N);
    CHECK(nanovec_ivf_index_add(&idx, vids[0], vecs) == NANOVEC_ERR_ALREADY_EXISTS);

    /* Verify posting list totals, alignment, and Voronoi cluster consistency. */
    size_t sum_count = 0U;
    size_t sum_live  = 0U;
    for (uint32_t c = 0U; c < nlist; ++c) {
        const nanovec_posting_list_t *pl = nanovec_ivf_index_list(&idx, c);
        CHECK(pl != NULL);
        if (pl->capacity > 0U) {
            CHECK(((uintptr_t)pl->vids & 63U) == 0U);
            CHECK(((uintptr_t)pl->vectors & 63U) == 0U);
            CHECK(((uintptr_t)pl->tombstones & 63U) == 0U);
        }
        sum_count += pl->count;
        sum_live  += pl->live_count;
    }
    CHECK(sum_count == N && sum_live == N);
    CHECK(nanovec_ivf_index_list(&idx, nlist) == NULL);

    /* Spot-check get() returns exact stored vector and nearest Voronoi cluster. */
    float fetched[32];
    for (size_t i = 0U; i < N; i += 17U) {
        uint32_t cid = UINT32_MAX;
        CHECK(nanovec_ivf_index_contains(&idx, vids[i]));
        CHECK(nanovec_ivf_index_get(&idx, vids[i], fetched, &cid) == NANOVEC_SUCCESS);
        CHECK(cid == nanovec_ivf_centroids_assign_one(&idx.coarse, vecs + i * dim, NULL));
        CHECK(memcmp(fetched, vecs + i * dim, (size_t)dim * sizeof(float)) == 0);
    }

    /* Delete 300 vectors, verify tombstoning and re-insertion with updated vector. */
    for (size_t i = 0U; i < 300U; ++i) {
        CHECK(nanovec_ivf_index_remove(&idx, vids[i]) == NANOVEC_SUCCESS);
    }
    CHECK(nanovec_ivf_index_remove(&idx, vids[0]) == NANOVEC_ERR_NOT_FOUND);
    CHECK(!nanovec_ivf_index_contains(&idx, vids[0]));
    CHECK(nanovec_ivf_index_get(&idx, vids[0], fetched, NULL) == NANOVEC_ERR_NOT_FOUND);
    CHECK(idx.live_count == N - 300U && idx.total_count == N);

    /* Re-insert deleted ID with a different vector (moves to another cluster). */
    CHECK(nanovec_ivf_index_add(&idx, vids[0], vecs + 500U * dim) == NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_index_contains(&idx, vids[0]));
    CHECK(idx.live_count == N - 299U && idx.total_count == N + 1U);
    uint32_t new_cid = UINT32_MAX;
    CHECK(nanovec_ivf_index_get(&idx, vids[0], fetched, &new_cid) == NANOVEC_SUCCESS);
    CHECK(memcmp(fetched, vecs + 500U * dim, (size_t)dim * sizeof(float)) == 0);
    CHECK(new_cid == nanovec_ivf_centroids_assign_one(&idx.coarse, vecs + 500U * dim, NULL));

    nanovec_ivf_index_destroy(&idx);
    free(vecs);
    free(vids);
}

static size_t count_recall_hits(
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

static void test_ivf_multiprobe_exact_and_recall(void) {
    const uint16_t         dim        = 48U;
    const uint32_t         nlist      = 32U;
    const size_t           N          = 2048U;
    const size_t           Q          = 30U;
    const uint32_t         K          = 10U;
    const nanovec_metric_t metrics[3] = {
        NANOVEC_METRIC_L2,
        NANOVEC_METRIC_COSINE,
        NANOVEC_METRIC_DOT
    };
    const uint32_t probes_list[5] = {1U, 2U, 4U, 8U, 32U};

    float    *centers = (float *)malloc((size_t)nlist * (size_t)dim * sizeof(float));
    float    *vecs    = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids    = (uint64_t *)malloc(N * sizeof(uint64_t));
    float    *queries = (float *)malloc(Q * (size_t)dim * sizeof(float));
    CHECK(centers != NULL && vecs != NULL && vids != NULL && queries != NULL);

    uint64_t rng = 0x5151495646524F55ULL;
    for (uint32_t c = 0U; c < nlist; ++c) {
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            centers[(size_t)c * dim + d] = (float)raw * 0.005f;
        }
        centers[(size_t)c * dim + (c % dim)] += 3.0f;
    }
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 70000ULL + (uint64_t)i * 3ULL;
        uint32_t c = (uint32_t)(i % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = centers[(size_t)c * dim + d] + (float)noise * 0.0012f;
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        uint32_t c = (uint32_t)(rng_next(&rng) % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            queries[q * dim + d] = centers[(size_t)c * dim + d] + (float)noise * 0.0018f;
        }
    }

    for (size_t mi = 0U; mi < 3U; ++mi) {
        nanovec_metric_t    metric = metrics[mi];
        nanovec_ivf_index_t idx;
        CHECK(nanovec_ivf_index_init(&idx, dim, metric, nlist) == NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_index_train(&idx, vecs, N, NULL, NULL) == NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_index_add_batch(&idx, vids, vecs, N) == NANOVEC_SUCCESS);

        double prev_recall  = -1.0;
        size_t prev_scanned = 0U;

        for (size_t pi = 0U; pi < 5U; ++pi) {
            uint32_t np            = probes_list[pi];
            size_t   total_hits    = 0U;
            size_t   total_scanned = 0U;

            for (size_t q = 0U; q < Q; ++q) {
                const float     *qv = queries + q * dim;
                nanovec_result_t truth[10];
                nanovec_result_t got[10];
                size_t           truth_n = 0U;
                size_t           got_n   = 0U;
                nanovec_ivf_search_stats_t stats;

                CHECK(nanovec_flat_search(qv, vecs, vids, N, dim, metric, K, truth, &truth_n) ==
                      NANOVEC_SUCCESS);
                CHECK(nanovec_ivf_index_search(&idx, qv, K, np, got, &got_n, &stats) ==
                      NANOVEC_SUCCESS);
                size_t expect_n = (stats.vectors_scanned < (size_t)K)
                    ? stats.vectors_scanned
                    : (size_t)K;
                CHECK(truth_n == K && got_n == expect_n);
                CHECK(stats.clusters_probed == np);
                CHECK(stats.vectors_scanned <= N);
                total_scanned += stats.vectors_scanned;

                /* Verify results are sorted ascending by (distance, id). */
                for (size_t r = 1U; r < got_n; ++r) {
                    CHECK(got[r - 1U].distance < got[r].distance ||
                          (got[r - 1U].distance == got[r].distance && got[r - 1U].id <= got[r].id));
                }

                if (np == nlist) {
                    /* Full probe must match brute-force flat search bit-for-bit. */
                    CHECK(stats.vectors_scanned == N);
                    for (size_t r = 0U; r < K; ++r) {
                        CHECK(got[r].id == truth[r].id && got[r].distance == truth[r].distance);
                    }
                }
                total_hits += count_recall_hits(got, got_n, truth, truth_n);
            }

            double recall = (double)total_hits / (double)(Q * K);
            CHECK(recall >= prev_recall - 1e-9);
            CHECK(total_scanned >= prev_scanned);
            if (np == 1U) {
                /* Single probe should scan only a small fraction of N. */
                CHECK(total_scanned < (Q * N) / 4U);
            }
            if (np == 8U) {
                CHECK(recall >= 0.95);
            }
            if (np == nlist) {
                CHECK(recall == 1.0);
            }
            prev_recall  = recall;
            prev_scanned = total_scanned;
        }

        nanovec_ivf_index_destroy(&idx);
    }

    free(centers);
    free(vecs);
    free(vids);
    free(queries);
}

static void test_ivf_multiprobe_tombstones_large_nprobe_and_edges(void) {
    const uint16_t dim   = 32U;
    const uint32_t nlist = 80U; /* > NANOVEC_IVF_STACK_NPROBE (64) */
    const size_t   N     = 800U;
    const uint32_t K_big = 75U; /* > NANOVEC_IVF_STACK_TOPK (64) */

    nanovec_ivf_index_t idx;
    CHECK(nanovec_ivf_index_init(&idx, dim, NANOVEC_METRIC_L2, nlist) == NANOVEC_SUCCESS);

    float    *vecs = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
    float     query[32];
    CHECK(vecs != NULL && vids != NULL);

    uint64_t rng = 0x51704B4E50524F42ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 1000ULL + (uint64_t)i;
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = (float)raw * 0.01f;
        }
    }
    for (uint16_t d = 0U; d < dim; ++d) {
        int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
        query[d] = (float)raw * 0.01f;
    }

    nanovec_result_t *res   = (nanovec_result_t *)malloc(K_big * sizeof(nanovec_result_t));
    nanovec_result_t *truth = (nanovec_result_t *)malloc(K_big * sizeof(nanovec_result_t));
    CHECK(res != NULL && truth != NULL);
    size_t got_n = 0U, truth_n = 0U;

    /* Untrained index must fail search. */
    CHECK(nanovec_ivf_index_search(&idx, query, 10U, 4U, res, &got_n, NULL) ==
          NANOVEC_ERR_INVALID_ARG);

    CHECK(nanovec_ivf_index_train(&idx, vecs, N, NULL, NULL) == NANOVEC_SUCCESS);
    /* Empty trained index returns 0 results cleanly. */
    CHECK(nanovec_ivf_index_search(&idx, query, 10U, 4U, res, &got_n, NULL) == NANOVEC_SUCCESS);
    CHECK(got_n == 0U);

    CHECK(nanovec_ivf_index_add_batch(&idx, vids, vecs, N) == NANOVEC_SUCCESS);

    /* Delete every vector in the top-1 closest cluster to query. */
    uint32_t closest_cid = nanovec_ivf_centroids_assign_one(&idx.coarse, query, NULL);
    const nanovec_posting_list_t *pl0 = nanovec_ivf_index_list(&idx, closest_cid);
    CHECK(pl0 != NULL && pl0->count > 0U);
    uint32_t del_n = pl0->count;
    uint64_t *del_ids = (uint64_t *)malloc((size_t)del_n * sizeof(uint64_t));
    CHECK(del_ids != NULL);
    memcpy(del_ids, pl0->vids, (size_t)del_n * sizeof(uint64_t));
    for (uint32_t i = 0U; i < del_n; ++i) {
        CHECK(nanovec_ivf_index_remove(&idx, del_ids[i]) == NANOVEC_SUCCESS);
    }
    free(del_ids);

    /* nprobe=1 hits the now-empty closest cluster -> 0 results, 0 scanned. */
    nanovec_ivf_search_stats_t stats;
    CHECK(nanovec_ivf_index_search(&idx, query, 10U, 1U, res, &got_n, &stats) == NANOVEC_SUCCESS);
    CHECK(got_n == 0U && stats.clusters_probed == 1U && stats.nonempty_probed == 0U &&
          stats.vectors_scanned == 0U);

    /* Full probe with nprobe > nlist and K_big > 64 matches flat index with identical deletions. */
    nanovec_flat_index_t flat_ref;
    CHECK(nanovec_flat_index_init(&flat_ref, dim, NANOVEC_METRIC_L2, N) == NANOVEC_SUCCESS);
    for (size_t i = 0U; i < N; ++i) {
        if (nanovec_ivf_index_contains(&idx, vids[i])) {
            CHECK(nanovec_flat_index_add(&flat_ref, vids[i], vecs + i * dim) == NANOVEC_SUCCESS);
        }
    }
    CHECK(nanovec_flat_index_search(&flat_ref, query, K_big, truth, &truth_n) == NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_index_search(&idx, query, K_big, nlist + 20U, res, &got_n, &stats) ==
          NANOVEC_SUCCESS);
    CHECK(got_n == truth_n && got_n == K_big);
    CHECK(stats.clusters_probed == nlist);
    CHECK(stats.vectors_scanned == idx.live_count);
    for (size_t r = 0U; r < K_big; ++r) {
        CHECK(res[r].id == truth[r].id && res[r].distance == truth[r].distance);
    }

    /* Boundary checks: top_k=0, nprobe=0, NULL args. */
    CHECK(nanovec_ivf_index_search(&idx, query, 0U, 4U, NULL, &got_n, NULL) == NANOVEC_SUCCESS);
    CHECK(got_n == 0U);
    CHECK(nanovec_ivf_index_search(&idx, query, 10U, 0U, res, &got_n, NULL) == NANOVEC_SUCCESS);
    CHECK(got_n == 0U);
    CHECK(nanovec_ivf_index_search(&idx, NULL, 10U, 4U, res, &got_n, NULL) ==
          NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_ivf_index_search(&idx, query, 10U, 4U, NULL, &got_n, NULL) ==
          NANOVEC_ERR_INVALID_ARG);

    nanovec_flat_index_destroy(&flat_ref);
    nanovec_ivf_index_destroy(&idx);
    free(res);
    free(truth);
    free(vecs);
    free(vids);
}

static void test_ivf_sq8_hybrid_recall_and_compression(void) {
    const uint16_t         dim        = 128U;
    const uint32_t         nlist      = 32U;
    const size_t           N          = 2048U;
    const size_t           Q          = 30U;
    const uint32_t         K          = 10U;
    const nanovec_metric_t metrics[3] = {
        NANOVEC_METRIC_L2,
        NANOVEC_METRIC_COSINE,
        NANOVEC_METRIC_DOT
    };

    float    *centers = (float *)malloc((size_t)nlist * (size_t)dim * sizeof(float));
    float    *vecs    = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids    = (uint64_t *)malloc(N * sizeof(uint64_t));
    float    *queries = (float *)malloc(Q * (size_t)dim * sizeof(float));
    CHECK(centers != NULL && vecs != NULL && vids != NULL && queries != NULL);

    uint64_t rng = 0x5252495646535138ULL;
    for (uint32_t c = 0U; c < nlist; ++c) {
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            centers[(size_t)c * dim + d] = (float)raw * 0.004f;
        }
        centers[(size_t)c * dim + (c % dim)] += 2.5f;
    }
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 90000ULL + (uint64_t)i * 2ULL;
        uint32_t c = (uint32_t)(i % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = centers[(size_t)c * dim + d] + (float)noise * 0.001f;
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        uint32_t c = (uint32_t)(rng_next(&rng) % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            queries[q * dim + d] = centers[(size_t)c * dim + d] + (float)noise * 0.0015f;
        }
    }

    for (size_t mi = 0U; mi < 3U; ++mi) {
        nanovec_metric_t    metric = metrics[mi];
        nanovec_ivf_index_t idx;
        CHECK(nanovec_ivf_index_init_sq8(&idx, dim, metric, nlist, true) == NANOVEC_SUCCESS);
        CHECK(idx.quant == NANOVEC_QUANT_SQ8);
        if (metric == NANOVEC_METRIC_DOT) {
            CHECK(idx.stride_bytes == (uint32_t)dim); /* Exact 4.0x compression */
        } else {
            CHECK(idx.stride_bytes == (uint32_t)dim + (uint32_t)sizeof(float));
        }

        /* Must reject add/search before train. */
        CHECK(nanovec_ivf_index_add(&idx, vids[0], vecs) == NANOVEC_ERR_INVALID_ARG);

        CHECK(nanovec_ivf_index_train(&idx, vecs, N, NULL, NULL) == NANOVEC_SUCCESS);
        CHECK(idx.coarse.trained && idx.sq8.trained);
        CHECK(nanovec_ivf_index_add_batch(&idx, vids, vecs, N - 20U) == NANOVEC_SUCCESS);
        for (size_t i = N - 20U; i < N; ++i) {
            CHECK(nanovec_ivf_index_add(&idx, vids[i], vecs + i * dim) == NANOVEC_SUCCESS);
        }
        CHECK(idx.live_count == N && idx.total_count == N);

        /* Verify SQ8 get() decodes within tight reconstruction error. */
        float recon[128];
        CHECK(nanovec_ivf_index_get(&idx, vids[42], recon, NULL) == NANOVEC_SUCCESS);
        double mse = 0.0;
        for (uint16_t d = 0U; d < dim; ++d) {
            double diff = (double)recon[d] - (double)vecs[42U * dim + d];
            mse += diff * diff;
        }
        mse /= (double)dim;
        CHECK(mse < 1e-3);

        /* Verify Recall@10 vs FP32 brute-force ground truth at nprobe=8 and full probe. */
        size_t hits_p8   = 0U;
        size_t hits_full = 0U;
        for (size_t q = 0U; q < Q; ++q) {
            const float     *qv = queries + q * dim;
            nanovec_result_t truth[10], got8[10], got_full[10];
            size_t           tn = 0U, n8 = 0U, nf = 0U;
            nanovec_ivf_search_stats_t st8, stf;

            CHECK(nanovec_flat_search(qv, vecs, vids, N, dim, metric, K, truth, &tn) ==
                  NANOVEC_SUCCESS);
            CHECK(nanovec_ivf_index_search(&idx, qv, K, 8U, got8, &n8, &st8) == NANOVEC_SUCCESS);
            CHECK(nanovec_ivf_index_search(&idx, qv, K, nlist, got_full, &nf, &stf) ==
                  NANOVEC_SUCCESS);
            CHECK(tn == K && nf == K && stf.vectors_scanned == N);

            for (size_t r = 1U; r < nf; ++r) {
                CHECK(got_full[r - 1U].distance <= got_full[r].distance);
            }
            hits_p8   += count_recall_hits(got8, n8, truth, tn);
            hits_full += count_recall_hits(got_full, nf, truth, tn);
        }

        double recall_p8   = (double)hits_p8 / (double)(Q * K);
        double recall_full = (double)hits_full / (double)(Q * K);
        CHECK(recall_full >= recall_p8 - 1e-9);
        CHECK(recall_full >= 0.90);
        if (metric != NANOVEC_METRIC_DOT) {
            CHECK(recall_p8 >= 0.88);
        }

        /* Verify tombstoning skips deleted vectors in SQ8 scan. */
        nanovec_result_t before[5], after[5];
        size_t           bn = 0U, an = 0U;
        CHECK(nanovec_ivf_index_search(&idx, queries, 5U, nlist, before, &bn, NULL) ==
              NANOVEC_SUCCESS);
        CHECK(bn == 5U);
        CHECK(nanovec_ivf_index_remove(&idx, before[0].id) == NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_index_search(&idx, queries, 5U, nlist, after, &an, NULL) ==
              NANOVEC_SUCCESS);
        CHECK(an == 5U);
        for (size_t r = 0U; r < an; ++r) {
            CHECK(after[r].id != before[0].id);
        }

        /* Zero-query edge case (especially for COSINE division-by-zero guard). */
        float zero_q[128];
        memset(zero_q, 0, sizeof(zero_q));
        CHECK(nanovec_ivf_index_search(&idx, zero_q, 5U, 4U, after, &an, NULL) == NANOVEC_SUCCESS);
        if (metric == NANOVEC_METRIC_COSINE) {
            for (size_t r = 0U; r < an; ++r) {
                CHECK(after[r].distance == 1.0f);
            }
        }

        nanovec_ivf_index_destroy(&idx);
    }

    /* Global SQ8 (per_dim = false) smoke test. */
    nanovec_ivf_index_t global_sq8;
    CHECK(nanovec_ivf_index_init_sq8(&global_sq8, dim, NANOVEC_METRIC_L2, 16U, false) ==
          NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_index_train(&global_sq8, vecs, N, NULL, NULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_index_add_batch(&global_sq8, vids, vecs, 512U) == NANOVEC_SUCCESS);
    nanovec_result_t res[5];
    size_t           rn = 0U;
    CHECK(nanovec_ivf_index_search(&global_sq8, queries, 5U, 4U, res, &rn, NULL) ==
          NANOVEC_SUCCESS);
    CHECK(rn > 0U);
    nanovec_ivf_index_destroy(&global_sq8);

    free(centers);
    free(vecs);
    free(vids);
    free(queries);
}

static void test_ivf_pq_residual_l2_and_compression(void) {
    const uint16_t dim   = 64U;
    const uint16_t m     = 16U; /* 16 bytes vs 256 bytes FP32 -> 16x compression */
    const uint32_t nlist = 16U;
    const size_t   N     = 1024U;
    const size_t   Q     = 25U;
    const uint32_t K     = 10U;

    float    *centers = (float *)malloc((size_t)nlist * (size_t)dim * sizeof(float));
    float    *vecs    = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids    = (uint64_t *)malloc(N * sizeof(uint64_t));
    float    *queries = (float *)malloc(Q * (size_t)dim * sizeof(float));
    CHECK(centers != NULL && vecs != NULL && vids != NULL && queries != NULL);

    uint64_t rng = 0x5353495646505101ULL;
    for (uint32_t c = 0U; c < nlist; ++c) {
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            centers[(size_t)c * dim + d] = (float)raw * 0.006f;
        }
        centers[(size_t)c * dim + (c % dim)] += 4.0f;
    }
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 30000ULL + (uint64_t)i * 3ULL;
        uint32_t c = (uint32_t)(i % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = centers[(size_t)c * dim + d] + (float)noise * 0.0008f;
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        uint32_t c = (uint32_t)(rng_next(&rng) % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            queries[q * dim + d] = centers[(size_t)c * dim + d] + (float)noise * 0.001f;
        }
    }

    nanovec_ivf_pq_t idx_res, idx_raw;
    CHECK(nanovec_ivf_pq_init(&idx_res, dim, NANOVEC_METRIC_L2, nlist, m, true) == NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_pq_init(&idx_raw, dim, NANOVEC_METRIC_L2, nlist, m, false) == NANOVEC_SUCCESS);
    CHECK(idx_res.by_residual && !idx_raw.by_residual);

    nanovec_ivf_pq_train_params_t tp;
    memset(&tp, 0, sizeof(tp));
    tp.coarse.max_iters = 20U;
    tp.pq_iters         = 12U;

    CHECK(nanovec_ivf_pq_train(&idx_res, vecs, N, &tp, NULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_pq_train(&idx_raw, vecs, N, &tp, NULL) == NANOVEC_SUCCESS);
    CHECK(idx_res.coarse.trained && idx_res.pq.trained);

    CHECK(nanovec_ivf_pq_add_batch(&idx_res, vids, vecs, N - 16U) == NANOVEC_SUCCESS);
    for (size_t i = N - 16U; i < N; ++i) {
        CHECK(nanovec_ivf_pq_add(&idx_res, vids[i], vecs + i * dim) == NANOVEC_SUCCESS);
    }
    CHECK(nanovec_ivf_pq_add_batch(&idx_raw, vids, vecs, N) == NANOVEC_SUCCESS);
    CHECK(idx_res.live_count == N && idx_res.total_count == N);
    CHECK(nanovec_ivf_pq_add(&idx_res, vids[0], vecs) == NANOVEC_ERR_ALREADY_EXISTS);

    /* Verify posting list stride is strictly M bytes (16x compression vs FP32). */
    for (uint32_t c = 0U; c < nlist; ++c) {
        const nanovec_posting_list_t *pl = nanovec_ivf_pq_list(&idx_res, c);
        CHECK(pl != NULL && pl->stride_bytes == (uint32_t)m);
    }

    /* Residual encoding should reconstruct with lower MSE than raw PQ. */
    double mse_res = 0.0, mse_raw = 0.0;
    float  recon[64];
    for (size_t i = 0U; i < 64U; ++i) {
        CHECK(nanovec_ivf_pq_get(&idx_res, vids[i], recon, NULL) == NANOVEC_SUCCESS);
        for (uint16_t d = 0U; d < dim; ++d) {
            double diff = (double)recon[d] - (double)vecs[i * dim + d];
            mse_res += diff * diff;
        }
        CHECK(nanovec_ivf_pq_get(&idx_raw, vids[i], recon, NULL) == NANOVEC_SUCCESS);
        for (uint16_t d = 0U; d < dim; ++d) {
            double diff = (double)recon[d] - (double)vecs[i * dim + d];
            mse_raw += diff * diff;
        }
    }
    mse_res /= (double)(64U * dim);
    mse_raw /= (double)(64U * dim);
    CHECK(mse_res < mse_raw);

    /* Verify Recall@10 vs FP32 brute-force ground truth at nprobe=4 and nprobe=nlist. */
    size_t hits_p4   = 0U;
    size_t hits_full = 0U;
    for (size_t q = 0U; q < Q; ++q) {
        const float     *qv = queries + q * dim;
        nanovec_result_t truth[10], got4[10], gotf[10];
        size_t           tn = 0U, n4 = 0U, nf = 0U;
        nanovec_ivf_search_stats_t st4, stf;

        CHECK(nanovec_flat_search(qv, vecs, vids, N, dim, NANOVEC_METRIC_L2, K, truth, &tn) ==
              NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_pq_search(&idx_res, qv, K, 4U, got4, &n4, &st4) == NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_pq_search(&idx_res, qv, K, nlist, gotf, &nf, &stf) == NANOVEC_SUCCESS);
        CHECK(tn == K && nf == K && stf.vectors_scanned == N);
        for (size_t r = 1U; r < nf; ++r) {
            CHECK(gotf[r - 1U].distance <= gotf[r].distance);
        }
        hits_p4   += count_recall_hits(got4, n4, truth, tn);
        hits_full += count_recall_hits(gotf, nf, truth, tn);
    }
    double rec4 = (double)hits_p4 / (double)(Q * K);
    double recf = (double)hits_full / (double)(Q * K);
    CHECK(recf >= rec4 - 1e-9);
    CHECK(rec4 >= 0.75);
    CHECK(recf >= 0.80);

    /* Tombstoning & re-insertion verification. */
    nanovec_result_t b[5], a[5];
    size_t           bn = 0U, an = 0U;
    CHECK(nanovec_ivf_pq_search(&idx_res, queries, 5U, nlist, b, &bn, NULL) == NANOVEC_SUCCESS);
    CHECK(bn == 5U);
    CHECK(nanovec_ivf_pq_remove(&idx_res, b[0].id) == NANOVEC_SUCCESS);
    CHECK(!nanovec_ivf_pq_contains(&idx_res, b[0].id));
    CHECK(nanovec_ivf_pq_remove(&idx_res, b[0].id) == NANOVEC_ERR_NOT_FOUND);
    CHECK(nanovec_ivf_pq_search(&idx_res, queries, 5U, nlist, a, &an, NULL) == NANOVEC_SUCCESS);
    for (size_t r = 0U; r < an; ++r) {
        CHECK(a[r].id != b[0].id);
    }
    CHECK(nanovec_ivf_pq_add(&idx_res, b[0].id, queries) == NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_pq_contains(&idx_res, b[0].id));

    nanovec_ivf_pq_destroy(&idx_res);
    nanovec_ivf_pq_destroy(&idx_raw);
    free(centers);
    free(vecs);
    free(vids);
    free(queries);
}

static void test_ivf_pq_cosine_dot_and_edge_cases(void) {
    const uint16_t dim   = 64U;
    const uint16_t m     = 16U;
    const uint32_t nlist = 16U;
    const size_t   N     = 512U;

    float    *vecs = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
    float     query[64];
    CHECK(vecs != NULL && vids != NULL);

    uint64_t rng = 0x53434F53444F54ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 1000ULL + (uint64_t)i;
        uint32_t c = (uint32_t)(i % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = (float)noise * 0.002f + ((d == c) ? 3.0f : 0.0f);
        }
    }
    memcpy(query, vecs + 7U * dim, sizeof(query));

    const nanovec_metric_t metrics[2] = {NANOVEC_METRIC_COSINE, NANOVEC_METRIC_DOT};
    for (size_t mi = 0U; mi < 2U; ++mi) {
        nanovec_ivf_pq_t idx;
        CHECK(nanovec_ivf_pq_init(&idx, dim, metrics[mi], nlist, m, true) == NANOVEC_SUCCESS);
        CHECK(!idx.by_residual); /* Auto-disabled for COSINE / DOT */

        nanovec_ivf_pq_train_params_t tp;
        memset(&tp, 0, sizeof(tp));
        tp.coarse.max_iters = 15U;
        tp.pq_iters         = 10U;

        CHECK(nanovec_ivf_pq_train(&idx, vecs, N, &tp, NULL) == NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_pq_add_batch(&idx, vids, vecs, N) == NANOVEC_SUCCESS);

        nanovec_result_t res[10], truth[10];
        size_t           rn = 0U, tn = 0U;
        CHECK(nanovec_flat_search(query, vecs, vids, N, dim, metrics[mi], 10U, truth, &tn) ==
              NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_pq_search(&idx, query, 10U, nlist, res, &rn, NULL) == NANOVEC_SUCCESS);
        CHECK(rn == 10U);
        CHECK(count_recall_hits(res, rn, truth, tn) >= 7U);

        /* Boundary checks. */
        CHECK(nanovec_ivf_pq_search(&idx, query, 0U, 4U, NULL, &rn, NULL) == NANOVEC_SUCCESS);
        CHECK(rn == 0U);
        CHECK(nanovec_ivf_pq_search(&idx, query, 5U, 0U, res, &rn, NULL) == NANOVEC_SUCCESS);
        CHECK(rn == 0U);
        nanovec_ivf_pq_destroy(&idx);
    }

    /* Invalid args: dim not divisible by m, unsupported HAMMING, untrained search. */
    nanovec_ivf_pq_t bad;
    CHECK(nanovec_ivf_pq_init(&bad, 65U, NANOVEC_METRIC_L2, 16U, 16U, true) ==
          NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_ivf_pq_init(&bad, 64U, NANOVEC_METRIC_HAMMING, 16U, 16U, true) ==
          NANOVEC_ERR_UNSUPPORTED);
    CHECK(nanovec_ivf_pq_init(&bad, 64U, NANOVEC_METRIC_L2, 16U, 16U, true) == NANOVEC_SUCCESS);
    nanovec_result_t res[5];
    size_t           rn = 0U;
    CHECK(nanovec_ivf_pq_search(&bad, query, 5U, 4U, res, &rn, NULL) == NANOVEC_ERR_INVALID_ARG);
    nanovec_ivf_pq_destroy(&bad);

    free(vecs);
    free(vids);
}

static void test_gc_ivf_flat_and_sq8_compaction(void) {
    const uint16_t dim   = 32U;
    const uint32_t nlist = 16U;
    const size_t   N     = 1024U;

    float    *vecs = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
    float     query[32];
    CHECK(vecs != NULL && vids != NULL);

    uint64_t rng = 0x54544743434F4D50ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 20000ULL + (uint64_t)i * 3ULL;
        uint32_t c = (uint32_t)(i % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = (float)noise * 0.004f + ((d == c) ? 5.0f : 0.0f);
        }
    }
    for (uint16_t d = 0U; d < dim; ++d) {
        int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
        query[d] = (float)noise * 0.004f;
    }

    for (int mode = 0; mode < 2; ++mode) {
        nanovec_ivf_index_t idx;
        if (mode == 0) {
            CHECK(nanovec_ivf_index_init(&idx, dim, NANOVEC_METRIC_L2, nlist) == NANOVEC_SUCCESS);
        } else {
            CHECK(nanovec_ivf_index_init_sq8(&idx, dim, NANOVEC_METRIC_L2, nlist, true) ==
                  NANOVEC_SUCCESS);
        }
        CHECK(nanovec_ivf_index_train(&idx, vecs, N, NULL, NULL) == NANOVEC_SUCCESS);
        CHECK(nanovec_ivf_index_add_batch(&idx, vids, vecs, N) == NANOVEC_SUCCESS);
        CHECK(nanovec_gc_ivf_fragmentation(&idx) == 0.0f);

        /* Delete 75% of vectors and update 50 live vectors (creates tombstones in old lists). */
        for (size_t i = 0U; i < N; ++i) {
            if ((i % 4U) != 0U) {
                CHECK(nanovec_ivf_index_remove(&idx, vids[i]) == NANOVEC_SUCCESS);
            }
        }
        for (size_t i = 0U; i < 200U; i += 4U) {
            /* Update live vector vids[i] with a vector from a different cluster. */
            CHECK(nanovec_ivf_index_update(&idx, vids[i], vecs + ((i + 7U) % N) * dim) ==
                  NANOVEC_SUCCESS);
        }
        CHECK(idx.live_count == 256U);
        CHECK(idx.total_count == N + 50U);
        CHECK(nanovec_gc_ivf_fragmentation(&idx) > 0.70f);

        /* Capture exact search results BEFORE compaction. */
        nanovec_result_t before[15], after[15];
        size_t           bn = 0U, an = 0U;
        CHECK(nanovec_ivf_index_search(&idx, query, 15U, nlist, before, &bn, NULL) ==
              NANOVEC_SUCCESS);
        CHECK(bn == 15U);

        /* Run full GC compaction with shrink_to_fit. */
        nanovec_gc_policy_t pol = nanovec_gc_policy_full();
        nanovec_gc_stats_t  st;
        CHECK(nanovec_gc_compact_ivf(&idx, &pol, &st) == NANOVEC_SUCCESS);
        CHECK(st.lists_inspected == nlist);
        CHECK(st.lists_compacted > 0U);
        CHECK(st.slots_reclaimed == (N + 50U) - 256U);
        CHECK(st.bytes_reclaimed > 0U);
        CHECK(idx.total_count == 256U && idx.live_count == 256U);
        CHECK(idx.id_map_tombstones == 0U);
        CHECK(nanovec_gc_ivf_fragmentation(&idx) == 0.0f);

        /* Verify EVERY live VID resolves accurately after slot remapping. */
        float fetched[32];
        for (size_t i = 0U; i < N; ++i) {
            if ((i % 4U) == 0U) {
                CHECK(nanovec_ivf_index_contains(&idx, vids[i]));
                uint32_t cid = UINT32_MAX;
                CHECK(nanovec_ivf_index_get(&idx, vids[i], fetched, &cid) == NANOVEC_SUCCESS);
                CHECK(cid < nlist);
                if (mode == 0) {
                    const float *exp = (i < 200U)
                        ? (vecs + ((i + 7U) % N) * dim)
                        : (vecs + i * dim);
                    CHECK(memcmp(fetched, exp, (size_t)dim * sizeof(float)) == 0);
                }
            } else {
                CHECK(!nanovec_ivf_index_contains(&idx, vids[i]));
            }
        }

        /* Verify search results AFTER compaction are bit-for-bit identical to BEFORE. */
        CHECK(nanovec_ivf_index_search(&idx, query, 15U, nlist, after, &an, NULL) ==
              NANOVEC_SUCCESS);
        CHECK(an == bn);
        for (size_t r = 0U; r < bn; ++r) {
            CHECK(after[r].id == before[r].id && after[r].distance == before[r].distance);
        }

        /* Delete ALL remaining live vectors and compact -> all posting lists freed to 0 capacity. */
        for (size_t i = 0U; i < N; i += 4U) {
            CHECK(nanovec_ivf_index_remove(&idx, vids[i]) == NANOVEC_SUCCESS);
        }
        CHECK(nanovec_gc_compact_ivf(&idx, &pol, &st) == NANOVEC_SUCCESS);
        CHECK(idx.live_count == 0U && idx.total_count == 0U);
        CHECK(st.slots_reclaimed == 256U && st.bytes_reclaimed > 0U);
        for (uint32_t c = 0U; c < nlist; ++c) {
            const nanovec_posting_list_t *pl = nanovec_ivf_index_list(&idx, c);
            CHECK(pl->count == 0U && pl->capacity == 0U && pl->vids == NULL && pl->vectors == NULL);
        }

        /* Post-full-drain re-insertion works cleanly. */
        CHECK(nanovec_ivf_index_add(&idx, vids[0], vecs) == NANOVEC_SUCCESS);
        CHECK(idx.live_count == 1U && nanovec_ivf_index_contains(&idx, vids[0]));
        nanovec_ivf_index_destroy(&idx);
    }

    free(vecs);
    free(vids);
}

static void test_gc_ivf_pq_compaction_and_updates(void) {
    const uint16_t dim   = 64U;
    const uint16_t m     = 16U;
    const uint32_t nlist = 16U;
    const size_t   N     = 512U;

    float    *vecs = (float *)malloc(N * (size_t)dim * sizeof(float));
    uint64_t *vids = (uint64_t *)malloc(N * sizeof(uint64_t));
    float     query[64];
    CHECK(vecs != NULL && vids != NULL);

    uint64_t rng = 0x5450514743ULL;
    for (size_t i = 0U; i < N; ++i) {
        vids[i] = 40000ULL + (uint64_t)i;
        uint32_t c = (uint32_t)(i % nlist);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            vecs[i * dim + d] = (float)noise * 0.002f + ((d == c) ? 4.0f : 0.0f);
        }
    }
    memcpy(query, vecs + 3U * dim, sizeof(query));

    nanovec_ivf_pq_t idx;
    CHECK(nanovec_ivf_pq_init(&idx, dim, NANOVEC_METRIC_L2, nlist, m, true) == NANOVEC_SUCCESS);
    nanovec_ivf_pq_train_params_t tp;
    memset(&tp, 0, sizeof(tp));
    tp.coarse.max_iters = 15U;
    tp.pq_iters         = 10U;
    CHECK(nanovec_ivf_pq_train(&idx, vecs, N, &tp, NULL) == NANOVEC_SUCCESS);
    CHECK(nanovec_ivf_pq_add_batch(&idx, vids, vecs, N) == NANOVEC_SUCCESS);

    /* Remove ~75% of vectors and update 32 live vectors. */
    for (size_t i = 0U; i < N; ++i) {
        if ((i % 4U) != 0U) {
            CHECK(nanovec_ivf_pq_remove(&idx, vids[i]) == NANOVEC_SUCCESS);
        }
    }
    for (size_t i = 0U; i < 128U; i += 4U) {
        CHECK(nanovec_ivf_pq_update(&idx, vids[i], vecs + ((i + 5U) % N) * dim) == NANOVEC_SUCCESS);
    }
    CHECK(idx.live_count == 128U);
    CHECK(nanovec_gc_ivf_pq_fragmentation(&idx) > 0.70f);

    nanovec_result_t before[10], after[10];
    size_t           bn = 0U, an = 0U;
    CHECK(nanovec_ivf_pq_search(&idx, query, 10U, nlist, before, &bn, NULL) == NANOVEC_SUCCESS);
    CHECK(bn == 10U);

    nanovec_gc_stats_t st;
    CHECK(nanovec_gc_compact_ivf_pq(&idx, NULL, &st) == NANOVEC_SUCCESS);
    CHECK(st.slots_reclaimed == (N + 32U) - 128U);
    CHECK(st.bytes_reclaimed > 0U);
    CHECK(idx.total_count == 128U && idx.live_count == 128U && idx.id_map_tombstones == 0U);
    CHECK(nanovec_gc_ivf_pq_fragmentation(&idx) == 0.0f);

    /* Exact ADC result preservation after compaction. */
    CHECK(nanovec_ivf_pq_search(&idx, query, 10U, nlist, after, &an, NULL) == NANOVEC_SUCCESS);
    CHECK(an == bn);
    for (size_t r = 0U; r < bn; ++r) {
        CHECK(after[r].id == before[r].id && after[r].distance == before[r].distance);
    }

    /* Standalone posting list GC policy threshold test + invalid-arg checks. */
    nanovec_posting_list_t pl;
    CHECK(nanovec_posting_list_init(&pl, 16U, 64U) == NANOVEC_SUCCESS);
    uint8_t dummy[16] = {0};
    for (uint32_t i = 0U; i < 64U; ++i) {
        CHECK(nanovec_posting_list_append(&pl, (uint64_t)i, dummy, NULL) == NANOVEC_SUCCESS);
    }
    CHECK(nanovec_posting_list_mark_deleted(&pl, 0U) == NANOVEC_SUCCESS);
    nanovec_gc_policy_t strict = nanovec_gc_policy_default(); /* 25% & min 16 dead */
    CHECK(!nanovec_gc_should_compact_list(&pl, &strict));
    CHECK(nanovec_gc_compact_posting_list(&pl, &strict, &st) == NANOVEC_SUCCESS);
    CHECK(st.lists_compacted == 0U && pl.count == 64U);
    nanovec_posting_list_destroy(&pl);

    CHECK(nanovec_gc_compact_ivf(NULL, NULL, &st) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_gc_compact_ivf_pq(NULL, NULL, &st) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_gc_compact_posting_list(NULL, NULL, &st) == NANOVEC_ERR_INVALID_ARG);

    nanovec_ivf_pq_destroy(&idx);
    free(vecs);
    free(vids);
}

static double test_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void test_ivf_benchmark_and_autotune(void) {
    /* 1. Heuristic nlist scaling checks. */
    CHECK(nanovec_ivf_suggest_nlist(0U) == 1U);
    CHECK(nanovec_ivf_suggest_nlist(16U) == 1U);
    CHECK(nanovec_ivf_suggest_nlist(1024U) == 32U);
    CHECK(nanovec_ivf_suggest_nlist(4096U) == 128U);
    CHECK(nanovec_ivf_suggest_nlist(1000000U) >= 1000U &&
          nanovec_ivf_suggest_nlist(1000000U) <= 65536U);

    /* 2. Synthetic clustered dataset (N=4096, dim=64, 40 calibration queries). */
    const uint16_t dim   = 64U;
    const size_t   N     = 4096U;
    const size_t   Q     = 40U;
    const uint32_t K     = 10U;
    const uint32_t ng    = 48U;

    float *centers = (float *)malloc((size_t)ng * (size_t)dim * sizeof(float));
    float *base    = (float *)malloc(N * (size_t)dim * sizeof(float));
    float *queries = (float *)malloc(Q * (size_t)dim * sizeof(float));
    CHECK(centers != NULL && base != NULL && queries != NULL);

    uint64_t rng = 0x55554155544F5455ULL;
    for (uint32_t g = 0U; g < ng; ++g) {
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t raw = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            centers[(size_t)g * dim + d] = (float)raw * 0.005f;
        }
        centers[(size_t)g * dim + (g % dim)] += 3.5f;
    }
    for (size_t i = 0U; i < N; ++i) {
        uint32_t g = (uint32_t)(i % ng);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            base[i * dim + d] = centers[(size_t)g * dim + d] + (float)noise * 0.0012f;
        }
    }
    for (size_t q = 0U; q < Q; ++q) {
        uint32_t g = (uint32_t)(rng_next(&rng) % ng);
        for (uint16_t d = 0U; d < dim; ++d) {
            int32_t noise = (int32_t)(rng_next(&rng) % 2001ULL) - 1000;
            queries[q * dim + d] = centers[(size_t)g * dim + d] + (float)noise * 0.0016f;
        }
    }

    /* Baseline brute-force flat latency for comparison. */
    nanovec_result_t flat_res[10];
    size_t           fn = 0U;
    double           t0 = test_now_us();
    for (size_t q = 0U; q < Q; ++q) {
        CHECK(nanovec_flat_search(
                  queries + q * dim, base, NULL, N, dim, NANOVEC_METRIC_L2, K, flat_res, &fn
              ) == NANOVEC_SUCCESS);
    }
    double flat_us = (test_now_us() - t0) / (double)Q;

    /* 3. Auto-tune IVF-Flat targeting 95% Recall@10. */
    nanovec_ivf_tune_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim            = dim;
    cfg.metric         = NANOVEC_METRIC_L2;
    cfg.quant          = NANOVEC_QUANT_NONE;
    cfg.top_k          = K;
    cfg.target_recall  = 0.95f;
    cfg.max_candidates = 4U;
    cfg.kmeans_iters   = 15U;
    cfg.seed           = 0x55AAULL;

    nanovec_ivf_tune_result_t tune_fp32;
    CHECK(nanovec_ivf_autotune(base, N, queries, Q, &cfg, &tune_fp32) == NANOVEC_SUCCESS);
    CHECK(tune_fp32.target_met);
    CHECK(tune_fp32.achieved_recall >= 0.95f);
    CHECK(tune_fp32.best_nlist >= 1U && tune_fp32.best_nprobe >= 1U &&
          tune_fp32.best_nprobe <= tune_fp32.best_nlist);
    CHECK(tune_fp32.avg_scan_ratio > 0.0 && tune_fp32.avg_scan_ratio < 0.50);

    (void)printf(
        "  [IVF-AutoTune FP32] N=%zu dim=%u | C=%u nprobe=%u | Recall@%u=%.1f%% | "
        "scan=%.1f%% | ivf=%.1f us vs flat=%.1f us\n",
        N, dim, tune_fp32.best_nlist, tune_fp32.best_nprobe, K,
        (double)tune_fp32.achieved_recall * 100.0,
        tune_fp32.avg_scan_ratio * 100.0,
        tune_fp32.avg_query_us, flat_us
    );

    /* 4. Auto-tune IVF-SQ8 targeting 90% Recall@10. */
    cfg.quant         = NANOVEC_QUANT_SQ8;
    cfg.target_recall = 0.90f;
    nanovec_ivf_tune_result_t tune_sq8;
    CHECK(nanovec_ivf_autotune(base, N, queries, Q, &cfg, &tune_sq8) == NANOVEC_SUCCESS);
    CHECK(tune_sq8.target_met);
    CHECK(tune_sq8.achieved_recall >= 0.90f);
    CHECK(tune_sq8.best_nlist >= 1U && tune_sq8.best_nprobe >= 1U &&
          tune_sq8.best_nprobe <= tune_sq8.best_nlist);

    (void)printf(
        "  [IVF-AutoTune SQ8 ] N=%zu dim=%u | C=%u nprobe=%u | Recall@%u=%.1f%% | "
        "scan=%.1f%% | ivf=%.1f us\n",
        N, dim, tune_sq8.best_nlist, tune_sq8.best_nprobe, K,
        (double)tune_sq8.achieved_recall * 100.0,
        tune_sq8.avg_scan_ratio * 100.0,
        tune_sq8.avg_query_us
    );

    /* 5. Invalid-arg guards. */
    nanovec_ivf_tune_result_t bad_res;
    CHECK(nanovec_ivf_autotune(NULL, N, queries, Q, &cfg, &bad_res) == NANOVEC_ERR_INVALID_ARG);
    CHECK(nanovec_ivf_autotune(base, 0U, queries, Q, &cfg, &bad_res) == NANOVEC_ERR_INVALID_ARG);
    cfg.target_recall = 1.5f;
    CHECK(nanovec_ivf_autotune(base, N, queries, Q, &cfg, &bad_res) == NANOVEC_ERR_INVALID_ARG);
    cfg.target_recall = 0.95f;
    cfg.metric        = NANOVEC_METRIC_HAMMING;
    CHECK(nanovec_ivf_autotune(base, N, queries, Q, &cfg, &bad_res) == NANOVEC_ERR_INVALID_ARG);

    free(centers);
    free(base);
    free(queries);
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
    test_ivf_centroids_train_and_voronoi();
    test_ivf_centroids_route_and_serialize();
    test_posting_list_layout_and_ops();
    test_ivf_index_posting_lists_and_crud();
    test_ivf_multiprobe_exact_and_recall();
    test_ivf_multiprobe_tombstones_large_nprobe_and_edges();
    test_ivf_sq8_hybrid_recall_and_compression();
    test_ivf_pq_residual_l2_and_compression();
    test_ivf_pq_cosine_dot_and_edge_cases();
    test_gc_ivf_flat_and_sq8_compaction();
    test_gc_ivf_pq_compaction_and_updates();
    test_ivf_benchmark_and_autotune();
    (void)printf("test_ivf: Phase 46-55 Module 6 (Flat + IVF + GC + AutoTune) ALL PASSED\n");
    return 0;
}
