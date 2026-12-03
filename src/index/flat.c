/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/flat.h"
#include "core/alloc.h"
#include "core/cpu.h"
#include "core/error.h"
#include "math/distance.h"
#include "math/prefetch.h"
#include "quant/bq.h"

#include <pthread.h>
#include <string.h>

#define NANOVEC_FLAT_MIN_SLOTS    64U
#define NANOVEC_FLAT_MIN_CAPACITY 16U

enum {
    NANOVEC_FLAT_SLOT_EMPTY     = 0,
    NANOVEC_FLAT_SLOT_OCCUPIED  = 1,
    NANOVEC_FLAT_SLOT_TOMBSTONE = 2
};

static inline uint64_t nanovec_flat_hash_u64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline bool nanovec_flat_metric_valid(nanovec_metric_t metric) {
    return metric == NANOVEC_METRIC_L2 || metric == NANOVEC_METRIC_COSINE ||
           metric == NANOVEC_METRIC_DOT || metric == NANOVEC_METRIC_HAMMING;
}

static inline bool nanovec_flat_is_tombstone(const uint8_t *tombstones, size_t slot) {
    return tombstones != NULL && ((tombstones[slot >> 3] >> (slot & 7U)) & 1U) != 0U;
}

static inline void nanovec_flat_set_tombstone(uint8_t *tombstones, size_t slot, bool dead) {
    uint8_t mask = (uint8_t)(1U << (slot & 7U));
    if (dead) {
        tombstones[slot >> 3] |= mask;
    } else {
        tombstones[slot >> 3] &= (uint8_t)(~mask);
    }
}

size_t nanovec_flat_stride_bytes(uint16_t dim, nanovec_metric_t metric) {
    if (dim == 0U || !nanovec_flat_metric_valid(metric)) {
        return 0U;
    }
    if (metric == NANOVEC_METRIC_HAMMING) {
        return nanovec_bq_byte_size((uint32_t)dim);
    }
    return (size_t)dim * sizeof(float);
}

static nanovec_status_t nanovec_flat_scan_f32_range(
    const float          *query,
    const float          *vectors,
    const nanovec_vid_t  *vids,
    uint64_t              id_offset,
    size_t                count,
    uint16_t              dim,
    nanovec_dist_f32_fn_t dist_fn,
    const uint8_t        *tombstones,
    size_t                tomb_offset,
    nanovec_heap_t       *heap
) {
    if (count == 0U || heap->capacity == 0U) {
        return NANOVEC_SUCCESS;
    }

    const size_t stride_f  = (size_t)dim;
    const size_t vec_bytes = stride_f * sizeof(float);
    const size_t pf_ahead  = 2U;

    for (size_t i = 0U; i < count; ++i) {
        if (i + pf_ahead < count) {
            const float *pf_vec = vectors + (i + pf_ahead) * stride_f;
            nanovec_prefetch_l1(pf_vec);
            if (vec_bytes > NANOVEC_CACHE_LINE) {
                nanovec_prefetch_l1((const uint8_t *)pf_vec + NANOVEC_CACHE_LINE);
            }
        }

        if (nanovec_flat_is_tombstone(tombstones, tomb_offset + i)) {
            continue;
        }

        float dist = dist_fn(query, vectors + i * stride_f, (uint32_t)dim);
        if (dist <= nanovec_heap_threshold(heap)) {
            nanovec_vid_t vid = (vids != NULL) ? vids[i] : (nanovec_vid_t)(id_offset + (uint64_t)i);
            (void)nanovec_heap_push(heap, vid, dist);
        }
    }
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_flat_scan_hamming_range(
    const uint64_t      *query_bits,
    const uint64_t      *vectors,
    const nanovec_vid_t *vids,
    uint64_t             id_offset,
    size_t               count,
    uint32_t             num_words,
    const uint8_t       *tombstones,
    size_t               tomb_offset,
    nanovec_heap_t      *heap
) {
    if (count == 0U || heap->capacity == 0U) {
        return NANOVEC_SUCCESS;
    }

    const size_t stride_w = (size_t)num_words;
    const size_t pf_ahead = 4U;

    for (size_t i = 0U; i < count; ++i) {
        if (i + pf_ahead < count) {
            nanovec_prefetch_l1(vectors + (i + pf_ahead) * stride_w);
        }
        if (nanovec_flat_is_tombstone(tombstones, tomb_offset + i)) {
            continue;
        }
        uint32_t h = nanovec_dist_hamming_fn(query_bits, vectors + i * stride_w, num_words);
        float    d = (float)h;
        if (d <= nanovec_heap_threshold(heap)) {
            nanovec_vid_t vid = (vids != NULL) ? vids[i] : (nanovec_vid_t)(id_offset + (uint64_t)i);
            (void)nanovec_heap_push(heap, vid, d);
        }
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_flat_scan_f32(
    const float         *query,
    const float         *vectors,
    const nanovec_vid_t *vids,
    uint64_t             id_offset,
    size_t               count,
    uint16_t             dim,
    nanovec_metric_t     metric,
    const uint8_t       *tombstones,
    nanovec_heap_t      *heap
) {
    if (NANOVEC_UNLIKELY(
            query == NULL || dim == 0U || heap == NULL ||
            (count > 0U && vectors == NULL) ||
            (metric != NANOVEC_METRIC_L2 && metric != NANOVEC_METRIC_COSINE &&
             metric != NANOVEC_METRIC_DOT)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_scan_f32 args"
        );
    }

    if (count == 0U || heap->capacity == 0U) {
        return NANOVEC_SUCCESS;
    }

    nanovec_math_init();
    nanovec_dist_f32_fn_t dist_fn = nanovec_get_dist_f32_fn(metric);
    if (NANOVEC_UNLIKELY(dist_fn == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_UNSUPPORTED,
            "unsupported f32 metric %d",
            (int)metric
        );
    }

    return nanovec_flat_scan_f32_range(
        query, vectors, vids, id_offset, count, dim, dist_fn, tombstones, 0U, heap
    );
}

nanovec_status_t nanovec_flat_scan_hamming(
    const uint64_t      *query_bits,
    const uint64_t      *vectors,
    const nanovec_vid_t *vids,
    uint64_t             id_offset,
    size_t               count,
    uint32_t             num_words,
    const uint8_t       *tombstones,
    nanovec_heap_t      *heap
) {
    if (NANOVEC_UNLIKELY(
            query_bits == NULL || num_words == 0U || heap == NULL ||
            (count > 0U && vectors == NULL)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_scan_hamming args"
        );
    }

    if (count == 0U || heap->capacity == 0U) {
        return NANOVEC_SUCCESS;
    }

    nanovec_math_init();
    return nanovec_flat_scan_hamming_range(
        query_bits, vectors, vids, id_offset, count, num_words, tombstones, 0U, heap
    );
}

static nanovec_status_t nanovec_flat_search_internal(
    const void          *query,
    const void          *vectors,
    const nanovec_vid_t *vids,
    size_t               count,
    uint16_t             dim,
    nanovec_metric_t     metric,
    const uint8_t       *tombstones,
    uint32_t             top_k,
    nanovec_result_t    *out_results,
    size_t              *out_count
) {
    if (out_count != NULL) {
        *out_count = 0U;
    }
    if (NANOVEC_UNLIKELY(
            query == NULL || dim == 0U || !nanovec_flat_metric_valid(metric) ||
            out_count == NULL || (count > 0U && vectors == NULL) ||
            (top_k > 0U && out_results == NULL)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_search args"
        );
    }

    if (count == 0U || top_k == 0U) {
        return NANOVEC_SUCCESS;
    }

    size_t eff_k = ((size_t)top_k < count) ? (size_t)top_k : count;
    NANOVEC_ALIGNAS(NANOVEC_CACHE_LINE) nanovec_heap_item_t stack_buf[NANOVEC_FLAT_STACK_TOPK];
    nanovec_heap_t   heap;
    nanovec_status_t st;

    if (eff_k <= NANOVEC_FLAT_STACK_TOPK) {
        st = nanovec_heap_init_buffer(&heap, stack_buf, eff_k, NANOVEC_HEAP_MAX);
    } else {
        st = nanovec_heap_init(&heap, eff_k, NANOVEC_HEAP_MAX);
    }
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    if (metric == NANOVEC_METRIC_HAMMING) {
        uint32_t num_words = nanovec_bq_num_words((uint32_t)dim);
        st = nanovec_flat_scan_hamming(
            (const uint64_t *)query,
            (const uint64_t *)vectors,
            vids,
            0ULL,
            count,
            num_words,
            tombstones,
            &heap
        );
    } else {
        st = nanovec_flat_scan_f32(
            (const float *)query,
            (const float *)vectors,
            vids,
            0ULL,
            count,
            dim,
            metric,
            tombstones,
            &heap
        );
    }

    if (st == NANOVEC_SUCCESS) {
        *out_count = nanovec_heap_to_results(&heap, out_results, eff_k);
    }
    nanovec_heap_destroy(&heap);
    return st;
}

nanovec_status_t nanovec_flat_search(
    const void          *query,
    const void          *vectors,
    const nanovec_vid_t *vids,
    size_t               count,
    uint16_t             dim,
    nanovec_metric_t     metric,
    uint32_t             top_k,
    nanovec_result_t    *out_results,
    size_t              *out_count
) {
    return nanovec_flat_search_internal(
        query, vectors, vids, count, dim, metric, NULL, top_k, out_results, out_count
    );
}

#define NANOVEC_FLAT_MT_STACK_WORKERS 16U

typedef struct nanovec_flat_mt_ctx {
    const void           *query;
    const void           *vectors;
    const nanovec_vid_t  *vids;
    const uint8_t        *tombstones;
    nanovec_dist_f32_fn_t dist_f32_fn;
    nanovec_metric_t      metric;
    uint32_t              num_words;
    uint16_t              dim;
} nanovec_flat_mt_ctx_t;

typedef struct nanovec_flat_worker {
    NANOVEC_ALIGNAS(NANOVEC_CACHE_LINE) nanovec_heap_t heap;
    const nanovec_flat_mt_ctx_t *ctx;
    size_t                       start;
    size_t                       slice_count;
    pthread_t                    thread;
    nanovec_status_t             status;
    bool                         spawned;
} nanovec_flat_worker_t;

NANOVEC_STATIC_ASSERT(
    _Alignof(nanovec_flat_worker_t) >= NANOVEC_CACHE_LINE,
    "flat worker must be 64B cache-line aligned"
);
NANOVEC_STATIC_ASSERT(
    (sizeof(nanovec_flat_worker_t) % NANOVEC_CACHE_LINE) == 0U,
    "flat worker size must be a multiple of 64B to prevent false sharing"
);

static void nanovec_flat_worker_run(nanovec_flat_worker_t *w) {
    const nanovec_flat_mt_ctx_t *ctx      = w->ctx;
    const nanovec_vid_t         *vid_base = (ctx->vids != NULL) ? (ctx->vids + w->start) : NULL;

    if (ctx->metric == NANOVEC_METRIC_HAMMING) {
        const uint64_t *vec_base = (const uint64_t *)ctx->vectors + w->start * (size_t)ctx->num_words;
        w->status = nanovec_flat_scan_hamming_range(
            (const uint64_t *)ctx->query,
            vec_base,
            vid_base,
            (uint64_t)w->start,
            w->slice_count,
            ctx->num_words,
            ctx->tombstones,
            w->start,
            &w->heap
        );
    } else {
        const float *vec_base = (const float *)ctx->vectors + w->start * (size_t)ctx->dim;
        w->status = nanovec_flat_scan_f32_range(
            (const float *)ctx->query,
            vec_base,
            vid_base,
            (uint64_t)w->start,
            w->slice_count,
            ctx->dim,
            ctx->dist_f32_fn,
            ctx->tombstones,
            w->start,
            &w->heap
        );
    }
}

static void *nanovec_flat_worker_main(void *arg) {
    nanovec_flat_worker_run((nanovec_flat_worker_t *)arg);
    return NULL;
}

uint32_t nanovec_flat_choose_threads(size_t count, uint32_t requested_threads) {
    if (count <= 1U || requested_threads == 1U) {
        return 1U;
    }

    uint32_t n = requested_threads;
    if (n == 0U) {
        uint32_t cores = nanovec_cpu_logical_cores();
        if (cores <= 1U) {
            return 1U;
        }
        size_t max_useful = count / (size_t)NANOVEC_FLAT_MT_MIN_PER_THREAD;
        if (max_useful <= 1U) {
            return 1U;
        }
        n = (max_useful < (size_t)cores) ? (uint32_t)max_useful : cores;
    }

    if ((size_t)n > count) {
        n = (uint32_t)count;
    }
    if (n > NANOVEC_FLAT_MT_MAX_THREADS) {
        n = NANOVEC_FLAT_MT_MAX_THREADS;
    }
    return (n > 0U) ? n : 1U;
}

static nanovec_status_t nanovec_flat_search_mt_internal(
    const void          *query,
    const void          *vectors,
    const nanovec_vid_t *vids,
    size_t               count,
    uint16_t             dim,
    nanovec_metric_t     metric,
    const uint8_t       *tombstones,
    uint32_t             top_k,
    uint32_t             num_threads,
    nanovec_result_t    *out_results,
    size_t              *out_count
) {
    if (out_count != NULL) {
        *out_count = 0U;
    }
    if (NANOVEC_UNLIKELY(
            query == NULL || dim == 0U || !nanovec_flat_metric_valid(metric) ||
            out_count == NULL || (count > 0U && vectors == NULL) ||
            (top_k > 0U && out_results == NULL)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_search_mt args"
        );
    }

    if (count == 0U || top_k == 0U) {
        return NANOVEC_SUCCESS;
    }

    uint32_t nthreads = nanovec_flat_choose_threads(count, num_threads);
    if (nthreads <= 1U) {
        return nanovec_flat_search_internal(
            query, vectors, vids, count, dim, metric, tombstones, top_k, out_results, out_count
        );
    }

    nanovec_math_init();
    nanovec_dist_f32_fn_t dist_f32_fn = NULL;
    uint32_t              num_words   = 0U;
    if (metric == NANOVEC_METRIC_HAMMING) {
        num_words = nanovec_bq_num_words((uint32_t)dim);
    } else {
        dist_f32_fn = nanovec_get_dist_f32_fn(metric);
        if (NANOVEC_UNLIKELY(dist_f32_fn == NULL)) {
            return (nanovec_status_t)nanovec_set_error(
                NANOVEC_ERR_UNSUPPORTED,
                "unsupported f32 metric %d",
                (int)metric
            );
        }
    }

    size_t eff_k     = ((size_t)top_k < count) ? (size_t)top_k : count;
    size_t base      = count / (size_t)nthreads;
    size_t rem       = count % (size_t)nthreads;
    size_t max_slice = base + ((rem > 0U) ? 1U : 0U);
    size_t w_cap     = (eff_k < max_slice) ? eff_k : max_slice;
    if (w_cap == 0U) {
        w_cap = 1U;
    }

    if (NANOVEC_UNLIKELY(
            eff_k > (SIZE_MAX - NANOVEC_CACHE_LINE) / sizeof(nanovec_heap_item_t) ||
            w_cap > (SIZE_MAX - NANOVEC_CACHE_LINE) / sizeof(nanovec_heap_item_t)
        )) {
        return NANOVEC_ERR_OOM;
    }

    size_t w0_stride = nanovec_align_up(eff_k * sizeof(nanovec_heap_item_t), NANOVEC_CACHE_LINE);
    size_t w_stride  = nanovec_align_up(w_cap * sizeof(nanovec_heap_item_t), NANOVEC_CACHE_LINE);
    size_t extra_cnt = (size_t)nthreads - 1U;
    if (NANOVEC_UNLIKELY(
            extra_cnt > (SIZE_MAX - w0_stride) / w_stride
        )) {
        return NANOVEC_ERR_OOM;
    }
    size_t total_heap_bytes = w0_stride + extra_cnt * w_stride;

    uint8_t *heap_pool = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, total_heap_bytes);
    if (NANOVEC_UNLIKELY(heap_pool == NULL)) {
        return NANOVEC_ERR_OOM;
    }

    NANOVEC_ALIGNAS(NANOVEC_CACHE_LINE) nanovec_flat_worker_t stack_workers[NANOVEC_FLAT_MT_STACK_WORKERS];
    nanovec_flat_worker_t *workers       = stack_workers;
    bool                   heap_workers  = false;
    if (nthreads > NANOVEC_FLAT_MT_STACK_WORKERS) {
        workers = (nanovec_flat_worker_t *)nanovec_aligned_calloc(
            NANOVEC_CACHE_LINE, (size_t)nthreads, sizeof(nanovec_flat_worker_t)
        );
        if (NANOVEC_UNLIKELY(workers == NULL)) {
            nanovec_aligned_free(heap_pool);
            return NANOVEC_ERR_OOM;
        }
        heap_workers = true;
    } else {
        memset(workers, 0, (size_t)nthreads * sizeof(nanovec_flat_worker_t));
    }

    nanovec_flat_mt_ctx_t ctx;
    ctx.query       = query;
    ctx.vectors     = vectors;
    ctx.vids        = vids;
    ctx.tombstones  = tombstones;
    ctx.dist_f32_fn = dist_f32_fn;
    ctx.metric      = metric;
    ctx.num_words   = num_words;
    ctx.dim         = dim;

    size_t offset = 0U;
    for (uint32_t t = 0U; t < nthreads; ++t) {
        size_t slice = base + ((t < rem) ? 1U : 0U);
        workers[t].ctx         = &ctx;
        workers[t].start       = offset;
        workers[t].slice_count = slice;
        workers[t].status      = NANOVEC_SUCCESS;
        workers[t].spawned     = false;

        nanovec_heap_item_t *buf = (t == 0U)
            ? (nanovec_heap_item_t *)heap_pool
            : (nanovec_heap_item_t *)(heap_pool + w0_stride + (size_t)(t - 1U) * w_stride);
        size_t cap = (t == 0U) ? eff_k : w_cap;

        nanovec_status_t hst = nanovec_heap_init_buffer(&workers[t].heap, buf, cap, NANOVEC_HEAP_MAX);
        if (NANOVEC_UNLIKELY(hst != NANOVEC_SUCCESS)) {
            for (uint32_t j = 0U; j < t; ++j) {
                nanovec_heap_destroy(&workers[j].heap);
            }
            if (heap_workers) {
                nanovec_aligned_free(workers);
            }
            nanovec_aligned_free(heap_pool);
            return hst;
        }
        offset += slice;
    }

    /* Spawn N - 1 worker threads for partitions [1 .. nthreads - 1]. */
    for (uint32_t t = 1U; t < nthreads; ++t) {
        if (pthread_create(&workers[t].thread, NULL, nanovec_flat_worker_main, &workers[t]) == 0) {
            workers[t].spawned = true;
        }
    }

    /* Master thread executes partition 0 directly (zero idle wait, saves 1 thread spawn). */
    nanovec_flat_worker_run(&workers[0]);

    /* Gracefully run any partitions whose pthread_create failed inline on the master thread. */
    for (uint32_t t = 1U; t < nthreads; ++t) {
        if (!workers[t].spawned) {
            nanovec_flat_worker_run(&workers[t]);
        }
    }

    /* Join all spawned workers. */
    for (uint32_t t = 1U; t < nthreads; ++t) {
        if (workers[t].spawned) {
            (void)pthread_join(workers[t].thread, NULL);
        }
    }

    /* Verify worker statuses and merge local top-K heaps into workers[0].heap in O(N * K). */
    nanovec_status_t st = NANOVEC_SUCCESS;
    for (uint32_t t = 0U; t < nthreads; ++t) {
        if (workers[t].status != NANOVEC_SUCCESS && st == NANOVEC_SUCCESS) {
            st = workers[t].status;
        }
    }

    if (st == NANOVEC_SUCCESS) {
        for (uint32_t t = 1U; t < nthreads; ++t) {
            (void)nanovec_heap_merge(&workers[0].heap, &workers[t].heap);
        }
        *out_count = nanovec_heap_to_results(&workers[0].heap, out_results, eff_k);
    }

    for (uint32_t t = 0U; t < nthreads; ++t) {
        nanovec_heap_destroy(&workers[t].heap);
    }
    if (heap_workers) {
        nanovec_aligned_free(workers);
    }
    nanovec_aligned_free(heap_pool);
    return st;
}

nanovec_status_t nanovec_flat_search_mt(
    const void          *query,
    const void          *vectors,
    const nanovec_vid_t *vids,
    size_t               count,
    uint16_t             dim,
    nanovec_metric_t     metric,
    uint32_t             top_k,
    uint32_t             num_threads,
    nanovec_result_t    *out_results,
    size_t              *out_count
) {
    return nanovec_flat_search_mt_internal(
        query, vectors, vids, count, dim, metric, NULL, top_k, num_threads, out_results, out_count
    );
}

static nanovec_flat_slot_t *nanovec_flat_find_slot(
    const nanovec_flat_index_t *index,
    nanovec_vid_t               vid
) {
    if (index->id_map == NULL || index->id_map_cap == 0U) {
        return NULL;
    }
    size_t mask = index->id_map_cap - 1U;
    size_t pos  = (size_t)nanovec_flat_hash_u64(vid) & mask;
    for (size_t step = 0U; step < index->id_map_cap; ++step) {
        nanovec_flat_slot_t *s = &index->id_map[pos];
        if (s->state == NANOVEC_FLAT_SLOT_EMPTY) {
            return NULL;
        }
        if (s->state == NANOVEC_FLAT_SLOT_OCCUPIED && s->vid == vid) {
            return s;
        }
        pos = (pos + 1U) & mask;
    }
    return NULL;
}

static nanovec_status_t nanovec_flat_rehash_map(nanovec_flat_index_t *index, size_t new_cap) {
    size_t cap = NANOVEC_FLAT_MIN_SLOTS;
    while (cap < new_cap && cap <= SIZE_MAX / 2U) {
        cap *= 2U;
    }
    nanovec_flat_slot_t *next = (nanovec_flat_slot_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, cap, sizeof(nanovec_flat_slot_t)
    );
    if (NANOVEC_UNLIKELY(next == NULL)) {
        return NANOVEC_ERR_OOM;
    }

    size_t mask = cap - 1U;
    for (size_t i = 0U; i < index->id_map_cap; ++i) {
        const nanovec_flat_slot_t *src = &index->id_map[i];
        if (src->state != NANOVEC_FLAT_SLOT_OCCUPIED) {
            continue;
        }
        size_t pos = (size_t)nanovec_flat_hash_u64(src->vid) & mask;
        while (next[pos].state == NANOVEC_FLAT_SLOT_OCCUPIED) {
            pos = (pos + 1U) & mask;
        }
        next[pos] = *src;
    }

    nanovec_aligned_free(index->id_map);
    index->id_map            = next;
    index->id_map_cap        = cap;
    index->id_map_tombstones = 0U;
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_flat_map_insert(
    nanovec_flat_index_t *index,
    nanovec_vid_t         vid,
    uint32_t              slot
) {
    size_t used = index->live_count + index->id_map_tombstones;
    if ((used + 1U) * 10U >= index->id_map_cap * 7U) {
        size_t target = ((index->live_count + 1U) * 2U >= index->id_map_cap)
            ? (index->id_map_cap * 2U)
            : index->id_map_cap;
        nanovec_status_t st = nanovec_flat_rehash_map(index, target);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
    }

    size_t               mask       = index->id_map_cap - 1U;
    size_t               pos        = (size_t)nanovec_flat_hash_u64(vid) & mask;
    nanovec_flat_slot_t *first_tomb = NULL;

    for (size_t step = 0U; step < index->id_map_cap; ++step) {
        nanovec_flat_slot_t *s = &index->id_map[pos];
        if (s->state == NANOVEC_FLAT_SLOT_EMPTY) {
            nanovec_flat_slot_t *dst = (first_tomb != NULL) ? first_tomb : s;
            if (dst->state == NANOVEC_FLAT_SLOT_TOMBSTONE) {
                index->id_map_tombstones--;
            }
            dst->vid   = vid;
            dst->slot  = slot;
            dst->state = NANOVEC_FLAT_SLOT_OCCUPIED;
            return NANOVEC_SUCCESS;
        }
        if (s->state == NANOVEC_FLAT_SLOT_TOMBSTONE) {
            if (first_tomb == NULL) {
                first_tomb = s;
            }
        } else if (s->vid == vid) {
            return NANOVEC_ERR_ALREADY_EXISTS;
        }
        pos = (pos + 1U) & mask;
    }

    return NANOVEC_ERR_INTERNAL;
}

nanovec_status_t nanovec_flat_index_init(
    nanovec_flat_index_t *index,
    uint16_t              dim,
    nanovec_metric_t      metric,
    size_t                initial_capacity
) {
    if (NANOVEC_UNLIKELY(index == NULL || dim == 0U || !nanovec_flat_metric_valid(metric))) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_init args"
        );
    }

    memset(index, 0, sizeof(*index));
    index->dim          = dim;
    index->metric       = metric;
    index->stride_bytes = nanovec_flat_stride_bytes(dim, metric);
    index->owns_mem     = true;

    size_t cap = (initial_capacity > 0U) ? initial_capacity : NANOVEC_FLAT_MIN_CAPACITY;
    if (NANOVEC_UNLIKELY(cap > UINT32_MAX || cap > SIZE_MAX / index->stride_bytes)) {
        return NANOVEC_ERR_OOM;
    }

    size_t vec_bytes  = nanovec_align_up(cap * index->stride_bytes, NANOVEC_CACHE_LINE);
    size_t vid_bytes  = nanovec_align_up(cap * sizeof(nanovec_vid_t), NANOVEC_CACHE_LINE);
    size_t tomb_bytes = nanovec_align_up((cap + 7U) / 8U, NANOVEC_CACHE_LINE);

    index->vectors    = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, vec_bytes);
    index->vids       = (nanovec_vid_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, vid_bytes);
    index->tombstones = (uint8_t *)nanovec_aligned_calloc(NANOVEC_CACHE_LINE, 1U, tomb_bytes);

    size_t map_cap = NANOVEC_FLAT_MIN_SLOTS;
    while ((cap + 1U) * 10U >= map_cap * 7U && map_cap <= SIZE_MAX / 2U) {
        map_cap *= 2U;
    }
    index->id_map = (nanovec_flat_slot_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, map_cap, sizeof(nanovec_flat_slot_t)
    );

    if (NANOVEC_UNLIKELY(
            index->vectors == NULL || index->vids == NULL || index->tombstones == NULL ||
            index->id_map == NULL
        )) {
        nanovec_flat_index_destroy(index);
        return NANOVEC_ERR_OOM;
    }

    index->capacity    = cap;
    index->id_map_cap  = map_cap;
    index->initialized = true;
    return NANOVEC_SUCCESS;
}

void nanovec_flat_index_destroy(nanovec_flat_index_t *index) {
    if (index == NULL) {
        return;
    }
    if (index->owns_mem) {
        nanovec_aligned_free(index->vectors);
        nanovec_aligned_free(index->vids);
        nanovec_aligned_free(index->tombstones);
        nanovec_aligned_free(index->id_map);
    }
    memset(index, 0, sizeof(*index));
}

nanovec_status_t nanovec_flat_index_reserve(nanovec_flat_index_t *index, size_t min_capacity) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized || !index->owns_mem)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_reserve handle"
        );
    }
    if (min_capacity <= index->capacity) {
        return NANOVEC_SUCCESS;
    }
    if (NANOVEC_UNLIKELY(min_capacity > UINT32_MAX || min_capacity > SIZE_MAX / index->stride_bytes)) {
        return NANOVEC_ERR_OOM;
    }

    size_t new_cap = (index->capacity > 0U) ? index->capacity : NANOVEC_FLAT_MIN_CAPACITY;
    while (new_cap < min_capacity) {
        if (new_cap > (size_t)UINT32_MAX / 2U) {
            new_cap = min_capacity;
            break;
        }
        new_cap *= 2U;
    }

    size_t old_vec_bytes  = index->count * index->stride_bytes;
    size_t new_vec_bytes  = nanovec_align_up(new_cap * index->stride_bytes, NANOVEC_CACHE_LINE);
    size_t old_vid_bytes  = index->count * sizeof(nanovec_vid_t);
    size_t new_vid_bytes  = nanovec_align_up(new_cap * sizeof(nanovec_vid_t), NANOVEC_CACHE_LINE);
    size_t old_tomb_bytes = (index->count + 7U) / 8U;
    size_t new_tomb_bytes = nanovec_align_up((new_cap + 7U) / 8U, NANOVEC_CACHE_LINE);

    uint8_t *new_vecs = (uint8_t *)nanovec_aligned_realloc(
        index->vectors, old_vec_bytes, new_vec_bytes, NANOVEC_CACHE_LINE
    );
    if (NANOVEC_UNLIKELY(new_vecs == NULL)) {
        return NANOVEC_ERR_OOM;
    }
    index->vectors = new_vecs;

    nanovec_vid_t *new_vids = (nanovec_vid_t *)nanovec_aligned_realloc(
        index->vids, old_vid_bytes, new_vid_bytes, NANOVEC_CACHE_LINE
    );
    if (NANOVEC_UNLIKELY(new_vids == NULL)) {
        return NANOVEC_ERR_OOM;
    }
    index->vids = new_vids;

    uint8_t *new_tombs = (uint8_t *)nanovec_aligned_realloc(
        index->tombstones, old_tomb_bytes, new_tomb_bytes, NANOVEC_CACHE_LINE
    );
    if (NANOVEC_UNLIKELY(new_tombs == NULL)) {
        return NANOVEC_ERR_OOM;
    }
    if (new_tomb_bytes > old_tomb_bytes) {
        memset(new_tombs + old_tomb_bytes, 0, new_tomb_bytes - old_tomb_bytes);
    }
    index->tombstones = new_tombs;
    index->capacity   = new_cap;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_flat_index_add(
    nanovec_flat_index_t *index,
    nanovec_vid_t         vid,
    const void           *vec
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized || vec == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_add args"
        );
    }
    if (nanovec_flat_find_slot(index, vid) != NULL) {
        return NANOVEC_ERR_ALREADY_EXISTS;
    }

    if (index->count >= index->capacity) {
        if (NANOVEC_UNLIKELY(index->count >= (size_t)UINT32_MAX)) {
            return NANOVEC_ERR_FULL;
        }
        nanovec_status_t st = nanovec_flat_index_reserve(index, index->count + 1U);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
    }

    uint32_t slot = (uint32_t)index->count;
    nanovec_status_t st = nanovec_flat_map_insert(index, vid, slot);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    memcpy(index->vectors + (size_t)slot * index->stride_bytes, vec, index->stride_bytes);
    index->vids[slot] = vid;
    nanovec_flat_set_tombstone(index->tombstones, (size_t)slot, false);
    index->count++;
    index->live_count++;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_flat_index_add_batch(
    nanovec_flat_index_t *index,
    const nanovec_vid_t  *vids,
    const void           *vecs,
    size_t                count
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || (count > 0U && (vids == NULL || vecs == NULL))
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_add_batch args"
        );
    }
    if (count == 0U) {
        return NANOVEC_SUCCESS;
    }

    nanovec_status_t st = nanovec_flat_index_reserve(index, index->count + count);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    const uint8_t *src = (const uint8_t *)vecs;
    for (size_t i = 0U; i < count; ++i) {
        st = nanovec_flat_index_add(index, vids[i], src + i * index->stride_bytes);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_flat_index_remove(nanovec_flat_index_t *index, nanovec_vid_t vid) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_remove handle"
        );
    }
    nanovec_flat_slot_t *s = nanovec_flat_find_slot(index, vid);
    if (s == NULL) {
        return NANOVEC_ERR_NOT_FOUND;
    }

    nanovec_flat_set_tombstone(index->tombstones, (size_t)s->slot, true);
    s->state = NANOVEC_FLAT_SLOT_TOMBSTONE;
    index->live_count--;
    index->id_map_tombstones++;
    return NANOVEC_SUCCESS;
}

bool nanovec_flat_index_contains(const nanovec_flat_index_t *index, nanovec_vid_t vid) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return false;
    }
    return nanovec_flat_find_slot(index, vid) != NULL;
}

nanovec_status_t nanovec_flat_index_get(
    const nanovec_flat_index_t *index,
    nanovec_vid_t               vid,
    void                       *out_vec
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized || out_vec == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_get args"
        );
    }
    const nanovec_flat_slot_t *s = nanovec_flat_find_slot(index, vid);
    if (s == NULL) {
        return NANOVEC_ERR_NOT_FOUND;
    }
    memcpy(out_vec, index->vectors + (size_t)s->slot * index->stride_bytes, index->stride_bytes);
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_flat_index_compact(nanovec_flat_index_t *index) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized || !index->owns_mem)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_compact handle"
        );
    }
    if (index->live_count == index->count) {
        return NANOVEC_SUCCESS;
    }

    size_t write_idx = 0U;
    for (size_t i = 0U; i < index->count; ++i) {
        if (nanovec_flat_is_tombstone(index->tombstones, i)) {
            continue;
        }
        if (write_idx != i) {
            memcpy(
                index->vectors + write_idx * index->stride_bytes,
                index->vectors + i * index->stride_bytes,
                index->stride_bytes
            );
            index->vids[write_idx] = index->vids[i];
        }
        write_idx++;
    }

    size_t tomb_bytes = (index->capacity + 7U) / 8U;
    memset(index->tombstones, 0, tomb_bytes);
    index->count = write_idx;

    memset(index->id_map, 0, index->id_map_cap * sizeof(nanovec_flat_slot_t));
    index->id_map_tombstones = 0U;
    size_t mask = index->id_map_cap - 1U;
    for (size_t i = 0U; i < index->count; ++i) {
        size_t pos = (size_t)nanovec_flat_hash_u64(index->vids[i]) & mask;
        while (index->id_map[pos].state == NANOVEC_FLAT_SLOT_OCCUPIED) {
            pos = (pos + 1U) & mask;
        }
        index->id_map[pos].vid   = index->vids[i];
        index->id_map[pos].slot  = (uint32_t)i;
        index->id_map[pos].state = NANOVEC_FLAT_SLOT_OCCUPIED;
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_flat_index_search(
    const nanovec_flat_index_t *index,
    const void                 *query,
    uint32_t                    top_k,
    nanovec_result_t           *out_results,
    size_t                     *out_count
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        if (out_count != NULL) *out_count = 0U;
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_search handle"
        );
    }
    return nanovec_flat_search_internal(
        query,
        index->vectors,
        index->vids,
        index->count,
        index->dim,
        index->metric,
        index->tombstones,
        top_k,
        out_results,
        out_count
    );
}

nanovec_status_t nanovec_flat_index_search_mt(
    const nanovec_flat_index_t *index,
    const void                 *query,
    uint32_t                    top_k,
    uint32_t                    num_threads,
    nanovec_result_t           *out_results,
    size_t                     *out_count
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        if (out_count != NULL) *out_count = 0U;
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid flat_index_search_mt handle"
        );
    }
    if (index->live_count == 0U) {
        if (out_count == NULL || query == NULL || (top_k > 0U && out_results == NULL)) {
            if (out_count != NULL) *out_count = 0U;
            return (nanovec_status_t)nanovec_set_error(
                NANOVEC_ERR_INVALID_ARG,
                "invalid flat_index_search_mt args"
            );
        }
        *out_count = 0U;
        return NANOVEC_SUCCESS;
    }
    return nanovec_flat_search_mt_internal(
        query,
        index->vectors,
        index->vids,
        index->count,
        index->dim,
        index->metric,
        index->tombstones,
        top_k,
        num_threads,
        out_results,
        out_count
    );
}
