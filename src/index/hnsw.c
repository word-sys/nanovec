/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/hnsw.h"
#include "core/alloc.h"
#include "core/error.h"
#include "math/prefetch.h"
#include "quant/bq.h"

#include <math.h>
#include <string.h>

#define NANOVEC_HNSW_MIN_CAPACITY     16U
#define NANOVEC_HNSW_MAP_MIN_SLOTS    64U
#define NANOVEC_HNSW_MAX_M            127U
#define NANOVEC_HNSW_NODE_CHUNK_BYTES (256U * 1024U)

static inline uint64_t nanovec_hnsw_hash_u64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline bool nanovec_hnsw_metric_valid(nanovec_metric_t metric) {
    return metric == NANOVEC_METRIC_L2 || metric == NANOVEC_METRIC_COSINE ||
           metric == NANOVEC_METRIC_DOT || metric == NANOVEC_METRIC_HAMMING;
}

static inline size_t nanovec_hnsw_vec_stride(uint16_t dim, nanovec_metric_t metric) {
    if (metric == NANOVEC_METRIC_HAMMING) {
        return nanovec_bq_byte_size((uint32_t)dim);
    }
    return (size_t)dim * sizeof(float);
}

static inline void nanovec_hnsw_set_tombstone(uint8_t *tombstones, uint32_t node_id, bool dead) {
    uint8_t mask = (uint8_t)(1U << (node_id & 7U));
    if (dead) {
        (void)__atomic_fetch_or(&tombstones[node_id >> 3], mask, __ATOMIC_RELEASE);
    } else {
        (void)__atomic_fetch_and(
            &tombstones[node_id >> 3], (uint8_t)(~mask), __ATOMIC_RELEASE
        );
    }
}

static void nanovec_hnsw_retire_ptr_locked(nanovec_hnsw_t *hnsw, void *ptr) {
    if (ptr == NULL) {
        return;
    }
    nanovec_hnsw_retired_t *r = (nanovec_hnsw_retired_t *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE, sizeof(nanovec_hnsw_retired_t)
    );
    if (NANOVEC_UNLIKELY(r == NULL)) {
        /* If tiny metadata alloc fails, defer leak rather than UAF active readers. */
        return;
    }
    r->ptr          = ptr;
    r->retire_epoch = hnsw->gc_epoch;
    r->next         = hnsw->retired_list;
    hnsw->retired_list = r;
    hnsw->retired_count++;
}

static size_t nanovec_hnsw_reclaim_locked(nanovec_hnsw_t *hnsw) {
    if (hnsw->retired_list == NULL) {
        return 0U;
    }

    uint32_t c0 = __atomic_load_n(&hnsw->epoch_readers[0], __ATOMIC_SEQ_CST);
    uint32_t c1 = __atomic_load_n(&hnsw->epoch_readers[1], __ATOMIC_SEQ_CST);

    size_t freed_count = 0U;
    if (c0 == 0U && c1 == 0U) {
        /* Quiescent state: zero active readers anywhere — safe to free all retired buffers. */
        nanovec_hnsw_retired_t *cur = hnsw->retired_list;
        hnsw->retired_list  = NULL;
        hnsw->retired_count = 0U;
        while (cur != NULL) {
            nanovec_hnsw_retired_t *next = cur->next;
            nanovec_aligned_free(cur->ptr);
            nanovec_aligned_free(cur);
            freed_count++;
            cur = next;
        }
        return freed_count;
    }

    uint64_t e          = hnsw->gc_epoch;
    uint32_t other_slot = (uint32_t)((e & 1ULL) ^ 1ULL);
    uint32_t other_cnt  = (other_slot == 0U) ? c0 : c1;

    if (other_cnt == 0U) {
        /*
         * All readers from previous epoch (< e) have drained; free buffers retired
         * in epochs strictly before e, then advance gc_epoch to e + 1.
         */
        nanovec_hnsw_retired_t **pp = &hnsw->retired_list;
        while (*pp != NULL) {
            nanovec_hnsw_retired_t *cur = *pp;
            if (cur->retire_epoch < e) {
                *pp = cur->next;
                hnsw->retired_count--;
                nanovec_aligned_free(cur->ptr);
                nanovec_aligned_free(cur);
                freed_count++;
            } else {
                pp = &cur->next;
            }
        }
        __atomic_store_n(&hnsw->gc_epoch, e + 1ULL, __ATOMIC_SEQ_CST);
    }

    return freed_count;
}

uint64_t nanovec_hnsw_read_enter(const nanovec_hnsw_t *hnsw) {
    if (NANOVEC_UNLIKELY(hnsw == NULL)) {
        return 0ULL;
    }
    nanovec_hnsw_t *mut = (nanovec_hnsw_t *)(uintptr_t)hnsw;
    for (;;) {
        uint64_t e    = __atomic_load_n(&mut->gc_epoch, __ATOMIC_ACQUIRE);
        uint32_t slot = (uint32_t)(e & 1ULL);
        __atomic_fetch_add(&mut->epoch_readers[slot], 1U, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&mut->gc_epoch, __ATOMIC_SEQ_CST) == e) {
            return (uint64_t)slot;
        }
        __atomic_fetch_sub(&mut->epoch_readers[slot], 1U, __ATOMIC_RELEASE);
    }
}

void nanovec_hnsw_read_exit(const nanovec_hnsw_t *hnsw, uint64_t token) {
    if (NANOVEC_UNLIKELY(hnsw == NULL)) {
        return;
    }
    nanovec_hnsw_t *mut  = (nanovec_hnsw_t *)(uintptr_t)hnsw;
    uint32_t        slot = (uint32_t)(token & 1ULL);
    __atomic_fetch_sub(&mut->epoch_readers[slot], 1U, __ATOMIC_RELEASE);
}

size_t nanovec_hnsw_reclaim(nanovec_hnsw_t *hnsw) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized || !hnsw->lock_initialized)) {
        return 0U;
    }
    (void)pthread_mutex_lock(&hnsw->global_lock);
    size_t freed = nanovec_hnsw_reclaim_locked(hnsw);
    (void)pthread_mutex_unlock(&hnsw->global_lock);
    return freed;
}

size_t nanovec_hnsw_node_bytes(uint16_t m, uint16_t m_max0, uint16_t level) {
    if (m == 0U || m_max0 == 0U || level >= NANOVEC_HNSW_MAX_LEVELS) {
        return 0U;
    }
    size_t total_slots = (size_t)m_max0 + (size_t)level * (size_t)m;
    size_t raw_bytes   = sizeof(nanovec_hnsw_node_t) + total_slots * sizeof(uint32_t);
    return nanovec_align_up(raw_bytes, NANOVEC_CACHE_LINE);
}

static void nanovec_hnsw_pool_destroy(nanovec_hnsw_t *hnsw) {
    nanovec_hnsw_node_chunk_t *cur = hnsw->node_chunks;
    while (cur != NULL) {
        nanovec_hnsw_node_chunk_t *next = cur->next;
        nanovec_aligned_free(cur->base);
        nanovec_aligned_free(cur);
        cur = next;
    }
    hnsw->node_chunks      = NULL;
    hnsw->total_node_bytes = 0U;
}

static nanovec_hnsw_node_t *nanovec_hnsw_node_alloc(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    uint16_t        level,
    size_t         *out_bytes
) {
    size_t bytes = nanovec_hnsw_node_bytes(hnsw->m, hnsw->m_max0, level);
    if (NANOVEC_UNLIKELY(bytes == 0U)) {
        return NULL;
    }

    nanovec_hnsw_node_chunk_t *chunk = hnsw->node_chunks;
    if (chunk == NULL || (chunk->capacity - chunk->used) < bytes) {
        size_t chunk_cap = (bytes > NANOVEC_HNSW_NODE_CHUNK_BYTES)
            ? bytes
            : NANOVEC_HNSW_NODE_CHUNK_BYTES;
        chunk_cap = nanovec_align_up(chunk_cap, NANOVEC_CACHE_LINE);

        nanovec_hnsw_node_chunk_t *fresh = (nanovec_hnsw_node_chunk_t *)nanovec_aligned_calloc(
            NANOVEC_CACHE_LINE, 1U, sizeof(nanovec_hnsw_node_chunk_t)
        );
        if (NANOVEC_UNLIKELY(fresh == NULL)) {
            return NULL;
        }
        fresh->base = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, chunk_cap);
        if (NANOVEC_UNLIKELY(fresh->base == NULL)) {
            nanovec_aligned_free(fresh);
            return NULL;
        }
        fresh->capacity   = chunk_cap;
        fresh->used       = 0U;
        fresh->next       = hnsw->node_chunks;
        hnsw->node_chunks = fresh;
        chunk             = fresh;
    }

    nanovec_hnsw_node_t *node = (nanovec_hnsw_node_t *)(chunk->base + chunk->used);
    chunk->used           += bytes;
    hnsw->total_node_bytes += bytes;

    memset(node, 0, bytes);
    node->vid      = vid;
    node->level    = level;
    node->flags    = 0U;
    node->seq_lock = 0U;

    uint16_t off = 0U;
    for (uint16_t l = 0U; l <= level; ++l) {
        node->offsets[l] = off;
        node->counts[l]  = 0U;
        off              = (uint16_t)(off + nanovec_hnsw_max_degree(hnsw, l));
    }
    if (out_bytes != NULL) {
        *out_bytes = bytes;
    }
    return node;
}

static nanovec_hnsw_id_slot_t *nanovec_hnsw_map_find(
    const nanovec_hnsw_t *hnsw,
    nanovec_vid_t         vid
) {
    if (hnsw->id_map == NULL || hnsw->id_map_cap == 0U) {
        return NULL;
    }
    size_t mask = hnsw->id_map_cap - 1U;
    size_t pos  = (size_t)nanovec_hnsw_hash_u64(vid) & mask;
    for (size_t step = 0U; step < hnsw->id_map_cap; ++step) {
        nanovec_hnsw_id_slot_t *s = &hnsw->id_map[pos];
        if (s->state == NANOVEC_HNSW_SLOT_EMPTY) {
            return NULL;
        }
        if (s->state == NANOVEC_HNSW_SLOT_OCCUPIED && s->vid == vid) {
            return s;
        }
        pos = (pos + 1U) & mask;
    }
    return NULL;
}

static nanovec_status_t nanovec_hnsw_map_rehash(nanovec_hnsw_t *hnsw, size_t min_cap) {
    size_t cap = NANOVEC_HNSW_MAP_MIN_SLOTS;
    while (cap < min_cap && cap <= SIZE_MAX / 2U) {
        cap *= 2U;
    }
    nanovec_hnsw_id_slot_t *next = (nanovec_hnsw_id_slot_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, cap, sizeof(nanovec_hnsw_id_slot_t)
    );
    if (NANOVEC_UNLIKELY(next == NULL)) {
        return NANOVEC_ERR_OOM;
    }

    size_t mask = cap - 1U;
    for (size_t i = 0U; i < hnsw->id_map_cap; ++i) {
        const nanovec_hnsw_id_slot_t *src = &hnsw->id_map[i];
        if (src->state != NANOVEC_HNSW_SLOT_OCCUPIED) {
            continue;
        }
        size_t pos = (size_t)nanovec_hnsw_hash_u64(src->vid) & mask;
        while (next[pos].state == NANOVEC_HNSW_SLOT_OCCUPIED) {
            pos = (pos + 1U) & mask;
        }
        next[pos] = *src;
    }

    nanovec_hnsw_id_slot_t *old_map = hnsw->id_map;
    uint32_t seq = __atomic_load_n(&hnsw->id_map_seq, __ATOMIC_RELAXED);
    __atomic_store_n(&hnsw->id_map_seq, seq + 1U, __ATOMIC_RELEASE);
    __atomic_store_n(&hnsw->id_map, next, __ATOMIC_RELEASE);
    __atomic_store_n(&hnsw->id_map_cap, cap, __ATOMIC_RELEASE);
    hnsw->id_map_tombstones = 0U;
    __atomic_store_n(&hnsw->id_map_seq, seq + 2U, __ATOMIC_RELEASE);

    nanovec_hnsw_retire_ptr_locked(hnsw, old_map);
    (void)nanovec_hnsw_reclaim_locked(hnsw);
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_hnsw_map_insert(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    uint32_t        node_id
) {
    size_t used = (size_t)hnsw->live_count + hnsw->id_map_tombstones;
    if ((used + 1U) * 10U >= hnsw->id_map_cap * 7U) {
        size_t target = (((size_t)hnsw->live_count + 1U) * 2U >= hnsw->id_map_cap)
            ? (hnsw->id_map_cap * 2U)
            : hnsw->id_map_cap;
        nanovec_status_t st = nanovec_hnsw_map_rehash(hnsw, target);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
    }

    size_t                  mask       = hnsw->id_map_cap - 1U;
    size_t                  pos        = (size_t)nanovec_hnsw_hash_u64(vid) & mask;
    nanovec_hnsw_id_slot_t *first_tomb = NULL;

    for (size_t step = 0U; step < hnsw->id_map_cap; ++step) {
        nanovec_hnsw_id_slot_t *s = &hnsw->id_map[pos];
        if (s->state == NANOVEC_HNSW_SLOT_EMPTY) {
            nanovec_hnsw_id_slot_t *dst = (first_tomb != NULL) ? first_tomb : s;
            if (dst->state == NANOVEC_HNSW_SLOT_TOMBSTONE) {
                hnsw->id_map_tombstones--;
            }
            __atomic_store_n(&dst->vid, vid, __ATOMIC_RELAXED);
            __atomic_store_n(&dst->node_id, node_id, __ATOMIC_RELAXED);
            __atomic_store_n(&dst->state, (uint8_t)NANOVEC_HNSW_SLOT_OCCUPIED, __ATOMIC_RELEASE);
            return NANOVEC_SUCCESS;
        }
        if (s->state == NANOVEC_HNSW_SLOT_TOMBSTONE) {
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

static uint32_t nanovec_hnsw_map_find_concurrent(
    const nanovec_hnsw_t *hnsw,
    nanovec_vid_t         vid
) {
    const nanovec_hnsw_id_slot_t *map = NULL;
    size_t                        cap = 0U;

    for (;;) {
        uint32_t s1 = __atomic_load_n(&hnsw->id_map_seq, __ATOMIC_ACQUIRE);
        if ((s1 & 1U) != 0U) {
            nanovec_hnsw_cpu_relax();
            continue;
        }
        map = __atomic_load_n(&hnsw->id_map, __ATOMIC_ACQUIRE);
        cap = __atomic_load_n(&hnsw->id_map_cap, __ATOMIC_ACQUIRE);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t s2 = __atomic_load_n(&hnsw->id_map_seq, __ATOMIC_RELAXED);
        if (s1 == s2) {
            break;
        }
    }

    if (map == NULL || cap == 0U) {
        return NANOVEC_HNSW_INVALID_NODE;
    }

    size_t mask = cap - 1U;
    size_t pos  = (size_t)nanovec_hnsw_hash_u64(vid) & mask;
    for (size_t step = 0U; step < cap; ++step) {
        const nanovec_hnsw_id_slot_t *s     = &map[pos];
        uint8_t                       state = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
        if (state == NANOVEC_HNSW_SLOT_EMPTY) {
            return NANOVEC_HNSW_INVALID_NODE;
        }
        if (state == NANOVEC_HNSW_SLOT_OCCUPIED) {
            uint64_t slot_vid = __atomic_load_n(&s->vid, __ATOMIC_RELAXED);
            uint32_t slot_nid = __atomic_load_n(&s->node_id, __ATOMIC_RELAXED);
            if (slot_vid == vid) {
                return slot_nid;
            }
        }
        pos = (pos + 1U) & mask;
    }
    return NANOVEC_HNSW_INVALID_NODE;
}

nanovec_status_t nanovec_hnsw_init(
    nanovec_hnsw_t              *hnsw,
    uint16_t                     dim,
    nanovec_metric_t             metric,
    uint32_t                     initial_capacity,
    const nanovec_hnsw_params_t *params
) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || dim == 0U || !nanovec_hnsw_metric_valid(metric))) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_init args"
        );
    }

    nanovec_hnsw_params_t eff = (params != NULL) ? *params : nanovec_hnsw_params_default();
    if (eff.m == 0U) {
        eff.m = NANOVEC_HNSW_DEFAULT_M;
    }
    if (eff.m < 2U || eff.m > NANOVEC_HNSW_MAX_M) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "hnsw M must be in [2, %u]",
            (unsigned)NANOVEC_HNSW_MAX_M
        );
    }
    if (eff.m_max0 == 0U) {
        eff.m_max0 = (uint16_t)(eff.m * 2U);
    }
    if (eff.m_max0 < eff.m || eff.m_max0 > NANOVEC_HNSW_MAX_M * 2U) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "hnsw m_max0 must be >= M and <= %u",
            (unsigned)(NANOVEC_HNSW_MAX_M * 2U)
        );
    }
    if (eff.ef_construction == 0U) {
        eff.ef_construction = NANOVEC_HNSW_DEFAULT_EF_CONSTRUCT;
    }
    if (eff.ef_search == 0U) {
        eff.ef_search = NANOVEC_HNSW_DEFAULT_EF_SEARCH;
    }
    if (eff.seed == 0ULL) {
        eff.seed = NANOVEC_HNSW_DEFAULT_SEED;
    }

    memset(hnsw, 0, sizeof(*hnsw));
    hnsw->dim              = dim;
    hnsw->metric           = metric;
    hnsw->vec_stride_bytes = nanovec_hnsw_vec_stride(dim, metric);
    hnsw->m                = eff.m;
    hnsw->m_max0           = eff.m_max0;
    hnsw->ef_construction  = eff.ef_construction;
    hnsw->ef_search        = eff.ef_search;
    hnsw->m_l              = 1.0 / log((double)eff.m);
    hnsw->rng_state        = eff.seed;
    hnsw->entry_point      = NANOVEC_HNSW_INVALID_NODE;
    hnsw->max_level        = -1;
    hnsw->owns_mem         = true;

    uint32_t cap = (initial_capacity > 0U) ? initial_capacity : NANOVEC_HNSW_MIN_CAPACITY;
    size_t   cap_sz = (size_t)cap;
    if (NANOVEC_UNLIKELY(
            cap_sz > (SIZE_MAX - NANOVEC_CACHE_LINE) / hnsw->vec_stride_bytes ||
            cap_sz > (SIZE_MAX - NANOVEC_CACHE_LINE) / sizeof(nanovec_hnsw_node_t *)
        )) {
        memset(hnsw, 0, sizeof(*hnsw));
        return NANOVEC_ERR_OOM;
    }

    size_t vec_bytes  = nanovec_align_up(cap_sz * hnsw->vec_stride_bytes, NANOVEC_CACHE_LINE);
    size_t ptr_bytes  = nanovec_align_up(cap_sz * sizeof(nanovec_hnsw_node_t *), NANOVEC_CACHE_LINE);
    size_t tomb_bytes = nanovec_align_up((cap_sz + 7U) / 8U, NANOVEC_CACHE_LINE);

    hnsw->vectors    = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, vec_bytes);
    hnsw->nodes      = (nanovec_hnsw_node_t **)nanovec_aligned_calloc(NANOVEC_CACHE_LINE, 1U, ptr_bytes);
    hnsw->tombstones = (uint8_t *)nanovec_aligned_calloc(NANOVEC_CACHE_LINE, 1U, tomb_bytes);

    size_t map_cap = NANOVEC_HNSW_MAP_MIN_SLOTS;
    while ((cap_sz + 1U) * 10U >= map_cap * 7U && map_cap <= SIZE_MAX / 2U) {
        map_cap *= 2U;
    }
    hnsw->id_map = (nanovec_hnsw_id_slot_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, map_cap, sizeof(nanovec_hnsw_id_slot_t)
    );

    if (NANOVEC_UNLIKELY(
            hnsw->vectors == NULL || hnsw->nodes == NULL || hnsw->tombstones == NULL ||
            hnsw->id_map == NULL
        )) {
        nanovec_hnsw_destroy(hnsw);
        return NANOVEC_ERR_OOM;
    }

    if (pthread_mutex_init(&hnsw->global_lock, NULL) != 0) {
        nanovec_hnsw_destroy(hnsw);
        return NANOVEC_ERR_INTERNAL;
    }
    hnsw->lock_initialized = true;

    hnsw->capacity    = cap;
    hnsw->id_map_cap  = map_cap;
    hnsw->initialized = true;
    return NANOVEC_SUCCESS;
}

void nanovec_hnsw_destroy(nanovec_hnsw_t *hnsw) {
    if (hnsw == NULL) {
        return;
    }
    nanovec_hnsw_retired_t *cur = hnsw->retired_list;
    while (cur != NULL) {
        nanovec_hnsw_retired_t *next = cur->next;
        nanovec_aligned_free(cur->ptr);
        nanovec_aligned_free(cur);
        cur = next;
    }
    hnsw->retired_list  = NULL;
    hnsw->retired_count = 0U;

    if (hnsw->lock_initialized) {
        (void)pthread_mutex_destroy(&hnsw->global_lock);
        hnsw->lock_initialized = false;
    }
    if (hnsw->owns_mem) {
        nanovec_hnsw_pool_destroy(hnsw);
        nanovec_aligned_free(hnsw->nodes);
        nanovec_aligned_free(hnsw->vectors);
        nanovec_aligned_free(hnsw->tombstones);
        nanovec_aligned_free(hnsw->id_map);
    } else {
        /* Overlaid graph owns only its pointer index table if allocated. */
        nanovec_aligned_free(hnsw->nodes);
        nanovec_aligned_free(hnsw->id_map);
    }
    memset(hnsw, 0, sizeof(*hnsw));
}

static nanovec_status_t nanovec_hnsw_reserve_locked(nanovec_hnsw_t *hnsw, uint32_t min_capacity) {
    if (min_capacity <= hnsw->capacity) {
        return NANOVEC_SUCCESS;
    }

    uint32_t new_cap = (hnsw->capacity > 0U) ? hnsw->capacity : NANOVEC_HNSW_MIN_CAPACITY;
    while (new_cap < min_capacity) {
        if (new_cap > UINT32_MAX / 2U) {
            new_cap = min_capacity;
            break;
        }
        new_cap *= 2U;
    }

    size_t cap_sz = (size_t)new_cap;
    if (NANOVEC_UNLIKELY(
            cap_sz > (SIZE_MAX - NANOVEC_CACHE_LINE) / hnsw->vec_stride_bytes ||
            cap_sz > (SIZE_MAX - NANOVEC_CACHE_LINE) / sizeof(nanovec_hnsw_node_t *)
        )) {
        return NANOVEC_ERR_OOM;
    }

    size_t old_vec_b  = (size_t)hnsw->node_count * hnsw->vec_stride_bytes;
    size_t new_vec_b  = nanovec_align_up(cap_sz * hnsw->vec_stride_bytes, NANOVEC_CACHE_LINE);
    size_t old_ptr_b  = (size_t)hnsw->node_count * sizeof(nanovec_hnsw_node_t *);
    size_t new_ptr_b  = nanovec_align_up(cap_sz * sizeof(nanovec_hnsw_node_t *), NANOVEC_CACHE_LINE);
    size_t old_tomb_b = ((size_t)hnsw->node_count + 7U) / 8U;
    size_t new_tomb_b = nanovec_align_up((cap_sz + 7U) / 8U, NANOVEC_CACHE_LINE);

    uint8_t               *new_vecs  = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, new_vec_b);
    nanovec_hnsw_node_t  **new_nodes = (nanovec_hnsw_node_t **)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, 1U, new_ptr_b
    );
    uint8_t               *new_tombs = (uint8_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, 1U, new_tomb_b
    );

    if (NANOVEC_UNLIKELY(new_vecs == NULL || new_nodes == NULL || new_tombs == NULL)) {
        nanovec_aligned_free(new_vecs);
        nanovec_aligned_free(new_nodes);
        nanovec_aligned_free(new_tombs);
        return NANOVEC_ERR_OOM;
    }

    if (old_vec_b > 0U && hnsw->vectors != NULL) {
        memcpy(new_vecs, hnsw->vectors, old_vec_b);
    }
    if (old_ptr_b > 0U && hnsw->nodes != NULL) {
        memcpy(new_nodes, hnsw->nodes, old_ptr_b);
    }
    if (old_tomb_b > 0U && hnsw->tombstones != NULL) {
        memcpy(new_tombs, hnsw->tombstones, old_tomb_b);
    }

    uint8_t              *old_vecs  = hnsw->vectors;
    nanovec_hnsw_node_t **old_nodes = hnsw->nodes;
    uint8_t              *old_tombs = hnsw->tombstones;

    __atomic_store_n(&hnsw->vectors, new_vecs, __ATOMIC_RELEASE);
    __atomic_store_n(&hnsw->nodes, new_nodes, __ATOMIC_RELEASE);
    __atomic_store_n(&hnsw->tombstones, new_tombs, __ATOMIC_RELEASE);
    hnsw->capacity = new_cap;

    /*
     * Retire old buffers via epoch reclamation instead of freeing immediately,
     * so concurrent lock-free readers holding old pointers never suffer UAF.
     */
    nanovec_hnsw_retire_ptr_locked(hnsw, old_vecs);
    nanovec_hnsw_retire_ptr_locked(hnsw, old_nodes);
    nanovec_hnsw_retire_ptr_locked(hnsw, old_tombs);
    (void)nanovec_hnsw_reclaim_locked(hnsw);
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_reserve(nanovec_hnsw_t *hnsw, uint32_t min_capacity) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized || !hnsw->owns_mem)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_reserve handle"
        );
    }
    (void)pthread_mutex_lock(&hnsw->global_lock);
    nanovec_status_t st = nanovec_hnsw_reserve_locked(hnsw, min_capacity);
    (void)pthread_mutex_unlock(&hnsw->global_lock);
    return st;
}

static inline uint64_t nanovec_hnsw_splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint16_t nanovec_hnsw_level_from_u64(double m_l, uint64_t r) {
    if (NANOVEC_UNLIKELY(m_l <= 0.0 || !isfinite(m_l))) {
        return 0U;
    }
    /* Map top 53 bits strictly into open interval (0.0, 1.0) so log(u) is always finite. */
    double u = ((double)(r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double raw = -log(u) * m_l;
    if (raw <= 0.0 || !isfinite(raw)) {
        return 0U;
    }
    if (raw >= (double)(NANOVEC_HNSW_MAX_LEVELS - 1U)) {
        return (uint16_t)(NANOVEC_HNSW_MAX_LEVELS - 1U);
    }
    return (uint16_t)floor(raw);
}

uint16_t nanovec_hnsw_sample_level(double m_l, uint64_t *rng_state) {
    if (NANOVEC_UNLIKELY(rng_state == NULL)) {
        return 0U;
    }
    *rng_state += 0x9E3779B97F4A7C15ULL;
    uint64_t r = nanovec_hnsw_splitmix64_mix(*rng_state);
    return nanovec_hnsw_level_from_u64(m_l, r);
}

uint16_t nanovec_hnsw_random_level(nanovec_hnsw_t *hnsw) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized)) {
        return 0U;
    }
    uint64_t s = __atomic_add_fetch(
        &hnsw->rng_state, 0x9E3779B97F4A7C15ULL, __ATOMIC_RELAXED
    );
    uint64_t r = nanovec_hnsw_splitmix64_mix(s);
    return nanovec_hnsw_level_from_u64(hnsw->m_l, r);
}

nanovec_status_t nanovec_hnsw_register_node_deferred(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    const void     *vec,
    uint16_t        level,
    uint32_t       *out_node_id,
    uint32_t       *out_old_ep,
    int32_t        *out_old_max_level
) {
    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || !hnsw->owns_mem || vec == NULL ||
            level >= NANOVEC_HNSW_MAX_LEVELS
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_register_node_deferred args"
        );
    }

    (void)pthread_mutex_lock(&hnsw->global_lock);

    if (nanovec_hnsw_map_find(hnsw, vid) != NULL) {
        (void)pthread_mutex_unlock(&hnsw->global_lock);
        return NANOVEC_ERR_ALREADY_EXISTS;
    }
    if (NANOVEC_UNLIKELY(hnsw->node_count >= UINT32_MAX - 1U)) {
        (void)pthread_mutex_unlock(&hnsw->global_lock);
        return NANOVEC_ERR_FULL;
    }

    if (hnsw->node_count >= hnsw->capacity) {
        nanovec_status_t st = nanovec_hnsw_reserve_locked(hnsw, hnsw->node_count + 1U);
        if (st != NANOVEC_SUCCESS) {
            (void)pthread_mutex_unlock(&hnsw->global_lock);
            return st;
        }
    }

    uint32_t             nid        = hnsw->node_count;
    size_t               node_bytes = 0U;
    nanovec_hnsw_node_t *node       = nanovec_hnsw_node_alloc(hnsw, vid, level, &node_bytes);
    if (NANOVEC_UNLIKELY(node == NULL)) {
        (void)pthread_mutex_unlock(&hnsw->global_lock);
        return NANOVEC_ERR_OOM;
    }

    nanovec_status_t st = nanovec_hnsw_map_insert(hnsw, vid, nid);
    if (st != NANOVEC_SUCCESS) {
        if (hnsw->node_chunks != NULL && hnsw->node_chunks->used >= node_bytes) {
            hnsw->node_chunks->used -= node_bytes;
            hnsw->total_node_bytes  -= node_bytes;
        }
        (void)pthread_mutex_unlock(&hnsw->global_lock);
        return st;
    }

    uint32_t old_ep        = hnsw->entry_point;
    int32_t  old_max_level = hnsw->max_level;

    memcpy(hnsw->vectors + (size_t)nid * hnsw->vec_stride_bytes, vec, hnsw->vec_stride_bytes);
    nanovec_hnsw_set_tombstone(hnsw->tombstones, nid, false);

    /* Publish node pointer & incremented node_count with release semantics. */
    __atomic_store_n(&hnsw->nodes[nid], node, __ATOMIC_RELEASE);
    __atomic_store_n(&hnsw->node_count, nid + 1U, __ATOMIC_RELEASE);
    __atomic_add_fetch(&hnsw->live_count, 1U, __ATOMIC_RELEASE);
    for (uint16_t l = 0U; l <= level; ++l) {
        hnsw->layer_counts[l]++;
    }

    /*
     * Only initialize entry_point immediately for the very first node.
     * Higher-level promotions happen AFTER the new node is linked into the graph
     * so concurrent searchers never start from an isolated node.
     */
    if (old_ep == NANOVEC_HNSW_INVALID_NODE) {
        __atomic_store_n(&hnsw->entry_point, nid, __ATOMIC_RELEASE);
        __atomic_store_n(&hnsw->max_level, (int32_t)level, __ATOMIC_RELEASE);
    }

    (void)pthread_mutex_unlock(&hnsw->global_lock);

    if (out_node_id != NULL) {
        *out_node_id = nid;
    }
    if (out_old_ep != NULL) {
        *out_old_ep = old_ep;
    }
    if (out_old_max_level != NULL) {
        *out_old_max_level = old_max_level;
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_register_node(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    const void     *vec,
    uint16_t        level,
    uint32_t       *out_node_id
) {
    uint32_t nid           = NANOVEC_HNSW_INVALID_NODE;
    uint32_t old_ep        = NANOVEC_HNSW_INVALID_NODE;
    int32_t  old_max_level = -1;

    nanovec_status_t st = nanovec_hnsw_register_node_deferred(
        hnsw, vid, vec, level, &nid, &old_ep, &old_max_level
    );
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    if (old_ep != NANOVEC_HNSW_INVALID_NODE && (int32_t)level > old_max_level) {
        (void)pthread_mutex_lock(&hnsw->global_lock);
        if ((int32_t)level > hnsw->max_level) {
            __atomic_store_n(&hnsw->entry_point, nid, __ATOMIC_RELEASE);
            __atomic_store_n(&hnsw->max_level, (int32_t)level, __ATOMIC_RELEASE);
        }
        (void)pthread_mutex_unlock(&hnsw->global_lock);
    }

    if (out_node_id != NULL) {
        *out_node_id = nid;
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_link_add(
    nanovec_hnsw_t *hnsw,
    uint32_t        src_id,
    uint32_t        dst_id,
    uint16_t        level
) {
    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || !hnsw->owns_mem ||
            src_id >= hnsw->node_count || dst_id >= hnsw->node_count || src_id == dst_id
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_link_add args"
        );
    }

    nanovec_hnsw_node_t       *src = hnsw->nodes[src_id];
    const nanovec_hnsw_node_t *dst = hnsw->nodes[dst_id];
    if (NANOVEC_UNLIKELY(src == NULL || dst == NULL || level > src->level || level > dst->level)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "hnsw_link_add nodes must both reside on layer %u",
            (unsigned)level
        );
    }

    uint16_t  limit = nanovec_hnsw_max_degree(hnsw, level);
    uint32_t *nbrs  = src->neighbors + src->offsets[level];

    nanovec_hnsw_node_lock(src);
    uint16_t deg = (uint16_t)src->counts[level];
    for (uint16_t i = 0U; i < deg; ++i) {
        if (nbrs[i] == dst_id) {
            nanovec_hnsw_node_unlock(src);
            return NANOVEC_SUCCESS; /* Idempotent */
        }
    }
    if (deg >= limit) {
        nanovec_hnsw_node_unlock(src);
        return NANOVEC_ERR_FULL;
    }

    __atomic_store_n(&nbrs[deg], dst_id, __ATOMIC_RELAXED);
    __atomic_store_n(&src->counts[level], (uint8_t)(deg + 1U), __ATOMIC_RELAXED);
    nanovec_hnsw_node_unlock(src);
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_link_add_bidir(
    nanovec_hnsw_t *hnsw,
    uint32_t        a_id,
    uint32_t        b_id,
    uint16_t        level
) {
    nanovec_status_t st = nanovec_hnsw_link_add(hnsw, a_id, b_id, level);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }
    return nanovec_hnsw_link_add(hnsw, b_id, a_id, level);
}

uint32_t nanovec_hnsw_find_node(const nanovec_hnsw_t *hnsw, nanovec_vid_t vid) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized)) {
        return NANOVEC_HNSW_INVALID_NODE;
    }
    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);
    uint32_t nid  = nanovec_hnsw_map_find_concurrent(hnsw, vid);
    nanovec_hnsw_read_exit(hnsw, rtok);
    return nid;
}

bool nanovec_hnsw_contains(const nanovec_hnsw_t *hnsw, nanovec_vid_t vid) {
    return nanovec_hnsw_find_node(hnsw, vid) != NANOVEC_HNSW_INVALID_NODE;
}

uint32_t nanovec_hnsw_node_count(const nanovec_hnsw_t *hnsw) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized)) {
        return 0U;
    }
    return __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
}

uint32_t nanovec_hnsw_live_count(const nanovec_hnsw_t *hnsw) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized)) {
        return 0U;
    }
    return __atomic_load_n(&hnsw->live_count, __ATOMIC_ACQUIRE);
}

nanovec_status_t nanovec_hnsw_get_vector_by_vid(
    const nanovec_hnsw_t *hnsw,
    nanovec_vid_t         vid,
    void                 *out_vec
) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized || out_vec == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_get_vector_by_vid args"
        );
    }

    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);
    uint32_t nid  = nanovec_hnsw_map_find_concurrent(hnsw, vid);
    if (nid == NANOVEC_HNSW_INVALID_NODE) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_ERR_NOT_FOUND;
    }

    uint32_t       ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    const uint8_t *vecs = __atomic_load_n(&hnsw->vectors, __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(nid >= ncnt || vecs == NULL)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_ERR_NOT_FOUND;
    }

    memcpy(out_vec, vecs + (size_t)nid * hnsw->vec_stride_bytes, hnsw->vec_stride_bytes);
    nanovec_hnsw_read_exit(hnsw, rtok);
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_verify_topology(const nanovec_hnsw_t *hnsw) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized)) {
        return NANOVEC_ERR_INVALID_ARG;
    }

    if (hnsw->node_count == 0U) {
        if (hnsw->entry_point != NANOVEC_HNSW_INVALID_NODE || hnsw->max_level != -1 ||
            hnsw->live_count != 0U) {
            return NANOVEC_ERR_CORRUPT;
        }
        for (uint16_t l = 0U; l < NANOVEC_HNSW_MAX_LEVELS; ++l) {
            if (hnsw->layer_counts[l] != 0U) {
                return NANOVEC_ERR_CORRUPT;
            }
        }
        return NANOVEC_SUCCESS;
    }

    if (hnsw->entry_point >= hnsw->node_count || hnsw->max_level < 0 ||
        hnsw->max_level >= (int32_t)NANOVEC_HNSW_MAX_LEVELS) {
        return NANOVEC_ERR_CORRUPT;
    }
    if (hnsw->nodes[hnsw->entry_point] == NULL ||
        (int32_t)hnsw->nodes[hnsw->entry_point]->level != hnsw->max_level) {
        return NANOVEC_ERR_CORRUPT;
    }

    uint32_t computed_layers[NANOVEC_HNSW_MAX_LEVELS];
    memset(computed_layers, 0, sizeof(computed_layers));

    for (uint32_t nid = 0U; nid < hnsw->node_count; ++nid) {
        const nanovec_hnsw_node_t *u = hnsw->nodes[nid];
        if (u == NULL || ((uintptr_t)u & (NANOVEC_CACHE_LINE - 1U)) != 0U ||
            u->level >= NANOVEC_HNSW_MAX_LEVELS || (int32_t)u->level > hnsw->max_level) {
            return NANOVEC_ERR_CORRUPT;
        }

        for (uint16_t l = 0U; l <= u->level; ++l) {
            computed_layers[l]++;
            uint16_t        deg   = 0U;
            const uint32_t *nbrs  = nanovec_hnsw_node_neighbors(u, l, &deg);
            uint16_t        limit = nanovec_hnsw_max_degree(hnsw, l);
            if (nbrs == NULL || deg > limit) {
                return NANOVEC_ERR_CORRUPT;
            }
            for (uint16_t i = 0U; i < deg; ++i) {
                uint32_t v_id = nbrs[i];
                if (v_id >= hnsw->node_count || v_id == nid || hnsw->nodes[v_id] == NULL ||
                    hnsw->nodes[v_id]->level < l) {
                    return NANOVEC_ERR_CORRUPT;
                }
                for (uint16_t j = (uint16_t)(i + 1U); j < deg; ++j) {
                    if (nbrs[j] == v_id) {
                        return NANOVEC_ERR_CORRUPT;
                    }
                }
            }
        }
    }

    if (computed_layers[0] != hnsw->node_count) {
        return NANOVEC_ERR_CORRUPT;
    }
    for (uint16_t l = 0U; l < NANOVEC_HNSW_MAX_LEVELS; ++l) {
        if (computed_layers[l] != hnsw->layer_counts[l]) {
            return NANOVEC_ERR_CORRUPT;
        }
        if (l + 1U < NANOVEC_HNSW_MAX_LEVELS && computed_layers[l] < computed_layers[l + 1U]) {
            return NANOVEC_ERR_CORRUPT;
        }
    }

    return NANOVEC_SUCCESS;
}

void nanovec_hnsw_prefetch_node(const nanovec_hnsw_t *hnsw, uint32_t node_id) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || node_id >= hnsw->node_count)) {
        return;
    }
    const nanovec_hnsw_node_t *node = hnsw->nodes[node_id];
    if (NANOVEC_LIKELY(node != NULL)) {
        /* Cache line 0: 64-byte node header; cache line 1: layer-0 neighbors[0..15]. */
        nanovec_prefetch_l1(node);
        nanovec_prefetch_l1((const uint8_t *)node + NANOVEC_CACHE_LINE);
    }
    if (NANOVEC_LIKELY(hnsw->vectors != NULL)) {
        const uint8_t *vec = hnsw->vectors + (size_t)node_id * hnsw->vec_stride_bytes;
        nanovec_prefetch_l1(vec);
        if (hnsw->vec_stride_bytes > NANOVEC_CACHE_LINE) {
            nanovec_prefetch_l1(vec + NANOVEC_CACHE_LINE);
        }
    }
}

void nanovec_hnsw_layout_stats(
    const nanovec_hnsw_t        *hnsw,
    nanovec_hnsw_layout_stats_t *out_stats
) {
    if (out_stats == NULL) {
        return;
    }
    memset(out_stats, 0, sizeof(*out_stats));
    if (hnsw == NULL || !hnsw->initialized) {
        return;
    }

    out_stats->node_header_bytes  = sizeof(nanovec_hnsw_node_t);
    out_stats->level0_node_bytes  = nanovec_hnsw_node_bytes(hnsw->m, hnsw->m_max0, 0U);
    out_stats->total_node_bytes   = hnsw->total_node_bytes;
    out_stats->total_vector_bytes = (size_t)hnsw->node_count * hnsw->vec_stride_bytes;

    const nanovec_hnsw_node_chunk_t *cur = hnsw->node_chunks;
    while (cur != NULL) {
        out_stats->pool_chunks++;
        out_stats->pool_allocated_bytes += cur->capacity;
        cur = cur->next;
    }
}
