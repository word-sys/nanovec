/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/hnsw.h"
#include "core/alloc.h"
#include "core/error.h"
#include "math/prefetch.h"
#include "quant/bq.h"
#include "storage/checksum.h"
#include "storage/file.h"
#include "storage/format.h"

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

static nanovec_status_t nanovec_hnsw_map_ensure_space(nanovec_hnsw_t *hnsw) {
    size_t used = (size_t)hnsw->live_count + hnsw->id_map_tombstones;
    if ((used + 1U) * 10U >= hnsw->id_map_cap * 7U) {
        size_t target = (((size_t)hnsw->live_count + 1U) * 2U >= hnsw->id_map_cap)
            ? (hnsw->id_map_cap * 2U)
            : hnsw->id_map_cap;
        return nanovec_hnsw_map_rehash(hnsw, target);
    }
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_hnsw_map_insert(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    uint32_t        node_id
) {
    nanovec_status_t st = nanovec_hnsw_map_ensure_space(hnsw);
    if (st != NANOVEC_SUCCESS) {
        return st;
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
        if (!hnsw->owns_mem && hnsw->flat_graph_buf != NULL) {
            uint32_t ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
            for (uint32_t i = 0U; i < ncnt; ++i) {
                if (nanovec_hnsw_is_tombstone(hnsw, i)) {
                    continue;
                }
                const nanovec_hnsw_node_t *nd = nanovec_hnsw_get_node(hnsw, i);
                if (nd != NULL && nd->vid == vid) {
                    return i;
                }
            }
        }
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
        /* Overlaid graph owns only its pointer index table / mmap handle if allocated. */
        nanovec_aligned_free(hnsw->nodes);
        nanovec_aligned_free(hnsw->id_map);
        if (hnsw->owns_mmap) {
            (void)nanovec_mmap_close(&hnsw->mmap_handle);
            hnsw->owns_mmap = false;
        }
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

    nanovec_status_t st = nanovec_hnsw_map_ensure_space(hnsw);
    if (st != NANOVEC_SUCCESS) {
        (void)pthread_mutex_unlock(&hnsw->global_lock);
        return st;
    }

    uint32_t             nid        = hnsw->node_count;
    size_t               node_bytes = 0U;
    nanovec_hnsw_node_t *node       = nanovec_hnsw_node_alloc(hnsw, vid, level, &node_bytes);
    if (NANOVEC_UNLIKELY(node == NULL)) {
        (void)pthread_mutex_unlock(&hnsw->global_lock);
        return NANOVEC_ERR_OOM;
    }

    uint32_t old_ep        = hnsw->entry_point;
    int32_t  old_max_level = hnsw->max_level;

    memcpy(hnsw->vectors + (size_t)nid * hnsw->vec_stride_bytes, vec, hnsw->vec_stride_bytes);
    nanovec_hnsw_set_tombstone(hnsw->tombstones, nid, false);

    /* Publish node pointer & incremented node_count BEFORE publishing VID in id_map. */
    __atomic_store_n(&hnsw->nodes[nid], node, __ATOMIC_RELEASE);
    __atomic_store_n(&hnsw->node_count, nid + 1U, __ATOMIC_RELEASE);
    __atomic_add_fetch(&hnsw->live_count, 1U, __ATOMIC_RELEASE);
    for (uint16_t l = 0U; l <= level; ++l) {
        hnsw->layer_counts[l]++;
    }

    st = nanovec_hnsw_map_insert(hnsw, vid, nid);
    if (NANOVEC_UNLIKELY(st != NANOVEC_SUCCESS)) {
        (void)pthread_mutex_unlock(&hnsw->global_lock);
        return st;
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
    const nanovec_hnsw_node_t *ep_nd = nanovec_hnsw_get_node(hnsw, hnsw->entry_point);
    if (ep_nd == NULL || (int32_t)ep_nd->level != hnsw->max_level) {
        return NANOVEC_ERR_CORRUPT;
    }

    uint32_t computed_layers[NANOVEC_HNSW_MAX_LEVELS];
    memset(computed_layers, 0, sizeof(computed_layers));

    for (uint32_t nid = 0U; nid < hnsw->node_count; ++nid) {
        const nanovec_hnsw_node_t *u = nanovec_hnsw_get_node(hnsw, nid);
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
                const nanovec_hnsw_node_t *v =
                    (v_id < hnsw->node_count) ? nanovec_hnsw_get_node(hnsw, v_id) : NULL;
                if (v_id >= hnsw->node_count || v_id == nid || v == NULL || v->level < l) {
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
    const nanovec_hnsw_node_t *node = nanovec_hnsw_get_node(hnsw, node_id);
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

/* ==========================================================================
 * Phase 65: Contiguous Serialization of HNSW Graphs (.nvec / HSWG)
 * ========================================================================== */

static uint32_t nanovec_hnsw_ser_header_crc(const nanovec_hnsw_ser_header_t *hdr) {
    nanovec_hnsw_ser_header_t tmp = *hdr;
    tmp.header_crc32 = 0U;
    return nanovec_crc32c(&tmp, sizeof(tmp));
}

size_t nanovec_hnsw_serialized_size(const nanovec_hnsw_t *hnsw, bool include_vectors) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized)) {
        return 0U;
    }

    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);
    uint32_t ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);

    size_t total = NANOVEC_HNSW_SER_HDR_SIZE;
    if (ncnt == 0U) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return total;
    }

    if (include_vectors) {
        if ((size_t)ncnt > (SIZE_MAX - NANOVEC_CACHE_LINE) / hnsw->vec_stride_bytes) {
            nanovec_hnsw_read_exit(hnsw, rtok);
            return 0U;
        }
        size_t vec_b = nanovec_align_up((size_t)ncnt * hnsw->vec_stride_bytes, NANOVEC_CACHE_LINE);
        if (total > SIZE_MAX - vec_b) {
            nanovec_hnsw_read_exit(hnsw, rtok);
            return 0U;
        }
        total += vec_b;
    }

    size_t tomb_b = nanovec_align_up(((size_t)ncnt + 7U) / 8U, NANOVEC_CACHE_LINE);
    size_t offs_b = nanovec_align_up((size_t)ncnt * sizeof(uint64_t), NANOVEC_CACHE_LINE);
    if (total > SIZE_MAX - tomb_b || (total + tomb_b) > SIZE_MAX - offs_b) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return 0U;
    }
    total += tomb_b + offs_b;

    for (uint32_t i = 0U; i < ncnt; ++i) {
        const nanovec_hnsw_node_t *nd = nanovec_hnsw_get_node(hnsw, i);
        if (NANOVEC_UNLIKELY(nd == NULL)) {
            nanovec_hnsw_read_exit(hnsw, rtok);
            return 0U;
        }
        size_t nb = nanovec_hnsw_node_bytes(hnsw->m, hnsw->m_max0, nd->level);
        if (nb == 0U || total > SIZE_MAX - nb) {
            nanovec_hnsw_read_exit(hnsw, rtok);
            return 0U;
        }
        total += nb;
    }

    nanovec_hnsw_read_exit(hnsw, rtok);
    return total;
}

nanovec_status_t nanovec_hnsw_serialize(
    const nanovec_hnsw_t *hnsw,
    bool                  include_vectors,
    void                 *out_buf,
    size_t                buf_cap,
    size_t               *out_written
) {
    if (out_written != NULL) {
        *out_written = 0U;
    }
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized || out_buf == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_serialize args"
        );
    }

    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);

    uint32_t       ncnt  = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    uint32_t       lcnt  = __atomic_load_n(&hnsw->live_count, __ATOMIC_ACQUIRE);
    uint32_t       ep    = __atomic_load_n(&hnsw->entry_point, __ATOMIC_ACQUIRE);
    int32_t        maxl  = __atomic_load_n(&hnsw->max_level, __ATOMIC_ACQUIRE);
    const uint8_t *vecs  = __atomic_load_n(&hnsw->vectors, __ATOMIC_ACQUIRE);
    const uint8_t *tombs = __atomic_load_n(&hnsw->tombstones, __ATOMIC_ACQUIRE);

    size_t cursor = NANOVEC_HNSW_SER_HDR_SIZE;
    size_t vec_off = 0U;
    size_t tomb_off = 0U;
    size_t offs_off = 0U;
    size_t nodes_off = 0U;
    size_t vec_raw = 0U;
    size_t vec_pad = 0U;
    size_t tomb_raw = 0U;
    size_t tomb_pad = 0U;
    size_t offs_raw = 0U;
    size_t offs_pad = 0U;

    if (ncnt > 0U) {
        if (include_vectors) {
            vec_raw = (size_t)ncnt * hnsw->vec_stride_bytes;
            vec_pad = nanovec_align_up(vec_raw, NANOVEC_CACHE_LINE);
            vec_off = cursor;
            cursor += vec_pad;
        }
        tomb_raw = ((size_t)ncnt + 7U) / 8U;
        tomb_pad = nanovec_align_up(tomb_raw, NANOVEC_CACHE_LINE);
        tomb_off = cursor;
        cursor  += tomb_pad;

        offs_raw = (size_t)ncnt * sizeof(uint64_t);
        offs_pad = nanovec_align_up(offs_raw, NANOVEC_CACHE_LINE);
        offs_off = cursor;
        cursor  += offs_pad;

        nodes_off = cursor;
        for (uint32_t i = 0U; i < ncnt; ++i) {
            const nanovec_hnsw_node_t *nd = nanovec_hnsw_get_node(hnsw, i);
            if (NANOVEC_UNLIKELY(nd == NULL)) {
                nanovec_hnsw_read_exit(hnsw, rtok);
                return NANOVEC_ERR_CORRUPT;
            }
            size_t nb = nanovec_hnsw_node_bytes(hnsw->m, hnsw->m_max0, nd->level);
            if (nb == 0U || cursor > SIZE_MAX - nb) {
                nanovec_hnsw_read_exit(hnsw, rtok);
                return NANOVEC_ERR_CORRUPT;
            }
            cursor += nb;
        }
    }

    size_t total_bytes = cursor;
    if (NANOVEC_UNLIKELY(buf_cap < total_bytes)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "hnsw_serialize buffer too small (%zu < %zu)",
            buf_cap,
            total_bytes
        );
    }

    uint8_t *dst = (uint8_t *)out_buf;
    if (ncnt > 0U) {
        if (include_vectors && vec_pad > 0U) {
            if (NANOVEC_UNLIKELY(vecs == NULL)) {
                nanovec_hnsw_read_exit(hnsw, rtok);
                return NANOVEC_ERR_CORRUPT;
            }
            memcpy(dst + vec_off, vecs, vec_raw);
            if (vec_pad > vec_raw) {
                memset(dst + vec_off + vec_raw, 0, vec_pad - vec_raw);
            }
        }

        if (tombs != NULL) {
            memcpy(dst + tomb_off, tombs, tomb_raw);
        } else {
            memset(dst + tomb_off, 0, tomb_raw);
        }
        if (tomb_pad > tomb_raw) {
            memset(dst + tomb_off + tomb_raw, 0, tomb_pad - tomb_raw);
        }

        memset(dst + offs_off, 0, offs_pad);
        uint64_t *off_tbl = (uint64_t *)(void *)(dst + offs_off);

        size_t   node_cursor = nodes_off;
        uint32_t nbr_snap[256];
        for (uint32_t i = 0U; i < ncnt; ++i) {
            const nanovec_hnsw_node_t *src = nanovec_hnsw_get_node(hnsw, i);
            if (NANOVEC_UNLIKELY(src == NULL)) {
                nanovec_hnsw_read_exit(hnsw, rtok);
                return NANOVEC_ERR_CORRUPT;
            }
            size_t                     nb  = nanovec_hnsw_node_bytes(
                hnsw->m, hnsw->m_max0, src->level
            );

            off_tbl[i] = nanovec_htole64((uint64_t)node_cursor);
            nanovec_hnsw_node_t *out_nd = (nanovec_hnsw_node_t *)(void *)(dst + node_cursor);
            memset(out_nd, 0, nb);

            out_nd->vid      = src->vid;
            out_nd->level    = src->level;
            out_nd->flags    = __atomic_load_n(&src->flags, __ATOMIC_ACQUIRE);
            out_nd->seq_lock = 0U;

            for (uint16_t l = 0U; l <= src->level; ++l) {
                out_nd->offsets[l] = src->offsets[l];
                uint16_t cap_l     = nanovec_hnsw_max_degree(hnsw, l);
                uint16_t deg       = nanovec_hnsw_read_neighbors_seq(src, l, nbr_snap, cap_l);
                out_nd->counts[l]  = (uint8_t)deg;
                if (deg > 0U) {
                    memcpy(
                        out_nd->neighbors + out_nd->offsets[l],
                        nbr_snap,
                        (size_t)deg * sizeof(uint32_t)
                    );
                }
            }

            node_cursor += nb;
        }
    }

    uint32_t payload_crc = (total_bytes > NANOVEC_HNSW_SER_HDR_SIZE)
        ? nanovec_crc32c(dst + NANOVEC_HNSW_SER_HDR_SIZE, total_bytes - NANOVEC_HNSW_SER_HDR_SIZE)
        : 0U;

    nanovec_hnsw_ser_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic               = nanovec_htole32(NANOVEC_HNSW_SER_MAGIC);
    hdr.version             = nanovec_htole16((uint16_t)NANOVEC_HNSW_SER_VERSION);
    hdr.dim                 = nanovec_htole16(hnsw->dim);
    hdr.metric              = nanovec_htole16((uint16_t)hnsw->metric);
    hdr.m                   = nanovec_htole16(hnsw->m);
    hdr.m_max0              = nanovec_htole16(hnsw->m_max0);
    hdr.flags               = nanovec_htole16(
        (uint16_t)(include_vectors ? NANOVEC_HNSW_SER_HAS_VECTORS : 0U)
    );
    hdr.ef_construction     = nanovec_htole32(hnsw->ef_construction);
    hdr.ef_search           = nanovec_htole32(hnsw->ef_search);
    hdr.entry_point         = nanovec_htole32(ep);
    hdr.max_level           = (int32_t)nanovec_htole32((uint32_t)maxl);
    hdr.node_count          = nanovec_htole32(ncnt);
    hdr.live_count          = nanovec_htole32(lcnt);
    hdr.total_bytes         = nanovec_htole64((uint64_t)total_bytes);
    hdr.vectors_offset      = nanovec_htole64((uint64_t)vec_off);
    hdr.tombstones_offset   = nanovec_htole64((uint64_t)tomb_off);
    hdr.node_offsets_offset = nanovec_htole64((uint64_t)offs_off);
    hdr.nodes_data_offset   = nanovec_htole64((uint64_t)nodes_off);
    hdr.payload_crc32       = nanovec_htole32(payload_crc);
    hdr.rng_state           = nanovec_htole64(__atomic_load_n(&hnsw->rng_state, __ATOMIC_RELAXED));
    for (uint16_t l = 0U; l < NANOVEC_HNSW_MAX_LEVELS; ++l) {
        hdr.layer_counts[l] = nanovec_htole32(hnsw->layer_counts[l]);
    }
    hdr.header_crc32 = nanovec_htole32(nanovec_hnsw_ser_header_crc(&hdr));

    memcpy(dst, &hdr, sizeof(hdr));
    nanovec_hnsw_read_exit(hnsw, rtok);

    if (out_written != NULL) {
        *out_written = total_bytes;
    }
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_hnsw_parse_ser_header(
    const void                *buf,
    size_t                     buf_size,
    bool                       verify_payload_crc,
    nanovec_hnsw_ser_header_t *out_hdr
) {
    if (NANOVEC_UNLIKELY(buf == NULL || buf_size < NANOVEC_HNSW_SER_HDR_SIZE || out_hdr == NULL)) {
        return NANOVEC_ERR_CORRUPT;
    }

    nanovec_hnsw_ser_header_t raw;
    memcpy(&raw, buf, sizeof(raw));

    if (nanovec_le32toh(raw.magic) != NANOVEC_HNSW_SER_MAGIC) {
        return NANOVEC_ERR_CORRUPT;
    }
    if (nanovec_le16toh(raw.version) != NANOVEC_HNSW_SER_VERSION) {
        return NANOVEC_ERR_VERSION;
    }
    if (nanovec_hnsw_ser_header_crc(&raw) != nanovec_le32toh(raw.header_crc32)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_CORRUPT,
            "hnsw graph header CRC-32C mismatch"
        );
    }

    nanovec_hnsw_ser_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic               = nanovec_le32toh(raw.magic);
    hdr.version             = nanovec_le16toh(raw.version);
    hdr.dim                 = nanovec_le16toh(raw.dim);
    hdr.metric              = nanovec_le16toh(raw.metric);
    hdr.m                   = nanovec_le16toh(raw.m);
    hdr.m_max0              = nanovec_le16toh(raw.m_max0);
    hdr.flags               = nanovec_le16toh(raw.flags);
    hdr.ef_construction     = nanovec_le32toh(raw.ef_construction);
    hdr.ef_search           = nanovec_le32toh(raw.ef_search);
    hdr.entry_point         = nanovec_le32toh(raw.entry_point);
    hdr.max_level           = (int32_t)nanovec_le32toh((uint32_t)raw.max_level);
    hdr.node_count          = nanovec_le32toh(raw.node_count);
    hdr.live_count          = nanovec_le32toh(raw.live_count);
    hdr.total_bytes         = nanovec_le64toh(raw.total_bytes);
    hdr.vectors_offset      = nanovec_le64toh(raw.vectors_offset);
    hdr.tombstones_offset   = nanovec_le64toh(raw.tombstones_offset);
    hdr.node_offsets_offset = nanovec_le64toh(raw.node_offsets_offset);
    hdr.nodes_data_offset   = nanovec_le64toh(raw.nodes_data_offset);
    hdr.payload_crc32       = nanovec_le32toh(raw.payload_crc32);
    hdr.header_crc32        = nanovec_le32toh(raw.header_crc32);
    hdr.rng_state           = nanovec_le64toh(raw.rng_state);
    for (uint16_t l = 0U; l < NANOVEC_HNSW_MAX_LEVELS; ++l) {
        hdr.layer_counts[l] = nanovec_le32toh(raw.layer_counts[l]);
    }

    if (hdr.dim == 0U || !nanovec_hnsw_metric_valid((nanovec_metric_t)hdr.metric) ||
        hdr.m < 2U || hdr.m > NANOVEC_HNSW_MAX_M || hdr.m_max0 < hdr.m ||
        hdr.m_max0 > NANOVEC_HNSW_MAX_M * 2U || hdr.live_count > hdr.node_count) {
        return NANOVEC_ERR_CORRUPT;
    }

    if (hdr.total_bytes < NANOVEC_HNSW_SER_HDR_SIZE || hdr.total_bytes > (uint64_t)buf_size) {
        return NANOVEC_ERR_CORRUPT;
    }

    if (verify_payload_crc) {
        uint32_t calc_crc = (hdr.total_bytes > NANOVEC_HNSW_SER_HDR_SIZE)
            ? nanovec_crc32c(
                  (const uint8_t *)buf + NANOVEC_HNSW_SER_HDR_SIZE,
                  (size_t)(hdr.total_bytes - NANOVEC_HNSW_SER_HDR_SIZE)
              )
            : 0U;
        if (calc_crc != hdr.payload_crc32) {
            return (nanovec_status_t)nanovec_set_error(
                NANOVEC_ERR_CORRUPT,
                "hnsw graph payload CRC-32C mismatch"
            );
        }
    }

    *out_hdr = hdr;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_deserialize(
    const void     *buf,
    size_t          buf_size,
    const void     *external_vectors,
    size_t          external_vectors_bytes,
    nanovec_hnsw_t *out_hnsw
) {
    if (NANOVEC_UNLIKELY(out_hnsw == NULL)) {
        return NANOVEC_ERR_INVALID_ARG;
    }

    nanovec_hnsw_ser_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    nanovec_status_t st = nanovec_hnsw_parse_ser_header(buf, buf_size, true, &hdr);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    nanovec_hnsw_params_t p;
    p.m               = hdr.m;
    p.m_max0          = hdr.m_max0;
    p.ef_construction = hdr.ef_construction;
    p.ef_search       = hdr.ef_search;
    p.seed            = (hdr.rng_state != 0ULL) ? hdr.rng_state : NANOVEC_HNSW_DEFAULT_SEED;

    st = nanovec_hnsw_init(
        out_hnsw, hdr.dim, (nanovec_metric_t)hdr.metric, hdr.node_count, &p
    );
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    if (hdr.node_count == 0U) {
        return NANOVEC_SUCCESS;
    }

    const uint8_t *base      = (const uint8_t *)buf;
    size_t         vec_bytes = (size_t)hdr.node_count * out_hnsw->vec_stride_bytes;
    const void    *src_vecs  = NULL;

    if ((hdr.flags & NANOVEC_HNSW_SER_HAS_VECTORS) != 0U) {
        if (hdr.vectors_offset < NANOVEC_HNSW_SER_HDR_SIZE ||
            (hdr.vectors_offset & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
            hdr.vectors_offset > hdr.total_bytes ||
            vec_bytes > (size_t)(hdr.total_bytes - hdr.vectors_offset)) {
            nanovec_hnsw_destroy(out_hnsw);
            return NANOVEC_ERR_CORRUPT;
        }
        src_vecs = base + (size_t)hdr.vectors_offset;
    } else {
        if (external_vectors == NULL || external_vectors_bytes < vec_bytes) {
            nanovec_hnsw_destroy(out_hnsw);
            return NANOVEC_ERR_INVALID_ARG;
        }
        src_vecs = external_vectors;
    }

    size_t tomb_bytes = ((size_t)hdr.node_count + 7U) / 8U;
    size_t offs_bytes = (size_t)hdr.node_count * sizeof(uint64_t);
    if (hdr.tombstones_offset < NANOVEC_HNSW_SER_HDR_SIZE ||
        hdr.node_offsets_offset < NANOVEC_HNSW_SER_HDR_SIZE ||
        hdr.nodes_data_offset < NANOVEC_HNSW_SER_HDR_SIZE ||
        (hdr.tombstones_offset & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
        (hdr.node_offsets_offset & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
        (hdr.nodes_data_offset & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
        hdr.tombstones_offset > hdr.total_bytes ||
        tomb_bytes > (size_t)(hdr.total_bytes - hdr.tombstones_offset) ||
        hdr.node_offsets_offset > hdr.total_bytes ||
        offs_bytes > (size_t)(hdr.total_bytes - hdr.node_offsets_offset) ||
        hdr.nodes_data_offset > hdr.total_bytes) {
        nanovec_hnsw_destroy(out_hnsw);
        return NANOVEC_ERR_CORRUPT;
    }

    memcpy(out_hnsw->vectors, src_vecs, vec_bytes);
    memcpy(out_hnsw->tombstones, base + (size_t)hdr.tombstones_offset, tomb_bytes);

    const uint64_t *off_tbl      = (const uint64_t *)(const void *)(base + (size_t)hdr.node_offsets_offset);
    uint32_t        live_counted = 0U;

    for (uint32_t i = 0U; i < hdr.node_count; ++i) {
        uint64_t node_off = nanovec_le64toh(off_tbl[i]);
        if (node_off < hdr.nodes_data_offset ||
            (node_off & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
            node_off > hdr.total_bytes ||
            sizeof(nanovec_hnsw_node_t) > (size_t)(hdr.total_bytes - node_off)) {
            nanovec_hnsw_destroy(out_hnsw);
            return NANOVEC_ERR_CORRUPT;
        }

        const nanovec_hnsw_node_t *src_nd = (const nanovec_hnsw_node_t *)(const void *)(base + (size_t)node_off);
        if (src_nd->level >= NANOVEC_HNSW_MAX_LEVELS) {
            nanovec_hnsw_destroy(out_hnsw);
            return NANOVEC_ERR_CORRUPT;
        }

        size_t src_bytes = nanovec_hnsw_node_bytes(out_hnsw->m, out_hnsw->m_max0, src_nd->level);
        if (src_bytes == 0U || src_bytes > (size_t)(hdr.total_bytes - node_off)) {
            nanovec_hnsw_destroy(out_hnsw);
            return NANOVEC_ERR_CORRUPT;
        }

        size_t               alloc_b = 0U;
        nanovec_hnsw_node_t *dst_nd  = nanovec_hnsw_node_alloc(
            out_hnsw, src_nd->vid, src_nd->level, &alloc_b
        );
        if (NANOVEC_UNLIKELY(dst_nd == NULL)) {
            nanovec_hnsw_destroy(out_hnsw);
            return NANOVEC_ERR_OOM;
        }
        dst_nd->flags = src_nd->flags;

        for (uint16_t l = 0U; l <= src_nd->level; ++l) {
            uint16_t max_d = nanovec_hnsw_max_degree(out_hnsw, l);
            uint16_t deg   = (uint16_t)src_nd->counts[l];
            if (deg > max_d || src_nd->offsets[l] != dst_nd->offsets[l]) {
                nanovec_hnsw_destroy(out_hnsw);
                return NANOVEC_ERR_CORRUPT;
            }
            const uint32_t *src_nbrs = src_nd->neighbors + src_nd->offsets[l];
            uint32_t       *dst_nbrs = dst_nd->neighbors + dst_nd->offsets[l];
            for (uint16_t j = 0U; j < deg; ++j) {
                if (src_nbrs[j] >= hdr.node_count || src_nbrs[j] == i) {
                    nanovec_hnsw_destroy(out_hnsw);
                    return NANOVEC_ERR_CORRUPT;
                }
                dst_nbrs[j] = src_nbrs[j];
            }
            dst_nd->counts[l] = (uint8_t)deg;
        }

        out_hnsw->nodes[i] = dst_nd;
        bool is_dead = ((out_hnsw->tombstones[i >> 3] >> (i & 7U)) & 1U) != 0U;
        if (!is_dead) {
            st = nanovec_hnsw_map_insert(out_hnsw, dst_nd->vid, i);
            if (st != NANOVEC_SUCCESS) {
                nanovec_hnsw_destroy(out_hnsw);
                return st;
            }
            live_counted++;
            out_hnsw->live_count++;
        }
        out_hnsw->node_count++;
    }

    if (live_counted != hdr.live_count) {
        nanovec_hnsw_destroy(out_hnsw);
        return NANOVEC_ERR_CORRUPT;
    }

    out_hnsw->entry_point = hdr.entry_point;
    out_hnsw->max_level   = hdr.max_level;
    for (uint16_t l = 0U; l < NANOVEC_HNSW_MAX_LEVELS; ++l) {
        out_hnsw->layer_counts[l] = hdr.layer_counts[l];
    }

    if (nanovec_hnsw_verify_topology(out_hnsw) != NANOVEC_SUCCESS) {
        nanovec_hnsw_destroy(out_hnsw);
        return NANOVEC_ERR_CORRUPT;
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_save_nvec(const nanovec_hnsw_t *hnsw, const char *path) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized || path == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_save_nvec args"
        );
    }

    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);

    uint32_t       ncnt       = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    uint32_t       lcnt       = __atomic_load_n(&hnsw->live_count, __ATOMIC_ACQUIRE);
    const uint8_t *vecs       = __atomic_load_n(&hnsw->vectors, __ATOMIC_ACQUIRE);
    size_t         vec_raw    = (size_t)ncnt * hnsw->vec_stride_bytes;
    size_t         vec_pad    = nanovec_align_up(vec_raw, NANOVEC_CACHE_LINE);
    size_t         graph_sz   = nanovec_hnsw_serialized_size(hnsw, false);
    if (graph_sz == 0U || vec_pad > SIZE_MAX - NANOVEC_HEADER_SIZE - graph_sz) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_ERR_OOM;
    }

    size_t   total_sz = NANOVEC_HEADER_SIZE + vec_pad + graph_sz;
    uint8_t *file_buf = (uint8_t *)nanovec_aligned_calloc(NANOVEC_CACHE_LINE, 1U, total_sz);
    if (NANOVEC_UNLIKELY(file_buf == NULL)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_ERR_OOM;
    }

    nanovec_quant_t qtype = (hnsw->metric == NANOVEC_METRIC_HAMMING)
        ? NANOVEC_QUANT_BQ
        : NANOVEC_QUANT_NONE;
    nanovec_file_header_t hdr;
    nanovec_header_init(&hdr, hnsw->dim, hnsw->metric, NANOVEC_INDEX_HNSW, qtype, (uint64_t)ncnt);
    hdr.vector_count   = nanovec_htole64((uint64_t)lcnt);
    hdr.vectors_offset = nanovec_htole64((uint64_t)NANOVEC_HEADER_SIZE);
    hdr.graph_offset   = nanovec_htole64((uint64_t)(NANOVEC_HEADER_SIZE + vec_pad));
    nanovec_header_seal(&hdr);

    memcpy(file_buf, &hdr, sizeof(hdr));
    if (vec_raw > 0U && vecs != NULL) {
        memcpy(file_buf + NANOVEC_HEADER_SIZE, vecs, vec_raw);
    }

    size_t           graph_written = 0U;
    nanovec_status_t st            = nanovec_hnsw_serialize(
        hnsw, false, file_buf + NANOVEC_HEADER_SIZE + vec_pad, graph_sz, &graph_written
    );
    nanovec_hnsw_read_exit(hnsw, rtok);

    if (st != NANOVEC_SUCCESS) {
        nanovec_aligned_free(file_buf);
        return st;
    }

    size_t         actual_file_sz = NANOVEC_HEADER_SIZE + vec_pad + graph_written;
    nanovec_file_t f;
    st = nanovec_file_open(
        path, NANOVEC_FILE_CREATE | NANOVEC_FILE_TRUNCATE, &f
    );
    if (st != NANOVEC_SUCCESS) {
        nanovec_aligned_free(file_buf);
        return st;
    }

    st = nanovec_file_write_exact(&f, file_buf, actual_file_sz);
    nanovec_aligned_free(file_buf);
    if (st == NANOVEC_SUCCESS) {
        st = nanovec_file_sync(&f);
    }
    nanovec_status_t cst = nanovec_file_close(&f);
    return (st != NANOVEC_SUCCESS) ? st : cst;
}

nanovec_status_t nanovec_hnsw_load_nvec(const char *path, nanovec_hnsw_t *out_hnsw) {
    if (NANOVEC_UNLIKELY(path == NULL || out_hnsw == NULL)) {
        return NANOVEC_ERR_INVALID_ARG;
    }

    nanovec_file_t   f;
    nanovec_status_t st = nanovec_file_open(path, NANOVEC_FILE_READONLY, &f);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    uint64_t fsize = 0U;
    st = nanovec_file_size(&f, &fsize);
    if (st != NANOVEC_SUCCESS || fsize < NANOVEC_HEADER_SIZE + NANOVEC_HNSW_SER_HDR_SIZE ||
        fsize > (uint64_t)SIZE_MAX) {
        (void)nanovec_file_close(&f);
        return (st != NANOVEC_SUCCESS) ? st : NANOVEC_ERR_CORRUPT;
    }

    uint8_t *buf = (uint8_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, (size_t)fsize);
    if (NANOVEC_UNLIKELY(buf == NULL)) {
        (void)nanovec_file_close(&f);
        return NANOVEC_ERR_OOM;
    }

    st = nanovec_file_read_exact(&f, buf, (size_t)fsize);
    (void)nanovec_file_close(&f);
    if (st != NANOVEC_SUCCESS) {
        nanovec_aligned_free(buf);
        return st;
    }

    nanovec_file_header_t hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    st = nanovec_header_verify(&hdr);
    if (st != NANOVEC_SUCCESS) {
        nanovec_aligned_free(buf);
        return st;
    }
    if (nanovec_le16toh(hdr.index_type) != NANOVEC_INDEX_HNSW) {
        nanovec_aligned_free(buf);
        return NANOVEC_ERR_CORRUPT;
    }

    uint64_t vec_off   = nanovec_le64toh(hdr.vectors_offset);
    uint64_t graph_off = nanovec_le64toh(hdr.graph_offset);
    if (vec_off < NANOVEC_HEADER_SIZE || graph_off < vec_off || graph_off >= fsize) {
        nanovec_aligned_free(buf);
        return NANOVEC_ERR_CORRUPT;
    }

    st = nanovec_hnsw_deserialize(
        buf + (size_t)graph_off,
        (size_t)(fsize - graph_off),
        buf + (size_t)vec_off,
        (size_t)(graph_off - vec_off),
        out_hnsw
    );
    nanovec_aligned_free(buf);
    return st;
}

/* ==========================================================================
 * Phase 66: Zero-Copy Deserialization via Pointer Overlay
 * ========================================================================== */

nanovec_status_t nanovec_hnsw_overlay(
    const void     *buf,
    size_t          buf_size,
    const void     *external_vectors,
    size_t          external_vectors_bytes,
    bool            verify_payload_crc,
    nanovec_hnsw_t *out_hnsw
) {
    if (NANOVEC_UNLIKELY(out_hnsw == NULL || buf == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_overlay args"
        );
    }
    if (NANOVEC_UNLIKELY((((uintptr_t)buf) & (NANOVEC_CACHE_LINE - 1U)) != 0U)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "hnsw_overlay buffer must be 64-byte aligned"
        );
    }

    nanovec_hnsw_ser_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    nanovec_status_t st = nanovec_hnsw_parse_ser_header(buf, buf_size, verify_payload_crc, &hdr);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    memset(out_hnsw, 0, sizeof(*out_hnsw));
    out_hnsw->dim              = hdr.dim;
    out_hnsw->metric           = (nanovec_metric_t)hdr.metric;
    out_hnsw->vec_stride_bytes = nanovec_hnsw_vec_stride(hdr.dim, (nanovec_metric_t)hdr.metric);
    out_hnsw->m                = hdr.m;
    out_hnsw->m_max0           = hdr.m_max0;
    out_hnsw->ef_construction  = (hdr.ef_construction > 0U)
        ? hdr.ef_construction
        : NANOVEC_HNSW_DEFAULT_EF_CONSTRUCT;
    out_hnsw->ef_search        = (hdr.ef_search > 0U)
        ? hdr.ef_search
        : NANOVEC_HNSW_DEFAULT_EF_SEARCH;
    out_hnsw->m_l              = 1.0 / log((double)hdr.m);
    out_hnsw->rng_state        = (hdr.rng_state != 0ULL) ? hdr.rng_state : NANOVEC_HNSW_DEFAULT_SEED;
    out_hnsw->entry_point      = hdr.entry_point;
    out_hnsw->max_level        = hdr.max_level;
    out_hnsw->node_count       = hdr.node_count;
    out_hnsw->live_count       = hdr.live_count;
    out_hnsw->capacity         = hdr.node_count;
    for (uint16_t l = 0U; l < NANOVEC_HNSW_MAX_LEVELS; ++l) {
        out_hnsw->layer_counts[l] = hdr.layer_counts[l];
    }
    out_hnsw->owns_mem         = false;
    out_hnsw->owns_mmap        = false;
    out_hnsw->lock_initialized = false;

    if (hdr.node_count == 0U) {
        if (hdr.entry_point != NANOVEC_HNSW_INVALID_NODE || hdr.max_level != -1 ||
            hdr.live_count != 0U) {
            memset(out_hnsw, 0, sizeof(*out_hnsw));
            return NANOVEC_ERR_CORRUPT;
        }
        out_hnsw->flat_graph_buf  = (void *)(uintptr_t)buf;
        out_hnsw->flat_graph_size = (size_t)hdr.total_bytes;
        out_hnsw->initialized     = true;
        return NANOVEC_SUCCESS;
    }

    if (hdr.entry_point >= hdr.node_count || hdr.max_level < 0 ||
        hdr.max_level >= (int32_t)NANOVEC_HNSW_MAX_LEVELS) {
        memset(out_hnsw, 0, sizeof(*out_hnsw));
        return NANOVEC_ERR_CORRUPT;
    }

    if ((size_t)hdr.node_count > SIZE_MAX / out_hnsw->vec_stride_bytes) {
        memset(out_hnsw, 0, sizeof(*out_hnsw));
        return NANOVEC_ERR_CORRUPT;
    }

    const uint8_t *base      = (const uint8_t *)buf;
    size_t         vec_bytes = (size_t)hdr.node_count * out_hnsw->vec_stride_bytes;

    if ((hdr.flags & NANOVEC_HNSW_SER_HAS_VECTORS) != 0U) {
        if (hdr.vectors_offset < NANOVEC_HNSW_SER_HDR_SIZE ||
            (hdr.vectors_offset & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
            hdr.vectors_offset > hdr.total_bytes ||
            vec_bytes > (size_t)(hdr.total_bytes - hdr.vectors_offset)) {
            memset(out_hnsw, 0, sizeof(*out_hnsw));
            return NANOVEC_ERR_CORRUPT;
        }
        out_hnsw->vectors = (uint8_t *)(uintptr_t)(base + (size_t)hdr.vectors_offset);
    } else {
        size_t vec_align = (out_hnsw->metric == NANOVEC_METRIC_HAMMING)
            ? sizeof(uint64_t)
            : sizeof(float);
        if (external_vectors == NULL || external_vectors_bytes < vec_bytes ||
            (((uintptr_t)external_vectors) & (vec_align - 1U)) != 0U) {
            memset(out_hnsw, 0, sizeof(*out_hnsw));
            return (nanovec_status_t)nanovec_set_error(
                NANOVEC_ERR_INVALID_ARG,
                "hnsw_overlay missing or misaligned external vectors"
            );
        }
        out_hnsw->vectors = (uint8_t *)(uintptr_t)external_vectors;
    }

    uint64_t tomb_bytes64 = ((uint64_t)hdr.node_count + 7ULL) / 8ULL;
    uint64_t offs_bytes64 = (uint64_t)hdr.node_count * (uint64_t)sizeof(uint64_t);
    if (hdr.tombstones_offset < NANOVEC_HNSW_SER_HDR_SIZE ||
        hdr.node_offsets_offset < NANOVEC_HNSW_SER_HDR_SIZE ||
        hdr.nodes_data_offset < NANOVEC_HNSW_SER_HDR_SIZE ||
        (hdr.tombstones_offset & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
        (hdr.node_offsets_offset & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
        (hdr.nodes_data_offset & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
        hdr.tombstones_offset > hdr.total_bytes ||
        tomb_bytes64 > (hdr.total_bytes - hdr.tombstones_offset) ||
        hdr.node_offsets_offset > hdr.total_bytes ||
        offs_bytes64 > (hdr.total_bytes - hdr.node_offsets_offset) ||
        hdr.nodes_data_offset > hdr.total_bytes) {
        memset(out_hnsw, 0, sizeof(*out_hnsw));
        return NANOVEC_ERR_CORRUPT;
    }

    out_hnsw->tombstones        = (uint8_t *)(uintptr_t)(base + (size_t)hdr.tombstones_offset);
    out_hnsw->flat_graph_buf    = (void *)(uintptr_t)base;
    out_hnsw->flat_graph_size   = (size_t)hdr.total_bytes;
    out_hnsw->flat_node_offsets = (const uint64_t *)(const void *)(
        base + (size_t)hdr.node_offsets_offset
    );
    out_hnsw->total_node_bytes  = (size_t)(hdr.total_bytes - hdr.nodes_data_offset);

    /* O(1) entry-point verification to catch truncated/invalid offset tables immediately. */
    const nanovec_hnsw_node_t *ep = nanovec_hnsw_get_node(out_hnsw, hdr.entry_point);
    if (NANOVEC_UNLIKELY(
            ep == NULL || (int32_t)ep->level != hdr.max_level || (ep->seq_lock & 1U) != 0U
        )) {
        memset(out_hnsw, 0, sizeof(*out_hnsw));
        return NANOVEC_ERR_CORRUPT;
    }

    out_hnsw->initialized = true;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_attach_mmap(
    const nanovec_mmap_t *map,
    bool                  verify_payload_crc,
    nanovec_hnsw_t       *out_hnsw
) {
    if (NANOVEC_UNLIKELY(map == NULL || map->base == NULL || out_hnsw == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_attach_mmap args"
        );
    }
    if (NANOVEC_UNLIKELY(map->mapped_len < NANOVEC_HEADER_SIZE + NANOVEC_HNSW_SER_HDR_SIZE)) {
        return NANOVEC_ERR_CORRUPT;
    }

    nanovec_file_header_t fhdr;
    memcpy(&fhdr, map->base, sizeof(fhdr));
    nanovec_status_t st = nanovec_header_verify(&fhdr);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }
    if (nanovec_le16toh(fhdr.index_type) != NANOVEC_INDEX_HNSW) {
        return NANOVEC_ERR_CORRUPT;
    }

    uint64_t vec_off   = nanovec_le64toh(fhdr.vectors_offset);
    uint64_t graph_off = nanovec_le64toh(fhdr.graph_offset);
    if (vec_off < NANOVEC_HEADER_SIZE || graph_off < vec_off ||
        graph_off >= (uint64_t)map->mapped_len ||
        (vec_off & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
        (graph_off & (NANOVEC_CACHE_LINE - 1U)) != 0ULL) {
        return NANOVEC_ERR_CORRUPT;
    }

    st = nanovec_hnsw_overlay(
        map->base + (size_t)graph_off,
        map->mapped_len - (size_t)graph_off,
        map->base + (size_t)vec_off,
        (size_t)(graph_off - vec_off),
        verify_payload_crc,
        out_hnsw
    );
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    if (out_hnsw->dim != nanovec_le16toh(fhdr.dim) ||
        (uint16_t)out_hnsw->metric != nanovec_le16toh(fhdr.metric)) {
        nanovec_hnsw_destroy(out_hnsw);
        return NANOVEC_ERR_CORRUPT;
    }

    (void)nanovec_madvise_rand(map, graph_off, map->mapped_len - (size_t)graph_off);
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_hnsw_open_mmap(
    const char     *path,
    bool            verify_payload_crc,
    nanovec_hnsw_t *out_hnsw
) {
    if (NANOVEC_UNLIKELY(path == NULL || out_hnsw == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_open_mmap args"
        );
    }

    nanovec_mmap_t map;
    nanovec_status_t st = nanovec_mmap_open_nvec(path, NULL, 0U, true, false, &map);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    st = nanovec_hnsw_attach_mmap(&map, verify_payload_crc, out_hnsw);
    if (st != NANOVEC_SUCCESS) {
        (void)nanovec_mmap_close(&map);
        return st;
    }

    out_hnsw->mmap_handle = map;
    out_hnsw->owns_mmap   = true;
    return NANOVEC_SUCCESS;
}
