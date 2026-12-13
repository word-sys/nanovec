/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/hnsw.h"
#include "core/alloc.h"
#include "core/error.h"
#include "index/heap.h"
#include "math/distance.h"
#include "math/prefetch.h"

#include <float.h>
#include <math.h>
#include <string.h>

float nanovec_hnsw_node_dist(
    const nanovec_hnsw_t *hnsw,
    const void           *query,
    uint32_t              node_id
) {
    const void *vec = nanovec_hnsw_get_vector(hnsw, node_id);
    if (NANOVEC_UNLIKELY(vec == NULL || query == NULL)) {
        return FLT_MAX;
    }
    return nanovec_compute_distance(hnsw->metric, query, vec, (uint32_t)hnsw->dim);
}

float nanovec_hnsw_pair_dist(
    const nanovec_hnsw_t *hnsw,
    uint32_t              a_id,
    uint32_t              b_id
) {
    const void *va = nanovec_hnsw_get_vector(hnsw, a_id);
    const void *vb = nanovec_hnsw_get_vector(hnsw, b_id);
    if (NANOVEC_UNLIKELY(va == NULL || vb == NULL)) {
        return FLT_MAX;
    }
    return nanovec_compute_distance(hnsw->metric, va, vb, (uint32_t)hnsw->dim);
}

uint32_t nanovec_hnsw_greedy_layer(
    const nanovec_hnsw_t *hnsw,
    const void           *query,
    uint32_t              entry_id,
    uint16_t              level,
    float                *io_best_dist,
    uint32_t             *out_hops
) {
    if (out_hops != NULL) {
        *out_hops = 0U;
    }
    if (NANOVEC_UNLIKELY(hnsw == NULL || !hnsw->initialized || query == NULL)) {
        return NANOVEC_HNSW_INVALID_NODE;
    }

    nanovec_math_init();

    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);

    uint32_t                   ncnt  = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    nanovec_hnsw_node_t *const *nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(nodes == NULL || entry_id >= ncnt)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_HNSW_INVALID_NODE;
    }
    const nanovec_hnsw_node_t *ep_node = __atomic_load_n(&nodes[entry_id], __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(ep_node == NULL || level > ep_node->level)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_HNSW_INVALID_NODE;
    }

    uint32_t curr      = entry_id;
    float    best_dist = (io_best_dist != NULL && isfinite(*io_best_dist))
        ? *io_best_dist
        : nanovec_hnsw_node_dist(hnsw, query, curr);
    uint32_t hops      = 0U;
    uint32_t nbr_buf[256];

    for (;;) {
        ncnt  = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
        nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
        if (NANOVEC_UNLIKELY(nodes == NULL || curr >= ncnt)) {
            break;
        }
        const nanovec_hnsw_node_t *node = __atomic_load_n(&nodes[curr], __ATOMIC_ACQUIRE);
        if (NANOVEC_UNLIKELY(node == NULL || level > node->level)) {
            break;
        }

        uint16_t       deg  = nanovec_hnsw_read_neighbors_seq(node, level, nbr_buf, 256U);
        uint32_t       next = curr;
        const uint8_t *vecs = __atomic_load_n(&hnsw->vectors, __ATOMIC_ACQUIRE);

        for (uint16_t i = 0U; i < deg; ++i) {
            if ((uint16_t)(i + 2U) < deg && vecs != NULL) {
                uint32_t pf_id = nbr_buf[i + 2U];
                if (pf_id < ncnt) {
                    nanovec_prefetch_l1(vecs + (size_t)pf_id * hnsw->vec_stride_bytes);
                }
            }

            uint32_t nbr_id = nbr_buf[i];
            if (NANOVEC_UNLIKELY(nbr_id >= ncnt)) {
                continue;
            }

            float d = nanovec_hnsw_node_dist(hnsw, query, nbr_id);
            /* Strict '<' guarantees cycle-free convergence to a local minimum. */
            if (d < best_dist) {
                best_dist = d;
                next      = nbr_id;
            }
        }

        if (next == curr) {
            break;
        }
        curr = next;
        hops++;
        if (NANOVEC_UNLIKELY(hops >= ncnt)) {
            break;
        }
    }

    nanovec_hnsw_read_exit(hnsw, rtok);

    if (io_best_dist != NULL) {
        *io_best_dist = best_dist;
    }
    if (out_hops != NULL) {
        *out_hops = hops;
    }
    return curr;
}

nanovec_status_t nanovec_hnsw_greedy_descend(
    const nanovec_hnsw_t *hnsw,
    const void           *query,
    uint16_t              target_level,
    uint32_t             *out_entry_id,
    float                *out_entry_dist,
    uint32_t             *out_total_hops
) {
    if (out_entry_id != NULL) {
        *out_entry_id = NANOVEC_HNSW_INVALID_NODE;
    }
    if (out_entry_dist != NULL) {
        *out_entry_dist = FLT_MAX;
    }
    if (out_total_hops != NULL) {
        *out_total_hops = 0U;
    }

    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || query == NULL || out_entry_id == NULL ||
            target_level >= NANOVEC_HNSW_MAX_LEVELS
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_greedy_descend args"
        );
    }

    nanovec_math_init();

    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);

    uint32_t ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    uint32_t curr = __atomic_load_n(&hnsw->entry_point, __ATOMIC_ACQUIRE);
    if (ncnt == 0U || curr == NANOVEC_HNSW_INVALID_NODE || curr >= ncnt) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_ERR_NOT_FOUND;
    }

    nanovec_hnsw_node_t *const *nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
    const nanovec_hnsw_node_t  *ep_node =
        (nodes != NULL) ? __atomic_load_n(&nodes[curr], __ATOMIC_ACQUIRE) : NULL;
    if (NANOVEC_UNLIKELY(ep_node == NULL)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_ERR_CORRUPT;
    }

    /* Derive starting level from ep_node->level (immutable) so curr & level never tear. */
    int32_t  start_level = (int32_t)ep_node->level;
    float    curr_dist   = nanovec_hnsw_node_dist(hnsw, query, curr);
    uint32_t tot_hops    = 0U;

    for (int32_t l = start_level; l >= (int32_t)target_level; --l) {
        uint32_t layer_hops = 0U;
        uint32_t next = nanovec_hnsw_greedy_layer(
            hnsw, query, curr, (uint16_t)l, &curr_dist, &layer_hops
        );
        if (NANOVEC_UNLIKELY(next == NANOVEC_HNSW_INVALID_NODE)) {
            nanovec_hnsw_read_exit(hnsw, rtok);
            return NANOVEC_ERR_CORRUPT;
        }
        curr      = next;
        tot_hops += layer_hops;
    }

    nanovec_hnsw_read_exit(hnsw, rtok);

    *out_entry_id = curr;
    if (out_entry_dist != NULL) {
        *out_entry_dist = curr_dist;
    }
    if (out_total_hops != NULL) {
        *out_total_hops = tot_hops;
    }
    return NANOVEC_SUCCESS;
}

/* ==========================================================================
 * Phase 60: Multi-Candidate Beam Search on Layer 0 (Visited Set + Min-Max/Max Heaps)
 * ========================================================================== */

#define NANOVEC_HNSW_STACK_EF           64U
#define NANOVEC_HNSW_STACK_BITSET_BYTES 512U   /* Covers up to 4096 nodes on stack */
#define NANOVEC_HNSW_BITSET_MAX_NODES   262144U /* 32 KiB bitset threshold; hash table above */

typedef struct nanovec_hnsw_visited {
    bool      use_hash;
    bool      owns_mem;
    uint32_t  node_cap;
    uint8_t  *bits;
    uint32_t *table;
    size_t    table_cap;
    size_t    table_count;
} nanovec_hnsw_visited_t;

static inline uint32_t nanovec_hnsw_hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352DU;
    x ^= x >> 15;
    x *= 0x846CA68BU;
    x ^= x >> 16;
    return x;
}

static nanovec_status_t nanovec_hnsw_visited_init(
    nanovec_hnsw_visited_t *v,
    uint32_t                node_count,
    uint32_t                ef,
    uint8_t                *stack_bits
) {
    memset(v, 0, sizeof(*v));
    v->node_cap = node_count;

    if (node_count <= NANOVEC_HNSW_BITSET_MAX_NODES) {
        size_t need_bytes = ((size_t)node_count + 7U) / 8U;
        if (need_bytes == 0U) {
            need_bytes = 1U;
        }
        v->use_hash = false;
        if (need_bytes <= NANOVEC_HNSW_STACK_BITSET_BYTES && stack_bits != NULL) {
            memset(stack_bits, 0, need_bytes);
            v->bits     = stack_bits;
            v->owns_mem = false;
            return NANOVEC_SUCCESS;
        }
        size_t alloc_b = nanovec_align_up(need_bytes, NANOVEC_CACHE_LINE);
        v->bits = (uint8_t *)nanovec_aligned_calloc(NANOVEC_CACHE_LINE, 1U, alloc_b);
        if (NANOVEC_UNLIKELY(v->bits == NULL)) {
            return NANOVEC_ERR_OOM;
        }
        v->owns_mem = true;
        return NANOVEC_SUCCESS;
    }

    /* Linear-probe hash table for large graphs (> 262K nodes) with small ef. */
    size_t cap = 256U;
    size_t target = (size_t)ef * 16U;
    while (cap < target && cap <= SIZE_MAX / 2U) {
        cap *= 2U;
    }
    v->table = (uint32_t *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE, nanovec_align_up(cap * sizeof(uint32_t), NANOVEC_CACHE_LINE)
    );
    if (NANOVEC_UNLIKELY(v->table == NULL)) {
        return NANOVEC_ERR_OOM;
    }
    for (size_t i = 0U; i < cap; ++i) {
        v->table[i] = NANOVEC_HNSW_INVALID_NODE;
    }
    v->use_hash  = true;
    v->owns_mem  = true;
    v->table_cap = cap;
    return NANOVEC_SUCCESS;
}

static void nanovec_hnsw_visited_destroy(nanovec_hnsw_visited_t *v) {
    if (v == NULL) {
        return;
    }
    if (v->owns_mem) {
        nanovec_aligned_free(v->bits);
        nanovec_aligned_free(v->table);
    }
    memset(v, 0, sizeof(*v));
}

static bool nanovec_hnsw_visited_grow_hash(nanovec_hnsw_visited_t *v) {
    if (v->table_cap > SIZE_MAX / 2U) {
        return false;
    }
    size_t    new_cap = v->table_cap * 2U;
    uint32_t *next    = (uint32_t *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE, nanovec_align_up(new_cap * sizeof(uint32_t), NANOVEC_CACHE_LINE)
    );
    if (NANOVEC_UNLIKELY(next == NULL)) {
        return false;
    }
    for (size_t i = 0U; i < new_cap; ++i) {
        next[i] = NANOVEC_HNSW_INVALID_NODE;
    }
    size_t mask = new_cap - 1U;
    for (size_t i = 0U; i < v->table_cap; ++i) {
        uint32_t id = v->table[i];
        if (id == NANOVEC_HNSW_INVALID_NODE) {
            continue;
        }
        size_t pos = (size_t)nanovec_hnsw_hash_u32(id) & mask;
        while (next[pos] != NANOVEC_HNSW_INVALID_NODE) {
            pos = (pos + 1U) & mask;
        }
        next[pos] = id;
    }
    nanovec_aligned_free(v->table);
    v->table     = next;
    v->table_cap = new_cap;
    return true;
}

/* Returns true if node_id was newly marked visited, false if already visited. */
static inline bool nanovec_hnsw_visited_mark(nanovec_hnsw_visited_t *v, uint32_t node_id) {
    if (!v->use_hash) {
        uint8_t mask = (uint8_t)(1U << (node_id & 7U));
        uint8_t byte = v->bits[node_id >> 3];
        if ((byte & mask) != 0U) {
            return false;
        }
        v->bits[node_id >> 3] = (uint8_t)(byte | mask);
        return true;
    }

    if ((v->table_count + 1U) * 10U >= v->table_cap * 6U) {
        if (!nanovec_hnsw_visited_grow_hash(v)) {
            return false;
        }
    }
    size_t mask = v->table_cap - 1U;
    size_t pos  = (size_t)nanovec_hnsw_hash_u32(node_id) & mask;
    for (;;) {
        uint32_t cur = v->table[pos];
        if (cur == node_id) {
            return false;
        }
        if (cur == NANOVEC_HNSW_INVALID_NODE) {
            v->table[pos] = node_id;
            v->table_count++;
            return true;
        }
        pos = (pos + 1U) & mask;
    }
}

nanovec_status_t nanovec_hnsw_search_layer(
    const nanovec_hnsw_t     *hnsw,
    const void               *query,
    uint32_t                  entry_id,
    float                     entry_dist,
    uint16_t                  level,
    uint32_t                  ef,
    bool                      filter_tombstones,
    nanovec_hnsw_candidate_t *out_candidates,
    size_t                    max_candidates,
    size_t                   *out_count,
    uint32_t                 *out_hops,
    uint32_t                 *out_dist_evals
) {
    if (out_count != NULL) *out_count = 0U;
    if (out_hops != NULL) *out_hops = 0U;
    if (out_dist_evals != NULL) *out_dist_evals = 0U;

    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || query == NULL || out_count == NULL ||
            ef == 0U || (max_candidates > 0U && out_candidates == NULL)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_search_layer args"
        );
    }

    nanovec_math_init();

    uint64_t rtok       = nanovec_hnsw_read_enter(hnsw);
    uint32_t snapshot_n = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    nanovec_hnsw_node_t *const *nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
    const nanovec_hnsw_node_t  *ep_node =
        (nodes != NULL && entry_id < snapshot_n)
            ? __atomic_load_n(&nodes[entry_id], __ATOMIC_ACQUIRE)
            : NULL;

    if (NANOVEC_UNLIKELY(ep_node == NULL || level > ep_node->level)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_search_layer entry_id or level"
        );
    }

    uint8_t                stack_bits[NANOVEC_HNSW_STACK_BITSET_BYTES];
    nanovec_hnsw_visited_t visited;
    nanovec_status_t       st = nanovec_hnsw_visited_init(
        &visited, snapshot_n, ef, stack_bits
    );
    if (st != NANOVEC_SUCCESS) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return st;
    }

    size_t cand_cap = ((size_t)ef > 16U) ? (size_t)ef : 16U;
    NANOVEC_ALIGNAS(NANOVEC_CACHE_LINE) nanovec_heap_item_t stack_c[NANOVEC_HNSW_STACK_EF];
    NANOVEC_ALIGNAS(NANOVEC_CACHE_LINE) nanovec_heap_item_t stack_w[NANOVEC_HNSW_STACK_EF];

    nanovec_heap_t cand_heap; /* MIN_MAX: pop_min gets closest candidate; bounded at cand_cap */
    nanovec_heap_t res_heap;  /* MAX: top-ef best results; root is farthest threshold */

    if (cand_cap <= NANOVEC_HNSW_STACK_EF) {
        st = nanovec_heap_init_buffer(&cand_heap, stack_c, cand_cap, NANOVEC_HEAP_MIN_MAX);
    } else {
        st = nanovec_heap_init(&cand_heap, cand_cap, NANOVEC_HEAP_MIN_MAX);
    }
    if (st != NANOVEC_SUCCESS) {
        nanovec_hnsw_visited_destroy(&visited);
        nanovec_hnsw_read_exit(hnsw, rtok);
        return st;
    }

    if ((size_t)ef <= NANOVEC_HNSW_STACK_EF) {
        st = nanovec_heap_init_buffer(&res_heap, stack_w, (size_t)ef, NANOVEC_HEAP_MAX);
    } else {
        st = nanovec_heap_init(&res_heap, (size_t)ef, NANOVEC_HEAP_MAX);
    }
    if (st != NANOVEC_SUCCESS) {
        nanovec_heap_destroy(&cand_heap);
        nanovec_hnsw_visited_destroy(&visited);
        nanovec_hnsw_read_exit(hnsw, rtok);
        return st;
    }

    uint32_t dist_evals = 0U;
    uint32_t hops       = 0U;

    float ep_dist = entry_dist;
    if (!isfinite(ep_dist)) {
        ep_dist = nanovec_hnsw_node_dist(hnsw, query, entry_id);
        dist_evals++;
    }

    (void)nanovec_hnsw_visited_mark(&visited, entry_id);
    (void)nanovec_heap_push(&cand_heap, (nanovec_vid_t)entry_id, ep_dist);
    if (!filter_tombstones || !nanovec_hnsw_is_tombstone(hnsw, entry_id)) {
        (void)nanovec_heap_push(&res_heap, (nanovec_vid_t)entry_id, ep_dist);
    }

    uint32_t nbr_buf[256];
    while (!nanovec_heap_empty(&cand_heap)) {
        nanovec_heap_item_t curr;
        if (!nanovec_heap_pop_min(&cand_heap, &curr)) {
            break;
        }

        /* Stopping condition: closest unexplored candidate is strictly worse than worst in W. */
        if (nanovec_heap_full(&res_heap) && curr.dist > nanovec_heap_threshold(&res_heap)) {
            break;
        }

        uint32_t curr_id = (uint32_t)curr.vid;
        nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
        const nanovec_hnsw_node_t *node =
            (nodes != NULL && curr_id < snapshot_n)
                ? __atomic_load_n(&nodes[curr_id], __ATOMIC_ACQUIRE)
                : NULL;
        if (NANOVEC_UNLIKELY(node == NULL || level > node->level)) {
            continue;
        }
        hops++;

        uint16_t       deg  = nanovec_hnsw_read_neighbors_seq(node, level, nbr_buf, 256U);
        const uint8_t *vecs = __atomic_load_n(&hnsw->vectors, __ATOMIC_ACQUIRE);

        for (uint16_t i = 0U; i < deg; ++i) {
            if ((uint16_t)(i + 2U) < deg && vecs != NULL) {
                uint32_t pf_id = nbr_buf[i + 2U];
                if (pf_id < snapshot_n) {
                    nanovec_prefetch_l1(vecs + (size_t)pf_id * hnsw->vec_stride_bytes);
                }
            }

            uint32_t nbr_id = nbr_buf[i];
            if (NANOVEC_UNLIKELY(nbr_id >= snapshot_n)) {
                continue;
            }
            if (!nanovec_hnsw_visited_mark(&visited, nbr_id)) {
                continue;
            }

            float d = nanovec_hnsw_node_dist(hnsw, query, nbr_id);
            dist_evals++;

            if (!nanovec_heap_full(&res_heap) || d <= nanovec_heap_threshold(&res_heap)) {
                (void)nanovec_heap_push(&cand_heap, (nanovec_vid_t)nbr_id, d);
                if (!filter_tombstones || !nanovec_hnsw_is_tombstone(hnsw, nbr_id)) {
                    (void)nanovec_heap_push(&res_heap, (nanovec_vid_t)nbr_id, d);
                }
            }
        }
    }

    nanovec_heap_sort_asc(&res_heap);
    size_t n = nanovec_heap_size(&res_heap);
    if (n > max_candidates) {
        n = max_candidates;
    }
    for (size_t i = 0U; i < n; ++i) {
        out_candidates[i].node_id  = (uint32_t)res_heap.elems[i].vid;
        out_candidates[i].distance = res_heap.elems[i].dist;
    }
    *out_count = n;

    if (out_hops != NULL) *out_hops = hops;
    if (out_dist_evals != NULL) *out_dist_evals = dist_evals;

    nanovec_heap_destroy(&res_heap);
    nanovec_heap_destroy(&cand_heap);
    nanovec_hnsw_visited_destroy(&visited);
    nanovec_hnsw_read_exit(hnsw, rtok);
    return NANOVEC_SUCCESS;
}

static void nanovec_hnsw_sort_results_canonical(nanovec_result_t *res, size_t n) {
    /* Insertion sort on small top-K to enforce canonical (distance asc, external vid asc). */
    for (size_t i = 1U; i < n; ++i) {
        nanovec_result_t key = res[i];
        size_t           j   = i;
        while (j > 0U &&
               (res[j - 1U].distance > key.distance ||
                (res[j - 1U].distance == key.distance && res[j - 1U].id > key.id))) {
            res[j] = res[j - 1U];
            j--;
        }
        res[j] = key;
    }
}

nanovec_status_t nanovec_hnsw_search(
    const nanovec_hnsw_t        *hnsw,
    const void                  *query,
    uint32_t                     top_k,
    uint32_t                     ef_search,
    nanovec_result_t            *out_results,
    size_t                      *out_count,
    nanovec_hnsw_search_stats_t *out_stats
) {
    if (out_count != NULL) {
        *out_count = 0U;
    }
    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
    }

    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || query == NULL || out_count == NULL ||
            (top_k > 0U && out_results == NULL)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_search args"
        );
    }

    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);

    uint32_t ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    uint32_t lcnt = __atomic_load_n(&hnsw->live_count, __ATOMIC_ACQUIRE);
    uint32_t ep0  = __atomic_load_n(&hnsw->entry_point, __ATOMIC_ACQUIRE);

    if (top_k == 0U || ncnt == 0U || lcnt == 0U || ep0 == NANOVEC_HNSW_INVALID_NODE) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_SUCCESS;
    }

    uint32_t eff_ef = (ef_search > 0U) ? ef_search : hnsw->ef_search;
    if (eff_ef < top_k) {
        eff_ef = top_k;
    }

    /* Phase 59: Greedy single-path routing from max_level down to Layer 1. */
    uint32_t ep         = NANOVEC_HNSW_INVALID_NODE;
    float    ep_dist    = FLT_MAX;
    uint32_t upper_hops = 0U;
    nanovec_status_t st = nanovec_hnsw_greedy_descend(
        hnsw, query, 1U, &ep, &ep_dist, &upper_hops
    );
    if (st != NANOVEC_SUCCESS) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return st;
    }

    /* Phase 60: Multi-candidate beam search on Layer 0 with tombstone filtering. */
    lcnt = __atomic_load_n(&hnsw->live_count, __ATOMIC_ACQUIRE);
    size_t max_out = ((size_t)top_k < (size_t)lcnt) ? (size_t)top_k : (size_t)lcnt;

    nanovec_hnsw_candidate_t  stack_cands[NANOVEC_HNSW_STACK_EF];
    nanovec_hnsw_candidate_t *cands      = stack_cands;
    bool                      heap_cands = false;
    if (eff_ef > NANOVEC_HNSW_STACK_EF) {
        cands = (nanovec_hnsw_candidate_t *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE,
            nanovec_align_up((size_t)eff_ef * sizeof(nanovec_hnsw_candidate_t), NANOVEC_CACHE_LINE)
        );
        if (NANOVEC_UNLIKELY(cands == NULL)) {
            nanovec_hnsw_read_exit(hnsw, rtok);
            return NANOVEC_ERR_OOM;
        }
        heap_cands = true;
    }

    size_t   cand_n     = 0U;
    uint32_t l0_hops    = 0U;
    uint32_t dist_evals = 0U;

    st = nanovec_hnsw_search_layer(
        hnsw, query, ep, ep_dist, 0U, eff_ef, true,
        cands, (size_t)eff_ef, &cand_n, &l0_hops, &dist_evals
    );

    if (st == NANOVEC_SUCCESS) {
        ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
        nanovec_hnsw_node_t *const *nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
        size_t out_n = (cand_n < max_out) ? cand_n : max_out;
        size_t written = 0U;
        for (size_t i = 0U; i < out_n; ++i) {
            uint32_t nid = cands[i].node_id;
            if (NANOVEC_UNLIKELY(nodes == NULL || nid >= ncnt)) {
                continue;
            }
            const nanovec_hnsw_node_t *nd = __atomic_load_n(&nodes[nid], __ATOMIC_ACQUIRE);
            if (NANOVEC_UNLIKELY(nd == NULL)) {
                continue;
            }
            out_results[written].id       = nd->vid;
            out_results[written].distance = cands[i].distance;
            out_results[written]._pad     = 0U;
            written++;
        }
        nanovec_hnsw_sort_results_canonical(out_results, written);
        *out_count = written;

        if (out_stats != NULL) {
            out_stats->upper_hops  = upper_hops;
            out_stats->layer0_hops = l0_hops;
            out_stats->dist_evals  = dist_evals;
        }
    }

    if (heap_cands) {
        nanovec_aligned_free(cands);
    }
    nanovec_hnsw_read_exit(hnsw, rtok);
    return st;
}
