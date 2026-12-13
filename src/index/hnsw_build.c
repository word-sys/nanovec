/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/hnsw.h"
#include "core/alloc.h"
#include "core/cpu.h"
#include "core/error.h"
#include "math/distance.h"

#include <float.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define NANOVEC_HNSW_HEURISTIC_STACK_CAP 256U

static int nanovec_hnsw_cmp_cand_asc(const void *pa, const void *pb) {
    const nanovec_hnsw_candidate_t *a = (const nanovec_hnsw_candidate_t *)pa;
    const nanovec_hnsw_candidate_t *b = (const nanovec_hnsw_candidate_t *)pb;
    if (a->distance < b->distance) return -1;
    if (a->distance > b->distance) return 1;
    if (a->node_id < b->node_id) return -1;
    if (a->node_id > b->node_id) return 1;
    return 0;
}

/*
 * Phase 61: HNSW Algorithm 4 (SELECT-NEIGHBORS-HEURISTIC).
 * Rejects any candidate e that is strictly closer to an already-selected neighbor r
 * than to base_id (dist(e, r) < dist(e, base)), preserving directional diversity
 * across clusters. When keep_pruned is true, any remaining slots up to max_neighbors
 * are backfilled with the closest discarded candidates.
 */
nanovec_status_t nanovec_hnsw_select_neighbors_heuristic(
    const nanovec_hnsw_t           *hnsw,
    uint32_t                        base_id,
    const nanovec_hnsw_candidate_t *candidates,
    size_t                          cand_count,
    uint16_t                        max_neighbors,
    bool                            keep_pruned,
    uint32_t                       *out_selected,
    uint16_t                       *out_count
) {
    if (out_count != NULL) {
        *out_count = 0U;
    }
    uint32_t ncnt = (hnsw != NULL) ? __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE) : 0U;
    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || base_id >= ncnt ||
            out_count == NULL || (max_neighbors > 0U && cand_count > 0U &&
                                  (candidates == NULL || out_selected == NULL))
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_select_neighbors_heuristic args"
        );
    }

    if (cand_count == 0U || max_neighbors == 0U) {
        return NANOVEC_SUCCESS;
    }

    nanovec_math_init();

    nanovec_hnsw_candidate_t  stack_work[NANOVEC_HNSW_HEURISTIC_STACK_CAP];
    uint32_t                  stack_disc[NANOVEC_HNSW_HEURISTIC_STACK_CAP];
    nanovec_hnsw_candidate_t *work       = stack_work;
    uint32_t                 *discarded  = stack_disc;
    bool                      heap_alloc = false;

    if (cand_count > NANOVEC_HNSW_HEURISTIC_STACK_CAP) {
        work = (nanovec_hnsw_candidate_t *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE,
            nanovec_align_up(cand_count * sizeof(nanovec_hnsw_candidate_t), NANOVEC_CACHE_LINE)
        );
        if (keep_pruned) {
            discarded = (uint32_t *)nanovec_aligned_alloc(
                NANOVEC_CACHE_LINE,
                nanovec_align_up(cand_count * sizeof(uint32_t), NANOVEC_CACHE_LINE)
            );
        } else {
            discarded = NULL;
        }
        if (NANOVEC_UNLIKELY(work == NULL || (keep_pruned && discarded == NULL))) {
            nanovec_aligned_free(work);
            nanovec_aligned_free(discarded);
            return NANOVEC_ERR_OOM;
        }
        heap_alloc = true;
    }

    /* Filter self-loops and out-of-range IDs, then sort ascending by (distance, node_id). */
    size_t work_n = 0U;
    for (size_t i = 0U; i < cand_count; ++i) {
        uint32_t nid = candidates[i].node_id;
        if (nid == base_id || nid >= ncnt) {
            continue;
        }
        work[work_n++] = candidates[i];
    }

    if (work_n > 1U) {
        qsort(work, work_n, sizeof(work[0]), nanovec_hnsw_cmp_cand_asc);
    }

    /* Deduplicate sorted candidates by node_id (keeping smallest distance). */
    size_t uniq_n = 0U;
    for (size_t i = 0U; i < work_n; ++i) {
        bool dup = false;
        for (size_t j = 0U; j < uniq_n; ++j) {
            if (work[j].node_id == work[i].node_id) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            work[uniq_n++] = work[i];
        }
    }

    uint16_t selected_n  = 0U;
    size_t   discarded_n = 0U;

    for (size_t i = 0U; i < uniq_n && selected_n < max_neighbors; ++i) {
        uint32_t cand_id   = work[i].node_id;
        float    cand_dist = work[i].distance;
        bool     occluded  = false;

        for (uint16_t j = 0U; j < selected_n; ++j) {
            float d_cr = nanovec_hnsw_pair_dist(hnsw, cand_id, out_selected[j]);
            if (d_cr < cand_dist) {
                occluded = true;
                break;
            }
        }

        if (!occluded) {
            out_selected[selected_n++] = cand_id;
        } else if (keep_pruned) {
            discarded[discarded_n++] = cand_id;
        }
    }

    if (keep_pruned) {
        for (size_t i = 0U; i < discarded_n && selected_n < max_neighbors; ++i) {
            out_selected[selected_n++] = discarded[i];
        }
    }

    *out_count = selected_n;

    if (heap_alloc) {
        nanovec_aligned_free(work);
        nanovec_aligned_free(discarded);
    }
    return NANOVEC_SUCCESS;
}

/* ==========================================================================
 * Phase 62: Concurrent-Safe Bidirectional Edge Insertion & Multi-Thread Build
 * ========================================================================== */

static void nanovec_hnsw_set_neighbors_locked(
    nanovec_hnsw_node_t *node,
    uint16_t             level,
    const uint32_t      *selected,
    uint16_t             sel_count
) {
    uint32_t *dst = node->neighbors + node->offsets[level];
    nanovec_hnsw_node_lock(node);
    for (uint16_t i = 0U; i < sel_count; ++i) {
        __atomic_store_n(&dst[i], selected[i], __ATOMIC_RELAXED);
    }
    __atomic_store_n(&node->counts[level], (uint8_t)sel_count, __ATOMIC_RELAXED);
    nanovec_hnsw_node_unlock(node);
}

/*
 * Phase 63: Concurrent-safe directed edge insertion with dynamic heuristic pruning.
 * If src_id's neighbor list on `level` is already at M_max, re-runs HNSW heuristic
 * neighbor selection over all (M_max + 1) candidates so the least diverse / occluded
 * edge is pruned rather than naively dropping long-range bridge connections.
 */
nanovec_status_t nanovec_hnsw_connect_with_prune(
    nanovec_hnsw_t *hnsw,
    uint32_t        src_id,
    uint32_t        dst_id,
    uint16_t        level
) {
    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || !hnsw->owns_mem || src_id == dst_id
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_connect_with_prune args"
        );
    }

    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);

    uint32_t                    ncnt  = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    nanovec_hnsw_node_t *const *nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(nodes == NULL || src_id >= ncnt || dst_id >= ncnt)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_ERR_INVALID_ARG;
    }

    nanovec_hnsw_node_t       *src = __atomic_load_n(&nodes[src_id], __ATOMIC_ACQUIRE);
    const nanovec_hnsw_node_t *dst = __atomic_load_n(&nodes[dst_id], __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(src == NULL || dst == NULL || level > src->level || level > dst->level)) {
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_ERR_INVALID_ARG;
    }

    nanovec_math_init();

    uint16_t  limit = nanovec_hnsw_max_degree(hnsw, level);
    uint32_t *nbrs  = src->neighbors + src->offsets[level];

    nanovec_hnsw_node_lock(src);

    uint16_t deg = (uint16_t)src->counts[level];
    for (uint16_t i = 0U; i < deg; ++i) {
        if (nbrs[i] == dst_id) {
            nanovec_hnsw_node_unlock(src);
            nanovec_hnsw_read_exit(hnsw, rtok);
            return NANOVEC_SUCCESS; /* Already connected */
        }
    }

    if (deg < limit) {
        __atomic_store_n(&nbrs[deg], dst_id, __ATOMIC_RELAXED);
        __atomic_store_n(&src->counts[level], (uint8_t)(deg + 1U), __ATOMIC_RELAXED);
        nanovec_hnsw_node_unlock(src);
        nanovec_hnsw_read_exit(hnsw, rtok);
        return NANOVEC_SUCCESS;
    }

    /*
     * Degree saturated (deg == limit <= 254): collect all (deg + 1) candidates on stack
     * and re-run heuristic neighbor selection with directional diversity.
     */
    nanovec_hnsw_candidate_t pool[256];
    uint32_t                 pruned[256];
    size_t                   pool_n = 0U;

    for (uint16_t i = 0U; i < deg && pool_n < 255U; ++i) {
        pool[pool_n].node_id  = nbrs[i];
        pool[pool_n].distance = nanovec_hnsw_pair_dist(hnsw, src_id, nbrs[i]);
        pool_n++;
    }
    pool[pool_n].node_id  = dst_id;
    pool[pool_n].distance = nanovec_hnsw_pair_dist(hnsw, src_id, dst_id);
    pool_n++;

    uint16_t         pruned_n = 0U;
    nanovec_status_t st       = nanovec_hnsw_select_neighbors_heuristic(
        hnsw, src_id, pool, pool_n, limit, true, pruned, &pruned_n
    );
    if (st == NANOVEC_SUCCESS) {
        for (uint16_t i = 0U; i < pruned_n; ++i) {
            __atomic_store_n(&nbrs[i], pruned[i], __ATOMIC_RELAXED);
        }
        __atomic_store_n(&src->counts[level], (uint8_t)pruned_n, __ATOMIC_RELAXED);
    }

    nanovec_hnsw_node_unlock(src);
    nanovec_hnsw_read_exit(hnsw, rtok);
    return st;
}

static void nanovec_hnsw_add_reverse_edge_safe(
    nanovec_hnsw_t *hnsw,
    uint32_t        nbr_id,
    uint32_t        new_id,
    uint16_t        level
) {
    (void)nanovec_hnsw_connect_with_prune(hnsw, nbr_id, new_id, level);
}

nanovec_status_t nanovec_hnsw_insert(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    const void     *vec
) {
    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || !hnsw->owns_mem || vec == NULL
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_insert args"
        );
    }

    nanovec_math_init();

    uint16_t new_level     = nanovec_hnsw_random_level(hnsw);
    uint32_t new_id        = NANOVEC_HNSW_INVALID_NODE;
    uint32_t old_ep        = NANOVEC_HNSW_INVALID_NODE;
    int32_t  old_max_level = -1;

    nanovec_status_t st = nanovec_hnsw_register_node_deferred(
        hnsw, vid, vec, new_level, &new_id, &old_ep, &old_max_level
    );
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    /* First node in the graph needs no edges. */
    if (old_ep == NANOVEC_HNSW_INVALID_NODE) {
        return NANOVEC_SUCCESS;
    }

    /* Phase 1 & 2 execute inside an epoch-guarded read region so concurrent reserves are safe. */
    uint64_t rtok = nanovec_hnsw_read_enter(hnsw);

    /* Phase 1: Greedy single-path descent from old_max_level down to new_level + 1. */
    uint32_t curr      = old_ep;
    float    curr_dist = nanovec_hnsw_node_dist(hnsw, vec, curr);

    for (int32_t l = old_max_level; l > (int32_t)new_level; --l) {
        uint32_t next = nanovec_hnsw_greedy_layer(
            hnsw, vec, curr, (uint16_t)l, &curr_dist, NULL
        );
        if (next != NANOVEC_HNSW_INVALID_NODE) {
            curr = next;
        }
    }

    /* Phase 2: Beam search + heuristic selection + lock-guarded bidirectional linking. */
    uint32_t ef_c = hnsw->ef_construction;
    nanovec_hnsw_candidate_t  stack_cands[NANOVEC_HNSW_HEURISTIC_STACK_CAP];
    nanovec_hnsw_candidate_t *cands      = stack_cands;
    bool                      heap_cands = false;
    if (ef_c > NANOVEC_HNSW_HEURISTIC_STACK_CAP) {
        cands = (nanovec_hnsw_candidate_t *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE,
            nanovec_align_up((size_t)ef_c * sizeof(nanovec_hnsw_candidate_t), NANOVEC_CACHE_LINE)
        );
        if (NANOVEC_UNLIKELY(cands == NULL)) {
            nanovec_hnsw_read_exit(hnsw, rtok);
            return NANOVEC_ERR_OOM;
        }
        heap_cands = true;
    }

    uint32_t selected[256];
    int32_t  top_l = ((int32_t)new_level < old_max_level) ? (int32_t)new_level : old_max_level;

    for (int32_t l = top_l; l >= 0; --l) {
        size_t cand_n = 0U;
        st = nanovec_hnsw_search_layer(
            hnsw, vec, curr, curr_dist, (uint16_t)l, ef_c, false,
            cands, (size_t)ef_c, &cand_n, NULL, NULL
        );
        if (st != NANOVEC_SUCCESS) {
            break;
        }

        if (cand_n > 0U) {
            curr      = cands[0].node_id;
            curr_dist = cands[0].distance;
        }

        uint16_t max_deg = nanovec_hnsw_max_degree(hnsw, (uint16_t)l);
        uint16_t sel_n   = 0U;
        st = nanovec_hnsw_select_neighbors_heuristic(
            hnsw, new_id, cands, cand_n, max_deg, true, selected, &sel_n
        );
        if (st != NANOVEC_SUCCESS) {
            break;
        }

        /* Step A: Write new_id's neighbor list under its own seq_lock. */
        nanovec_hnsw_node_t *const *nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
        nanovec_hnsw_node_t        *new_node =
            (nodes != NULL) ? __atomic_load_n(&nodes[new_id], __ATOMIC_ACQUIRE) : NULL;
        if (NANOVEC_UNLIKELY(new_node == NULL)) {
            st = NANOVEC_ERR_CORRUPT;
            break;
        }
        nanovec_hnsw_set_neighbors_locked(new_node, (uint16_t)l, selected, sel_n);

        /* Step B: Connect each selected neighbor back to new_id one lock at a time (deadlock-free). */
        for (uint16_t i = 0U; i < sel_n; ++i) {
            nanovec_hnsw_add_reverse_edge_safe(hnsw, selected[i], new_id, (uint16_t)l);
        }
    }

    if (heap_cands) {
        nanovec_aligned_free(cands);
    }
    nanovec_hnsw_read_exit(hnsw, rtok);

    /* Phase 3: Promote global entry_point only AFTER new_id is linked on all its layers. */
    if (st == NANOVEC_SUCCESS && (int32_t)new_level > old_max_level) {
        (void)pthread_mutex_lock(&hnsw->global_lock);
        if ((int32_t)new_level > hnsw->max_level) {
            __atomic_store_n(&hnsw->entry_point, new_id, __ATOMIC_RELEASE);
            __atomic_store_n(&hnsw->max_level, (int32_t)new_level, __ATOMIC_RELEASE);
        }
        (void)pthread_mutex_unlock(&hnsw->global_lock);
    }

    return st;
}

typedef struct nanovec_hnsw_build_worker {
    nanovec_hnsw_t      *hnsw;
    const nanovec_vid_t *vids;
    const uint8_t       *vecs;
    size_t               start;
    size_t               count;
    pthread_t            thread;
    nanovec_status_t     status;
    bool                 spawned;
} nanovec_hnsw_build_worker_t;

static void nanovec_hnsw_build_worker_run(nanovec_hnsw_build_worker_t *w) {
    const size_t stride = w->hnsw->vec_stride_bytes;
    for (size_t i = 0U; i < w->count; ++i) {
        size_t           idx = w->start + i;
        nanovec_status_t st  = nanovec_hnsw_insert(
            w->hnsw, w->vids[idx], w->vecs + idx * stride
        );
        if (st != NANOVEC_SUCCESS) {
            w->status = st;
            return;
        }
    }
    w->status = NANOVEC_SUCCESS;
}

static void *nanovec_hnsw_build_worker_main(void *arg) {
    nanovec_hnsw_build_worker_run((nanovec_hnsw_build_worker_t *)arg);
    return NULL;
}

nanovec_status_t nanovec_hnsw_insert_batch_mt(
    nanovec_hnsw_t      *hnsw,
    const nanovec_vid_t *vids,
    const void          *vecs,
    size_t               count,
    uint32_t             num_threads
) {
    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || !hnsw->owns_mem ||
            (count > 0U && (vids == NULL || vecs == NULL))
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid hnsw_insert_batch_mt args"
        );
    }
    if (count == 0U) {
        return NANOVEC_SUCCESS;
    }
    if (NANOVEC_UNLIKELY(count > (size_t)(UINT32_MAX - 1U - hnsw->node_count))) {
        return NANOVEC_ERR_FULL;
    }

    /* Pre-reserve so vectors/nodes/tombstones arrays never reallocate during parallel inserts. */
    nanovec_status_t st = nanovec_hnsw_reserve(hnsw, hnsw->node_count + (uint32_t)count);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    uint32_t nt = num_threads;
    if (nt == 0U) {
        nt = nanovec_cpu_logical_cores();
    }
    if (nt == 0U) {
        nt = 1U;
    }
    if ((size_t)nt > count) {
        nt = (uint32_t)count;
    }
    if (nt > 64U) {
        nt = 64U;
    }

    /* Seed the first node single-threaded so entry_point is established before worker fan-out. */
    size_t start_idx = 0U;
    if (hnsw->node_count == 0U) {
        st = nanovec_hnsw_insert(hnsw, vids[0], vecs);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
        start_idx = 1U;
    }

    size_t rem_count = count - start_idx;
    if (rem_count == 0U) {
        return NANOVEC_SUCCESS;
    }
    if (nt <= 1U || rem_count < 2U) {
        const uint8_t *base   = (const uint8_t *)vecs;
        const size_t   stride = hnsw->vec_stride_bytes;
        for (size_t i = start_idx; i < count; ++i) {
            st = nanovec_hnsw_insert(hnsw, vids[i], base + i * stride);
            if (st != NANOVEC_SUCCESS) {
                return st;
            }
        }
        return NANOVEC_SUCCESS;
    }
    if ((size_t)nt > rem_count) {
        nt = (uint32_t)rem_count;
    }

    nanovec_hnsw_build_worker_t workers[64];
    memset(workers, 0, (size_t)nt * sizeof(workers[0]));

    size_t base_slice = rem_count / (size_t)nt;
    size_t extra      = rem_count % (size_t)nt;
    size_t offset     = start_idx;

    for (uint32_t t = 0U; t < nt; ++t) {
        size_t slice       = base_slice + ((t < extra) ? 1U : 0U);
        workers[t].hnsw    = hnsw;
        workers[t].vids    = vids;
        workers[t].vecs    = (const uint8_t *)vecs;
        workers[t].start   = offset;
        workers[t].count   = slice;
        workers[t].status  = NANOVEC_SUCCESS;
        workers[t].spawned = false;
        offset += slice;
    }

    for (uint32_t t = 1U; t < nt; ++t) {
        if (pthread_create(&workers[t].thread, NULL, nanovec_hnsw_build_worker_main, &workers[t]) == 0) {
            workers[t].spawned = true;
        }
    }

    nanovec_hnsw_build_worker_run(&workers[0]);

    for (uint32_t t = 1U; t < nt; ++t) {
        if (!workers[t].spawned) {
            nanovec_hnsw_build_worker_run(&workers[t]);
        }
    }
    for (uint32_t t = 1U; t < nt; ++t) {
        if (workers[t].spawned) {
            (void)pthread_join(workers[t].thread, NULL);
        }
    }

    for (uint32_t t = 0U; t < nt; ++t) {
        if (workers[t].status != NANOVEC_SUCCESS) {
            return workers[t].status;
        }
    }
    (void)nanovec_hnsw_reclaim(hnsw);
    return NANOVEC_SUCCESS;
}
