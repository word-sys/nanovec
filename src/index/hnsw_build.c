/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/hnsw.h"
#include "core/alloc.h"
#include "core/error.h"
#include "math/distance.h"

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
    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || base_id >= hnsw->node_count ||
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
        if (nid == base_id || nid >= hnsw->node_count) {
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
