/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/hnsw.h"
#include "core/error.h"
#include "math/distance.h"
#include "math/prefetch.h"

#include <float.h>
#include <math.h>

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
    if (NANOVEC_UNLIKELY(
            hnsw == NULL || !hnsw->initialized || query == NULL ||
            entry_id >= hnsw->node_count || hnsw->nodes[entry_id] == NULL ||
            level > hnsw->nodes[entry_id]->level
        )) {
        return NANOVEC_HNSW_INVALID_NODE;
    }

    nanovec_math_init();

    uint32_t curr      = entry_id;
    float    best_dist = (io_best_dist != NULL && isfinite(*io_best_dist))
        ? *io_best_dist
        : nanovec_hnsw_node_dist(hnsw, query, curr);
    uint32_t hops      = 0U;

    for (;;) {
        const nanovec_hnsw_node_t *node = hnsw->nodes[curr];
        if (NANOVEC_UNLIKELY(node == NULL || level > node->level)) {
            break;
        }

        uint16_t        deg  = 0U;
        const uint32_t *nbrs = nanovec_hnsw_node_neighbors(node, level, &deg);
        uint32_t        next = curr;

        for (uint16_t i = 0U; i < deg; ++i) {
            if ((uint16_t)(i + 2U) < deg) {
                uint32_t pf_id = nbrs[i + 2U];
                if (pf_id < hnsw->node_count) {
                    nanovec_prefetch_l1(
                        hnsw->vectors + (size_t)pf_id * hnsw->vec_stride_bytes
                    );
                }
            }

            uint32_t nbr_id = nbrs[i];
            if (NANOVEC_UNLIKELY(nbr_id >= hnsw->node_count)) {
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
        if (NANOVEC_UNLIKELY(hops >= hnsw->node_count)) {
            break;
        }
    }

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

    if (hnsw->node_count == 0U || hnsw->entry_point == NANOVEC_HNSW_INVALID_NODE) {
        return NANOVEC_ERR_NOT_FOUND;
    }

    nanovec_math_init();

    uint32_t curr      = hnsw->entry_point;
    float    curr_dist = nanovec_hnsw_node_dist(hnsw, query, curr);
    uint32_t tot_hops  = 0U;

    for (int32_t l = hnsw->max_level; l >= (int32_t)target_level; --l) {
        uint32_t layer_hops = 0U;
        uint32_t next = nanovec_hnsw_greedy_layer(
            hnsw, query, curr, (uint16_t)l, &curr_dist, &layer_hops
        );
        if (NANOVEC_UNLIKELY(next == NANOVEC_HNSW_INVALID_NODE)) {
            return NANOVEC_ERR_CORRUPT;
        }
        curr      = next;
        tot_hops += layer_hops;
    }

    *out_entry_id = curr;
    if (out_entry_dist != NULL) {
        *out_entry_dist = curr_dist;
    }
    if (out_total_hops != NULL) {
        *out_total_hops = tot_hops;
    }
    return NANOVEC_SUCCESS;
}
