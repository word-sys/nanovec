/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#ifndef NANOVEC_INDEX_HNSW_H
#define NANOVEC_INDEX_HNSW_H

#include "core/types.h"

#define NANOVEC_HNSW_MAX_LEVELS           16U
#define NANOVEC_HNSW_DEFAULT_M            16U
#define NANOVEC_HNSW_DEFAULT_EF_CONSTRUCT 200U
#define NANOVEC_HNSW_DEFAULT_EF_SEARCH    64U
#define NANOVEC_HNSW_DEFAULT_SEED         0x484E535700000001ULL
#define NANOVEC_HNSW_INVALID_NODE         UINT32_MAX

#define NANOVEC_HNSW_NODE_FLAG_TOMBSTONE  (1U << 0)

enum {
    NANOVEC_HNSW_SLOT_EMPTY     = 0,
    NANOVEC_HNSW_SLOT_OCCUPIED  = 1,
    NANOVEC_HNSW_SLOT_TOMBSTONE = 2
};

typedef struct nanovec_hnsw_params {
    uint16_t m;               /* Max edges per node on layers >= 1 (default 16, range [2, 256]) */
    uint16_t m_max0;          /* Max edges per node on layer 0 (0 -> 2 * m) */
    uint32_t ef_construction; /* Dynamic beam width during construction (0 -> 200) */
    uint32_t ef_search;       /* Default beam width during search (0 -> 64) */
    uint64_t seed;            /* PRNG seed for level generation (0 -> default) */
} nanovec_hnsw_params_t;

/*
 * Cache-optimized contiguous HNSW node layout:
 * Fixed 80-byte header followed immediately by flat per-layer neighbor ID arrays.
 * Every allocated node starts on a 64-byte cache-line boundary.
 */
typedef struct nanovec_hnsw_node {
    uint64_t vid;
    uint16_t level;
    uint16_t flags;
    uint32_t seq_lock;
    uint16_t offsets[NANOVEC_HNSW_MAX_LEVELS];
    uint16_t counts[NANOVEC_HNSW_MAX_LEVELS];
    uint32_t neighbors[];
} nanovec_hnsw_node_t;

NANOVEC_STATIC_ASSERT(
    sizeof(nanovec_hnsw_node_t) == 80U,
    "HNSW node header must be 80 bytes"
);

typedef struct nanovec_hnsw_id_slot {
    uint64_t vid;
    uint32_t node_id;
    uint8_t  state;
    uint8_t  _pad[3];
} nanovec_hnsw_id_slot_t;

typedef struct nanovec_hnsw {
    uint16_t                dim;
    nanovec_metric_t        metric;
    size_t                  vec_stride_bytes;
    uint16_t                m;
    uint16_t                m_max0;
    uint32_t                ef_construction;
    uint32_t                ef_search;
    double                  m_l;
    uint64_t                rng_state;

    uint32_t                entry_point;
    int32_t                 max_level;
    uint32_t                node_count;
    uint32_t                live_count;
    uint32_t                capacity;
    uint32_t                layer_counts[NANOVEC_HNSW_MAX_LEVELS];

    uint8_t                *vectors;
    nanovec_hnsw_node_t   **nodes;
    uint8_t                *tombstones;
    nanovec_hnsw_id_slot_t *id_map;
    size_t                  id_map_cap;
    size_t                  id_map_tombstones;

    void                   *flat_graph_buf;
    bool                    owns_mem;
    bool                    initialized;
} nanovec_hnsw_t;

static inline nanovec_hnsw_params_t nanovec_hnsw_params_default(void) {
    nanovec_hnsw_params_t p;
    p.m               = NANOVEC_HNSW_DEFAULT_M;
    p.m_max0          = NANOVEC_HNSW_DEFAULT_M * 2U;
    p.ef_construction = NANOVEC_HNSW_DEFAULT_EF_CONSTRUCT;
    p.ef_search       = NANOVEC_HNSW_DEFAULT_EF_SEARCH;
    p.seed            = NANOVEC_HNSW_DEFAULT_SEED;
    return p;
}

static inline uint16_t nanovec_hnsw_max_degree(const nanovec_hnsw_t *hnsw, uint16_t level) {
    return (level == 0U) ? hnsw->m_max0 : hnsw->m;
}

static inline uint32_t *nanovec_hnsw_node_neighbors_mut(
    nanovec_hnsw_node_t *node,
    uint16_t             level,
    uint16_t            *out_count
) {
    if (NANOVEC_UNLIKELY(node == NULL || level > node->level)) {
        if (out_count != NULL) *out_count = 0U;
        return NULL;
    }
    if (out_count != NULL) {
        *out_count = node->counts[level];
    }
    return node->neighbors + node->offsets[level];
}

static inline const uint32_t *nanovec_hnsw_node_neighbors(
    const nanovec_hnsw_node_t *node,
    uint16_t                   level,
    uint16_t                  *out_count
) {
    if (NANOVEC_UNLIKELY(node == NULL || level > node->level)) {
        if (out_count != NULL) *out_count = 0U;
        return NULL;
    }
    if (out_count != NULL) {
        *out_count = node->counts[level];
    }
    return node->neighbors + node->offsets[level];
}

static inline bool nanovec_hnsw_is_tombstone(const nanovec_hnsw_t *hnsw, uint32_t node_id) {
    if (hnsw == NULL || hnsw->tombstones == NULL || node_id >= hnsw->node_count) {
        return false;
    }
    return ((hnsw->tombstones[node_id >> 3] >> (node_id & 7U)) & 1U) != 0U;
}

static inline const void *nanovec_hnsw_get_vector(const nanovec_hnsw_t *hnsw, uint32_t node_id) {
    if (NANOVEC_UNLIKELY(hnsw == NULL || hnsw->vectors == NULL || node_id >= hnsw->node_count)) {
        return NULL;
    }
    return hnsw->vectors + (size_t)node_id * hnsw->vec_stride_bytes;
}

size_t nanovec_hnsw_node_bytes(uint16_t m, uint16_t m_max0, uint16_t level);

nanovec_status_t nanovec_hnsw_init(
    nanovec_hnsw_t              *hnsw,
    uint16_t                     dim,
    nanovec_metric_t             metric,
    uint32_t                     initial_capacity,
    const nanovec_hnsw_params_t *params
);

void nanovec_hnsw_destroy(nanovec_hnsw_t *hnsw);

nanovec_status_t nanovec_hnsw_reserve(nanovec_hnsw_t *hnsw, uint32_t min_capacity);

/* Phase 57: Exponential Decay Level Generator (l = floor(-ln(U) * m_L)) */
uint16_t nanovec_hnsw_sample_level(double m_l, uint64_t *rng_state);
uint16_t nanovec_hnsw_random_level(nanovec_hnsw_t *hnsw);

nanovec_status_t nanovec_hnsw_register_node(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    const void     *vec,
    uint16_t        level,
    uint32_t       *out_node_id
);

nanovec_status_t nanovec_hnsw_link_add(
    nanovec_hnsw_t *hnsw,
    uint32_t        src_id,
    uint32_t        dst_id,
    uint16_t        level
);

nanovec_status_t nanovec_hnsw_link_add_bidir(
    nanovec_hnsw_t *hnsw,
    uint32_t        a_id,
    uint32_t        b_id,
    uint16_t        level
);

uint32_t nanovec_hnsw_find_node(const nanovec_hnsw_t *hnsw, nanovec_vid_t vid);
bool     nanovec_hnsw_contains(const nanovec_hnsw_t *hnsw, nanovec_vid_t vid);

nanovec_status_t nanovec_hnsw_verify_topology(const nanovec_hnsw_t *hnsw);

#endif /* NANOVEC_INDEX_HNSW_H */
