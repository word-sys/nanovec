/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#ifndef NANOVEC_INDEX_FLAT_H
#define NANOVEC_INDEX_FLAT_H

#include "core/types.h"
#include "index/heap.h"

#define NANOVEC_FLAT_STACK_TOPK        64U
#define NANOVEC_FLAT_MT_MIN_PER_THREAD 1024U
#define NANOVEC_FLAT_MT_MAX_THREADS    256U

typedef struct nanovec_flat_slot {
    uint64_t vid;
    uint32_t slot;
    uint8_t  state;
    uint8_t  _pad[3];
} nanovec_flat_slot_t;

typedef struct nanovec_flat_index {
    uint16_t             dim;
    nanovec_metric_t     metric;
    size_t               stride_bytes;
    size_t               count;
    size_t               live_count;
    size_t               capacity;
    uint8_t             *vectors;
    nanovec_vid_t       *vids;
    uint8_t             *tombstones;
    nanovec_flat_slot_t *id_map;
    size_t               id_map_cap;
    size_t               id_map_tombstones;
    bool                 owns_mem;
    bool                 initialized;
} nanovec_flat_index_t;

size_t nanovec_flat_stride_bytes(uint16_t dim, nanovec_metric_t metric);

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
);

nanovec_status_t nanovec_flat_scan_hamming(
    const uint64_t      *query_bits,
    const uint64_t      *vectors,
    const nanovec_vid_t *vids,
    uint64_t             id_offset,
    size_t               count,
    uint32_t             num_words,
    const uint8_t       *tombstones,
    nanovec_heap_t      *heap
);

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
);

uint32_t nanovec_flat_choose_threads(size_t count, uint32_t requested_threads);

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
);

nanovec_status_t nanovec_flat_index_init(
    nanovec_flat_index_t *index,
    uint16_t              dim,
    nanovec_metric_t      metric,
    size_t                initial_capacity
);
void nanovec_flat_index_destroy(nanovec_flat_index_t *index);

nanovec_status_t nanovec_flat_index_reserve(nanovec_flat_index_t *index, size_t min_capacity);

nanovec_status_t nanovec_flat_index_add(
    nanovec_flat_index_t *index,
    nanovec_vid_t         vid,
    const void           *vec
);

nanovec_status_t nanovec_flat_index_add_batch(
    nanovec_flat_index_t *index,
    const nanovec_vid_t  *vids,
    const void           *vecs,
    size_t                count
);

nanovec_status_t nanovec_flat_index_remove(nanovec_flat_index_t *index, nanovec_vid_t vid);
bool             nanovec_flat_index_contains(const nanovec_flat_index_t *index, nanovec_vid_t vid);
nanovec_status_t nanovec_flat_index_get(
    const nanovec_flat_index_t *index,
    nanovec_vid_t               vid,
    void                       *out_vec
);
nanovec_status_t nanovec_flat_index_compact(nanovec_flat_index_t *index);

nanovec_status_t nanovec_flat_index_search(
    const nanovec_flat_index_t *index,
    const void                 *query,
    uint32_t                    top_k,
    nanovec_result_t           *out_results,
    size_t                     *out_count
);

nanovec_status_t nanovec_flat_index_search_mt(
    const nanovec_flat_index_t *index,
    const void                 *query,
    uint32_t                    top_k,
    uint32_t                    num_threads,
    nanovec_result_t           *out_results,
    size_t                     *out_count
);

#endif /* NANOVEC_INDEX_FLAT_H */
