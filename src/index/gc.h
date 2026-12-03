/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#ifndef NANOVEC_INDEX_GC_H
#define NANOVEC_INDEX_GC_H

#include "core/types.h"
#include "index/ivf.h"
#include "index/ivf_pq.h"

typedef struct nanovec_gc_policy {
    float    tombstone_ratio; /* Compact list when dead/count >= ratio (0.0f = any dead slots) */
    uint32_t min_dead_slots;  /* Minimum dead slots in a list before compacting */
    bool     shrink_to_fit;   /* Shrink/free oversized posting list & ID map heap buffers */
} nanovec_gc_policy_t;

typedef struct nanovec_gc_stats {
    uint32_t lists_inspected; /* Total posting lists examined */
    uint32_t lists_compacted; /* Posting lists compacted */
    uint32_t lists_shrunk;    /* Posting lists whose backing allocations were shrunk/freed */
    size_t   slots_reclaimed; /* Tombstoned vector slots reclaimed */
    size_t   bytes_reclaimed; /* Physical heap bytes freed */
} nanovec_gc_stats_t;

static inline nanovec_gc_policy_t nanovec_gc_policy_default(void) {
    nanovec_gc_policy_t p;
    p.tombstone_ratio = 0.25f;
    p.min_dead_slots  = 16U;
    p.shrink_to_fit   = true;
    return p;
}

static inline nanovec_gc_policy_t nanovec_gc_policy_full(void) {
    nanovec_gc_policy_t p;
    p.tombstone_ratio = 0.0f;
    p.min_dead_slots  = 1U;
    p.shrink_to_fit   = true;
    return p;
}

bool nanovec_gc_should_compact_list(
    const nanovec_posting_list_t *list,
    const nanovec_gc_policy_t    *policy
);

float nanovec_gc_ivf_fragmentation(const nanovec_ivf_index_t *index);
float nanovec_gc_ivf_pq_fragmentation(const nanovec_ivf_pq_t *index);

nanovec_status_t nanovec_gc_compact_posting_list(
    nanovec_posting_list_t    *list,
    const nanovec_gc_policy_t *policy,
    nanovec_gc_stats_t        *out_stats
);

nanovec_status_t nanovec_gc_compact_ivf(
    nanovec_ivf_index_t       *index,
    const nanovec_gc_policy_t *policy,
    nanovec_gc_stats_t        *out_stats
);

nanovec_status_t nanovec_gc_compact_ivf_pq(
    nanovec_ivf_pq_t          *index,
    const nanovec_gc_policy_t *policy,
    nanovec_gc_stats_t        *out_stats
);

#endif /* NANOVEC_INDEX_GC_H */
