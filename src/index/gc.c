/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/gc.h"
#include "core/alloc.h"
#include "core/error.h"

#include <string.h>

#define NANOVEC_GC_MAP_MIN_SLOTS 64U

static inline uint64_t nanovec_gc_hash_u64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static size_t nanovec_gc_list_alloc_bytes(uint32_t capacity, uint32_t stride_bytes) {
    if (capacity == 0U || stride_bytes == 0U) {
        return 0U;
    }
    size_t vid_b  = nanovec_align_up((size_t)capacity * sizeof(uint64_t), NANOVEC_CACHE_LINE);
    size_t vec_b  = nanovec_align_up((size_t)capacity * (size_t)stride_bytes, NANOVEC_CACHE_LINE);
    size_t tomb_b = nanovec_align_up(((size_t)capacity + 7U) / 8U, NANOVEC_CACHE_LINE);
    return vid_b + vec_b + tomb_b;
}

static uint32_t nanovec_gc_target_list_cap(uint32_t live_count) {
    if (live_count == 0U) {
        return 0U;
    }
    uint32_t cap = NANOVEC_POSTING_MIN_CAPACITY;
    while (cap < live_count && cap <= UINT32_MAX / 2U) {
        cap *= 2U;
    }
    return (cap < live_count) ? live_count : cap;
}

/* Reclaims excess capacity from a compacted posting list; best-effort on OOM. */
static size_t nanovec_gc_shrink_posting_list(nanovec_posting_list_t *list, bool *out_shrunk) {
    if (out_shrunk != NULL) {
        *out_shrunk = false;
    }
    if (list == NULL || !list->owns_mem || list->capacity == 0U) {
        return 0U;
    }

    uint32_t target_cap = nanovec_gc_target_list_cap(list->count);
    if (target_cap >= list->capacity) {
        return 0U;
    }

    size_t old_bytes = nanovec_gc_list_alloc_bytes(list->capacity, list->stride_bytes);

    if (target_cap == 0U) {
        nanovec_aligned_free(list->vids);
        nanovec_aligned_free(list->vectors);
        nanovec_aligned_free(list->tombstones);
        list->vids       = NULL;
        list->vectors    = NULL;
        list->tombstones = NULL;
        list->capacity   = 0U;
        if (out_shrunk != NULL) {
            *out_shrunk = true;
        }
        return old_bytes;
    }

    size_t new_vid_b  = nanovec_align_up((size_t)target_cap * sizeof(uint64_t), NANOVEC_CACHE_LINE);
    size_t new_vec_b  = nanovec_align_up(
        (size_t)target_cap * (size_t)list->stride_bytes, NANOVEC_CACHE_LINE
    );
    size_t new_tomb_b = nanovec_align_up(((size_t)target_cap + 7U) / 8U, NANOVEC_CACHE_LINE);

    uint64_t *new_vids  = (uint64_t *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, new_vid_b);
    void     *new_vecs  = nanovec_aligned_alloc(NANOVEC_CACHE_LINE, new_vec_b);
    uint8_t  *new_tombs = (uint8_t *)nanovec_aligned_calloc(NANOVEC_CACHE_LINE, 1U, new_tomb_b);
    if (NANOVEC_UNLIKELY(new_vids == NULL || new_vecs == NULL || new_tombs == NULL)) {
        nanovec_aligned_free(new_vids);
        nanovec_aligned_free(new_vecs);
        nanovec_aligned_free(new_tombs);
        return 0U;
    }

    if (list->count > 0U) {
        memcpy(new_vids, list->vids, (size_t)list->count * sizeof(uint64_t));
        memcpy(new_vecs, list->vectors, (size_t)list->count * (size_t)list->stride_bytes);
        if (list->tombstones != NULL) {
            size_t copy_tomb = ((size_t)list->count + 7U) / 8U;
            memcpy(new_tombs, list->tombstones, copy_tomb);
        }
    }

    nanovec_aligned_free(list->vids);
    nanovec_aligned_free(list->vectors);
    nanovec_aligned_free(list->tombstones);

    list->vids       = new_vids;
    list->vectors    = new_vecs;
    list->tombstones = new_tombs;
    list->capacity   = target_cap;

    if (out_shrunk != NULL) {
        *out_shrunk = true;
    }
    size_t new_bytes = new_vid_b + new_vec_b + new_tomb_b;
    return (old_bytes > new_bytes) ? (old_bytes - new_bytes) : 0U;
}

bool nanovec_gc_should_compact_list(
    const nanovec_posting_list_t *list,
    const nanovec_gc_policy_t    *policy
) {
    if (list == NULL || !list->owns_mem || list->count <= list->live_count) {
        return false;
    }

    nanovec_gc_policy_t eff = (policy != NULL) ? *policy : nanovec_gc_policy_default();
    uint32_t dead = list->count - list->live_count;
    if (dead < eff.min_dead_slots) {
        return false;
    }
    if (eff.tombstone_ratio <= 0.0f) {
        return dead > 0U;
    }
    float ratio = (float)dead / (float)list->count;
    return ratio >= eff.tombstone_ratio;
}

float nanovec_gc_ivf_fragmentation(const nanovec_ivf_index_t *index) {
    if (index == NULL || !index->initialized || index->total_count == 0U) {
        return 0.0f;
    }
    if (index->live_count >= index->total_count) {
        return 0.0f;
    }
    return (float)(index->total_count - index->live_count) / (float)index->total_count;
}

float nanovec_gc_ivf_pq_fragmentation(const nanovec_ivf_pq_t *index) {
    if (index == NULL || !index->initialized || index->total_count == 0U) {
        return 0.0f;
    }
    if (index->live_count >= index->total_count) {
        return 0.0f;
    }
    return (float)(index->total_count - index->live_count) / (float)index->total_count;
}

nanovec_status_t nanovec_gc_compact_posting_list(
    nanovec_posting_list_t    *list,
    const nanovec_gc_policy_t *policy,
    nanovec_gc_stats_t        *out_stats
) {
    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
    }
    if (NANOVEC_UNLIKELY(list == NULL || !list->owns_mem)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid gc_compact_posting_list handle"
        );
    }

    nanovec_gc_policy_t eff = (policy != NULL) ? *policy : nanovec_gc_policy_full();
    nanovec_gc_stats_t  st;
    memset(&st, 0, sizeof(st));
    st.lists_inspected = 1U;

    if (nanovec_gc_should_compact_list(list, &eff)) {
        uint32_t reclaimed = nanovec_posting_list_compact(list);
        if (reclaimed > 0U) {
            st.lists_compacted = 1U;
            st.slots_reclaimed = (size_t)reclaimed;
        }
    }

    if (eff.shrink_to_fit && list->count == list->live_count) {
        bool   shrunk = false;
        size_t freed  = nanovec_gc_shrink_posting_list(list, &shrunk);
        if (shrunk) {
            st.lists_shrunk    = 1U;
            st.bytes_reclaimed = freed;
        }
    }

    if (out_stats != NULL) {
        *out_stats = st;
    }
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_gc_compact_ivf_core(
    nanovec_posting_list_t  *lists,
    uint32_t                 nlist,
    nanovec_ivf_id_slot_t  **id_map_ptr,
    size_t                  *id_map_cap_ptr,
    size_t                  *id_map_tombs_ptr,
    size_t                  *total_count_ptr,
    size_t                  *live_count_ptr,
    const nanovec_gc_policy_t *policy,
    nanovec_gc_stats_t        *out_stats
) {
    nanovec_gc_policy_t eff = (policy != NULL) ? *policy : nanovec_gc_policy_full();
    nanovec_gc_stats_t  stats;
    memset(&stats, 0, sizeof(stats));

    size_t new_total = 0U;
    size_t new_live  = 0U;

    for (uint32_t c = 0U; c < nlist; ++c) {
        nanovec_posting_list_t *pl = &lists[c];
        stats.lists_inspected++;

        if (nanovec_gc_should_compact_list(pl, &eff)) {
            uint32_t reclaimed = nanovec_posting_list_compact(pl);
            if (reclaimed > 0U) {
                stats.lists_compacted++;
                stats.slots_reclaimed += (size_t)reclaimed;
            }
        }

        if (eff.shrink_to_fit && pl->count == pl->live_count) {
            bool   shrunk = false;
            size_t freed  = nanovec_gc_shrink_posting_list(pl, &shrunk);
            if (shrunk) {
                stats.lists_shrunk++;
                stats.bytes_reclaimed += freed;
            }
        }

        new_total += (size_t)pl->count;
        new_live  += (size_t)pl->live_count;
    }

    /* Rebuild VID -> (cluster_id, slot) directory if any list compacted or map has tombstones. */
    size_t old_cap = *id_map_cap_ptr;
    size_t min_cap = NANOVEC_GC_MAP_MIN_SLOTS;
    while ((new_live + 1U) * 10U >= min_cap * 7U && min_cap <= SIZE_MAX / 2U) {
        min_cap *= 2U;
    }
    size_t target_cap = eff.shrink_to_fit ? min_cap : ((old_cap > min_cap) ? old_cap : min_cap);

    bool need_rebuild = (stats.lists_compacted > 0U) || (*id_map_tombs_ptr > 0U) ||
                        (target_cap != old_cap);
    if (need_rebuild) {
        nanovec_ivf_id_slot_t *dst_map = *id_map_ptr;
        bool                   reallocated = false;

        if (target_cap != old_cap) {
            nanovec_ivf_id_slot_t *fresh = (nanovec_ivf_id_slot_t *)nanovec_aligned_calloc(
                NANOVEC_CACHE_LINE, target_cap, sizeof(nanovec_ivf_id_slot_t)
            );
            if (fresh != NULL) {
                dst_map     = fresh;
                reallocated = true;
            } else {
                /* Best-effort shrink fallback: rebuild existing table in-place if large enough. */
                if (target_cap > old_cap) {
                    return NANOVEC_ERR_OOM;
                }
                target_cap = old_cap;
                memset(dst_map, 0, target_cap * sizeof(nanovec_ivf_id_slot_t));
            }
        } else {
            memset(dst_map, 0, target_cap * sizeof(nanovec_ivf_id_slot_t));
        }

        size_t mask = target_cap - 1U;
        for (uint32_t c = 0U; c < nlist; ++c) {
            const nanovec_posting_list_t *pl = &lists[c];
            for (uint32_t s = 0U; s < pl->count; ++s) {
                if (nanovec_posting_list_is_deleted(pl, s)) {
                    continue;
                }
                uint64_t vid = pl->vids[s];
                size_t   pos = (size_t)nanovec_gc_hash_u64(vid) & mask;
                while (dst_map[pos].state == NANOVEC_IVF_SLOT_OCCUPIED) {
                    pos = (pos + 1U) & mask;
                }
                dst_map[pos].vid        = vid;
                dst_map[pos].cluster_id = c;
                dst_map[pos].slot       = s;
                dst_map[pos].state      = NANOVEC_IVF_SLOT_OCCUPIED;
            }
        }

        if (reallocated) {
            nanovec_aligned_free(*id_map_ptr);
            *id_map_ptr     = dst_map;
            *id_map_cap_ptr = target_cap;
            if (old_cap > target_cap) {
                stats.bytes_reclaimed += (old_cap - target_cap) * sizeof(nanovec_ivf_id_slot_t);
            }
        }
        *id_map_tombs_ptr = 0U;
    }

    *total_count_ptr = new_total;
    *live_count_ptr  = new_live;

    if (out_stats != NULL) {
        *out_stats = stats;
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_gc_compact_ivf(
    nanovec_ivf_index_t       *index,
    const nanovec_gc_policy_t *policy,
    nanovec_gc_stats_t        *out_stats
) {
    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
    }
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized || index->lists == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid gc_compact_ivf handle"
        );
    }

    return nanovec_gc_compact_ivf_core(
        index->lists,
        index->coarse.nlist,
        &index->id_map,
        &index->id_map_cap,
        &index->id_map_tombstones,
        &index->total_count,
        &index->live_count,
        policy,
        out_stats
    );
}

nanovec_status_t nanovec_gc_compact_ivf_pq(
    nanovec_ivf_pq_t          *index,
    const nanovec_gc_policy_t *policy,
    nanovec_gc_stats_t        *out_stats
) {
    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
    }
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized || index->lists == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid gc_compact_ivf_pq handle"
        );
    }

    return nanovec_gc_compact_ivf_core(
        index->lists,
        index->coarse.nlist,
        &index->id_map,
        &index->id_map_cap,
        &index->id_map_tombstones,
        &index->total_count,
        &index->live_count,
        policy,
        out_stats
    );
}
