/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/ivf_pq.h"
#include "core/alloc.h"
#include "core/error.h"
#include "index/heap.h"
#include "math/prefetch.h"

#include <math.h>
#include <string.h>

#define NANOVEC_IVF_PQ_MAP_MIN_SLOTS 64U
#define NANOVEC_IVF_PQ_STACK_DIM     512U

enum {
    NANOVEC_IVF_PQ_SLOT_EMPTY     = 0,
    NANOVEC_IVF_PQ_SLOT_OCCUPIED  = 1,
    NANOVEC_IVF_PQ_SLOT_TOMBSTONE = 2
};

static inline uint64_t nanovec_ivf_pq_hash_u64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void nanovec_ivf_pq_normalize(float *dst, const float *src, uint16_t dim) {
    double sq = 0.0;
    for (uint16_t d = 0U; d < dim; ++d) {
        double v = (double)src[d];
        sq += v * v;
    }
    if (sq > 0.0) {
        float inv = (float)(1.0 / sqrt(sq));
        for (uint16_t d = 0U; d < dim; ++d) {
            dst[d] = src[d] * inv;
        }
    } else {
        memset(dst, 0, (size_t)dim * sizeof(float));
    }
}

static void nanovec_ivf_pq_sub(float *dst, const float *a, const float *b, uint16_t dim) {
    for (uint16_t d = 0U; d < dim; ++d) {
        dst[d] = a[d] - b[d];
    }
}

static void nanovec_ivf_pq_add_vec(float *dst, const float *a, const float *b, uint16_t dim) {
    for (uint16_t d = 0U; d < dim; ++d) {
        dst[d] = a[d] + b[d];
    }
}

static nanovec_ivf_id_slot_t *nanovec_ivf_pq_map_find(
    const nanovec_ivf_pq_t *index,
    nanovec_vid_t           vid
) {
    if (index->id_map == NULL || index->id_map_cap == 0U) {
        return NULL;
    }
    size_t mask = index->id_map_cap - 1U;
    size_t pos  = (size_t)nanovec_ivf_pq_hash_u64(vid) & mask;
    for (size_t step = 0U; step < index->id_map_cap; ++step) {
        nanovec_ivf_id_slot_t *s = &index->id_map[pos];
        if (s->state == NANOVEC_IVF_PQ_SLOT_EMPTY) {
            return NULL;
        }
        if (s->state == NANOVEC_IVF_PQ_SLOT_OCCUPIED && s->vid == vid) {
            return s;
        }
        pos = (pos + 1U) & mask;
    }
    return NULL;
}

static nanovec_status_t nanovec_ivf_pq_map_rehash(nanovec_ivf_pq_t *index, size_t min_cap) {
    size_t cap = NANOVEC_IVF_PQ_MAP_MIN_SLOTS;
    while (cap < min_cap && cap <= SIZE_MAX / 2U) {
        cap *= 2U;
    }
    nanovec_ivf_id_slot_t *next = (nanovec_ivf_id_slot_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, cap, sizeof(nanovec_ivf_id_slot_t)
    );
    if (NANOVEC_UNLIKELY(next == NULL)) {
        return NANOVEC_ERR_OOM;
    }

    size_t mask = cap - 1U;
    for (size_t i = 0U; i < index->id_map_cap; ++i) {
        const nanovec_ivf_id_slot_t *src = &index->id_map[i];
        if (src->state != NANOVEC_IVF_PQ_SLOT_OCCUPIED) {
            continue;
        }
        size_t pos = (size_t)nanovec_ivf_pq_hash_u64(src->vid) & mask;
        while (next[pos].state == NANOVEC_IVF_PQ_SLOT_OCCUPIED) {
            pos = (pos + 1U) & mask;
        }
        next[pos] = *src;
    }

    nanovec_aligned_free(index->id_map);
    index->id_map            = next;
    index->id_map_cap        = cap;
    index->id_map_tombstones = 0U;
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_ivf_pq_map_insert(
    nanovec_ivf_pq_t *index,
    nanovec_vid_t     vid,
    uint32_t          cluster_id,
    uint32_t          slot
) {
    size_t used = index->live_count + index->id_map_tombstones;
    if ((used + 1U) * 10U >= index->id_map_cap * 7U) {
        size_t target = ((index->live_count + 1U) * 2U >= index->id_map_cap)
            ? (index->id_map_cap * 2U)
            : index->id_map_cap;
        nanovec_status_t st = nanovec_ivf_pq_map_rehash(index, target);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
    }

    size_t                 mask       = index->id_map_cap - 1U;
    size_t                 pos        = (size_t)nanovec_ivf_pq_hash_u64(vid) & mask;
    nanovec_ivf_id_slot_t *first_tomb = NULL;

    for (size_t step = 0U; step < index->id_map_cap; ++step) {
        nanovec_ivf_id_slot_t *s = &index->id_map[pos];
        if (s->state == NANOVEC_IVF_PQ_SLOT_EMPTY) {
            nanovec_ivf_id_slot_t *dst = (first_tomb != NULL) ? first_tomb : s;
            if (dst->state == NANOVEC_IVF_PQ_SLOT_TOMBSTONE) {
                index->id_map_tombstones--;
            }
            dst->vid        = vid;
            dst->cluster_id = cluster_id;
            dst->slot       = slot;
            dst->state      = NANOVEC_IVF_PQ_SLOT_OCCUPIED;
            return NANOVEC_SUCCESS;
        }
        if (s->state == NANOVEC_IVF_PQ_SLOT_TOMBSTONE) {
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

nanovec_status_t nanovec_ivf_pq_init(
    nanovec_ivf_pq_t *index,
    uint16_t          dim,
    nanovec_metric_t  metric,
    uint32_t          nlist,
    uint16_t          m,
    bool              by_residual
) {
    if (NANOVEC_UNLIKELY(index == NULL || dim == 0U || m == 0U || (dim % m) != 0U)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_pq_init args (dim must be divisible by m)"
        );
    }

    memset(index, 0, sizeof(*index));
    nanovec_status_t st = nanovec_ivf_centroids_init(&index->coarse, dim, metric, nlist);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    st = nanovec_pq_init(&index->pq, dim, m);
    if (st != NANOVEC_SUCCESS) {
        nanovec_ivf_centroids_destroy(&index->coarse);
        memset(index, 0, sizeof(*index));
        return st;
    }

    /* Residual encoding (x - c(x)) is exact for L2; raw/unit PQ is used for DOT/COSINE. */
    index->by_residual = (by_residual && metric == NANOVEC_METRIC_L2);

    index->lists = (nanovec_posting_list_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, (size_t)nlist, sizeof(nanovec_posting_list_t)
    );
    index->id_map = (nanovec_ivf_id_slot_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, NANOVEC_IVF_PQ_MAP_MIN_SLOTS, sizeof(nanovec_ivf_id_slot_t)
    );
    if (NANOVEC_UNLIKELY(index->lists == NULL || index->id_map == NULL)) {
        nanovec_ivf_pq_destroy(index);
        return NANOVEC_ERR_OOM;
    }

    for (uint32_t c = 0U; c < nlist; ++c) {
        st = nanovec_posting_list_init(&index->lists[c], (uint32_t)m, 0U);
        if (st != NANOVEC_SUCCESS) {
            nanovec_ivf_pq_destroy(index);
            return st;
        }
    }

    index->id_map_cap  = NANOVEC_IVF_PQ_MAP_MIN_SLOTS;
    index->initialized = true;
    return NANOVEC_SUCCESS;
}

void nanovec_ivf_pq_destroy(nanovec_ivf_pq_t *index) {
    if (index == NULL) {
        return;
    }
    if (index->lists != NULL) {
        for (uint32_t c = 0U; c < index->coarse.nlist; ++c) {
            nanovec_posting_list_destroy(&index->lists[c]);
        }
        nanovec_aligned_free(index->lists);
    }
    nanovec_aligned_free(index->id_map);
    nanovec_pq_destroy(&index->pq);
    nanovec_ivf_centroids_destroy(&index->coarse);
    memset(index, 0, sizeof(*index));
}

nanovec_status_t nanovec_ivf_pq_train(
    nanovec_ivf_pq_t                    *index,
    const float                         *train_vecs,
    size_t                               train_count,
    const nanovec_ivf_pq_train_params_t *params,
    nanovec_kmeans_result_t             *out_coarse_result
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || train_vecs == NULL ||
            train_count < (size_t)index->coarse.nlist
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_pq_train args"
        );
    }

    const nanovec_ivf_train_params_t *coarse_p = (params != NULL) ? &params->coarse : NULL;
    uint32_t pq_iters = (params != NULL && params->pq_iters > 0U)
        ? params->pq_iters
        : NANOVEC_IVF_PQ_DEFAULT_ITERS;
    uint64_t pq_seed  = (params != NULL && params->pq_seed != 0ULL)
        ? params->pq_seed
        : NANOVEC_IVF_PQ_DEFAULT_SEED;

    uint32_t *assign = NULL;
    if (index->by_residual) {
        assign = (uint32_t *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE,
            nanovec_align_up(train_count * sizeof(uint32_t), NANOVEC_CACHE_LINE)
        );
        if (NANOVEC_UNLIKELY(assign == NULL)) {
            return NANOVEC_ERR_OOM;
        }
    }

    nanovec_status_t st = nanovec_ivf_centroids_train(
        &index->coarse, train_vecs, train_count, coarse_p, assign, out_coarse_result
    );
    if (st != NANOVEC_SUCCESS) {
        nanovec_aligned_free(assign);
        return st;
    }

    const float *pq_input = train_vecs;
    float       *tmp_vecs = NULL;
    uint16_t     dim      = index->coarse.dim;

    if (index->by_residual || index->coarse.metric == NANOVEC_METRIC_COSINE) {
        if (NANOVEC_UNLIKELY(
                train_count > (SIZE_MAX - NANOVEC_CACHE_LINE) / ((size_t)dim * sizeof(float))
            )) {
            nanovec_aligned_free(assign);
            return NANOVEC_ERR_OOM;
        }
        size_t bytes = nanovec_align_up(
            train_count * (size_t)dim * sizeof(float), NANOVEC_CACHE_LINE
        );
        tmp_vecs = (float *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, bytes);
        if (NANOVEC_UNLIKELY(tmp_vecs == NULL)) {
            nanovec_aligned_free(assign);
            return NANOVEC_ERR_OOM;
        }

        if (index->by_residual) {
            for (size_t i = 0U; i < train_count; ++i) {
                const float *cent = nanovec_ivf_centroid_ptr(&index->coarse, assign[i]);
                nanovec_ivf_pq_sub(
                    tmp_vecs + i * (size_t)dim, train_vecs + i * (size_t)dim, cent, dim
                );
            }
        } else {
            /* Unit-normalize training vectors for COSINE ADC consistency. */
            for (size_t i = 0U; i < train_count; ++i) {
                nanovec_ivf_pq_normalize(
                    tmp_vecs + i * (size_t)dim, train_vecs + i * (size_t)dim, dim
                );
            }
        }
        pq_input = tmp_vecs;
    }

    st = nanovec_pq_train(&index->pq, pq_input, train_count, pq_iters, pq_seed);
    nanovec_aligned_free(tmp_vecs);
    nanovec_aligned_free(assign);
    return st;
}

static nanovec_status_t nanovec_ivf_pq_encode_one(
    const nanovec_ivf_pq_t *index,
    const float            *vec,
    uint32_t                cid,
    float                  *scratch_f,
    uint8_t                *out_code
) {
    const float *src = vec;
    uint16_t     dim = index->coarse.dim;
    if (index->by_residual) {
        const float *cent = nanovec_ivf_centroid_ptr(&index->coarse, cid);
        nanovec_ivf_pq_sub(scratch_f, vec, cent, dim);
        src = scratch_f;
    } else if (index->coarse.metric == NANOVEC_METRIC_COSINE) {
        nanovec_ivf_pq_normalize(scratch_f, vec, dim);
        src = scratch_f;
    }
    return nanovec_pq_encode(&index->pq, src, out_code);
}

nanovec_status_t nanovec_ivf_pq_add(
    nanovec_ivf_pq_t *index,
    nanovec_vid_t     vid,
    const float      *vec
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || !index->coarse.trained ||
            !index->pq.trained || vec == NULL
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_pq_add args (index must be trained)"
        );
    }

    if (nanovec_ivf_pq_map_find(index, vid) != NULL) {
        return NANOVEC_ERR_ALREADY_EXISTS;
    }

    uint32_t cid = nanovec_ivf_centroids_assign_one(&index->coarse, vec, NULL);
    if (NANOVEC_UNLIKELY(cid >= index->coarse.nlist)) {
        return NANOVEC_ERR_INTERNAL;
    }

    float    stack_f[NANOVEC_IVF_PQ_STACK_DIM];
    float   *heap_f    = NULL;
    float   *scratch_f = stack_f;
    if (index->coarse.dim > NANOVEC_IVF_PQ_STACK_DIM) {
        heap_f = (float *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE,
            nanovec_align_up((size_t)index->coarse.dim * sizeof(float), NANOVEC_CACHE_LINE)
        );
        if (NANOVEC_UNLIKELY(heap_f == NULL)) {
            return NANOVEC_ERR_OOM;
        }
        scratch_f = heap_f;
    }

    uint8_t  stack_code[NANOVEC_IVF_PQ_STACK_DIM];
    uint8_t *heap_code = NULL;
    uint8_t *code_buf  = stack_code;
    if (index->pq.m > sizeof(stack_code)) {
        heap_code = (uint8_t *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE, nanovec_align_up((size_t)index->pq.m, NANOVEC_CACHE_LINE)
        );
        if (NANOVEC_UNLIKELY(heap_code == NULL)) {
            nanovec_aligned_free(heap_f);
            return NANOVEC_ERR_OOM;
        }
        code_buf = heap_code;
    }

    nanovec_status_t st = nanovec_ivf_pq_encode_one(index, vec, cid, scratch_f, code_buf);
    if (st == NANOVEC_SUCCESS) {
        uint32_t slot = 0U;
        st = nanovec_posting_list_append(&index->lists[cid], vid, code_buf, &slot);
        if (st == NANOVEC_SUCCESS) {
            st = nanovec_ivf_pq_map_insert(index, vid, cid, slot);
            if (st != NANOVEC_SUCCESS) {
                (void)nanovec_posting_list_mark_deleted(&index->lists[cid], slot);
            } else {
                index->total_count++;
                index->live_count++;
            }
        }
    }

    nanovec_aligned_free(heap_code);
    nanovec_aligned_free(heap_f);
    return st;
}

nanovec_status_t nanovec_ivf_pq_add_batch(
    nanovec_ivf_pq_t    *index,
    const nanovec_vid_t *vids,
    const float         *vecs,
    size_t               count
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || !index->coarse.trained ||
            !index->pq.trained || (count > 0U && (vids == NULL || vecs == NULL))
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_pq_add_batch args"
        );
    }
    if (count == 0U) {
        return NANOVEC_SUCCESS;
    }

    uint32_t *cids = (uint32_t *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE,
        nanovec_align_up(count * sizeof(uint32_t), NANOVEC_CACHE_LINE)
    );
    uint32_t *per_cluster = (uint32_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, (size_t)index->coarse.nlist, sizeof(uint32_t)
    );
    float *scratch_f = (float *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE,
        nanovec_align_up((size_t)index->coarse.dim * sizeof(float), NANOVEC_CACHE_LINE)
    );
    uint8_t *code_buf = (uint8_t *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE, nanovec_align_up((size_t)index->pq.m, NANOVEC_CACHE_LINE)
    );
    if (NANOVEC_UNLIKELY(
            cids == NULL || per_cluster == NULL || scratch_f == NULL || code_buf == NULL
        )) {
        nanovec_aligned_free(cids);
        nanovec_aligned_free(per_cluster);
        nanovec_aligned_free(scratch_f);
        nanovec_aligned_free(code_buf);
        return NANOVEC_ERR_OOM;
    }

    nanovec_status_t st = nanovec_ivf_centroids_assign_batch(
        &index->coarse, vecs, count, cids, NULL
    );
    if (st == NANOVEC_SUCCESS) {
        for (size_t i = 0U; i < count; ++i) {
            per_cluster[cids[i]]++;
        }
        for (uint32_t c = 0U; c < index->coarse.nlist; ++c) {
            if (per_cluster[c] == 0U) {
                continue;
            }
            if (NANOVEC_UNLIKELY(per_cluster[c] > UINT32_MAX - index->lists[c].count)) {
                st = NANOVEC_ERR_FULL;
                break;
            }
            st = nanovec_posting_list_reserve(
                &index->lists[c], index->lists[c].count + per_cluster[c]
            );
            if (st != NANOVEC_SUCCESS) {
                break;
            }
        }
    }

    if (st == NANOVEC_SUCCESS) {
        size_t projected = index->live_count + index->id_map_tombstones + count;
        if (projected * 10U >= index->id_map_cap * 7U) {
            size_t target = (index->live_count + count) * 2U;
            if (target < NANOVEC_IVF_PQ_MAP_MIN_SLOTS) {
                target = NANOVEC_IVF_PQ_MAP_MIN_SLOTS;
            }
            st = nanovec_ivf_pq_map_rehash(index, target);
        }
    }

    if (st == NANOVEC_SUCCESS) {
        const size_t stride_f = (size_t)index->coarse.dim;
        for (size_t i = 0U; i < count; ++i) {
            if (nanovec_ivf_pq_map_find(index, vids[i]) != NULL) {
                st = NANOVEC_ERR_ALREADY_EXISTS;
                break;
            }
            uint32_t cid = cids[i];
            st = nanovec_ivf_pq_encode_one(
                index, vecs + i * stride_f, cid, scratch_f, code_buf
            );
            if (st != NANOVEC_SUCCESS) {
                break;
            }
            uint32_t slot = 0U;
            st = nanovec_posting_list_append(&index->lists[cid], vids[i], code_buf, &slot);
            if (st != NANOVEC_SUCCESS) {
                break;
            }
            st = nanovec_ivf_pq_map_insert(index, vids[i], cid, slot);
            if (st != NANOVEC_SUCCESS) {
                (void)nanovec_posting_list_mark_deleted(&index->lists[cid], slot);
                break;
            }
            index->total_count++;
            index->live_count++;
        }
    }

    nanovec_aligned_free(cids);
    nanovec_aligned_free(per_cluster);
    nanovec_aligned_free(scratch_f);
    nanovec_aligned_free(code_buf);
    return st;
}

nanovec_status_t nanovec_ivf_pq_remove(
    nanovec_ivf_pq_t *index,
    nanovec_vid_t     vid
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return NANOVEC_ERR_INVALID_ARG;
    }

    nanovec_ivf_id_slot_t *s = nanovec_ivf_pq_map_find(index, vid);
    if (s == NULL) {
        return NANOVEC_ERR_NOT_FOUND;
    }

    nanovec_status_t st = nanovec_posting_list_mark_deleted(&index->lists[s->cluster_id], s->slot);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    s->state = NANOVEC_IVF_PQ_SLOT_TOMBSTONE;
    index->live_count--;
    index->id_map_tombstones++;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_pq_update(
    nanovec_ivf_pq_t *index,
    nanovec_vid_t     vid,
    const float      *new_vec
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || !index->coarse.trained ||
            !index->pq.trained || new_vec == NULL
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_pq_update args"
        );
    }
    nanovec_status_t st = nanovec_ivf_pq_remove(index, vid);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }
    return nanovec_ivf_pq_add(index, vid, new_vec);
}

bool nanovec_ivf_pq_contains(
    const nanovec_ivf_pq_t *index,
    nanovec_vid_t           vid
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return false;
    }
    return nanovec_ivf_pq_map_find(index, vid) != NULL;
}

nanovec_status_t nanovec_ivf_pq_get(
    const nanovec_ivf_pq_t *index,
    nanovec_vid_t           vid,
    float                  *out_vec,
    uint32_t               *out_cluster_id
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return NANOVEC_ERR_INVALID_ARG;
    }

    const nanovec_ivf_id_slot_t *s = nanovec_ivf_pq_map_find(index, vid);
    if (s == NULL) {
        return NANOVEC_ERR_NOT_FOUND;
    }

    if (out_cluster_id != NULL) {
        *out_cluster_id = s->cluster_id;
    }
    if (out_vec != NULL) {
        const nanovec_posting_list_t *pl = &index->lists[s->cluster_id];
        if (nanovec_posting_list_is_deleted(pl, s->slot)) {
            return NANOVEC_ERR_NOT_FOUND;
        }
        const uint8_t *code =
            (const uint8_t *)pl->vectors + (size_t)s->slot * (size_t)pl->stride_bytes;
        nanovec_status_t st = nanovec_pq_decode(&index->pq, code, out_vec);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
        if (index->by_residual) {
            const float *cent = nanovec_ivf_centroid_ptr(&index->coarse, s->cluster_id);
            nanovec_ivf_pq_add_vec(out_vec, out_vec, cent, index->coarse.dim);
        }
    }
    return NANOVEC_SUCCESS;
}

const nanovec_posting_list_t *nanovec_ivf_pq_list(
    const nanovec_ivf_pq_t *index,
    uint32_t                cluster_id
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || cluster_id >= index->coarse.nlist
        )) {
        return NULL;
    }
    return &index->lists[cluster_id];
}

nanovec_status_t nanovec_ivf_pq_search(
    const nanovec_ivf_pq_t     *index,
    const float                *query,
    uint32_t                    top_k,
    uint32_t                    nprobe,
    nanovec_result_t           *out_results,
    size_t                     *out_count,
    nanovec_ivf_search_stats_t *out_stats
) {
    if (out_count != NULL) {
        *out_count = 0U;
    }
    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
    }

    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || !index->coarse.trained ||
            !index->pq.trained || query == NULL || out_count == NULL ||
            (top_k > 0U && out_results == NULL)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_pq_search args (index must be initialized and trained)"
        );
    }

    if (top_k == 0U || nprobe == 0U || index->live_count == 0U || index->coarse.nlist == 0U) {
        return NANOVEC_SUCCESS;
    }

    size_t eff_probe = ((size_t)nprobe < (size_t)index->coarse.nlist)
        ? (size_t)nprobe
        : (size_t)index->coarse.nlist;

    nanovec_ivf_probe_t  stack_probes[NANOVEC_IVF_STACK_NPROBE];
    nanovec_ivf_probe_t *probes      = stack_probes;
    bool                 heap_probes = false;
    if (eff_probe > NANOVEC_IVF_STACK_NPROBE) {
        probes = (nanovec_ivf_probe_t *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE,
            nanovec_align_up(eff_probe * sizeof(nanovec_ivf_probe_t), NANOVEC_CACHE_LINE)
        );
        if (NANOVEC_UNLIKELY(probes == NULL)) {
            return NANOVEC_ERR_OOM;
        }
        heap_probes = true;
    }

    size_t           num_probed = 0U;
    nanovec_status_t st = nanovec_ivf_centroids_route(
        &index->coarse, query, (uint32_t)eff_probe, probes, &num_probed
    );
    if (st != NANOVEC_SUCCESS) {
        if (heap_probes) {
            nanovec_aligned_free(probes);
        }
        return st;
    }

    nanovec_adc_table_t adc;
    st = nanovec_adc_table_init(&adc, index->pq.m);
    if (st != NANOVEC_SUCCESS) {
        if (heap_probes) {
            nanovec_aligned_free(probes);
        }
        return st;
    }

    float  stack_qres[NANOVEC_IVF_PQ_STACK_DIM];
    float *heap_qres = NULL;
    float *q_res     = stack_qres;
    if (index->by_residual && index->coarse.dim > NANOVEC_IVF_PQ_STACK_DIM) {
        heap_qres = (float *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE,
            nanovec_align_up((size_t)index->coarse.dim * sizeof(float), NANOVEC_CACHE_LINE)
        );
        if (NANOVEC_UNLIKELY(heap_qres == NULL)) {
            nanovec_adc_table_destroy(&adc);
            if (heap_probes) {
                nanovec_aligned_free(probes);
            }
            return NANOVEC_ERR_OOM;
        }
        q_res = heap_qres;
    }

    if (!index->by_residual) {
        st = nanovec_adc_table_compute(&adc, &index->pq, query, index->coarse.metric);
        if (st != NANOVEC_SUCCESS) {
            nanovec_aligned_free(heap_qres);
            nanovec_adc_table_destroy(&adc);
            if (heap_probes) {
                nanovec_aligned_free(probes);
            }
            return st;
        }
    }

    size_t eff_k = ((size_t)top_k < index->live_count) ? (size_t)top_k : index->live_count;
    NANOVEC_ALIGNAS(NANOVEC_CACHE_LINE) nanovec_heap_item_t stack_heap[NANOVEC_IVF_STACK_TOPK];
    nanovec_heap_t heap;
    if (eff_k <= NANOVEC_IVF_STACK_TOPK) {
        st = nanovec_heap_init_buffer(&heap, stack_heap, eff_k, NANOVEC_HEAP_MAX);
    } else {
        st = nanovec_heap_init(&heap, eff_k, NANOVEC_HEAP_MAX);
    }
    if (st != NANOVEC_SUCCESS) {
        nanovec_aligned_free(heap_qres);
        nanovec_adc_table_destroy(&adc);
        if (heap_probes) {
            nanovec_aligned_free(probes);
        }
        return st;
    }

    uint32_t     nonempty_probed = 0U;
    size_t       vectors_scanned = 0U;
    const size_t code_stride     = (size_t)index->pq.m;
    const uint16_t dim           = index->coarse.dim;

    for (size_t p = 0U; p < num_probed; ++p) {
        uint32_t cid = probes[p].cluster_id;
        const nanovec_posting_list_t *pl = &index->lists[cid];
        if (pl->live_count == 0U || pl->count == 0U) {
            continue;
        }

        if (index->by_residual) {
            const float *cent = nanovec_ivf_centroid_ptr(&index->coarse, cid);
            nanovec_ivf_pq_sub(q_res, query, cent, dim);
            st = nanovec_adc_table_compute(&adc, &index->pq, q_res, NANOVEC_METRIC_L2);
            if (st != NANOVEC_SUCCESS) {
                break;
            }
        }

        nonempty_probed++;
        vectors_scanned += (size_t)pl->live_count;

        const uint8_t *codes = (const uint8_t *)pl->vectors;
        const uint32_t count = pl->count;
        const uint32_t pf    = 4U;

        for (uint32_t i = 0U; i < count; ++i) {
            if (i + pf < count) {
                nanovec_prefetch_l1(codes + (size_t)(i + pf) * code_stride);
            }
            if (nanovec_posting_list_is_deleted(pl, i)) {
                continue;
            }
            float dist = nanovec_adc_distance(&adc, codes + (size_t)i * code_stride);
            if (dist <= nanovec_heap_threshold(&heap)) {
                (void)nanovec_heap_push(&heap, pl->vids[i], dist);
            }
        }
    }

    if (st == NANOVEC_SUCCESS) {
        *out_count = nanovec_heap_to_results(&heap, out_results, eff_k);
        if (out_stats != NULL) {
            out_stats->clusters_probed = (uint32_t)num_probed;
            out_stats->nonempty_probed = nonempty_probed;
            out_stats->vectors_scanned = vectors_scanned;
        }
    }

    nanovec_heap_destroy(&heap);
    nanovec_aligned_free(heap_qres);
    nanovec_adc_table_destroy(&adc);
    if (heap_probes) {
        nanovec_aligned_free(probes);
    }
    return st;
}
