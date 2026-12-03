/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#ifndef NANOVEC_INDEX_IVF_PQ_H
#define NANOVEC_INDEX_IVF_PQ_H

#include "core/types.h"
#include "index/ivf.h"
#include "quant/adc.h"
#include "quant/pq.h"

#define NANOVEC_IVF_PQ_DEFAULT_ITERS 20U
#define NANOVEC_IVF_PQ_DEFAULT_SEED  0x4956465051000001ULL

typedef struct nanovec_ivf_pq_train_params {
    nanovec_ivf_train_params_t coarse;
    uint32_t                   pq_iters;
    uint64_t                   pq_seed;
} nanovec_ivf_pq_train_params_t;

typedef struct nanovec_ivf_pq {
    nanovec_ivf_centroids_t  coarse;
    nanovec_pq_t             pq;
    bool                     by_residual;
    nanovec_posting_list_t  *lists;       /* [coarse.nlist], stride_bytes == pq.m */
    nanovec_ivf_id_slot_t   *id_map;
    size_t                   id_map_cap;
    size_t                   id_map_tombstones;
    size_t                   total_count;
    size_t                   live_count;
    bool                     initialized;
} nanovec_ivf_pq_t;

nanovec_status_t nanovec_ivf_pq_init(
    nanovec_ivf_pq_t *index,
    uint16_t          dim,
    nanovec_metric_t  metric,
    uint32_t          nlist,
    uint16_t          m,
    bool              by_residual
);

void nanovec_ivf_pq_destroy(nanovec_ivf_pq_t *index);

nanovec_status_t nanovec_ivf_pq_train(
    nanovec_ivf_pq_t                    *index,
    const float                         *train_vecs,
    size_t                               train_count,
    const nanovec_ivf_pq_train_params_t *params,
    nanovec_kmeans_result_t             *out_coarse_result
);

nanovec_status_t nanovec_ivf_pq_add(
    nanovec_ivf_pq_t *index,
    nanovec_vid_t     vid,
    const float      *vec
);

nanovec_status_t nanovec_ivf_pq_add_batch(
    nanovec_ivf_pq_t    *index,
    const nanovec_vid_t *vids,
    const float         *vecs,
    size_t               count
);

nanovec_status_t nanovec_ivf_pq_remove(
    nanovec_ivf_pq_t *index,
    nanovec_vid_t     vid
);

nanovec_status_t nanovec_ivf_pq_update(
    nanovec_ivf_pq_t *index,
    nanovec_vid_t     vid,
    const float      *new_vec
);

bool nanovec_ivf_pq_contains(
    const nanovec_ivf_pq_t *index,
    nanovec_vid_t           vid
);

nanovec_status_t nanovec_ivf_pq_get(
    const nanovec_ivf_pq_t *index,
    nanovec_vid_t           vid,
    float                  *out_vec,
    uint32_t               *out_cluster_id
);

const nanovec_posting_list_t *nanovec_ivf_pq_list(
    const nanovec_ivf_pq_t *index,
    uint32_t                cluster_id
);

nanovec_status_t nanovec_ivf_pq_search(
    const nanovec_ivf_pq_t     *index,
    const float                *query,
    uint32_t                    top_k,
    uint32_t                    nprobe,
    nanovec_result_t           *out_results,
    size_t                     *out_count,
    nanovec_ivf_search_stats_t *out_stats
);

#endif /* NANOVEC_INDEX_IVF_PQ_H */
