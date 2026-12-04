/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#ifndef NANOVEC_INDEX_IVF_H
#define NANOVEC_INDEX_IVF_H

#include "core/types.h"
#include "quant/kmeans.h"
#include "quant/sq8.h"

#define NANOVEC_IVF_DEFAULT_ITERS     25U
#define NANOVEC_IVF_DEFAULT_TOL       1e-5f
#define NANOVEC_IVF_DEFAULT_SEED      0x4956464300000001ULL
#define NANOVEC_IVF_STACK_NPROBE      64U
#define NANOVEC_IVF_CENTROIDS_MAGIC   0x43465649U /* "IVFC" little-endian */
#define NANOVEC_IVF_CENTROIDS_VERSION 1U
#define NANOVEC_IVF_CENTROIDS_HDR_SZ  64U

typedef struct nanovec_ivf_train_params {
    uint32_t max_iters;
    float    tol;
    uint64_t seed;
    bool     spherical;
} nanovec_ivf_train_params_t;

typedef struct nanovec_ivf_probe {
    uint32_t cluster_id;
    float    distance;
} nanovec_ivf_probe_t;

typedef struct nanovec_ivf_centroids {
    uint16_t         dim;
    nanovec_metric_t metric;
    uint32_t         nlist;
    float           *centroids;     /* Contiguous 64B-aligned [nlist * dim] */
    uint64_t        *cluster_sizes; /* Training / assignment histogram [nlist] */
    bool             spherical;
    bool             owns_mem;
    bool             trained;
} nanovec_ivf_centroids_t;

static inline const float *nanovec_ivf_centroid_ptr(
    const nanovec_ivf_centroids_t *c,
    uint32_t                       cluster_id
) {
    if (NANOVEC_UNLIKELY(c == NULL || c->centroids == NULL || cluster_id >= c->nlist)) {
        return NULL;
    }
    return c->centroids + (size_t)cluster_id * (size_t)c->dim;
}

nanovec_status_t nanovec_ivf_centroids_init(
    nanovec_ivf_centroids_t *c,
    uint16_t                 dim,
    nanovec_metric_t         metric,
    uint32_t                 nlist
);

void nanovec_ivf_centroids_destroy(nanovec_ivf_centroids_t *c);

nanovec_status_t nanovec_ivf_centroids_set(
    nanovec_ivf_centroids_t *c,
    const float             *centroids,
    uint32_t                 nlist
);

nanovec_status_t nanovec_ivf_centroids_train(
    nanovec_ivf_centroids_t          *c,
    const float                      *train_vecs,
    size_t                            train_count,
    const nanovec_ivf_train_params_t *params,
    uint32_t                         *out_assignments,
    nanovec_kmeans_result_t          *out_result
);

uint32_t nanovec_ivf_centroids_assign_one(
    const nanovec_ivf_centroids_t *c,
    const float                   *vec,
    float                         *out_dist
);

nanovec_status_t nanovec_ivf_centroids_assign_batch(
    const nanovec_ivf_centroids_t *c,
    const float                   *vecs,
    size_t                         count,
    uint32_t                      *out_cluster_ids,
    float                         *out_dists
);

nanovec_status_t nanovec_ivf_centroids_route(
    const nanovec_ivf_centroids_t *c,
    const float                   *query,
    uint32_t                       nprobe,
    nanovec_ivf_probe_t           *out_probes,
    size_t                        *out_count
);

size_t nanovec_ivf_centroids_serialized_size(uint32_t nlist, uint16_t dim);

nanovec_status_t nanovec_ivf_centroids_serialize(
    const nanovec_ivf_centroids_t *c,
    void                          *out_buf,
    size_t                         buf_cap,
    size_t                        *out_written
);

nanovec_status_t nanovec_ivf_centroids_deserialize(
    const void              *buf,
    size_t                   buf_size,
    nanovec_ivf_centroids_t *out_c
);

nanovec_status_t nanovec_ivf_centroids_overlay(
    const void              *buf,
    size_t                   buf_size,
    nanovec_ivf_centroids_t *out_c
);

/* --------------------------------------------------------------------------
 * Phase 50: Dense IVF Inverted Posting List Layout & IVF Index Container
 * -------------------------------------------------------------------------- */

#define NANOVEC_POSTING_MIN_CAPACITY 16U

typedef struct nanovec_posting_list {
    uint32_t  count;        /* Total slots used (including tombstoned) */
    uint32_t  live_count;   /* Active non-tombstoned entries */
    uint32_t  capacity;     /* Allocated slot capacity */
    uint32_t  stride_bytes; /* Bytes per stored vector or quantized code */
    uint64_t *vids;         /* 64B-aligned contiguous array [capacity] */
    void     *vectors;      /* 64B-aligned contiguous payload [capacity * stride_bytes] */
    uint8_t  *tombstones;   /* 64B-aligned bitset [(capacity + 7) / 8] */
    bool      owns_mem;     /* False when overlaid on mmap'd buffer */
} nanovec_posting_list_t;

static inline bool nanovec_posting_list_is_deleted(
    const nanovec_posting_list_t *list,
    uint32_t                      slot
) {
    if (list == NULL || list->tombstones == NULL || slot >= list->count) {
        return false;
    }
    return ((list->tombstones[slot >> 3] >> (slot & 7U)) & 1U) != 0U;
}

nanovec_status_t nanovec_posting_list_init(
    nanovec_posting_list_t *list,
    uint32_t                stride_bytes,
    uint32_t                initial_capacity
);

void nanovec_posting_list_destroy(nanovec_posting_list_t *list);

nanovec_status_t nanovec_posting_list_reserve(
    nanovec_posting_list_t *list,
    uint32_t                min_capacity
);

nanovec_status_t nanovec_posting_list_append(
    nanovec_posting_list_t *list,
    nanovec_vid_t           vid,
    const void             *vec_data,
    uint32_t               *out_slot
);

nanovec_status_t nanovec_posting_list_append_batch(
    nanovec_posting_list_t *list,
    const nanovec_vid_t    *vids,
    const void             *vecs,
    uint32_t                count
);

nanovec_status_t nanovec_posting_list_mark_deleted(
    nanovec_posting_list_t *list,
    uint32_t                slot
);

nanovec_status_t nanovec_posting_list_get(
    const nanovec_posting_list_t *list,
    uint32_t                      slot,
    void                         *out_vec
);

uint32_t nanovec_posting_list_compact(nanovec_posting_list_t *list);

enum {
    NANOVEC_IVF_SLOT_EMPTY     = 0,
    NANOVEC_IVF_SLOT_OCCUPIED  = 1,
    NANOVEC_IVF_SLOT_TOMBSTONE = 2
};

typedef struct nanovec_ivf_id_slot {
    uint64_t vid;
    uint32_t cluster_id;
    uint32_t slot;
    uint8_t  state;
    uint8_t  _pad[7];
} nanovec_ivf_id_slot_t;

typedef struct nanovec_ivf_index {
    nanovec_ivf_centroids_t  coarse;
    nanovec_quant_t          quant;
    nanovec_sq8_t            sq8;
    uint32_t                 stride_bytes;
    nanovec_posting_list_t  *lists;
    nanovec_ivf_id_slot_t   *id_map;
    size_t                   id_map_cap;
    size_t                   id_map_tombstones;
    size_t                   total_count;
    size_t                   live_count;
    bool                     initialized;
} nanovec_ivf_index_t;

nanovec_status_t nanovec_ivf_index_init(
    nanovec_ivf_index_t *index,
    uint16_t             dim,
    nanovec_metric_t     metric,
    uint32_t             nlist
);

nanovec_status_t nanovec_ivf_index_init_sq8(
    nanovec_ivf_index_t *index,
    uint16_t             dim,
    nanovec_metric_t     metric,
    uint32_t             nlist,
    bool                 per_dim
);

void nanovec_ivf_index_destroy(nanovec_ivf_index_t *index);

nanovec_status_t nanovec_ivf_index_train(
    nanovec_ivf_index_t              *index,
    const float                      *train_vecs,
    size_t                            train_count,
    const nanovec_ivf_train_params_t *params,
    nanovec_kmeans_result_t          *out_result
);

nanovec_status_t nanovec_ivf_index_add(
    nanovec_ivf_index_t *index,
    nanovec_vid_t        vid,
    const float         *vec
);

nanovec_status_t nanovec_ivf_index_add_batch(
    nanovec_ivf_index_t *index,
    const nanovec_vid_t *vids,
    const float         *vecs,
    size_t               count
);

nanovec_status_t nanovec_ivf_index_remove(
    nanovec_ivf_index_t *index,
    nanovec_vid_t        vid
);

nanovec_status_t nanovec_ivf_index_update(
    nanovec_ivf_index_t *index,
    nanovec_vid_t        vid,
    const float         *new_vec
);

bool nanovec_ivf_index_contains(
    const nanovec_ivf_index_t *index,
    nanovec_vid_t              vid
);

nanovec_status_t nanovec_ivf_index_get(
    const nanovec_ivf_index_t *index,
    nanovec_vid_t              vid,
    float                     *out_vec,
    uint32_t                  *out_cluster_id
);

const nanovec_posting_list_t *nanovec_ivf_index_list(
    const nanovec_ivf_index_t *index,
    uint32_t                   cluster_id
);

/* --------------------------------------------------------------------------
 * Phase 51: Multi-Probe IVF Search Routing Algorithm
 * -------------------------------------------------------------------------- */

#define NANOVEC_IVF_STACK_TOPK 64U

typedef struct nanovec_ivf_search_stats {
    uint32_t clusters_probed; /* Actual clusters routed (min(nprobe, nlist)) */
    uint32_t nonempty_probed; /* Probed clusters containing >= 1 live vector */
    size_t   vectors_scanned; /* Total live vectors evaluated across probed lists */
} nanovec_ivf_search_stats_t;

nanovec_status_t nanovec_ivf_index_search(
    const nanovec_ivf_index_t  *index,
    const float                *query,
    uint32_t                    top_k,
    uint32_t                    nprobe,
    nanovec_result_t           *out_results,
    size_t                     *out_count,
    nanovec_ivf_search_stats_t *out_stats
);

/* --------------------------------------------------------------------------
 * Phase 55: IVF Benchmarking & Parameter Auto-Tuning
 * -------------------------------------------------------------------------- */

typedef struct nanovec_ivf_tune_config {
    uint16_t         dim;
    nanovec_metric_t metric;
    nanovec_quant_t  quant;          /* NANOVEC_QUANT_NONE or NANOVEC_QUANT_SQ8 */
    uint32_t         top_k;          /* e.g. 10 */
    float            target_recall;  /* (0.0, 1.0], e.g. 0.95f */
    uint32_t         max_candidates; /* 0 -> default (4 candidate nlist values) */
    uint32_t         kmeans_iters;   /* 0 -> default (15) */
    uint64_t         seed;           /* 0 -> default */
} nanovec_ivf_tune_config_t;

typedef struct nanovec_ivf_tune_result {
    uint32_t best_nlist;      /* Selected optimal cluster count C */
    uint32_t best_nprobe;     /* Minimal nprobe achieving target_recall */
    float    achieved_recall; /* Measured Recall@K on calibration queries */
    double   avg_query_us;    /* Average query latency in microseconds */
    double   avg_scan_ratio;  /* Average fraction of live vectors scanned */
    bool     target_met;      /* True if achieved_recall >= target_recall */
} nanovec_ivf_tune_result_t;

uint32_t nanovec_ivf_suggest_nlist(size_t vector_count);

nanovec_status_t nanovec_ivf_autotune(
    const float                     *base_vecs,
    size_t                           base_count,
    const float                     *query_vecs,
    size_t                           query_count,
    const nanovec_ivf_tune_config_t *cfg,
    nanovec_ivf_tune_result_t       *out_result
);

#endif /* NANOVEC_INDEX_IVF_H */
