/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#ifndef NANOVEC_INDEX_IVF_H
#define NANOVEC_INDEX_IVF_H

#include "core/types.h"
#include "quant/kmeans.h"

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

#endif /* NANOVEC_INDEX_IVF_H */
