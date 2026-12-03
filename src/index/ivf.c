/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/ivf.h"
#include "core/alloc.h"
#include "core/error.h"
#include "index/heap.h"
#include "math/distance.h"
#include "math/prefetch.h"
#include "storage/checksum.h"

#include <float.h>
#include <math.h>
#include <string.h>

#define NANOVEC_IVF_FLAG_SPHERICAL (1U << 0)

typedef struct NANOVEC_PACKED nanovec_ivf_centroids_hdr {
    uint32_t magic;
    uint16_t version;
    uint16_t dim;
    uint16_t metric;
    uint16_t flags;
    uint32_t nlist;
    uint32_t crc32;
    uint8_t  reserved[44];
} nanovec_ivf_centroids_hdr_t;

NANOVEC_STATIC_ASSERT(
    sizeof(nanovec_ivf_centroids_hdr_t) == NANOVEC_IVF_CENTROIDS_HDR_SZ,
    "IVF centroids header must be exactly 64 bytes"
);

static inline bool nanovec_ivf_metric_supported(nanovec_metric_t metric) {
    return metric == NANOVEC_METRIC_L2 || metric == NANOVEC_METRIC_COSINE ||
           metric == NANOVEC_METRIC_DOT;
}

static void nanovec_ivf_normalize_row(float *dst, const float *src, uint16_t dim) {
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

nanovec_status_t nanovec_ivf_centroids_init(
    nanovec_ivf_centroids_t *c,
    uint16_t                 dim,
    nanovec_metric_t         metric,
    uint32_t                 nlist
) {
    if (NANOVEC_UNLIKELY(c == NULL || dim == 0U || nlist == 0U)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_centroids_init args"
        );
    }
    if (NANOVEC_UNLIKELY(!nanovec_ivf_metric_supported(metric))) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_UNSUPPORTED,
            "unsupported IVF metric %d",
            (int)metric
        );
    }

    memset(c, 0, sizeof(*c));
    if (NANOVEC_UNLIKELY(
            (size_t)nlist > (SIZE_MAX - NANOVEC_CACHE_LINE) / ((size_t)dim * sizeof(float))
        )) {
        return NANOVEC_ERR_OOM;
    }

    size_t cent_bytes = nanovec_align_up((size_t)nlist * (size_t)dim * sizeof(float), NANOVEC_CACHE_LINE);
    size_t size_bytes = nanovec_align_up((size_t)nlist * sizeof(uint64_t), NANOVEC_CACHE_LINE);

    c->centroids     = (float *)nanovec_aligned_calloc(NANOVEC_CACHE_LINE, 1U, cent_bytes);
    c->cluster_sizes = (uint64_t *)nanovec_aligned_calloc(NANOVEC_CACHE_LINE, 1U, size_bytes);
    if (NANOVEC_UNLIKELY(c->centroids == NULL || c->cluster_sizes == NULL)) {
        nanovec_aligned_free(c->centroids);
        nanovec_aligned_free(c->cluster_sizes);
        memset(c, 0, sizeof(*c));
        return NANOVEC_ERR_OOM;
    }

    c->dim       = dim;
    c->metric    = metric;
    c->nlist     = nlist;
    c->spherical = (metric == NANOVEC_METRIC_COSINE);
    c->owns_mem  = true;
    c->trained   = false;
    return NANOVEC_SUCCESS;
}

void nanovec_ivf_centroids_destroy(nanovec_ivf_centroids_t *c) {
    if (c == NULL) {
        return;
    }
    if (c->owns_mem) {
        nanovec_aligned_free(c->centroids);
        nanovec_aligned_free(c->cluster_sizes);
    }
    memset(c, 0, sizeof(*c));
}

nanovec_status_t nanovec_ivf_centroids_set(
    nanovec_ivf_centroids_t *c,
    const float             *centroids,
    uint32_t                 nlist
) {
    if (NANOVEC_UNLIKELY(
            c == NULL || c->centroids == NULL || !c->owns_mem || centroids == NULL ||
            nlist != c->nlist
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_centroids_set args"
        );
    }

    size_t total_floats = (size_t)c->nlist * (size_t)c->dim;
    memcpy(c->centroids, centroids, total_floats * sizeof(float));
    if (c->cluster_sizes != NULL) {
        memset(c->cluster_sizes, 0, (size_t)c->nlist * sizeof(uint64_t));
    }
    c->trained = true;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_centroids_train(
    nanovec_ivf_centroids_t          *c,
    const float                      *train_vecs,
    size_t                            train_count,
    const nanovec_ivf_train_params_t *params,
    uint32_t                         *out_assignments,
    nanovec_kmeans_result_t          *out_result
) {
    if (NANOVEC_UNLIKELY(
            c == NULL || c->centroids == NULL || !c->owns_mem || train_vecs == NULL ||
            train_count < (size_t)c->nlist
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_centroids_train args (need train_count >= nlist)"
        );
    }

    nanovec_math_init();

    nanovec_kmeans_params_t kp;
    kp.k         = c->nlist;
    kp.max_iters = (params != NULL && params->max_iters > 0U)
        ? params->max_iters
        : NANOVEC_IVF_DEFAULT_ITERS;
    kp.tol       = (params != NULL && params->tol > 0.0f)
        ? params->tol
        : NANOVEC_IVF_DEFAULT_TOL;
    kp.seed      = (params != NULL && params->seed != 0ULL)
        ? params->seed
        : NANOVEC_IVF_DEFAULT_SEED;
    kp.spherical = (params != NULL) ? params->spherical : (c->metric == NANOVEC_METRIC_COSINE);

    const float *fit_data = train_vecs;
    float       *norm_buf = NULL;
    if (kp.spherical) {
        if (NANOVEC_UNLIKELY(
                train_count > (SIZE_MAX - NANOVEC_CACHE_LINE) / ((size_t)c->dim * sizeof(float))
            )) {
            return NANOVEC_ERR_OOM;
        }
        size_t norm_bytes = nanovec_align_up(
            train_count * (size_t)c->dim * sizeof(float), NANOVEC_CACHE_LINE
        );
        norm_buf = (float *)nanovec_aligned_alloc(NANOVEC_CACHE_LINE, norm_bytes);
        if (NANOVEC_UNLIKELY(norm_buf == NULL)) {
            return NANOVEC_ERR_OOM;
        }
        for (size_t i = 0U; i < train_count; ++i) {
            nanovec_ivf_normalize_row(
                norm_buf + i * (size_t)c->dim,
                train_vecs + i * (size_t)c->dim,
                c->dim
            );
        }
        fit_data = norm_buf;
    }

    uint32_t *km_assign = out_assignments;
    bool      tmp_assign = false;
    if (km_assign == NULL && c->metric == NANOVEC_METRIC_L2) {
        km_assign = (uint32_t *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE,
            nanovec_align_up(train_count * sizeof(uint32_t), NANOVEC_CACHE_LINE)
        );
        if (NANOVEC_UNLIKELY(km_assign == NULL)) {
            nanovec_aligned_free(norm_buf);
            return NANOVEC_ERR_OOM;
        }
        tmp_assign = true;
    }

    nanovec_status_t st = nanovec_kmeans_fit(
        fit_data,
        train_count,
        (uint32_t)c->dim,
        &kp,
        c->centroids,
        km_assign,
        out_result
    );
    nanovec_aligned_free(norm_buf);

    if (st != NANOVEC_SUCCESS) {
        if (tmp_assign) {
            nanovec_aligned_free(km_assign);
        }
        return st;
    }

    c->spherical = kp.spherical;
    c->trained   = true;

    if (c->cluster_sizes != NULL) {
        memset(c->cluster_sizes, 0, (size_t)c->nlist * sizeof(uint64_t));
    }

    if (c->metric == NANOVEC_METRIC_L2) {
        for (size_t i = 0U; i < train_count; ++i) {
            uint32_t cid = km_assign[i];
            if (cid < c->nlist && c->cluster_sizes != NULL) {
                c->cluster_sizes[cid]++;
            }
        }
    } else {
        /* For COSINE / DOT, assign under the index's configured routing metric. */
        for (size_t i = 0U; i < train_count; ++i) {
            uint32_t cid = nanovec_ivf_centroids_assign_one(
                c, train_vecs + i * (size_t)c->dim, NULL
            );
            if (out_assignments != NULL) {
                out_assignments[i] = cid;
            }
            if (cid < c->nlist && c->cluster_sizes != NULL) {
                c->cluster_sizes[cid]++;
            }
        }
    }

    if (tmp_assign) {
        nanovec_aligned_free(km_assign);
    }
    return NANOVEC_SUCCESS;
}

uint32_t nanovec_ivf_centroids_assign_one(
    const nanovec_ivf_centroids_t *c,
    const float                   *vec,
    float                         *out_dist
) {
    if (NANOVEC_UNLIKELY(
            c == NULL || !c->trained || c->centroids == NULL || c->nlist == 0U || vec == NULL
        )) {
        if (out_dist != NULL) {
            *out_dist = FLT_MAX;
        }
        return UINT32_MAX;
    }

    nanovec_math_init();
    nanovec_dist_f32_fn_t dist_fn = nanovec_get_dist_f32_fn(c->metric);
    if (NANOVEC_UNLIKELY(dist_fn == NULL)) {
        if (out_dist != NULL) {
            *out_dist = FLT_MAX;
        }
        return UINT32_MAX;
    }

    const size_t stride    = (size_t)c->dim;
    const size_t vec_bytes = stride * sizeof(float);
    uint32_t     best_id   = 0U;
    float        best_dist = FLT_MAX;

    for (uint32_t cid = 0U; cid < c->nlist; ++cid) {
        if (cid + 2U < c->nlist) {
            const float *pf = c->centroids + (size_t)(cid + 2U) * stride;
            nanovec_prefetch_l1(pf);
            if (vec_bytes > NANOVEC_CACHE_LINE) {
                nanovec_prefetch_l1((const uint8_t *)pf + NANOVEC_CACHE_LINE);
            }
        }
        float d = dist_fn(vec, c->centroids + (size_t)cid * stride, (uint32_t)c->dim);
        if (d < best_dist) {
            best_dist = d;
            best_id   = cid;
        }
    }

    if (out_dist != NULL) {
        *out_dist = best_dist;
    }
    return best_id;
}

nanovec_status_t nanovec_ivf_centroids_assign_batch(
    const nanovec_ivf_centroids_t *c,
    const float                   *vecs,
    size_t                         count,
    uint32_t                      *out_cluster_ids,
    float                         *out_dists
) {
    if (NANOVEC_UNLIKELY(
            c == NULL || !c->trained || c->centroids == NULL ||
            (count > 0U && (vecs == NULL || out_cluster_ids == NULL))
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_centroids_assign_batch args"
        );
    }

    if (count == 0U) {
        return NANOVEC_SUCCESS;
    }

    nanovec_math_init();
    const size_t stride = (size_t)c->dim;
    for (size_t i = 0U; i < count; ++i) {
        if (i + 1U < count) {
            nanovec_prefetch_l1(vecs + (i + 1U) * stride);
        }
        float    d   = 0.0f;
        uint32_t cid = nanovec_ivf_centroids_assign_one(c, vecs + i * stride, &d);
        if (NANOVEC_UNLIKELY(cid == UINT32_MAX)) {
            return NANOVEC_ERR_INTERNAL;
        }
        out_cluster_ids[i] = cid;
        if (out_dists != NULL) {
            out_dists[i] = d;
        }
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_centroids_route(
    const nanovec_ivf_centroids_t *c,
    const float                   *query,
    uint32_t                       nprobe,
    nanovec_ivf_probe_t           *out_probes,
    size_t                        *out_count
) {
    if (out_count != NULL) {
        *out_count = 0U;
    }
    if (NANOVEC_UNLIKELY(
            c == NULL || !c->trained || c->centroids == NULL || query == NULL ||
            out_count == NULL || (nprobe > 0U && out_probes == NULL)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_centroids_route args"
        );
    }

    if (nprobe == 0U || c->nlist == 0U) {
        return NANOVEC_SUCCESS;
    }

    size_t eff_p = ((size_t)nprobe < (size_t)c->nlist) ? (size_t)nprobe : (size_t)c->nlist;

    /* Fast path for nprobe == 1: avoid heap setup completely. */
    if (eff_p == 1U) {
        float    d   = 0.0f;
        uint32_t cid = nanovec_ivf_centroids_assign_one(c, query, &d);
        if (NANOVEC_UNLIKELY(cid == UINT32_MAX)) {
            return NANOVEC_ERR_INTERNAL;
        }
        out_probes[0].cluster_id = cid;
        out_probes[0].distance   = d;
        *out_count               = 1U;
        return NANOVEC_SUCCESS;
    }

    nanovec_math_init();
    nanovec_dist_f32_fn_t dist_fn = nanovec_get_dist_f32_fn(c->metric);
    if (NANOVEC_UNLIKELY(dist_fn == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_UNSUPPORTED,
            "unsupported IVF metric %d",
            (int)c->metric
        );
    }

    NANOVEC_ALIGNAS(NANOVEC_CACHE_LINE) nanovec_heap_item_t stack_buf[NANOVEC_IVF_STACK_NPROBE];
    nanovec_heap_t   heap;
    nanovec_status_t st;
    if (eff_p <= NANOVEC_IVF_STACK_NPROBE) {
        st = nanovec_heap_init_buffer(&heap, stack_buf, eff_p, NANOVEC_HEAP_MAX);
    } else {
        st = nanovec_heap_init(&heap, eff_p, NANOVEC_HEAP_MAX);
    }
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    const size_t stride    = (size_t)c->dim;
    const size_t vec_bytes = stride * sizeof(float);
    for (uint32_t cid = 0U; cid < c->nlist; ++cid) {
        if (cid + 2U < c->nlist) {
            const float *pf = c->centroids + (size_t)(cid + 2U) * stride;
            nanovec_prefetch_l1(pf);
            if (vec_bytes > NANOVEC_CACHE_LINE) {
                nanovec_prefetch_l1((const uint8_t *)pf + NANOVEC_CACHE_LINE);
            }
        }
        float d = dist_fn(query, c->centroids + (size_t)cid * stride, (uint32_t)c->dim);
        if (d <= nanovec_heap_threshold(&heap)) {
            (void)nanovec_heap_push(&heap, (nanovec_vid_t)cid, d);
        }
    }

    nanovec_heap_sort_asc(&heap);
    size_t n = nanovec_heap_size(&heap);
    if (n > eff_p) {
        n = eff_p;
    }
    for (size_t i = 0U; i < n; ++i) {
        out_probes[i].cluster_id = (uint32_t)heap.elems[i].vid;
        out_probes[i].distance   = heap.elems[i].dist;
    }
    *out_count = n;

    nanovec_heap_destroy(&heap);
    return NANOVEC_SUCCESS;
}

size_t nanovec_ivf_centroids_serialized_size(uint32_t nlist, uint16_t dim) {
    if (nlist == 0U || dim == 0U) {
        return 0U;
    }
    size_t row_bytes = (size_t)dim * sizeof(float);
    if ((size_t)nlist > (SIZE_MAX - NANOVEC_IVF_CENTROIDS_HDR_SZ - NANOVEC_CACHE_LINE) / row_bytes) {
        return 0U;
    }
    size_t payload = (size_t)nlist * row_bytes;
    return NANOVEC_IVF_CENTROIDS_HDR_SZ + nanovec_align_up(payload, NANOVEC_CACHE_LINE);
}

nanovec_status_t nanovec_ivf_centroids_serialize(
    const nanovec_ivf_centroids_t *c,
    void                          *out_buf,
    size_t                         buf_cap,
    size_t                        *out_written
) {
    if (out_written != NULL) {
        *out_written = 0U;
    }
    if (NANOVEC_UNLIKELY(
            c == NULL || !c->trained || c->centroids == NULL || out_buf == NULL
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_centroids_serialize args"
        );
    }

    size_t need = nanovec_ivf_centroids_serialized_size(c->nlist, c->dim);
    if (need == 0U || buf_cap < need) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "ivf_centroids_serialize buffer too small"
        );
    }

    size_t payload_bytes = (size_t)c->nlist * (size_t)c->dim * sizeof(float);
    uint32_t crc         = nanovec_crc32c(c->centroids, payload_bytes);

    nanovec_ivf_centroids_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic   = nanovec_htole32(NANOVEC_IVF_CENTROIDS_MAGIC);
    hdr.version = nanovec_htole16((uint16_t)NANOVEC_IVF_CENTROIDS_VERSION);
    hdr.dim     = nanovec_htole16(c->dim);
    hdr.metric  = nanovec_htole16((uint16_t)c->metric);
    hdr.flags   = nanovec_htole16((uint16_t)(c->spherical ? NANOVEC_IVF_FLAG_SPHERICAL : 0U));
    hdr.nlist   = nanovec_htole32(c->nlist);
    hdr.crc32   = nanovec_htole32(crc);

    uint8_t *dst = (uint8_t *)out_buf;
    memcpy(dst, &hdr, sizeof(hdr));
    memcpy(dst + NANOVEC_IVF_CENTROIDS_HDR_SZ, c->centroids, payload_bytes);
    size_t tail = need - (NANOVEC_IVF_CENTROIDS_HDR_SZ + payload_bytes);
    if (tail > 0U) {
        memset(dst + NANOVEC_IVF_CENTROIDS_HDR_SZ + payload_bytes, 0, tail);
    }

    if (out_written != NULL) {
        *out_written = need;
    }
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_ivf_parse_header(
    const void                  *buf,
    size_t                       buf_size,
    uint16_t                    *out_dim,
    nanovec_metric_t            *out_metric,
    uint32_t                    *out_nlist,
    bool                        *out_spherical,
    size_t                      *out_payload_bytes
) {
    if (NANOVEC_UNLIKELY(buf == NULL || buf_size < NANOVEC_IVF_CENTROIDS_HDR_SZ)) {
        return NANOVEC_ERR_CORRUPT;
    }

    nanovec_ivf_centroids_hdr_t hdr;
    memcpy(&hdr, buf, sizeof(hdr));

    if (nanovec_le32toh(hdr.magic) != NANOVEC_IVF_CENTROIDS_MAGIC) {
        return NANOVEC_ERR_CORRUPT;
    }
    if (nanovec_le16toh(hdr.version) != NANOVEC_IVF_CENTROIDS_VERSION) {
        return NANOVEC_ERR_VERSION;
    }

    uint16_t         dim       = nanovec_le16toh(hdr.dim);
    nanovec_metric_t metric    = (nanovec_metric_t)nanovec_le16toh(hdr.metric);
    uint16_t         flags     = nanovec_le16toh(hdr.flags);
    uint32_t         nlist     = nanovec_le32toh(hdr.nlist);
    uint32_t         saved_crc = nanovec_le32toh(hdr.crc32);

    if (dim == 0U || nlist == 0U || !nanovec_ivf_metric_supported(metric)) {
        return NANOVEC_ERR_CORRUPT;
    }

    size_t need = nanovec_ivf_centroids_serialized_size(nlist, dim);
    if (need == 0U || buf_size < need) {
        return NANOVEC_ERR_CORRUPT;
    }

    size_t         payload_bytes = (size_t)nlist * (size_t)dim * sizeof(float);
    const uint8_t *payload       = (const uint8_t *)buf + NANOVEC_IVF_CENTROIDS_HDR_SZ;
    if (nanovec_crc32c(payload, payload_bytes) != saved_crc) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_CORRUPT,
            "ivf centroids CRC-32C checksum mismatch"
        );
    }

    *out_dim           = dim;
    *out_metric        = metric;
    *out_nlist         = nlist;
    *out_spherical     = (flags & NANOVEC_IVF_FLAG_SPHERICAL) != 0U;
    *out_payload_bytes = payload_bytes;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_centroids_deserialize(
    const void              *buf,
    size_t                   buf_size,
    nanovec_ivf_centroids_t *out_c
) {
    if (NANOVEC_UNLIKELY(out_c == NULL)) {
        return NANOVEC_ERR_INVALID_ARG;
    }

    uint16_t         dim           = 0U;
    nanovec_metric_t metric        = NANOVEC_METRIC_L2;
    uint32_t         nlist         = 0U;
    bool             spherical     = false;
    size_t           payload_bytes = 0U;

    nanovec_status_t st = nanovec_ivf_parse_header(
        buf, buf_size, &dim, &metric, &nlist, &spherical, &payload_bytes
    );
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    st = nanovec_ivf_centroids_init(out_c, dim, metric, nlist);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    memcpy(out_c->centroids, (const uint8_t *)buf + NANOVEC_IVF_CENTROIDS_HDR_SZ, payload_bytes);
    out_c->spherical = spherical;
    out_c->trained   = true;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_centroids_overlay(
    const void              *buf,
    size_t                   buf_size,
    nanovec_ivf_centroids_t *out_c
) {
    if (NANOVEC_UNLIKELY(out_c == NULL)) {
        return NANOVEC_ERR_INVALID_ARG;
    }
    if (NANOVEC_UNLIKELY(((uintptr_t)buf & (NANOVEC_CACHE_LINE - 1U)) != 0U)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "ivf_centroids_overlay requires 64-byte aligned buffer"
        );
    }

    uint16_t         dim           = 0U;
    nanovec_metric_t metric        = NANOVEC_METRIC_L2;
    uint32_t         nlist         = 0U;
    bool             spherical     = false;
    size_t           payload_bytes = 0U;

    nanovec_status_t st = nanovec_ivf_parse_header(
        buf, buf_size, &dim, &metric, &nlist, &spherical, &payload_bytes
    );
    if (st != NANOVEC_SUCCESS) {
        return st;
    }
    (void)payload_bytes;

    memset(out_c, 0, sizeof(*out_c));
    out_c->dim           = dim;
    out_c->metric        = metric;
    out_c->nlist         = nlist;
    out_c->centroids     = (float *)(uintptr_t)((const uint8_t *)buf + NANOVEC_IVF_CENTROIDS_HDR_SZ);
    out_c->cluster_sizes = NULL;
    out_c->spherical     = spherical;
    out_c->owns_mem      = false;
    out_c->trained       = true;
    return NANOVEC_SUCCESS;
}
