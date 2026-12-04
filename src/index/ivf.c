/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#include "index/ivf.h"
#include "core/alloc.h"
#include "core/error.h"
#include "index/flat.h"
#include "index/heap.h"
#include "math/distance.h"
#include "math/prefetch.h"
#include "storage/checksum.h"

#include <float.h>
#include <math.h>
#include <string.h>
#include <time.h>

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

/* ==========================================================================
 * Phase 50: Dense IVF Inverted Posting List Layout & IVF Index Container
 * ========================================================================== */

#define NANOVEC_IVF_MAP_MIN_SLOTS 64U

static inline uint64_t nanovec_ivf_hash_u64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline void nanovec_posting_set_tombstone(uint8_t *tombstones, uint32_t slot, bool dead) {
    uint8_t mask = (uint8_t)(1U << (slot & 7U));
    if (dead) {
        tombstones[slot >> 3] |= mask;
    } else {
        tombstones[slot >> 3] &= (uint8_t)(~mask);
    }
}

nanovec_status_t nanovec_posting_list_init(
    nanovec_posting_list_t *list,
    uint32_t                stride_bytes,
    uint32_t                initial_capacity
) {
    if (NANOVEC_UNLIKELY(list == NULL || stride_bytes == 0U)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid posting_list_init args"
        );
    }

    memset(list, 0, sizeof(*list));
    list->stride_bytes = stride_bytes;
    list->owns_mem     = true;

    if (initial_capacity > 0U) {
        nanovec_status_t st = nanovec_posting_list_reserve(list, initial_capacity);
        if (st != NANOVEC_SUCCESS) {
            memset(list, 0, sizeof(*list));
            return st;
        }
    }
    return NANOVEC_SUCCESS;
}

void nanovec_posting_list_destroy(nanovec_posting_list_t *list) {
    if (list == NULL) {
        return;
    }
    if (list->owns_mem) {
        nanovec_aligned_free(list->vids);
        nanovec_aligned_free(list->vectors);
        nanovec_aligned_free(list->tombstones);
    }
    memset(list, 0, sizeof(*list));
}

nanovec_status_t nanovec_posting_list_reserve(
    nanovec_posting_list_t *list,
    uint32_t                min_capacity
) {
    if (NANOVEC_UNLIKELY(list == NULL || !list->owns_mem || list->stride_bytes == 0U)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid posting_list_reserve handle"
        );
    }
    if (min_capacity <= list->capacity) {
        return NANOVEC_SUCCESS;
    }

    uint32_t new_cap = (list->capacity > 0U) ? list->capacity : NANOVEC_POSTING_MIN_CAPACITY;
    while (new_cap < min_capacity) {
        if (new_cap > UINT32_MAX / 2U) {
            new_cap = min_capacity;
            break;
        }
        new_cap *= 2U;
    }

    size_t cap_sz = (size_t)new_cap;
    if (NANOVEC_UNLIKELY(
            cap_sz > (SIZE_MAX - NANOVEC_CACHE_LINE) / (size_t)list->stride_bytes ||
            cap_sz > (SIZE_MAX - NANOVEC_CACHE_LINE) / sizeof(uint64_t)
        )) {
        return NANOVEC_ERR_OOM;
    }

    size_t old_vid_bytes  = (size_t)list->count * sizeof(uint64_t);
    size_t new_vid_bytes  = nanovec_align_up((size_t)new_cap * sizeof(uint64_t), NANOVEC_CACHE_LINE);
    size_t old_vec_bytes  = (size_t)list->count * (size_t)list->stride_bytes;
    size_t new_vec_bytes  = nanovec_align_up(
        (size_t)new_cap * (size_t)list->stride_bytes, NANOVEC_CACHE_LINE
    );
    size_t old_tomb_bytes = ((size_t)list->count + 7U) / 8U;
    size_t new_tomb_bytes = nanovec_align_up(((size_t)new_cap + 7U) / 8U, NANOVEC_CACHE_LINE);

    uint64_t *new_vids = (uint64_t *)nanovec_aligned_realloc(
        list->vids, old_vid_bytes, new_vid_bytes, NANOVEC_CACHE_LINE
    );
    if (NANOVEC_UNLIKELY(new_vids == NULL)) {
        return NANOVEC_ERR_OOM;
    }
    list->vids = new_vids;

    void *new_vecs = nanovec_aligned_realloc(
        list->vectors, old_vec_bytes, new_vec_bytes, NANOVEC_CACHE_LINE
    );
    if (NANOVEC_UNLIKELY(new_vecs == NULL)) {
        return NANOVEC_ERR_OOM;
    }
    list->vectors = new_vecs;

    uint8_t *new_tombs = (uint8_t *)nanovec_aligned_realloc(
        list->tombstones, old_tomb_bytes, new_tomb_bytes, NANOVEC_CACHE_LINE
    );
    if (NANOVEC_UNLIKELY(new_tombs == NULL)) {
        return NANOVEC_ERR_OOM;
    }
    if (new_tomb_bytes > old_tomb_bytes) {
        memset(new_tombs + old_tomb_bytes, 0, new_tomb_bytes - old_tomb_bytes);
    }
    list->tombstones = new_tombs;
    list->capacity   = new_cap;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_posting_list_append(
    nanovec_posting_list_t *list,
    nanovec_vid_t           vid,
    const void             *vec_data,
    uint32_t               *out_slot
) {
    if (NANOVEC_UNLIKELY(
            list == NULL || !list->owns_mem || list->stride_bytes == 0U || vec_data == NULL
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid posting_list_append args"
        );
    }
    if (NANOVEC_UNLIKELY(list->count == UINT32_MAX)) {
        return NANOVEC_ERR_FULL;
    }

    if (list->count >= list->capacity) {
        nanovec_status_t st = nanovec_posting_list_reserve(list, list->count + 1U);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
    }

    uint32_t slot = list->count;
    list->vids[slot] = vid;
    memcpy(
        (uint8_t *)list->vectors + (size_t)slot * (size_t)list->stride_bytes,
        vec_data,
        (size_t)list->stride_bytes
    );
    nanovec_posting_set_tombstone(list->tombstones, slot, false);
    list->count++;
    list->live_count++;

    if (out_slot != NULL) {
        *out_slot = slot;
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_posting_list_append_batch(
    nanovec_posting_list_t *list,
    const nanovec_vid_t    *vids,
    const void             *vecs,
    uint32_t                count
) {
    if (NANOVEC_UNLIKELY(
            list == NULL || !list->owns_mem || list->stride_bytes == 0U ||
            (count > 0U && (vids == NULL || vecs == NULL))
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid posting_list_append_batch args"
        );
    }
    if (count == 0U) {
        return NANOVEC_SUCCESS;
    }
    if (NANOVEC_UNLIKELY(count > UINT32_MAX - list->count)) {
        return NANOVEC_ERR_FULL;
    }

    nanovec_status_t st = nanovec_posting_list_reserve(list, list->count + count);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    uint32_t start = list->count;
    memcpy(list->vids + start, vids, (size_t)count * sizeof(uint64_t));
    memcpy(
        (uint8_t *)list->vectors + (size_t)start * (size_t)list->stride_bytes,
        vecs,
        (size_t)count * (size_t)list->stride_bytes
    );
    for (uint32_t i = 0U; i < count; ++i) {
        nanovec_posting_set_tombstone(list->tombstones, start + i, false);
    }
    list->count      += count;
    list->live_count += count;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_posting_list_mark_deleted(
    nanovec_posting_list_t *list,
    uint32_t                slot
) {
    if (NANOVEC_UNLIKELY(list == NULL || !list->owns_mem || slot >= list->count)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid posting_list_mark_deleted args"
        );
    }
    if (!nanovec_posting_list_is_deleted(list, slot)) {
        nanovec_posting_set_tombstone(list->tombstones, slot, true);
        if (list->live_count > 0U) {
            list->live_count--;
        }
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_posting_list_get(
    const nanovec_posting_list_t *list,
    uint32_t                      slot,
    void                         *out_vec
) {
    if (NANOVEC_UNLIKELY(list == NULL || out_vec == NULL || slot >= list->count)) {
        return NANOVEC_ERR_INVALID_ARG;
    }
    if (nanovec_posting_list_is_deleted(list, slot)) {
        return NANOVEC_ERR_NOT_FOUND;
    }
    memcpy(
        out_vec,
        (const uint8_t *)list->vectors + (size_t)slot * (size_t)list->stride_bytes,
        (size_t)list->stride_bytes
    );
    return NANOVEC_SUCCESS;
}

uint32_t nanovec_posting_list_compact(nanovec_posting_list_t *list) {
    if (NANOVEC_UNLIKELY(list == NULL || !list->owns_mem || list->count == list->live_count)) {
        return 0U;
    }

    uint32_t old_count = list->count;
    uint32_t write_idx = 0U;
    uint8_t *vecs      = (uint8_t *)list->vectors;
    size_t   stride    = (size_t)list->stride_bytes;

    for (uint32_t i = 0U; i < old_count; ++i) {
        if (nanovec_posting_list_is_deleted(list, i)) {
            continue;
        }
        if (write_idx != i) {
            list->vids[write_idx] = list->vids[i];
            memcpy(vecs + (size_t)write_idx * stride, vecs + (size_t)i * stride, stride);
        }
        write_idx++;
    }

    if (list->tombstones != NULL && list->capacity > 0U) {
        size_t tomb_bytes = ((size_t)list->capacity + 7U) / 8U;
        memset(list->tombstones, 0, tomb_bytes);
    }
    list->count      = write_idx;
    list->live_count = write_idx;
    return old_count - write_idx;
}

/* ---- IVF Index ID Directory (VID -> cluster_id, slot) ---- */

static nanovec_ivf_id_slot_t *nanovec_ivf_map_find(
    const nanovec_ivf_index_t *index,
    nanovec_vid_t              vid
) {
    if (index->id_map == NULL || index->id_map_cap == 0U) {
        return NULL;
    }
    size_t mask = index->id_map_cap - 1U;
    size_t pos  = (size_t)nanovec_ivf_hash_u64(vid) & mask;
    for (size_t step = 0U; step < index->id_map_cap; ++step) {
        nanovec_ivf_id_slot_t *s = &index->id_map[pos];
        if (s->state == NANOVEC_IVF_SLOT_EMPTY) {
            return NULL;
        }
        if (s->state == NANOVEC_IVF_SLOT_OCCUPIED && s->vid == vid) {
            return s;
        }
        pos = (pos + 1U) & mask;
    }
    return NULL;
}

static nanovec_status_t nanovec_ivf_map_rehash(nanovec_ivf_index_t *index, size_t min_cap) {
    size_t cap = NANOVEC_IVF_MAP_MIN_SLOTS;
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
        if (src->state != NANOVEC_IVF_SLOT_OCCUPIED) {
            continue;
        }
        size_t pos = (size_t)nanovec_ivf_hash_u64(src->vid) & mask;
        while (next[pos].state == NANOVEC_IVF_SLOT_OCCUPIED) {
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

static nanovec_status_t nanovec_ivf_map_insert(
    nanovec_ivf_index_t *index,
    nanovec_vid_t        vid,
    uint32_t             cluster_id,
    uint32_t             slot
) {
    size_t used = index->live_count + index->id_map_tombstones;
    if ((used + 1U) * 10U >= index->id_map_cap * 7U) {
        size_t target = ((index->live_count + 1U) * 2U >= index->id_map_cap)
            ? (index->id_map_cap * 2U)
            : index->id_map_cap;
        nanovec_status_t st = nanovec_ivf_map_rehash(index, target);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
    }

    size_t                 mask       = index->id_map_cap - 1U;
    size_t                 pos        = (size_t)nanovec_ivf_hash_u64(vid) & mask;
    nanovec_ivf_id_slot_t *first_tomb = NULL;

    for (size_t step = 0U; step < index->id_map_cap; ++step) {
        nanovec_ivf_id_slot_t *s = &index->id_map[pos];
        if (s->state == NANOVEC_IVF_SLOT_EMPTY) {
            nanovec_ivf_id_slot_t *dst = (first_tomb != NULL) ? first_tomb : s;
            if (dst->state == NANOVEC_IVF_SLOT_TOMBSTONE) {
                index->id_map_tombstones--;
            }
            dst->vid        = vid;
            dst->cluster_id = cluster_id;
            dst->slot       = slot;
            dst->state      = NANOVEC_IVF_SLOT_OCCUPIED;
            return NANOVEC_SUCCESS;
        }
        if (s->state == NANOVEC_IVF_SLOT_TOMBSTONE) {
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

static nanovec_status_t nanovec_ivf_index_init_internal(
    nanovec_ivf_index_t *index,
    uint16_t             dim,
    nanovec_metric_t     metric,
    uint32_t             nlist,
    nanovec_quant_t      quant,
    bool                 sq8_per_dim
) {
    if (NANOVEC_UNLIKELY(index == NULL)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_index_init handle"
        );
    }
    if (NANOVEC_UNLIKELY(quant != NANOVEC_QUANT_NONE && quant != NANOVEC_QUANT_SQ8)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_UNSUPPORTED,
            "unsupported IVF quant mode %d",
            (int)quant
        );
    }

    memset(index, 0, sizeof(*index));
    nanovec_status_t st = nanovec_ivf_centroids_init(&index->coarse, dim, metric, nlist);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    index->quant = quant;
    if (quant == NANOVEC_QUANT_SQ8) {
        st = nanovec_sq8_init(&index->sq8, dim, sq8_per_dim);
        if (st != NANOVEC_SUCCESS) {
            nanovec_ivf_centroids_destroy(&index->coarse);
            memset(index, 0, sizeof(*index));
            return st;
        }
        index->stride_bytes = (metric == NANOVEC_METRIC_DOT)
            ? (uint32_t)dim
            : (uint32_t)dim + (uint32_t)sizeof(float);
    } else {
        index->stride_bytes = (uint32_t)((size_t)dim * sizeof(float));
    }

    index->lists = (nanovec_posting_list_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, (size_t)nlist, sizeof(nanovec_posting_list_t)
    );
    index->id_map = (nanovec_ivf_id_slot_t *)nanovec_aligned_calloc(
        NANOVEC_CACHE_LINE, NANOVEC_IVF_MAP_MIN_SLOTS, sizeof(nanovec_ivf_id_slot_t)
    );
    if (NANOVEC_UNLIKELY(index->lists == NULL || index->id_map == NULL)) {
        nanovec_ivf_index_destroy(index);
        return NANOVEC_ERR_OOM;
    }

    for (uint32_t c = 0U; c < nlist; ++c) {
        st = nanovec_posting_list_init(&index->lists[c], index->stride_bytes, 0U);
        if (st != NANOVEC_SUCCESS) {
            nanovec_ivf_index_destroy(index);
            return st;
        }
    }

    index->id_map_cap  = NANOVEC_IVF_MAP_MIN_SLOTS;
    index->initialized = true;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_index_init(
    nanovec_ivf_index_t *index,
    uint16_t             dim,
    nanovec_metric_t     metric,
    uint32_t             nlist
) {
    return nanovec_ivf_index_init_internal(index, dim, metric, nlist, NANOVEC_QUANT_NONE, false);
}

nanovec_status_t nanovec_ivf_index_init_sq8(
    nanovec_ivf_index_t *index,
    uint16_t             dim,
    nanovec_metric_t     metric,
    uint32_t             nlist,
    bool                 per_dim
) {
    return nanovec_ivf_index_init_internal(index, dim, metric, nlist, NANOVEC_QUANT_SQ8, per_dim);
}

void nanovec_ivf_index_destroy(nanovec_ivf_index_t *index) {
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
    if (index->quant == NANOVEC_QUANT_SQ8) {
        nanovec_sq8_destroy(&index->sq8);
    }
    nanovec_ivf_centroids_destroy(&index->coarse);
    memset(index, 0, sizeof(*index));
}

nanovec_status_t nanovec_ivf_index_train(
    nanovec_ivf_index_t              *index,
    const float                      *train_vecs,
    size_t                            train_count,
    const nanovec_ivf_train_params_t *params,
    nanovec_kmeans_result_t          *out_result
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_index_train handle"
        );
    }
    nanovec_status_t st = nanovec_ivf_centroids_train(
        &index->coarse, train_vecs, train_count, params, NULL, out_result
    );
    if (st != NANOVEC_SUCCESS) {
        return st;
    }
    if (index->quant == NANOVEC_QUANT_SQ8) {
        st = nanovec_sq8_train(&index->sq8, train_vecs, train_count);
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
    }
    return NANOVEC_SUCCESS;
}

static nanovec_status_t nanovec_ivf_encode_sq8_entry(
    const nanovec_ivf_index_t *index,
    const float               *vec,
    uint8_t                   *out_entry
) {
    nanovec_status_t st = nanovec_sq8_encode(&index->sq8, vec, out_entry);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    if (index->coarse.metric != NANOVEC_METRIC_DOT) {
        uint16_t     dim   = index->coarse.dim;
        const float *min_v = index->sq8.min_val;
        const float *sc    = index->sq8.scale;
        double       sq    = 0.0;
        for (uint16_t d = 0U; d < dim; ++d) {
            double xh = (double)min_v[d] + (double)out_entry[d] * (double)sc[d];
            sq += xh * xh;
        }
        float meta = (index->coarse.metric == NANOVEC_METRIC_L2)
            ? (float)sq
            : ((sq > 0.0) ? (float)(1.0 / sqrt(sq)) : 0.0f);
        memcpy(out_entry + dim, &meta, sizeof(float));
    }
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_index_add(
    nanovec_ivf_index_t *index,
    nanovec_vid_t        vid,
    const float         *vec
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || !index->coarse.trained || vec == NULL ||
            (index->quant == NANOVEC_QUANT_SQ8 && !index->sq8.trained)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_index_add args (index must be trained)"
        );
    }

    if (nanovec_ivf_map_find(index, vid) != NULL) {
        return NANOVEC_ERR_ALREADY_EXISTS;
    }

    uint32_t cid = nanovec_ivf_centroids_assign_one(&index->coarse, vec, NULL);
    if (NANOVEC_UNLIKELY(cid >= index->coarse.nlist)) {
        return NANOVEC_ERR_INTERNAL;
    }

    uint8_t      stack_enc[1028];
    uint8_t     *heap_enc = NULL;
    const void  *payload  = vec;
    if (index->quant == NANOVEC_QUANT_SQ8) {
        uint8_t *enc_buf = stack_enc;
        if (index->stride_bytes > sizeof(stack_enc)) {
            heap_enc = (uint8_t *)nanovec_aligned_alloc(
                NANOVEC_CACHE_LINE, nanovec_align_up((size_t)index->stride_bytes, NANOVEC_CACHE_LINE)
            );
            if (NANOVEC_UNLIKELY(heap_enc == NULL)) {
                return NANOVEC_ERR_OOM;
            }
            enc_buf = heap_enc;
        }
        nanovec_status_t est = nanovec_ivf_encode_sq8_entry(index, vec, enc_buf);
        if (est != NANOVEC_SUCCESS) {
            nanovec_aligned_free(heap_enc);
            return est;
        }
        payload = enc_buf;
    }

    uint32_t         slot = 0U;
    nanovec_status_t st   = nanovec_posting_list_append(&index->lists[cid], vid, payload, &slot);
    nanovec_aligned_free(heap_enc);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    st = nanovec_ivf_map_insert(index, vid, cid, slot);
    if (st != NANOVEC_SUCCESS) {
        (void)nanovec_posting_list_mark_deleted(&index->lists[cid], slot);
        return st;
    }

    index->total_count++;
    index->live_count++;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_index_add_batch(
    nanovec_ivf_index_t *index,
    const nanovec_vid_t *vids,
    const float         *vecs,
    size_t               count
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || !index->coarse.trained ||
            (index->quant == NANOVEC_QUANT_SQ8 && !index->sq8.trained) ||
            (count > 0U && (vids == NULL || vecs == NULL))
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_index_add_batch args"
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
    uint8_t *enc_buf = NULL;
    if (index->quant == NANOVEC_QUANT_SQ8) {
        enc_buf = (uint8_t *)nanovec_aligned_alloc(
            NANOVEC_CACHE_LINE, nanovec_align_up((size_t)index->stride_bytes, NANOVEC_CACHE_LINE)
        );
    }
    if (NANOVEC_UNLIKELY(
            cids == NULL || per_cluster == NULL ||
            (index->quant == NANOVEC_QUANT_SQ8 && enc_buf == NULL)
        )) {
        nanovec_aligned_free(cids);
        nanovec_aligned_free(per_cluster);
        nanovec_aligned_free(enc_buf);
        return NANOVEC_ERR_OOM;
    }

    nanovec_status_t st = nanovec_ivf_centroids_assign_batch(
        &index->coarse, vecs, count, cids, NULL
    );
    if (st != NANOVEC_SUCCESS) {
        nanovec_aligned_free(cids);
        nanovec_aligned_free(per_cluster);
        nanovec_aligned_free(enc_buf);
        return st;
    }

    /* Tally per-cluster additions and pre-reserve each target posting list once. */
    for (size_t i = 0U; i < count; ++i) {
        per_cluster[cids[i]]++;
    }
    for (uint32_t c = 0U; c < index->coarse.nlist; ++c) {
        if (per_cluster[c] == 0U) {
            continue;
        }
        if (NANOVEC_UNLIKELY(per_cluster[c] > UINT32_MAX - index->lists[c].count)) {
            nanovec_aligned_free(cids);
            nanovec_aligned_free(per_cluster);
            nanovec_aligned_free(enc_buf);
            return NANOVEC_ERR_FULL;
        }
        st = nanovec_posting_list_reserve(&index->lists[c], index->lists[c].count + per_cluster[c]);
        if (st != NANOVEC_SUCCESS) {
            nanovec_aligned_free(cids);
            nanovec_aligned_free(per_cluster);
            nanovec_aligned_free(enc_buf);
            return st;
        }
    }

    /* Pre-size ID directory so batch inserts avoid repeated rehashes. */
    size_t projected = index->live_count + index->id_map_tombstones + count;
    if (projected * 10U >= index->id_map_cap * 7U) {
        size_t target = (index->live_count + count) * 2U;
        if (target < NANOVEC_IVF_MAP_MIN_SLOTS) {
            target = NANOVEC_IVF_MAP_MIN_SLOTS;
        }
        st = nanovec_ivf_map_rehash(index, target);
        if (st != NANOVEC_SUCCESS) {
            nanovec_aligned_free(cids);
            nanovec_aligned_free(per_cluster);
            nanovec_aligned_free(enc_buf);
            return st;
        }
    }

    const size_t stride_f = (size_t)index->coarse.dim;
    for (size_t i = 0U; i < count; ++i) {
        if (nanovec_ivf_map_find(index, vids[i]) != NULL) {
            st = NANOVEC_ERR_ALREADY_EXISTS;
            break;
        }
        uint32_t    cid     = cids[i];
        const void *payload = vecs + i * stride_f;
        if (index->quant == NANOVEC_QUANT_SQ8) {
            st = nanovec_ivf_encode_sq8_entry(index, vecs + i * stride_f, enc_buf);
            if (st != NANOVEC_SUCCESS) {
                break;
            }
            payload = enc_buf;
        }
        uint32_t slot = 0U;
        st = nanovec_posting_list_append(&index->lists[cid], vids[i], payload, &slot);
        if (st != NANOVEC_SUCCESS) {
            break;
        }
        st = nanovec_ivf_map_insert(index, vids[i], cid, slot);
        if (st != NANOVEC_SUCCESS) {
            (void)nanovec_posting_list_mark_deleted(&index->lists[cid], slot);
            break;
        }
        index->total_count++;
        index->live_count++;
    }

    nanovec_aligned_free(cids);
    nanovec_aligned_free(per_cluster);
    nanovec_aligned_free(enc_buf);
    return st;
}

nanovec_status_t nanovec_ivf_index_remove(
    nanovec_ivf_index_t *index,
    nanovec_vid_t        vid
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_index_remove handle"
        );
    }

    nanovec_ivf_id_slot_t *s = nanovec_ivf_map_find(index, vid);
    if (s == NULL) {
        return NANOVEC_ERR_NOT_FOUND;
    }

    nanovec_status_t st = nanovec_posting_list_mark_deleted(&index->lists[s->cluster_id], s->slot);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }

    s->state = NANOVEC_IVF_SLOT_TOMBSTONE;
    index->live_count--;
    index->id_map_tombstones++;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_index_update(
    nanovec_ivf_index_t *index,
    nanovec_vid_t        vid,
    const float         *new_vec
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || !index->coarse.trained || new_vec == NULL ||
            (index->quant == NANOVEC_QUANT_SQ8 && !index->sq8.trained)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_index_update args"
        );
    }
    nanovec_status_t st = nanovec_ivf_index_remove(index, vid);
    if (st != NANOVEC_SUCCESS) {
        return st;
    }
    return nanovec_ivf_index_add(index, vid, new_vec);
}

bool nanovec_ivf_index_contains(
    const nanovec_ivf_index_t *index,
    nanovec_vid_t              vid
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return false;
    }
    return nanovec_ivf_map_find(index, vid) != NULL;
}

nanovec_status_t nanovec_ivf_index_get(
    const nanovec_ivf_index_t *index,
    nanovec_vid_t              vid,
    float                     *out_vec,
    uint32_t                  *out_cluster_id
) {
    if (NANOVEC_UNLIKELY(index == NULL || !index->initialized)) {
        return NANOVEC_ERR_INVALID_ARG;
    }

    const nanovec_ivf_id_slot_t *s = nanovec_ivf_map_find(index, vid);
    if (s == NULL) {
        return NANOVEC_ERR_NOT_FOUND;
    }

    if (out_cluster_id != NULL) {
        *out_cluster_id = s->cluster_id;
    }
    if (out_vec != NULL) {
        const nanovec_posting_list_t *pl = &index->lists[s->cluster_id];
        if (index->quant == NANOVEC_QUANT_SQ8) {
            if (nanovec_posting_list_is_deleted(pl, s->slot)) {
                return NANOVEC_ERR_NOT_FOUND;
            }
            const uint8_t *code =
                (const uint8_t *)pl->vectors + (size_t)s->slot * (size_t)pl->stride_bytes;
            return nanovec_sq8_decode(&index->sq8, code, out_vec);
        }
        return nanovec_posting_list_get(pl, s->slot, out_vec);
    }
    return NANOVEC_SUCCESS;
}

const nanovec_posting_list_t *nanovec_ivf_index_list(
    const nanovec_ivf_index_t *index,
    uint32_t                   cluster_id
) {
    if (NANOVEC_UNLIKELY(
            index == NULL || !index->initialized || cluster_id >= index->coarse.nlist
        )) {
        return NULL;
    }
    return &index->lists[cluster_id];
}

/* ==========================================================================
 * Phase 51 & 52: Multi-Probe IVF Search Routing & IVF-SQ8 Asymmetric Scanning
 * ========================================================================== */

static void nanovec_ivf_scan_sq8_list(
    const nanovec_posting_list_t *pl,
    const nanovec_sq8_query_t    *sq_q,
    nanovec_metric_t              metric,
    uint16_t                      dim,
    float                         q_norm_sq,
    float                         q_inv_norm,
    nanovec_heap_t               *heap
) {
    const uint8_t *base   = (const uint8_t *)pl->vectors;
    const size_t   stride = (size_t)pl->stride_bytes;
    const uint32_t count  = pl->count;
    const uint32_t pf     = 4U;

    for (uint32_t i = 0U; i < count; ++i) {
        if (i + pf < count) {
            nanovec_prefetch_l1(base + (size_t)(i + pf) * stride);
        }
        if (nanovec_posting_list_is_deleted(pl, i)) {
            continue;
        }

        const uint8_t *entry = base + (size_t)i * stride;
        float          dot   = nanovec_sq8_dot_prepared(sq_q, entry);
        float          dist;

        if (metric == NANOVEC_METRIC_DOT) {
            dist = 0.0f - dot;
        } else if (metric == NANOVEC_METRIC_L2) {
            float x_norm_sq = 0.0f;
            memcpy(&x_norm_sq, entry + dim, sizeof(float));
            dist = q_norm_sq + x_norm_sq - 2.0f * dot;
            if (dist < 0.0f) {
                dist = 0.0f;
            }
        } else {
            float x_inv_norm = 0.0f;
            memcpy(&x_inv_norm, entry + dim, sizeof(float));
            if (q_inv_norm <= 0.0f || x_inv_norm <= 0.0f) {
                dist = 1.0f;
            } else {
                float cos_sim = dot * q_inv_norm * x_inv_norm;
                if (cos_sim > 1.0f) cos_sim = 1.0f;
                if (cos_sim < -1.0f) cos_sim = -1.0f;
                dist = 1.0f - cos_sim;
            }
        }

        if (dist <= nanovec_heap_threshold(heap)) {
            (void)nanovec_heap_push(heap, pl->vids[i], dist);
        }
    }
}

nanovec_status_t nanovec_ivf_index_search(
    const nanovec_ivf_index_t  *index,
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
            (index->quant == NANOVEC_QUANT_SQ8 && !index->sq8.trained) ||
            query == NULL || out_count == NULL || (top_k > 0U && out_results == NULL)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_index_search args (index must be initialized and trained)"
        );
    }

    if (top_k == 0U || nprobe == 0U || index->live_count == 0U || index->coarse.nlist == 0U) {
        return NANOVEC_SUCCESS;
    }

    /* Step 1: Coarse routing — select top-P closest Voronoi centroids. */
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

    /* Prepare SQ8 asymmetric query weights once before scanning probed posting lists. */
    nanovec_sq8_query_t sq_q;
    memset(&sq_q, 0, sizeof(sq_q));
    float q_norm_sq  = 0.0f;
    float q_inv_norm = 0.0f;
    if (index->quant == NANOVEC_QUANT_SQ8) {
        st = nanovec_sq8_prepare_query(&index->sq8, query, &sq_q);
        if (st != NANOVEC_SUCCESS) {
            if (heap_probes) {
                nanovec_aligned_free(probes);
            }
            return st;
        }
        if (index->coarse.metric != NANOVEC_METRIC_DOT) {
            double qsq = 0.0;
            for (uint16_t d = 0U; d < index->coarse.dim; ++d) {
                double qv = (double)query[d];
                qsq += qv * qv;
            }
            q_norm_sq  = (float)qsq;
            q_inv_norm = (qsq > 0.0) ? (float)(1.0 / sqrt(qsq)) : 0.0f;
        }
    }

    /* Step 2: Scan only posting lists of the selected clusters into a shared bounded top-K heap. */
    size_t eff_k = ((size_t)top_k < index->live_count) ? (size_t)top_k : index->live_count;

    NANOVEC_ALIGNAS(NANOVEC_CACHE_LINE) nanovec_heap_item_t stack_heap[NANOVEC_IVF_STACK_TOPK];
    nanovec_heap_t heap;
    if (eff_k <= NANOVEC_IVF_STACK_TOPK) {
        st = nanovec_heap_init_buffer(&heap, stack_heap, eff_k, NANOVEC_HEAP_MAX);
    } else {
        st = nanovec_heap_init(&heap, eff_k, NANOVEC_HEAP_MAX);
    }
    if (st != NANOVEC_SUCCESS) {
        if (index->quant == NANOVEC_QUANT_SQ8) {
            nanovec_sq8_query_destroy(&sq_q);
        }
        if (heap_probes) {
            nanovec_aligned_free(probes);
        }
        return st;
    }

    uint32_t nonempty_probed = 0U;
    size_t   vectors_scanned = 0U;

    for (size_t p = 0U; p < num_probed; ++p) {
        uint32_t cid = probes[p].cluster_id;
        const nanovec_posting_list_t *pl = &index->lists[cid];
        if (pl->live_count == 0U || pl->count == 0U) {
            continue;
        }

        nonempty_probed++;
        vectors_scanned += (size_t)pl->live_count;

        if (index->quant == NANOVEC_QUANT_NONE) {
            st = nanovec_flat_scan_f32(
                query,
                (const float *)pl->vectors,
                pl->vids,
                0ULL,
                (size_t)pl->count,
                index->coarse.dim,
                index->coarse.metric,
                pl->tombstones,
                &heap
            );
            if (st != NANOVEC_SUCCESS) {
                break;
            }
        } else if (index->quant == NANOVEC_QUANT_SQ8) {
            nanovec_ivf_scan_sq8_list(
                pl,
                &sq_q,
                index->coarse.metric,
                index->coarse.dim,
                q_norm_sq,
                q_inv_norm,
                &heap
            );
        } else {
            st = (nanovec_status_t)nanovec_set_error(
                NANOVEC_ERR_UNSUPPORTED,
                "unsupported IVF quant mode %d",
                (int)index->quant
            );
            break;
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
    if (index->quant == NANOVEC_QUANT_SQ8) {
        nanovec_sq8_query_destroy(&sq_q);
    }
    if (heap_probes) {
        nanovec_aligned_free(probes);
    }
    return st;
}

/* ==========================================================================
 * Phase 55: IVF Benchmarking & Parameter Auto-Tuning
 * ========================================================================== */

static double nanovec_ivf_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

uint32_t nanovec_ivf_suggest_nlist(size_t vector_count) {
    if (vector_count < 32U) {
        return 1U;
    }
    double   root  = sqrt((double)vector_count);
    double   mult  = (vector_count >= 4096U) ? 2.0 : 1.0;
    uint32_t nlist = (uint32_t)(root * mult + 0.5);
    uint32_t max_c = (uint32_t)(vector_count / 16U);
    if (max_c < 1U) {
        max_c = 1U;
    }
    if (max_c > 65536U) {
        max_c = 65536U;
    }
    if (nlist < 1U) {
        nlist = 1U;
    }
    if (nlist > max_c) {
        nlist = max_c;
    }
    return nlist;
}

static size_t nanovec_ivf_count_hits(
    const nanovec_result_t *got,
    size_t                  got_n,
    const nanovec_result_t *truth,
    size_t                  truth_n
) {
    size_t hits = 0U;
    for (size_t i = 0U; i < got_n; ++i) {
        for (size_t j = 0U; j < truth_n; ++j) {
            if (got[i].id == truth[j].id) {
                hits++;
                break;
            }
        }
    }
    return hits;
}

static nanovec_status_t nanovec_ivf_eval_nprobe(
    const nanovec_ivf_index_t *idx,
    const float               *queries,
    size_t                     query_count,
    const nanovec_result_t    *truth_all,
    uint32_t                   top_k,
    uint32_t                   nprobe,
    nanovec_result_t          *scratch_res,
    float                     *out_recall,
    double                    *out_avg_us,
    double                    *out_scan_ratio
) {
    const size_t dim           = (size_t)idx->coarse.dim;
    size_t       total_hits    = 0U;
    size_t       total_truth   = query_count * (size_t)top_k;
    size_t       total_scanned = 0U;

    double t0 = nanovec_ivf_now_us();
    for (size_t q = 0U; q < query_count; ++q) {
        size_t                     got_n = 0U;
        nanovec_ivf_search_stats_t stats;
        nanovec_status_t           st = nanovec_ivf_index_search(
            idx, queries + q * dim, top_k, nprobe, scratch_res, &got_n, &stats
        );
        if (st != NANOVEC_SUCCESS) {
            return st;
        }
        total_scanned += stats.vectors_scanned;
        total_hits    += nanovec_ivf_count_hits(
            scratch_res, got_n, truth_all + q * (size_t)top_k, (size_t)top_k
        );
    }
    double elapsed = nanovec_ivf_now_us() - t0;
    if (elapsed < 0.0) {
        elapsed = 0.0;
    }

    *out_recall     = (total_truth > 0U) ? (float)((double)total_hits / (double)total_truth) : 0.0f;
    *out_avg_us     = (query_count > 0U) ? (elapsed / (double)query_count) : 0.0;
    *out_scan_ratio = (query_count > 0U && idx->live_count > 0U)
        ? ((double)total_scanned / ((double)query_count * (double)idx->live_count))
        : 0.0;
    return NANOVEC_SUCCESS;
}

nanovec_status_t nanovec_ivf_autotune(
    const float                     *base_vecs,
    size_t                           base_count,
    const float                     *query_vecs,
    size_t                           query_count,
    const nanovec_ivf_tune_config_t *cfg,
    nanovec_ivf_tune_result_t       *out_result
) {
    if (out_result != NULL) {
        memset(out_result, 0, sizeof(*out_result));
    }
    if (NANOVEC_UNLIKELY(
            base_vecs == NULL || base_count == 0U || query_vecs == NULL || query_count == 0U ||
            cfg == NULL || out_result == NULL || cfg->dim == 0U || cfg->top_k == 0U ||
            cfg->target_recall <= 0.0f || cfg->target_recall > 1.0f ||
            !nanovec_ivf_metric_supported(cfg->metric) ||
            (cfg->quant != NANOVEC_QUANT_NONE && cfg->quant != NANOVEC_QUANT_SQ8)
        )) {
        return (nanovec_status_t)nanovec_set_error(
            NANOVEC_ERR_INVALID_ARG,
            "invalid ivf_autotune args"
        );
    }

    uint32_t eff_k = ((size_t)cfg->top_k < base_count) ? cfg->top_k : (uint32_t)base_count;

    /* Step 1: Compute exact FP32 brute-force ground truth for all calibration queries. */
    nanovec_result_t *truth_all = (nanovec_result_t *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE,
        nanovec_align_up(query_count * (size_t)eff_k * sizeof(nanovec_result_t), NANOVEC_CACHE_LINE)
    );
    nanovec_result_t *scratch_res = (nanovec_result_t *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE,
        nanovec_align_up((size_t)eff_k * sizeof(nanovec_result_t), NANOVEC_CACHE_LINE)
    );
    nanovec_vid_t *vids = (nanovec_vid_t *)nanovec_aligned_alloc(
        NANOVEC_CACHE_LINE,
        nanovec_align_up(base_count * sizeof(nanovec_vid_t), NANOVEC_CACHE_LINE)
    );
    if (NANOVEC_UNLIKELY(truth_all == NULL || scratch_res == NULL || vids == NULL)) {
        nanovec_aligned_free(truth_all);
        nanovec_aligned_free(scratch_res);
        nanovec_aligned_free(vids);
        return NANOVEC_ERR_OOM;
    }

    for (size_t i = 0U; i < base_count; ++i) {
        vids[i] = (nanovec_vid_t)i;
    }

    nanovec_status_t st = NANOVEC_SUCCESS;
    for (size_t q = 0U; q < query_count; ++q) {
        size_t tn = 0U;
        st = nanovec_flat_search(
            query_vecs + q * (size_t)cfg->dim,
            base_vecs,
            NULL,
            base_count,
            cfg->dim,
            cfg->metric,
            eff_k,
            truth_all + q * (size_t)eff_k,
            &tn
        );
        if (st != NANOVEC_SUCCESS) {
            nanovec_aligned_free(truth_all);
            nanovec_aligned_free(scratch_res);
            nanovec_aligned_free(vids);
            return st;
        }
    }

    /* Step 2: Generate deduplicated candidate nlist grid around sqrt(base_count). */
    uint32_t max_cands = (cfg->max_candidates > 0U && cfg->max_candidates <= 8U)
        ? cfg->max_candidates
        : 4U;
    uint32_t base_c    = nanovec_ivf_suggest_nlist(base_count);
    uint32_t max_nlist = (uint32_t)(base_count / 16U);
    if (max_nlist < 1U) {
        max_nlist = 1U;
    }
    if (max_nlist > 65536U) {
        max_nlist = 65536U;
    }

    const double scales[8] = {0.5, 1.0, 2.0, 4.0, 0.25, 3.0, 6.0, 8.0};
    uint32_t     cands[8];
    uint32_t     num_cands = 0U;

    for (uint32_t s = 0U; s < 8U && num_cands < max_cands; ++s) {
        uint32_t c = (uint32_t)((double)base_c * scales[s] + 0.5);
        if (c < 1U) c = 1U;
        if (c > max_nlist) c = max_nlist;

        bool dup = false;
        for (uint32_t j = 0U; j < num_cands; ++j) {
            if (cands[j] == c) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            cands[num_cands++] = c;
        }
    }
    if (num_cands == 0U) {
        cands[num_cands++] = 1U;
    }

    /* Step 3: Evaluate each candidate C using binary search over nprobe in [1, C]. */
    nanovec_ivf_tune_result_t best;
    memset(&best, 0, sizeof(best));
    bool has_best = false;

    nanovec_ivf_train_params_t tp;
    tp.max_iters = (cfg->kmeans_iters > 0U) ? cfg->kmeans_iters : 15U;
    tp.tol       = NANOVEC_IVF_DEFAULT_TOL;
    tp.seed      = (cfg->seed != 0ULL) ? cfg->seed : NANOVEC_IVF_DEFAULT_SEED;
    tp.spherical = (cfg->metric == NANOVEC_METRIC_COSINE);

    for (uint32_t ci = 0U; ci < num_cands; ++ci) {
        uint32_t            nlist = cands[ci];
        nanovec_ivf_index_t idx;

        if (cfg->quant == NANOVEC_QUANT_SQ8) {
            st = nanovec_ivf_index_init_sq8(&idx, cfg->dim, cfg->metric, nlist, true);
        } else {
            st = nanovec_ivf_index_init(&idx, cfg->dim, cfg->metric, nlist);
        }
        if (st != NANOVEC_SUCCESS) {
            break;
        }

        st = nanovec_ivf_index_train(&idx, base_vecs, base_count, &tp, NULL);
        if (st == NANOVEC_SUCCESS) {
            st = nanovec_ivf_index_add_batch(&idx, vids, base_vecs, base_count);
        }
        if (st != NANOVEC_SUCCESS) {
            nanovec_ivf_index_destroy(&idx);
            break;
        }

        /* Binary search minimal nprobe in [1..nlist] meeting target_recall. */
        uint32_t lo       = 1U;
        uint32_t hi       = nlist;
        uint32_t best_p   = nlist;
        float    best_rec = 0.0f;
        double   best_us  = DBL_MAX;
        double   best_sr  = 1.0;
        bool     met      = false;

        while (lo <= hi) {
            uint32_t mid = lo + (hi - lo) / 2U;
            float    rec = 0.0f;
            double   us  = 0.0;
            double   sr  = 0.0;

            st = nanovec_ivf_eval_nprobe(
                &idx, query_vecs, query_count, truth_all, eff_k, mid,
                scratch_res, &rec, &us, &sr
            );
            if (st != NANOVEC_SUCCESS) {
                break;
            }

            if (rec >= cfg->target_recall) {
                met      = true;
                best_p   = mid;
                best_rec = rec;
                best_us  = us;
                best_sr  = sr;
                if (mid == 1U) {
                    break;
                }
                hi = mid - 1U;
            } else {
                if (!met && (rec > best_rec || (rec == best_rec && us < best_us))) {
                    best_p   = mid;
                    best_rec = rec;
                    best_us  = us;
                    best_sr  = sr;
                }
                lo = mid + 1U;
            }
        }

        nanovec_ivf_index_destroy(&idx);
        if (st != NANOVEC_SUCCESS) {
            break;
        }

        bool better = false;
        if (!has_best) {
            better = true;
        } else if (met && !best.target_met) {
            better = true;
        } else if (met == best.target_met) {
            if (met) {
                /* Both meet target: prefer lower latency, then lower scan ratio. */
                if (best_us < best.avg_query_us ||
                    (best_us == best.avg_query_us && best_sr < best.avg_scan_ratio)) {
                    better = true;
                }
            } else {
                /* Neither meets target: prefer higher recall, then lower latency. */
                if (best_rec > best.achieved_recall ||
                    (best_rec == best.achieved_recall && best_us < best.avg_query_us)) {
                    better = true;
                }
            }
        }

        if (better) {
            best.best_nlist      = nlist;
            best.best_nprobe     = best_p;
            best.achieved_recall = best_rec;
            best.avg_query_us    = best_us;
            best.avg_scan_ratio  = best_sr;
            best.target_met      = met;
            has_best             = true;
        }
    }

    nanovec_aligned_free(truth_all);
    nanovec_aligned_free(scratch_res);
    nanovec_aligned_free(vids);

    if (st == NANOVEC_SUCCESS && has_best) {
        *out_result = best;
    }
    return st;
}
