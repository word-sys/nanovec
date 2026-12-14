/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Barın Güzeldemirci */

#ifndef NANOVEC_INDEX_HNSW_H
#define NANOVEC_INDEX_HNSW_H

#include "core/types.h"
#include "storage/mmap.h"

#include <pthread.h>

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
 * Phase 58: Cache-optimized contiguous HNSW node layout:
 * Fixed 64-byte (1 cache line) header followed immediately at offset 64 by flat
 * 64-byte-aligned per-layer neighbor ID arrays. Every allocated node is 64B aligned
 * and served from a contiguous chunked arena to maximize spatial locality.
 */
typedef struct nanovec_hnsw_node {
    uint64_t vid;                              /* 0x00..0x07 */
    uint16_t level;                            /* 0x08..0x09 */
    uint16_t flags;                            /* 0x0A..0x0B */
    uint32_t seq_lock;                         /* 0x0C..0x0F */
    uint16_t offsets[NANOVEC_HNSW_MAX_LEVELS]; /* 0x10..0x2F */
    uint8_t  counts[NANOVEC_HNSW_MAX_LEVELS];  /* 0x30..0x3F */
    uint32_t neighbors[];                      /* 0x40.. (64B aligned!) */
} nanovec_hnsw_node_t;

NANOVEC_STATIC_ASSERT(
    sizeof(nanovec_hnsw_node_t) == NANOVEC_CACHE_LINE,
    "HNSW node header must fit in exactly 1 cache line (64 bytes)"
);
NANOVEC_STATIC_ASSERT(
    offsetof(nanovec_hnsw_node_t, neighbors) == NANOVEC_CACHE_LINE,
    "HNSW neighbors[] must start on a 64-byte cache-line boundary"
);

typedef struct nanovec_hnsw_node_chunk {
    struct nanovec_hnsw_node_chunk *next;
    size_t                          capacity;
    size_t                          used;
    uint8_t                        *base; /* 64-byte aligned contiguous backing storage */
} nanovec_hnsw_node_chunk_t;

typedef struct nanovec_hnsw_layout_stats {
    size_t   node_header_bytes;
    size_t   level0_node_bytes;
    size_t   total_node_bytes;
    size_t   total_vector_bytes;
    size_t   pool_allocated_bytes;
    uint32_t pool_chunks;
} nanovec_hnsw_layout_stats_t;

typedef struct nanovec_hnsw_id_slot {
    uint64_t vid;
    uint32_t node_id;
    uint8_t  state;
    uint8_t  _pad[3];
} nanovec_hnsw_id_slot_t;

typedef struct nanovec_hnsw_retired {
    struct nanovec_hnsw_retired *next;
    void                        *ptr;
    uint64_t                     retire_epoch;
} nanovec_hnsw_retired_t;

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

    uint8_t                   *vectors;
    nanovec_hnsw_node_t      **nodes;
    nanovec_hnsw_node_chunk_t *node_chunks;
    size_t                     total_node_bytes;
    uint8_t                   *tombstones;
    nanovec_hnsw_id_slot_t    *id_map;
    size_t                     id_map_cap;
    size_t                     id_map_tombstones;

    void                   *flat_graph_buf;
    size_t                  flat_graph_size;
    const uint64_t         *flat_node_offsets;
    nanovec_mmap_t          mmap_handle;
    bool                    owns_mmap;
    pthread_mutex_t         global_lock;
    uint64_t                gc_epoch;
    uint32_t                epoch_readers[2];
    uint32_t                id_map_seq;
    nanovec_hnsw_retired_t *retired_list;
    size_t                  retired_count;
    bool                    lock_initialized;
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

static inline void nanovec_hnsw_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

/* Per-node writer spinlock encoded in bit 0 of seq_lock (even=unlocked, odd=locked). */
static inline void nanovec_hnsw_node_lock(nanovec_hnsw_node_t *node) {
    for (;;) {
        uint32_t seq = __atomic_load_n(&node->seq_lock, __ATOMIC_RELAXED);
        if ((seq & 1U) == 0U) {
            if (__atomic_compare_exchange_n(
                    &node->seq_lock, &seq, seq + 1U,
                    false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED
                )) {
                return;
            }
        }
        nanovec_hnsw_cpu_relax();
    }
}

static inline void nanovec_hnsw_node_unlock(nanovec_hnsw_node_t *node) {
    uint32_t seq = __atomic_load_n(&node->seq_lock, __ATOMIC_RELAXED);
    __atomic_store_n(&node->seq_lock, seq + 1U, __ATOMIC_RELEASE);
}

/* Lock-free atomic seqlock snapshot of a node's neighbor list on a given layer. */
static inline uint16_t nanovec_hnsw_read_neighbors_seq(
    const nanovec_hnsw_node_t *node,
    uint16_t                   level,
    uint32_t                  *out_buf,
    uint16_t                   buf_cap
) {
    if (NANOVEC_UNLIKELY(node == NULL || level > node->level || out_buf == NULL || buf_cap == 0U)) {
        return 0U;
    }
    const uint32_t *src = node->neighbors + node->offsets[level];
    for (;;) {
        uint32_t s1 = __atomic_load_n(&node->seq_lock, __ATOMIC_ACQUIRE);
        if ((s1 & 1U) != 0U) {
            nanovec_hnsw_cpu_relax();
            continue;
        }
        uint16_t deg = __atomic_load_n(&node->counts[level], __ATOMIC_RELAXED);
        if (deg > buf_cap) {
            deg = buf_cap;
        }
        for (uint16_t i = 0U; i < deg; ++i) {
            out_buf[i] = __atomic_load_n(&src[i], __ATOMIC_RELAXED);
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t s2 = __atomic_load_n(&node->seq_lock, __ATOMIC_RELAXED);
        if (s1 == s2) {
            return deg;
        }
    }
}

static inline bool nanovec_hnsw_is_tombstone(const nanovec_hnsw_t *hnsw, uint32_t node_id) {
    if (NANOVEC_UNLIKELY(hnsw == NULL)) {
        return false;
    }
    uint32_t ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(node_id >= ncnt)) {
        return false;
    }
    const uint8_t *tombs = __atomic_load_n(&hnsw->tombstones, __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(tombs == NULL)) {
        return false;
    }
    uint8_t byte = __atomic_load_n(&tombs[node_id >> 3], __ATOMIC_RELAXED);
    return ((byte >> (node_id & 7U)) & 1U) != 0U;
}

static inline const void *nanovec_hnsw_get_vector(const nanovec_hnsw_t *hnsw, uint32_t node_id) {
    if (NANOVEC_UNLIKELY(hnsw == NULL)) {
        return NULL;
    }
    uint32_t ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(node_id >= ncnt)) {
        return NULL;
    }
    const uint8_t *vecs = __atomic_load_n(&hnsw->vectors, __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(vecs == NULL)) {
        return NULL;
    }
    return vecs + (size_t)node_id * hnsw->vec_stride_bytes;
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

/* Phase 58: Cache Prefetch & Memory Layout Telemetry */
void nanovec_hnsw_prefetch_node(const nanovec_hnsw_t *hnsw, uint32_t node_id);
void nanovec_hnsw_layout_stats(
    const nanovec_hnsw_t        *hnsw,
    nanovec_hnsw_layout_stats_t *out_stats
);

/* Phase 59: Distance Helpers & Greedy Single-Path Upper-Layer Routing */
float nanovec_hnsw_node_dist(
    const nanovec_hnsw_t *hnsw,
    const void           *query,
    uint32_t              node_id
);

float nanovec_hnsw_pair_dist(
    const nanovec_hnsw_t *hnsw,
    uint32_t              a_id,
    uint32_t              b_id
);

uint32_t nanovec_hnsw_greedy_layer(
    const nanovec_hnsw_t *hnsw,
    const void           *query,
    uint32_t              entry_id,
    uint16_t              level,
    float                *io_best_dist,
    uint32_t             *out_hops
);

nanovec_status_t nanovec_hnsw_greedy_descend(
    const nanovec_hnsw_t *hnsw,
    const void           *query,
    uint16_t              target_level,
    uint32_t             *out_entry_id,
    float                *out_entry_dist,
    uint32_t             *out_total_hops
);

/* Phase 60: Multi-Candidate Beam Search on Layer 0 (and general layer search) */
typedef struct nanovec_hnsw_candidate {
    uint32_t node_id;
    float    distance;
} nanovec_hnsw_candidate_t;

typedef struct nanovec_hnsw_search_stats {
    uint32_t upper_hops;  /* Greedy routing hops across upper layers */
    uint32_t layer0_hops; /* Candidate expansions on base layer 0 */
    uint32_t dist_evals;  /* Distance evaluations during beam search */
} nanovec_hnsw_search_stats_t;

nanovec_status_t nanovec_hnsw_search_layer(
    const nanovec_hnsw_t     *hnsw,
    const void               *query,
    uint32_t                  entry_id,
    float                     entry_dist,
    uint16_t                  level,
    uint32_t                  ef,
    bool                      filter_tombstones,
    nanovec_hnsw_candidate_t *out_candidates,
    size_t                    max_candidates,
    size_t                   *out_count,
    uint32_t                 *out_hops,
    uint32_t                 *out_dist_evals
);

nanovec_status_t nanovec_hnsw_search(
    const nanovec_hnsw_t        *hnsw,
    const void                  *query,
    uint32_t                     top_k,
    uint32_t                     ef_search,
    nanovec_result_t            *out_results,
    size_t                      *out_count,
    nanovec_hnsw_search_stats_t *out_stats
);

/* Phase 61: Heuristic Neighbor Selection with Directional Diversity */
nanovec_status_t nanovec_hnsw_select_neighbors_heuristic(
    const nanovec_hnsw_t           *hnsw,
    uint32_t                        base_id,
    const nanovec_hnsw_candidate_t *candidates,
    size_t                          cand_count,
    uint16_t                        max_neighbors,
    bool                            keep_pruned,
    uint32_t                       *out_selected,
    uint16_t                       *out_count
);

/* Phase 62: Concurrent-Safe Bidirectional Edge Insertion & Graph Build */
nanovec_status_t nanovec_hnsw_register_node_deferred(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    const void     *vec,
    uint16_t        level,
    uint32_t       *out_node_id,
    uint32_t       *out_old_ep,
    int32_t        *out_old_max_level
);

nanovec_status_t nanovec_hnsw_insert(
    nanovec_hnsw_t *hnsw,
    nanovec_vid_t   vid,
    const void     *vec
);

nanovec_status_t nanovec_hnsw_insert_batch_mt(
    nanovec_hnsw_t      *hnsw,
    const nanovec_vid_t *vids,
    const void          *vecs,
    size_t               count,
    uint32_t             num_threads
);

/* Phase 63: Edge Degree Saturation & Dynamic Heuristic Neighbor List Pruning */
nanovec_status_t nanovec_hnsw_connect_with_prune(
    nanovec_hnsw_t *hnsw,
    uint32_t        src_id,
    uint32_t        dst_id,
    uint16_t        level
);

/* Phase 64: Lock-Free Read Traversal Concurrency & Epoch-Based Reclamation */
uint64_t         nanovec_hnsw_read_enter(const nanovec_hnsw_t *hnsw);
void             nanovec_hnsw_read_exit(const nanovec_hnsw_t *hnsw, uint64_t token);
size_t           nanovec_hnsw_reclaim(nanovec_hnsw_t *hnsw);
uint32_t         nanovec_hnsw_node_count(const nanovec_hnsw_t *hnsw);
uint32_t         nanovec_hnsw_live_count(const nanovec_hnsw_t *hnsw);
nanovec_status_t nanovec_hnsw_get_vector_by_vid(
    const nanovec_hnsw_t *hnsw,
    nanovec_vid_t         vid,
    void                 *out_vec
);

/* Phase 65: Contiguous Serialization of HNSW Graphs (.nvec / HSWG) */
#define NANOVEC_HNSW_SER_MAGIC       0x47575348U /* "HSWG" little-endian */
#define NANOVEC_HNSW_SER_VERSION     1U
#define NANOVEC_HNSW_SER_HDR_SIZE    192U
#define NANOVEC_HNSW_SER_HAS_VECTORS (1U << 0)

typedef struct NANOVEC_PACKED nanovec_hnsw_ser_header {
    uint32_t magic;
    uint16_t version;
    uint16_t dim;
    uint16_t metric;
    uint16_t m;
    uint16_t m_max0;
    uint16_t flags;
    uint32_t ef_construction;
    uint32_t ef_search;
    uint32_t entry_point;
    int32_t  max_level;
    uint32_t node_count;
    uint32_t live_count;
    uint64_t total_bytes;
    uint64_t vectors_offset;
    uint64_t tombstones_offset;
    uint64_t node_offsets_offset;
    uint64_t nodes_data_offset;
    uint32_t payload_crc32;
    uint32_t header_crc32;
    uint64_t rng_state;
    uint32_t layer_counts[NANOVEC_HNSW_MAX_LEVELS];
    uint8_t  reserved[32];
} nanovec_hnsw_ser_header_t;

NANOVEC_STATIC_ASSERT(
    sizeof(nanovec_hnsw_ser_header_t) == NANOVEC_HNSW_SER_HDR_SIZE,
    "HNSW serialized header must be 192 bytes (3 cache lines)"
);

size_t nanovec_hnsw_serialized_size(const nanovec_hnsw_t *hnsw, bool include_vectors);

nanovec_status_t nanovec_hnsw_serialize(
    const nanovec_hnsw_t *hnsw,
    bool                  include_vectors,
    void                 *out_buf,
    size_t                buf_cap,
    size_t               *out_written
);

nanovec_status_t nanovec_hnsw_deserialize(
    const void     *buf,
    size_t          buf_size,
    const void     *external_vectors,
    size_t          external_vectors_bytes,
    nanovec_hnsw_t *out_hnsw
);

nanovec_status_t nanovec_hnsw_save_nvec(const nanovec_hnsw_t *hnsw, const char *path);
nanovec_status_t nanovec_hnsw_load_nvec(const char *path, nanovec_hnsw_t *out_hnsw);

/* Phase 66: Zero-Copy Deserialization via Pointer Overlay */
static inline bool nanovec_hnsw_is_overlaid(const nanovec_hnsw_t *hnsw) {
    return hnsw != NULL && hnsw->initialized && !hnsw->owns_mem &&
           hnsw->flat_graph_buf != NULL;
}

static inline const nanovec_hnsw_node_t *nanovec_hnsw_get_node(
    const nanovec_hnsw_t *hnsw,
    uint32_t              node_id
) {
    if (NANOVEC_UNLIKELY(hnsw == NULL)) {
        return NULL;
    }
    uint32_t ncnt = __atomic_load_n(&hnsw->node_count, __ATOMIC_ACQUIRE);
    if (NANOVEC_UNLIKELY(node_id >= ncnt)) {
        return NULL;
    }
    nanovec_hnsw_node_t *const *nodes = __atomic_load_n(&hnsw->nodes, __ATOMIC_ACQUIRE);
    if (NANOVEC_LIKELY(nodes != NULL)) {
        return __atomic_load_n(&nodes[node_id], __ATOMIC_ACQUIRE);
    }
    if (hnsw->flat_graph_buf != NULL && hnsw->flat_node_offsets != NULL) {
        uint64_t off = nanovec_le64toh(hnsw->flat_node_offsets[node_id]);
        if (NANOVEC_UNLIKELY(
                off < NANOVEC_HNSW_SER_HDR_SIZE ||
                (off & (NANOVEC_CACHE_LINE - 1U)) != 0ULL ||
                off > (uint64_t)hnsw->flat_graph_size ||
                sizeof(nanovec_hnsw_node_t) > hnsw->flat_graph_size - (size_t)off
            )) {
            return NULL;
        }
        const nanovec_hnsw_node_t *nd = (const nanovec_hnsw_node_t *)(const void *)(
            (const uint8_t *)hnsw->flat_graph_buf + (size_t)off
        );
        if (NANOVEC_UNLIKELY(nd->level >= NANOVEC_HNSW_MAX_LEVELS)) {
            return NULL;
        }
        size_t need = sizeof(nanovec_hnsw_node_t) +
                      ((size_t)hnsw->m_max0 + (size_t)nd->level * (size_t)hnsw->m) *
                      sizeof(uint32_t);
        if (NANOVEC_UNLIKELY(need > hnsw->flat_graph_size - (size_t)off)) {
            return NULL;
        }
        return nd;
    }
    return NULL;
}

nanovec_status_t nanovec_hnsw_overlay(
    const void     *buf,
    size_t          buf_size,
    const void     *external_vectors,
    size_t          external_vectors_bytes,
    bool            verify_payload_crc,
    nanovec_hnsw_t *out_hnsw
);

nanovec_status_t nanovec_hnsw_attach_mmap(
    const nanovec_mmap_t *map,
    bool                  verify_payload_crc,
    nanovec_hnsw_t       *out_hnsw
);

nanovec_status_t nanovec_hnsw_open_mmap(
    const char     *path,
    bool            verify_payload_crc,
    nanovec_hnsw_t *out_hnsw
);

#endif /* NANOVEC_INDEX_HNSW_H */
