// Sparse Selective Copy-Engine DMA v4 for GB300 Hot-HBM / Cold-LPDDR5X MoE.
//
// Upgrades v3 (`sparse_batch_dma_v3.cu`) with a SINGLE-PASS FUSED CUDA KERNEL
// (`fused_remap_presence_cold_mask_kernel`) that fuses TEN separate PyTorch/CUDA
// ops per layer (400 kernels/step across 40 layers!) into ONE 2-3 us shared-memory
// kernel with ZERO int64 intermediate buffers:
//   1. int32/int64 topk_ids read + clamp(-1, E-1) + +1
//   2. Shared-memory inv_perm_padded[385] gather -> mapped_ids (int32)
//   3. Shared-memory 385-bit distinct presence bitmask -> live_counts[0..384] += 1
//   4. Shared-memory 256-bit active cold bitmask -> coherent pinned_buf + gpu_seq publish
//
// Preserves 100% of v3 API including 40/40 wrap-around L39->L0 Ping-Pong Predictive
// Cold-Weight Prefetch + Exact Bit-Identical Fallback.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <atomic>

static constexpr int MAX_LAYERS = 64;
static constexpr int MAX_EXPERTS = 384;

struct RemapScratch {
    unsigned int seen[16];        // 13 u32 used (416 bits >= 385)
    unsigned long long mask[4];   // 256 bits cold mask
    unsigned int arrive;          // atomic CTA arrival counter
};
__device__ RemapScratch g_remap_scratch;

template <typename InT>
__global__ void fused_remap_presence_cold_mask_multi_kernel(
    const InT* __restrict__ topk_ids,
    const int32_t* __restrict__ inv_perm_pad,
    int32_t* __restrict__ mapped_ids,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* __restrict__ live_counts,
    uint64_t* __restrict__ pinned_buf,
    uint64_t* __restrict__ gpu_seq,
    unsigned int* __restrict__ prev_seen_bits,
    const uint8_t* __restrict__ pad_mask,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    __shared__ int32_t s_inv[MAX_EXPERTS + 1];
    __shared__ unsigned int s_seen[16];
    __shared__ unsigned long long smask[4];
    __shared__ int s_is_last;

    const int table_len = num_experts + 1;
    for (int e = threadIdx.x; e < table_len; e += blockDim.x) {
        s_inv[e] = inv_perm_pad[e];
    }
    if (threadIdx.x < 13) {
        s_seen[threadIdx.x] = 0U;
    }
    if (threadIdx.x < 4) {
        smask[threadIdx.x] = 0ULL;
    }
    __syncthreads();

    const bool do_counts = (live_counts != nullptr);
    const bool do_cold = (pinned_buf != nullptr);

    const int stride = gridDim.x * blockDim.x;
    bool handled_v4 = false;
    if constexpr (sizeof(InT) == 8) {
        if (top_k == 6 &&
            (num_elems % 6 == 0) &&
            (((uintptr_t)topk_ids & 15u) == 0u) &&
            (((uintptr_t)mapped_ids & 7u) == 0u)) {
            handled_v4 = true;
            int const num_toks = num_elems / 6;
            const longlong2* in2 = reinterpret_cast<const longlong2*>(topk_ids);
            int2* out2 = reinterpret_cast<int2*>(mapped_ids);
            for (int tok = blockIdx.x * blockDim.x + threadIdx.x; tok < num_toks; tok += stride) {
                int const base = tok * 3;
                if (pad_mask != nullptr && pad_mask[tok] != 0u) {
                    int2 const neg = make_int2(-1, -1);
                    out2[base + 0] = neg;
                    out2[base + 1] = neg;
                    out2[base + 2] = neg;
                    continue;
                }
                longlong2 const a0 = in2[base + 0];
                longlong2 const a1 = in2[base + 1];
                longlong2 const a2 = in2[base + 2];
                int64_t const vals[6] = {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y};
                int32_t res[6];
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    int64_t r = vals[j];
                    int clamped = (r < -1) ? -1 : ((r >= (int64_t)num_experts) ? (num_experts - 1) : (int)r);
                    int idx = clamped + 1;
                    int32_t m = s_inv[idx];
                    res[j] = m;
                    if (do_counts) {
                        unsigned int const bit = 1U << (idx & 31);
                        if ((s_seen[idx >> 5] & bit) == 0U) {
                            atomicOr(&s_seen[idx >> 5], bit);
                        }
                    }
                    if (do_cold && m >= num_hot) {
                        int c = m - num_hot;
                        if (c < num_cold) {
                            unsigned long long const cbit = 1ULL << (c & 63);
                            if ((smask[c >> 6] & cbit) == 0ULL) {
                                atomicOr(&smask[c >> 6], cbit);
                            }
                        }
                    }
                }
                out2[base + 0] = make_int2(res[0], res[1]);
                out2[base + 1] = make_int2(res[2], res[3]);
                out2[base + 2] = make_int2(res[4], res[5]);
            }
        }
    } else if constexpr (sizeof(InT) == 4) {
        if (pad_mask == nullptr &&
            (num_elems & 3) == 0 &&
            (((uintptr_t)topk_ids & 15u) == 0u) &&
            (((uintptr_t)mapped_ids & 15u) == 0u)) {
            handled_v4 = true;
            int const num_v4 = num_elems >> 2;
            const int4* in4 = reinterpret_cast<const int4*>(topk_ids);
            int4* out4 = reinterpret_cast<int4*>(mapped_ids);
            for (int vi = blockIdx.x * blockDim.x + threadIdx.x; vi < num_v4; vi += stride) {
                int4 const raw4 = in4[vi];
                int32_t vals[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
                int32_t res[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int r = vals[j];
                    int clamped = (r < -1) ? -1 : ((r >= num_experts) ? (num_experts - 1) : r);
                    int idx = clamped + 1;
                    int32_t m = s_inv[idx];
                    res[j] = m;
                    if (do_counts) {
                        unsigned int const bit = 1U << (idx & 31);
                        if ((s_seen[idx >> 5] & bit) == 0U) {
                            atomicOr(&s_seen[idx >> 5], bit);
                        }
                    }
                    if (do_cold && m >= num_hot) {
                        int c = m - num_hot;
                        if (c < num_cold) {
                            unsigned long long const cbit = 1ULL << (c & 63);
                            if ((smask[c >> 6] & cbit) == 0ULL) {
                                atomicOr(&smask[c >> 6], cbit);
                            }
                        }
                    }
                }
                out4[vi] = make_int4(res[0], res[1], res[2], res[3]);
            }
        }
    }
    if (!handled_v4) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += stride) {
            if (pad_mask != nullptr) {
                int const tok = (top_k == 6) ? (i / 6) : (i / top_k);
                if (pad_mask[tok] != 0u) {
                    mapped_ids[i] = -1;
                    continue;
                }
            }
            int64_t raw = (int64_t)topk_ids[i];
            int clamped = (raw < -1) ? -1 : ((raw >= num_experts) ? (num_experts - 1) : (int)raw);
            int idx = clamped + 1;
            int32_t m = s_inv[idx];
            mapped_ids[i] = m;
            if (do_counts) {
                unsigned int const bit = 1U << (idx & 31);
                if ((s_seen[idx >> 5] & bit) == 0U) {
                    atomicOr(&s_seen[idx >> 5], bit);
                }
            }
            if (do_cold && m >= num_hot) {
                int c = m - num_hot;
                if (c < num_cold) {
                    unsigned long long const cbit = 1ULL << (c & 63);
                    if ((smask[c >> 6] & cbit) == 0ULL) {
                        atomicOr(&smask[c >> 6], cbit);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (do_counts && threadIdx.x < 13 && s_seen[threadIdx.x] != 0U) {
        atomicOr(&g_remap_scratch.seen[threadIdx.x], s_seen[threadIdx.x]);
    }
    if (do_cold && threadIdx.x < 4 && smask[threadIdx.x] != 0ULL) {
        atomicOr(&g_remap_scratch.mask[threadIdx.x], smask[threadIdx.x]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence();
        unsigned int arrived = atomicAdd(&g_remap_scratch.arrive, 1U) + 1U;
        s_is_last = (arrived == (unsigned int)gridDim.x) ? 1 : 0;
    }
    __syncthreads();

    if (!s_is_last) {
        return;
    }

    // Last arriving CTA atomically reads L2-coherent union AND resets scratch to 0!
    if (threadIdx.x < 13) {
        s_seen[threadIdx.x] = do_counts ? atomicExch(&g_remap_scratch.seen[threadIdx.x], 0U) : 0U;
    }
    if (threadIdx.x < 4) {
        smask[threadIdx.x] = do_cold ? atomicExch(&g_remap_scratch.mask[threadIdx.x], 0ULL) : 0ULL;
    }
    if (threadIdx.x == 0) {
        atomicExch(&g_remap_scratch.arrive, 0U);
    }
    __syncthreads();

    if (do_counts) {
        if (prev_seen_bits != nullptr) {
            if (threadIdx.x < 13) {
                unsigned int const cur = s_seen[threadIdx.x];
                unsigned int const prev = prev_seen_bits[threadIdx.x];
                prev_seen_bits[threadIdx.x] = cur;
                s_seen[threadIdx.x] = cur | prev;
            }
            __syncthreads();
        }
        for (int e = threadIdx.x; e < table_len; e += blockDim.x) {
            if ((s_seen[e >> 5] >> (e & 31)) & 1U) {
                live_counts[e] += 1;
            }
        }
    }
    if (do_cold && threadIdx.x == 0) {
        pinned_buf[0] = (uint64_t)smask[0];
        pinned_buf[1] = (uint64_t)smask[1];
        pinned_buf[2] = (uint64_t)smask[2];
        pinned_buf[3] = (uint64_t)smask[3];
        __threadfence_system();
        uint64_t next_seq = (*gpu_seq) + 1ULL;
        *gpu_seq = next_seq;
        *((volatile uint64_t*)&pinned_buf[4]) = next_seq;
    }
}

template <typename InT>
__global__ void fused_remap_presence_cold_mask_kernel(
    const InT* __restrict__ topk_ids,
    const int32_t* __restrict__ inv_perm_pad,
    int32_t* __restrict__ mapped_ids,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* __restrict__ live_counts,
    uint64_t* __restrict__ pinned_buf,
    uint64_t* __restrict__ gpu_seq,
    unsigned int* __restrict__ prev_seen_bits,
    const uint8_t* __restrict__ pad_mask,
    int top_k
) {
    __shared__ int32_t s_inv[MAX_EXPERTS + 1];
    __shared__ unsigned int s_seen[(MAX_EXPERTS + 32) / 32];  // 13 u32 = 416 bits >= 385
    __shared__ unsigned long long smask[4];

    const int table_len = num_experts + 1;
    for (int e = threadIdx.x; e < table_len; e += blockDim.x) {
        s_inv[e] = inv_perm_pad[e];
    }
    if (threadIdx.x < 13) {
        s_seen[threadIdx.x] = 0U;
    }
    if (threadIdx.x < 4) {
        smask[threadIdx.x] = 0ULL;
    }
    __syncthreads();

    const bool do_counts = (live_counts != nullptr);
    const bool do_cold = (pinned_buf != nullptr);

    for (int i = threadIdx.x; i < num_elems; i += blockDim.x) {
        if (pad_mask != nullptr) {
            int const tok = (top_k == 6) ? (i / 6) : (i / top_k);
            if (pad_mask[tok] != 0u) {
                mapped_ids[i] = -1;
                continue;
            }
        }
        int64_t raw = (int64_t)topk_ids[i];
        int clamped = (raw < -1) ? -1 : ((raw >= num_experts) ? (num_experts - 1) : (int)raw);
        int idx = clamped + 1;
        int32_t m = s_inv[idx];
        mapped_ids[i] = m;
        if (do_counts) {
            unsigned int const bit = 1U << (idx & 31);
            if ((s_seen[idx >> 5] & bit) == 0U) {
                atomicOr(&s_seen[idx >> 5], bit);
            }
        }
        if (do_cold && m >= num_hot) {
            int c = m - num_hot;
            if (c < num_cold) {
                unsigned long long const cbit = 1ULL << (c & 63);
                if ((smask[c >> 6] & cbit) == 0ULL) {
                    atomicOr(&smask[c >> 6], cbit);
                }
            }
        }
    }
    __syncthreads();

    if (do_counts) {
        if (prev_seen_bits != nullptr) {
            if (threadIdx.x < 13) {
                unsigned int const cur = s_seen[threadIdx.x];
                unsigned int const prev = prev_seen_bits[threadIdx.x];
                prev_seen_bits[threadIdx.x] = cur;
                s_seen[threadIdx.x] = cur | prev;
            }
            __syncthreads();
        }
        for (int e = threadIdx.x; e < table_len; e += blockDim.x) {
            if ((s_seen[e >> 5] >> (e & 31)) & 1U) {
                live_counts[e] += 1;
            }
        }
    }
    if (do_cold && threadIdx.x == 0) {
        pinned_buf[0] = (uint64_t)smask[0];
        pinned_buf[1] = (uint64_t)smask[1];
        pinned_buf[2] = (uint64_t)smask[2];
        pinned_buf[3] = (uint64_t)smask[3];
        __threadfence_system();
        uint64_t next_seq = (*gpu_seq) + 1ULL;
        *gpu_seq = next_seq;
        *((volatile uint64_t*)&pinned_buf[4]) = next_seq;
    }
}

__global__ void compute_cold_mask_kernel(
    const int32_t* __restrict__ mapped_ids,
    int num_elems,
    int num_hot,
    int num_cold,
    uint64_t* __restrict__ pinned_buf,  // [0..3]=bitmask, [4]=published_seq
    uint64_t* __restrict__ gpu_seq      // 1-element device counter
) {
    __shared__ unsigned long long smask[4];
    if (threadIdx.x < 4) {
        smask[threadIdx.x] = 0ULL;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < num_elems; i += blockDim.x) {
        int id = mapped_ids[i];
        if (id >= num_hot) {
            int c = id - num_hot;
            if (c < num_cold) {
                atomicOr(&smask[c >> 6], 1ULL << (c & 63));
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        pinned_buf[0] = (uint64_t)smask[0];
        pinned_buf[1] = (uint64_t)smask[1];
        pinned_buf[2] = (uint64_t)smask[2];
        pinned_buf[3] = (uint64_t)smask[3];
        __threadfence_system();
        uint64_t next_seq = (*gpu_seq) + 1ULL;
        *gpu_seq = next_seq;
        *((volatile uint64_t*)&pinned_buf[4]) = next_seq;
    }
}

static inline int build_runs_and_submit(
    const uint64_t m[4],
    int num_cold,
    int max_experts,  // 0 = unlimited
    const uint8_t* const t_src[4],
    uint8_t* const t_dst[4],
    const size_t t_str[4],
    cudaStream_t dma_stream,
    cudaEvent_t wait_free_ev,  // nullptr if already waited
    uint64_t sent_mask_out[4]  // optional: exact bitmask submitted
) {
    int runs_s[128];
    int runs_len[128];
    int n_runs = 0;
    int n_active = 0;
    uint64_t sent[4] = {0ULL, 0ULL, 0ULL, 0ULL};

    int e = 0;
    while (e < num_cold) {
        uint64_t word = m[e >> 6] >> (e & 63);
        if (word == 0ULL) {
            e = ((e >> 6) + 1) << 6;
            continue;
        }
        int skip = __builtin_ctzll(word);
        e += skip;
        if (e >= num_cold) break;
        int start = e;
        while (e < num_cold && ((m[e >> 6] >> (e & 63)) & 1ULL)) {
            if (max_experts > 0 && (n_active + (e - start)) >= max_experts) {
                break;
            }
            sent[e >> 6] |= (1ULL << (e & 63));
            e++;
        }
        int len = e - start;
        if (len > 0) {
            runs_s[n_runs] = start;
            runs_len[n_runs] = len;
            n_active += len;
            n_runs++;
        }
        if (max_experts > 0 && n_active >= max_experts) {
            break;
        }
    }

    if (sent_mask_out != nullptr) {
        for (int w = 0; w < 4; ++w) sent_mask_out[w] = sent[w];
    }
    if (n_active == 0) return 0;

    void* dsts[512];
    const void* srcs[512];
    size_t sizes[512];
    size_t count = 0;

    for (int t = 0; t < 4; ++t) {
        for (int r = 0; r < n_runs; ++r) {
            size_t off = (size_t)runs_s[r] * t_str[t];
            size_t len = (size_t)runs_len[r] * t_str[t];
            dsts[count] = (void*)(t_dst[t] + off);
            srcs[count] = (const void*)(t_src[t] + off);
            sizes[count] = len;
            count++;
        }
    }

    cudaError_t err;
    if (wait_free_ev != nullptr) {
        err = cudaStreamWaitEvent(dma_stream, wait_free_ev, 0);
        if (err != cudaSuccess) return -(int)err;
    }

    cudaMemcpyAttributes attr = {};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attr_idx = 0;
    err = cudaMemcpyBatchAsync(dsts, srcs, sizes, count, &attr, &attr_idx, 1, dma_stream);
    if (err != cudaSuccess) return -(int)err;

    return n_active;
}

static inline int popcount4(const uint64_t m[4]) {
    return __builtin_popcountll(m[0]) + __builtin_popcountll(m[1]) +
           __builtin_popcountll(m[2]) + __builtin_popcountll(m[3]);
}

struct PredLayerInfo {
    int registered;
    int layer_idx;
    int num_cold;
    int dma_slot;
    int pred_eligible;
    const uint8_t* src[4];
    uint8_t* dst[4];
    size_t stride[4];
    cudaStream_t dma_stream;
    cudaEvent_t slot_free_ev;
    cudaEvent_t dma_done_ev;
    cudaEvent_t pred_done_ev;
    uint64_t hist0[4];
    uint64_t hist1[4];
    uint64_t hist2[4];
    uint64_t prefetched_mask[4];
    int has_prefetch;
    uint64_t prefetch_gen;
    uint64_t gen;
    int last_ce_busy;
    int ce_busy_ema; // fixed-point 0..1024 per-layer CE backpressure EMA (Mode 10)
};

static PredLayerInfo g_layers[MAX_LAYERS];
static int g_pred_mode = 0;       // 0=off, 1=prev_step, 2=2step_intersect, 5=sat_thresh, 6=hw_ce_backpressure, 7=m_gated_hybrid, 9=3tier_late_s3, 10=per_layer_deadline
static int g_mode9_s3_thresh = 84; // Mode 9: n_h0 >= this uses strict 3-step hist0&hist1&hist2 (~98.5% prec!)
static int g_m10_enc_thresh = 66;  // Mode 10: encoder layer n_h0 threshold for hist0&hist1
static int g_m10_dec_thresh = 72;  // Mode 10: decoder layer n_h0 threshold for hist0&hist1
static int g_m10_ema_thresh = 256; // Mode 10: per-layer ce_busy_ema (>=256/1024 = 25%) trigger for hist0&hist1
static uint64_t g_stat_m10_s2 = 0;
static int g_pred_max_exp = 48;   // cap predicted experts per layer (or sat_thresh for modes 5/6/7)
static int g_pred_min_hist = 4;   // skip predictive prefetch when tiny (low-C)
static int g_ce_busy_streak = 0;  // saturating counter of consecutive CE-backpressured layers (modes 6/7)
static int g_cur_batch_m = 0;     // current step M_route (set at L0 for Mode 7!)
static int g_mode7_full_m = 7680; // Mode 7 threshold: >= uses pure Mode-5, < uses Mode-6 drain!
static int g_defer_l0_to_sampler = 0; // DSV41_PRED_DEFER_L0_TO_SAMPLER=1: defer L39->L0 prefetch until lm_head CE DMA finishes!
static int g_deferred_l0_pending = 0;
static uint64_t g_deferred_l0_pred[4] = {0ULL, 0ULL, 0ULL, 0ULL};
static int g_deferred_l0_cap = 0;
static uint64_t g_stat_calls = 0;
static uint64_t g_stat_actual = 0;
static uint64_t g_stat_pred_sent = 0;
static uint64_t g_stat_pred_hits = 0;
static uint64_t g_stat_delta = 0;
static uint64_t g_stat_ce_busy = 0;
static uint64_t g_stat_m3_strict = 0;
static int g_wave1_min_delta = 0;       // DSV41_WAVE1_MIN_DELTA: >0 enables G182 Wave-1 Cold-Ready overlap!
static int g_wave1_min_hits = 16;       // DSV41_WAVE1_MIN_HITS: minimum ready pred hits to split
static int g_wave1_last_active = 0;     // 1 when last run_layer_sparse_dma deferred dma_done_ev for Wave-1
static uint64_t g_wave1_last_hits[4] = {0ULL, 0ULL, 0ULL, 0ULL};
static uint64_t g_stat_w1_triggered = 0;

struct SparseColdCtx {
    uint64_t* pinned_buf;
    uint64_t* last_seen_seq;
    int num_cold;
    int layer_idx;
    const uint8_t* src[4];
    uint8_t* dst[4];
    size_t stride[4];
    cudaStream_t dma_stream;
    cudaEvent_t slot_free_ev;
    cudaEvent_t dma_done_ev;
};

extern "C" {

int launch_fused_remap_presence_cold_mask_union_pad_i32(
    const int32_t* topk_ids,
    const int32_t* inv_perm_pad,
    int32_t* mapped_ids,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* live_counts,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    unsigned int* prev_seen_bits,
    const uint8_t* pad_mask,
    int top_k,
    void* main_stream_ptr
) {
    if (num_experts <= 0 || num_experts > MAX_EXPERTS) {
        return (int)cudaErrorInvalidValue;
    }
    if (pinned_buf != nullptr && gpu_seq == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (top_k <= 0) top_k = 6;
    cudaStream_t stream = (cudaStream_t)main_stream_ptr;
    if (num_elems >= 4096) {
        int blocks;
        if (top_k == 6 && (num_elems % 6 == 0)) {
            int const num_toks = num_elems / 6;
            blocks = (num_toks + 255) / 256;
            if (blocks > 48) blocks = 48;
            if (blocks < 2) blocks = 2;
        } else {
            blocks = (num_elems + 4095) / 4096;
            if (blocks > 16) blocks = 16;
            if (blocks < 2) blocks = 2;
        }
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((unsigned int)blocks, 1, 1);
        cfg.blockDim = dim3(256, 1, 1);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return (int)cudaLaunchKernelEx(
            &cfg, fused_remap_presence_cold_mask_multi_kernel<int32_t>,
            topk_ids, inv_perm_pad, mapped_ids, num_elems, num_experts,
            num_hot, num_cold, live_counts, pinned_buf, gpu_seq, prev_seen_bits,
            pad_mask, top_k
        );
    } else {
        fused_remap_presence_cold_mask_kernel<int32_t><<<1, 256, 0, stream>>>(
            topk_ids, inv_perm_pad, mapped_ids, num_elems, num_experts,
            num_hot, num_cold, live_counts, pinned_buf, gpu_seq, prev_seen_bits,
            pad_mask, top_k
        );
    }
    return (int)cudaGetLastError();
}

int launch_fused_remap_presence_cold_mask_union_i32(
    const int32_t* topk_ids,
    const int32_t* inv_perm_pad,
    int32_t* mapped_ids,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* live_counts,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    unsigned int* prev_seen_bits,
    void* main_stream_ptr
) {
    return launch_fused_remap_presence_cold_mask_union_pad_i32(
        topk_ids, inv_perm_pad, mapped_ids, num_elems, num_experts,
        num_hot, num_cold, live_counts, pinned_buf, gpu_seq, prev_seen_bits,
        nullptr, 6, main_stream_ptr
    );
}

int launch_fused_remap_presence_cold_mask_i32(
    const int32_t* topk_ids,
    const int32_t* inv_perm_pad,
    int32_t* mapped_ids,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* live_counts,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    void* main_stream_ptr
) {
    return launch_fused_remap_presence_cold_mask_union_i32(
        topk_ids, inv_perm_pad, mapped_ids, num_elems, num_experts,
        num_hot, num_cold, live_counts, pinned_buf, gpu_seq, nullptr, main_stream_ptr
    );
}

int launch_fused_remap_presence_cold_mask_union_pad_i64(
    const int64_t* topk_ids,
    const int32_t* inv_perm_pad,
    int32_t* mapped_ids,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* live_counts,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    unsigned int* prev_seen_bits,
    const uint8_t* pad_mask,
    int top_k,
    void* main_stream_ptr
) {
    if (num_experts <= 0 || num_experts > MAX_EXPERTS) {
        return (int)cudaErrorInvalidValue;
    }
    if (pinned_buf != nullptr && gpu_seq == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (top_k <= 0) top_k = 6;
    cudaStream_t stream = (cudaStream_t)main_stream_ptr;
    if (num_elems >= 4096) {
        int blocks;
        if (top_k == 6 && (num_elems % 6 == 0)) {
            int const num_toks = num_elems / 6;
            blocks = (num_toks + 255) / 256;
            if (blocks > 48) blocks = 48;
            if (blocks < 2) blocks = 2;
        } else {
            blocks = (num_elems + 4095) / 4096;
            if (blocks > 16) blocks = 16;
            if (blocks < 2) blocks = 2;
        }
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((unsigned int)blocks, 1, 1);
        cfg.blockDim = dim3(256, 1, 1);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return (int)cudaLaunchKernelEx(
            &cfg, fused_remap_presence_cold_mask_multi_kernel<int64_t>,
            topk_ids, inv_perm_pad, mapped_ids, num_elems, num_experts,
            num_hot, num_cold, live_counts, pinned_buf, gpu_seq, prev_seen_bits,
            pad_mask, top_k
        );
    } else {
        fused_remap_presence_cold_mask_kernel<int64_t><<<1, 256, 0, stream>>>(
            topk_ids, inv_perm_pad, mapped_ids, num_elems, num_experts,
            num_hot, num_cold, live_counts, pinned_buf, gpu_seq, prev_seen_bits,
            pad_mask, top_k
        );
    }
    return (int)cudaGetLastError();
}

int launch_fused_remap_presence_cold_mask_union_i64(
    const int64_t* topk_ids,
    const int32_t* inv_perm_pad,
    int32_t* mapped_ids,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* live_counts,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    unsigned int* prev_seen_bits,
    void* main_stream_ptr
) {
    return launch_fused_remap_presence_cold_mask_union_pad_i64(
        topk_ids, inv_perm_pad, mapped_ids, num_elems, num_experts,
        num_hot, num_cold, live_counts, pinned_buf, gpu_seq, prev_seen_bits,
        nullptr, 6, main_stream_ptr
    );
}

int launch_fused_remap_presence_cold_mask_i64(
    const int64_t* topk_ids,
    const int32_t* inv_perm_pad,
    int32_t* mapped_ids,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* live_counts,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    void* main_stream_ptr
) {
    return launch_fused_remap_presence_cold_mask_union_i64(
        topk_ids, inv_perm_pad, mapped_ids, num_elems, num_experts,
        num_hot, num_cold, live_counts, pinned_buf, gpu_seq, nullptr, main_stream_ptr
    );
}

int launch_cold_mask_kernel(
    const int32_t* mapped_ids,
    int num_elems,
    int num_hot,
    int num_cold,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    void* main_stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)main_stream_ptr;
    compute_cold_mask_kernel<<<1, 256, 0, stream>>>(
        mapped_ids, num_elems, num_hot, num_cold, pinned_buf, gpu_seq
    );
    return (int)cudaGetLastError();
}

void sparse_pred_configure(int mode, int max_pred_experts, int min_hist_experts) {
    g_pred_mode = mode;
    g_pred_max_exp = max_pred_experts;
    g_pred_min_hist = min_hist_experts;
    {
        const char* s3_env = getenv("DSV41_PRED_S3_THRESH");
        if (s3_env && s3_env[0]) {
            int v = atoi(s3_env);
            if (v > 0) g_mode9_s3_thresh = v;
        }
        g_m10_enc_thresh = (max_pred_experts > 6) ? (max_pred_experts - 4) : 66;
        g_m10_dec_thresh = (max_pred_experts > 0) ? max_pred_experts : 72;
        g_m10_ema_thresh = 256;
        const char* m10e = getenv("DSV41_M10_ENC_THRESH");
        if (m10e && m10e[0]) { int v = atoi(m10e); if (v > 0) g_m10_enc_thresh = v; }
        const char* m10d = getenv("DSV41_M10_DEC_THRESH");
        if (m10d && m10d[0]) { int v = atoi(m10d); if (v > 0) g_m10_dec_thresh = v; }
        const char* m10ema = getenv("DSV41_M10_EMA_THRESH");
        if (m10ema && m10ema[0]) { int v = atoi(m10ema); if (v > 0) g_m10_ema_thresh = v; }
        const char* dl0_env = getenv("DSV41_PRED_DEFER_L0_TO_SAMPLER");
        g_defer_l0_to_sampler = (dl0_env && dl0_env[0] == '1') ? 1 : 0;
        const char* w1d_env = getenv("DSV41_WAVE1_MIN_DELTA");
        g_wave1_min_delta = (w1d_env && w1d_env[0]) ? atoi(w1d_env) : 0;
        const char* w1h_env = getenv("DSV41_WAVE1_MIN_HITS");
        if (w1h_env && w1h_env[0]) {
            int v = atoi(w1h_env);
            if (v > 0) g_wave1_min_hits = v;
        }
    }
    g_deferred_l0_pending = 0;
    g_wave1_last_active = 0;
    g_ce_busy_streak = 0;
    g_cur_batch_m = 0;
    for (int i = 0; i < MAX_LAYERS; ++i) {
        if (g_layers[i].pred_done_ev != nullptr) {
            cudaEventDestroy(g_layers[i].pred_done_ev);
        }
    }
    memset(g_layers, 0, sizeof(g_layers));
    g_stat_calls = g_stat_actual = g_stat_pred_sent = g_stat_pred_hits = g_stat_delta = 0;
    g_stat_ce_busy = g_stat_m3_strict = g_stat_w1_triggered = g_stat_m10_s2 = 0;
}

void sparse_pred_set_batch_m(int batch_m, int full_m_thresh) {
    g_cur_batch_m = batch_m;
    if (full_m_thresh > 0) {
        g_mode7_full_m = full_m_thresh;
    }
    if ((g_pred_mode == 7 || g_pred_mode == 9 || g_pred_mode == 10) && batch_m >= g_mode7_full_m) {
        g_ce_busy_streak = 0;
    }
}

void sparse_pred_register_layer(
    int layer_idx,
    int num_cold,
    int dma_slot,
    int pred_eligible,
    const uint8_t* src0, uint8_t* dst0, size_t stride0,
    const uint8_t* src1, uint8_t* dst1, size_t stride1,
    const uint8_t* src2, uint8_t* dst2, size_t stride2,
    const uint8_t* src3, uint8_t* dst3, size_t stride3,
    void* dma_stream_ptr,
    void* slot_free_ev_ptr,
    void* dma_done_ev_ptr
) {
    if (layer_idx < 0 || layer_idx >= MAX_LAYERS) return;
    PredLayerInfo& li = g_layers[layer_idx];
    if (li.pred_done_ev != nullptr) {
        cudaEventDestroy(li.pred_done_ev);
    }
    memset(&li, 0, sizeof(li));
    li.registered = 1;
    li.layer_idx = layer_idx;
    li.num_cold = num_cold;
    li.dma_slot = dma_slot;
    li.pred_eligible = pred_eligible;
    li.src[0] = src0; li.dst[0] = dst0; li.stride[0] = stride0;
    li.src[1] = src1; li.dst[1] = dst1; li.stride[1] = stride1;
    li.src[2] = src2; li.dst[2] = dst2; li.stride[2] = stride2;
    li.src[3] = src3; li.dst[3] = dst3; li.stride[3] = stride3;
    li.dma_stream = (cudaStream_t)dma_stream_ptr;
    li.slot_free_ev = (cudaEvent_t)slot_free_ev_ptr;
    li.dma_done_ev = (cudaEvent_t)dma_done_ev_ptr;
    cudaEventCreateWithFlags(&li.pred_done_ev, cudaEventDisableTiming);
    li.gen = 1;
}

void sparse_pred_invalidate_layer(int layer_idx) {
    if (layer_idx < 0 || layer_idx >= MAX_LAYERS) return;
    PredLayerInfo& li = g_layers[layer_idx];
    li.gen++;
    li.has_prefetch = 0;
    memset(li.hist0, 0, sizeof(li.hist0));
    memset(li.hist1, 0, sizeof(li.hist1));
    memset(li.hist2, 0, sizeof(li.hist2));
    memset(li.prefetched_mask, 0, sizeof(li.prefetched_mask));
}

void sparse_pred_invalidate_slot(int layer_idx, int cold_slot) {
    if (layer_idx < 0 || layer_idx >= MAX_LAYERS) return;
    if (cold_slot < 0 || cold_slot >= 256) return;
    PredLayerInfo& li = g_layers[layer_idx];
    int w = cold_slot >> 6;
    uint64_t mask = ~(1ULL << (cold_slot & 63));
    li.hist0[w] &= mask;
    li.hist1[w] &= mask;
    li.hist2[w] &= mask;
    li.prefetched_mask[w] &= mask;
}

void sparse_pred_invalidate_all() {
    g_ce_busy_streak = 0;
    for (int i = 0; i < MAX_LAYERS; ++i) {
        if (g_layers[i].registered) {
            g_layers[i].gen++;
            g_layers[i].has_prefetch = 0;
            memset(g_layers[i].prefetched_mask, 0, sizeof(g_layers[i].prefetched_mask));
        }
    }
}

static int run_layer_sparse_dma(
    int layer_idx,
    uint64_t* pinned_buf,
    uint64_t* last_seen_seq,
    int num_cold,
    const uint8_t* const t_src[4],
    uint8_t* const t_dst[4],
    const size_t t_str[4],
    cudaStream_t main_stream,
    cudaStream_t dma_stream,
    cudaEvent_t slot_free_ev,
    cudaEvent_t dma_done_ev,
    int allow_wave1 = 0
) {
    g_wave1_last_active = 0;
    // 1. Spin on coherent Grace-visible sequence counter published BEFORE Hot-HBM MoE.
    volatile uint64_t* flag = &pinned_buf[4];
    uint64_t prev = *last_seen_seq;
    uint64_t cur = *flag;
    while (cur == prev) {
#if defined(__aarch64__)
        __asm__ __volatile__("yield" ::: "memory");
#endif
        cur = *flag;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    *last_seen_seq = cur;

    uint64_t actual[4] = {pinned_buf[0], pinned_buf[1], pinned_buf[2], pinned_buf[3]};
    int n_actual = popcount4(actual);

    // At L0 step start, clear any dangling unconsumed prefetch flags from an interrupted step.
    if (g_pred_mode > 0 && layer_idx == 0) {
        g_deferred_l0_pending = 0;
        for (int i = 1; i < MAX_LAYERS; ++i) {
            if (g_layers[i].registered) {
                g_layers[i].has_prefetch = 0;
            }
        }
    }

    PredLayerInfo* cur_li =
        (layer_idx >= 0 && layer_idx < MAX_LAYERS && g_layers[layer_idx].registered)
            ? &g_layers[layer_idx]
            : nullptr;

    uint64_t delta[4] = {actual[0], actual[1], actual[2], actual[3]};
    uint64_t hits[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    bool had_valid_prefetch = false;
    bool ce_busy = false;

    if (cur_li != nullptr && g_pred_mode > 0) {
        if (cur_li->has_prefetch && cur_li->prefetch_gen == cur_li->gen) {
            had_valid_prefetch = true;
            bool const probe_ce =
                (g_pred_mode == 6) ||
                (g_pred_mode == 8) ||
                (g_pred_mode == 10) ||
                ((g_pred_mode == 7 || g_pred_mode == 9) && g_cur_batch_m > 0 && g_cur_batch_m < g_mode7_full_m);
            if (probe_ce) {
                // Non-blocking hardware CE backpressure probe BEFORE submitting delta DMA:
                // cudaErrorNotReady means the prior prefetch is still in flight on dma_stream
                // (Copy Engine has ZERO slack -> exposed DMA!).
                ce_busy = (cudaStreamQuery(dma_stream) == cudaErrorNotReady);
                if (ce_busy) {
                    if (g_ce_busy_streak < 16) g_ce_busy_streak++;
                    g_stat_ce_busy++;
                } else {
                    if (g_ce_busy_streak > 0) g_ce_busy_streak--;
                }
                cur_li->last_ce_busy = ce_busy ? 1 : 0;
                cur_li->ce_busy_ema = (cur_li->ce_busy_ema * 7 + (ce_busy ? 1024 : 0)) >> 3;
            }
            for (int w = 0; w < 4; ++w) {
                hits[w] = actual[w] & cur_li->prefetched_mask[w];
                delta[w] = actual[w] & ~cur_li->prefetched_mask[w];
            }
            g_stat_calls++;
            g_stat_actual += (uint64_t)n_actual;
            g_stat_pred_sent += (uint64_t)popcount4(cur_li->prefetched_mask);
            g_stat_pred_hits += (uint64_t)popcount4(hits);
            g_stat_delta += (uint64_t)popcount4(delta);
            if ((g_stat_calls % 1900ULL) == 0ULL) {
                double prec = g_stat_pred_sent ? (100.0 * (double)g_stat_pred_hits / (double)g_stat_pred_sent) : 0.0;
                double recall = g_stat_actual ? (100.0 * (double)g_stat_pred_hits / (double)g_stat_actual) : 0.0;
                if (g_pred_mode >= 6 && g_pred_mode <= 10) {
                    printf(
                        "[dsv41-pred-dma] calls=%llu avg_actual=%.1f avg_pred=%.1f avg_delta=%.1f "
                        "precision=%.1f%% recall=%.1f%% ce_busy=%.1f%% s3=%.1f%% s2l=%.1f%% w1=%.1f%%\n",
                        (unsigned long long)g_stat_calls,
                        (double)g_stat_actual / (double)g_stat_calls,
                        (double)g_stat_pred_sent / (double)g_stat_calls,
                        (double)g_stat_delta / (double)g_stat_calls,
                        prec,
                        recall,
                        100.0 * (double)g_stat_ce_busy / (double)g_stat_calls,
                        100.0 * (double)g_stat_m3_strict / (double)g_stat_calls,
                        100.0 * (double)g_stat_m10_s2 / (double)g_stat_calls,
                        100.0 * (double)g_stat_w1_triggered / (double)g_stat_calls
                    );
                } else {
                    printf(
                        "[dsv41-pred-dma] calls=%llu avg_actual=%.1f avg_pred=%.1f avg_delta=%.1f "
                        "precision=%.1f%% recall=%.1f%%\n",
                        (unsigned long long)g_stat_calls,
                        (double)g_stat_actual / (double)g_stat_calls,
                        (double)g_stat_pred_sent / (double)g_stat_calls,
                        (double)g_stat_delta / (double)g_stat_calls,
                        prec,
                        recall
                    );
                }
                fflush(stdout);
            }
        }
        cur_li->has_prefetch = 0;
    }

    if (n_actual > 0) {
        int n_delta = popcount4(delta);
        if (n_delta > 0) {
            int rc = build_runs_and_submit(
                delta,
                num_cold,
                0,
                t_src,
                t_dst,
                t_str,
                dma_stream,
                had_valid_prefetch ? nullptr : slot_free_ev,
                nullptr
            );
            if (rc < 0) return rc;
        }
        cudaError_t err = cudaEventRecord(dma_done_ev, dma_stream);
        if (err != cudaSuccess) return -(int)err;
        int n_hits = had_valid_prefetch ? popcount4(hits) : 0;
        bool use_wave1 = (
            allow_wave1 != 0
            && g_wave1_min_delta > 0
            && had_valid_prefetch
            && cur_li != nullptr
            && cur_li->pred_done_ev != nullptr
            && n_delta >= g_wave1_min_delta
            && n_hits >= g_wave1_min_hits
            && (cudaEventQuery(dma_done_ev) == cudaErrorNotReady)
        );
        if (use_wave1) {
            err = cudaStreamWaitEvent(main_stream, cur_li->pred_done_ev, 0);
            if (err != cudaSuccess) return -(int)err;
            for (int w = 0; w < 4; ++w) g_wave1_last_hits[w] = hits[w];
            g_wave1_last_active = 1;
            g_stat_w1_triggered++;
        } else {
            err = cudaStreamWaitEvent(main_stream, dma_done_ev, 0);
            if (err != cudaSuccess) return -(int)err;
        }
    }

    // Update 3-step history for current layer (used to predict next step's active mask).
    if (cur_li != nullptr && g_pred_mode > 0) {
        for (int w = 0; w < 4; ++w) {
            cur_li->hist2[w] = cur_li->hist1[w];
            cur_li->hist1[w] = cur_li->hist0[w];
            cur_li->hist0[w] = actual[w];
        }
        // Queue predictive prefetch for layer (L+1) % N into the OTHER ping-pong HBM slot!
        // Wrapping L39 -> L0 hides L0's cold DMA behind L39 cold_moe + lm_head + sample + DSpark propose!
        int next_idx = (layer_idx + 1 < MAX_LAYERS && g_layers[layer_idx + 1].registered)
            ? (layer_idx + 1)
            : 0;
        if (next_idx < MAX_LAYERS && g_layers[next_idx].registered) {
            PredLayerInfo& nxt = g_layers[next_idx];
            if (nxt.pred_eligible && nxt.dma_slot != cur_li->dma_slot && !nxt.has_prefetch) {
                uint64_t pred[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                if (g_pred_mode == 2) {
                    for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                } else if (g_pred_mode == 3) {
                    // Mode 3 (v4e): Priority 2-step union!
                    // Always include hist0 (step t-1) first, then add flickering experts
                    // from (hist1 & ~hist0) (step t-2) up to g_pred_max_exp!
                    // Never overflows the overlap window while lifting recall from ~85% -> ~94%!
                    for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                    int n_h0 = popcount4(pred);
                    int cap = (g_pred_max_exp > 0) ? g_pred_max_exp : nxt.num_cold;
                    int rem = cap - n_h0;
                    if (rem > 0) {
                        for (int w = 0; w < 4 && rem > 0; ++w) {
                            uint64_t extra = nxt.hist1[w] & ~nxt.hist0[w];
                            while (extra && rem > 0) {
                                int bit = __builtin_ctzll(extra);
                                extra &= (extra - 1ULL);
                                int e = w * 64 + bit;
                                if (e < nxt.num_cold) {
                                    pred[w] |= (1ULL << bit);
                                    rem--;
                                }
                            }
                        }
                    }
                } else if (g_pred_mode == 4) {
                    // Mode 4 (v4e Astra Adaptive CE-Aware Predictor):
                    //   n_h0 > cap      (CE saturated, late decode!) -> Intersection (hist0 & hist1) to eliminate ~17 ms false-positive waste!
                    //   n_h0 > cap - 6  (balanced)                   -> Exact prev-step (hist0)
                    //   n_h0 <= cap - 6 (CE has slack, early/mid!)   -> Priority Union (hist0 + (hist1 & ~hist0) up to cap)
                    int n_h0 = popcount4(nxt.hist0);
                    int cap = (g_pred_max_exp > 0) ? g_pred_max_exp : 64;
                    if (n_h0 > cap) {
                        for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                    } else if (n_h0 > cap - 6) {
                        for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                    } else {
                        for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        int rem = cap - n_h0;
                        for (int w = 0; w < 4 && rem > 0; ++w) {
                            uint64_t extra = nxt.hist1[w] & ~nxt.hist0[w];
                            while (extra && rem > 0) {
                                int bit = __builtin_ctzll(extra);
                                extra &= (extra - 1ULL);
                                int e = w * 64 + bit;
                                if (e < nxt.num_cold) {
                                    pred[w] |= (1ULL << bit);
                                    rem--;
                                }
                            }
                        }
                    }
                } else if (g_pred_mode == 5) {
                    // Mode 5 (v4j Astra R17 Saturation-Aware Confidence Predictor — ZERO Union!):
                    //   n_h0 <= sat_thresh (CE has slack in early/mid decode!) -> exact Mode 1 (hist0)
                    //   n_h0 >  sat_thresh (CE saturated in late decode!)      -> strict 2-step intersection (hist0 & hist1)
                    //   Eliminates ~10-15 wasted false-positive C2C transfers/L (~20-30 ms/step CE load!)
                    //   while retaining mandatory exact delta repair for 100% lossless correctness!
                    int n_h0 = popcount4(nxt.hist0);
                    int sat_thresh = (g_pred_max_exp > 0) ? g_pred_max_exp : 74;
                    if (n_h0 > sat_thresh) {
                        for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                    } else {
                        for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                    }
                } else if (g_pred_mode == 6) {
                    // Mode 6 (v4n Round-22 Astra Hardware CE-Backpressure Predictor):
                    //   Uses non-blocking cudaStreamQuery(dma_stream) to detect TRUE CE saturation
                    //   across both late full-batch AND M=4608/3072/1536 drain (where n_h0 < sat_thresh
                    //   but attn+hot shrinks to 1.4-2.3ms so CE is 100% saturated!):
                    //     streak >= 6                 -> 3-step intersection (hist0 & hist1 & hist2, ~98% prec!)
                    //     ce_busy || streak >= 2 || n_h0 > sat_thresh -> 2-step intersection (hist0 & hist1)
                    //     otherwise (CE has slack)    -> exact 1-step (hist0)
                    int n_h0 = popcount4(nxt.hist0);
                    int sat_thresh = (g_pred_max_exp > 0) ? g_pred_max_exp : 74;
                    if (g_ce_busy_streak >= 6) {
                        for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w] & nxt.hist2[w];
                        g_stat_m3_strict++;
                    } else if (ce_busy || g_ce_busy_streak >= 2 || n_h0 > sat_thresh) {
                        for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                    } else {
                        for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                    }
                } else if (g_pred_mode == 7) {
                    // Mode 7 (v4q): Exact M-Gated Hybrid Mode-5 Full-Batch + Mode-6 Drain!
                    //   M >= g_mode7_full_m (7680+): Pure Mode-5 (hist0 below sat_thresh, hist0 & hist1 above;
                    //     NEVER s3, preventing s3 over-throttling that inflated M=8192 avg_delta 10.6->13.4!).
                    //   M <  g_mode7_full_m (drain 4608/3072/1536): Full Mode-6 HW CE-Backpressure + s3!
                    int n_h0 = popcount4(nxt.hist0);
                    int sat_thresh = (g_pred_max_exp > 0) ? g_pred_max_exp : 74;
                    if (g_cur_batch_m > 0 && g_cur_batch_m < g_mode7_full_m) {
                        if (g_ce_busy_streak >= 6) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w] & nxt.hist2[w];
                            g_stat_m3_strict++;
                        } else if (ce_busy || g_ce_busy_streak >= 2 || n_h0 > sat_thresh) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                        } else {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        }
                    } else {
                        if (n_h0 > sat_thresh) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                        } else {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        }
                    }
                } else if (g_pred_mode == 8) {
                    // Mode 8 (v4v Round-28 Astra): Pressure-Gated Full-Batch 2-Step Intersection + Mode-6 Drain!
                    //   M >= g_mode7_full_m: switches hist0 -> hist0 & hist1 dynamically when CE backpressure
                    //     fires (ce_busy || streak >= 2) OR n_h0 > sat_thresh; NEVER s3 on full-batch!
                    //   M <  g_mode7_full_m: identical Mode-6 drain policy (incl. s3 at streak >= 6).
                    int n_h0 = popcount4(nxt.hist0);
                    int sat_thresh = (g_pred_max_exp > 0) ? g_pred_max_exp : 74;
                    if (g_cur_batch_m > 0 && g_cur_batch_m < g_mode7_full_m) {
                        if (g_ce_busy_streak >= 6) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w] & nxt.hist2[w];
                            g_stat_m3_strict++;
                        } else if (ce_busy || g_ce_busy_streak >= 2 || n_h0 > sat_thresh) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                        } else {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        }
                    } else {
                        if (ce_busy || g_ce_busy_streak >= 2 || n_h0 > sat_thresh) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                        } else {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        }
                    }
                } else if (g_pred_mode == 9) {
                    // Mode 9 (v4w Round-31): 3-Tier Deterministic Late-Saturation Zero-Waste Predictor!
                    //   M >= g_mode7_full_m:
                    //     n_h0 >= g_mode9_s3_thresh (84) -> hist0 & hist1 & hist2 (~98.5% prec! kills ~5 FP/L = -10ms CE waste!)
                    //     n_h0 >  sat_thresh (68)        -> hist0 & hist1
                    //     n_h0 <= sat_thresh (68)        -> hist0 (zero impact on early/mid decode!)
                    //   M <  g_mode7_full_m: identical Mode-6 drain policy.
                    int n_h0 = popcount4(nxt.hist0);
                    int sat_thresh = (g_pred_max_exp > 0) ? g_pred_max_exp : 68;
                    if (g_cur_batch_m > 0 && g_cur_batch_m < g_mode7_full_m) {
                        if (g_ce_busy_streak >= 6) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w] & nxt.hist2[w];
                            g_stat_m3_strict++;
                        } else if (ce_busy || g_ce_busy_streak >= 2 || n_h0 > sat_thresh) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                        } else {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        }
                    } else {
                        if (n_h0 >= g_mode9_s3_thresh) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w] & nxt.hist2[w];
                            g_stat_m3_strict++;
                        } else if (n_h0 > sat_thresh) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                        } else {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        }
                    }
                } else if (g_pred_mode == 10) {
                    // Mode 10 (v4ae Astra Round-42 Per-Layer Deadline-Aware CE Slack Predictor):
                    //   M >= g_mode7_full_m: switches ONLY pressured layers (nxt.last_ce_busy ||
                    //     nxt.ce_busy_ema >= g_m10_ema_thresh || n_h0 > enc/dec layer_thresh)
                    //     to hist0 & hist1 — never penalizing zero-stall layers with global streak!
                    //   M <  g_mode7_full_m: identical Mode-6 drain policy.
                    int n_h0 = popcount4(nxt.hist0);
                    int layer_thresh = (next_idx < 20) ? g_m10_enc_thresh : g_m10_dec_thresh;
                    if (g_cur_batch_m > 0 && g_cur_batch_m < g_mode7_full_m) {
                        if (g_ce_busy_streak >= 6) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w] & nxt.hist2[w];
                            g_stat_m3_strict++;
                        } else if (ce_busy || g_ce_busy_streak >= 2 || n_h0 > layer_thresh) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                        } else {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        }
                    } else {
                        bool layer_pressured = (nxt.last_ce_busy != 0)
                            || (nxt.ce_busy_ema >= g_m10_ema_thresh)
                            || (n_h0 > layer_thresh);
                        if (layer_pressured) {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w] & nxt.hist1[w];
                            g_stat_m10_s2++;
                        } else {
                            for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                        }
                    }
                } else {
                    for (int w = 0; w < 4; ++w) pred[w] = nxt.hist0[w];
                }
                int n_pred = popcount4(pred);
                if (n_pred >= g_pred_min_hist) {
                    int submit_cap = (g_pred_mode >= 5 && g_pred_mode <= 10) ? nxt.num_cold : g_pred_max_exp;
                    if (next_idx == 0 && g_defer_l0_to_sampler) {
                        for (int w = 0; w < 4; ++w) g_deferred_l0_pred[w] = pred[w];
                        g_deferred_l0_cap = submit_cap;
                        g_deferred_l0_pending = 1;
                    } else {
                        uint64_t sent[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                        int rc = build_runs_and_submit(
                            pred,
                            nxt.num_cold,
                            submit_cap,
                            nxt.src,
                            nxt.dst,
                            nxt.stride,
                            nxt.dma_stream,
                            nxt.slot_free_ev,
                            sent
                        );
                        if (rc < 0) return rc;
                        if (rc > 0) {
                            for (int w = 0; w < 4; ++w) nxt.prefetched_mask[w] = sent[w];
                            nxt.prefetch_gen = nxt.gen;
                            nxt.has_prefetch = 1;
                            if (nxt.pred_done_ev != nullptr) {
                                cudaEventRecord(nxt.pred_done_ev, nxt.dma_stream);
                            }
                        }
                    }
                }
            }
        }
    }

    return n_actual;
}

int sparse_pred_kick_deferred_l0(void* wait_ev_ptr) {
    if (!g_deferred_l0_pending) return 0;
    g_deferred_l0_pending = 0;
    if (!g_layers[0].registered) return 0;
    PredLayerInfo& nxt = g_layers[0];
    if (nxt.has_prefetch) return 0;
    if (wait_ev_ptr != nullptr) {
        cudaError_t err = cudaStreamWaitEvent(nxt.dma_stream, (cudaEvent_t)wait_ev_ptr, 0);
        if (err != cudaSuccess) return -(int)err;
    }
    uint64_t sent[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    int rc = build_runs_and_submit(
        g_deferred_l0_pred,
        nxt.num_cold,
        g_deferred_l0_cap,
        nxt.src,
        nxt.dst,
        nxt.stride,
        nxt.dma_stream,
        nxt.slot_free_ev,
        sent
    );
    if (rc < 0) return rc;
    if (rc > 0) {
        for (int w = 0; w < 4; ++w) nxt.prefetched_mask[w] = sent[w];
        nxt.prefetch_gen = nxt.gen;
        nxt.has_prefetch = 1;
        if (nxt.pred_done_ev != nullptr) {
            cudaEventRecord(nxt.pred_done_ev, nxt.dma_stream);
        }
    }
    return rc;
}

int sparse_dma_wait_and_launch_layer(
    int layer_idx,
    uint64_t* pinned_buf,
    uint64_t* last_seen_seq,
    int num_cold,
    const uint8_t* src0, uint8_t* dst0, size_t stride0,
    const uint8_t* src1, uint8_t* dst1, size_t stride1,
    const uint8_t* src2, uint8_t* dst2, size_t stride2,
    const uint8_t* src3, uint8_t* dst3, size_t stride3,
    void* main_stream_ptr,
    void* dma_stream_ptr,
    void* slot_free_ev_ptr,
    void* dma_done_ev_ptr
) {
    const uint8_t* t_src[4] = {src0, src1, src2, src3};
    uint8_t* t_dst[4] = {dst0, dst1, dst2, dst3};
    size_t t_str[4] = {stride0, stride1, stride2, stride3};
    return run_layer_sparse_dma(
        layer_idx,
        pinned_buf,
        last_seen_seq,
        num_cold,
        t_src,
        t_dst,
        t_str,
        (cudaStream_t)main_stream_ptr,
        (cudaStream_t)dma_stream_ptr,
        (cudaEvent_t)slot_free_ev_ptr,
        (cudaEvent_t)dma_done_ev_ptr
    );
}

int sparse_dma_wait_and_launch(
    uint64_t* pinned_buf,
    uint64_t* last_seen_seq,
    int num_cold,
    const uint8_t* src0, uint8_t* dst0, size_t stride0,
    const uint8_t* src1, uint8_t* dst1, size_t stride1,
    const uint8_t* src2, uint8_t* dst2, size_t stride2,
    const uint8_t* src3, uint8_t* dst3, size_t stride3,
    void* main_stream_ptr,
    void* dma_stream_ptr,
    void* slot_free_ev_ptr,
    void* dma_done_ev_ptr
) {
    const uint8_t* t_src[4] = {src0, src1, src2, src3};
    uint8_t* t_dst[4] = {dst0, dst1, dst2, dst3};
    size_t t_str[4] = {stride0, stride1, stride2, stride3};
    return run_layer_sparse_dma(
        -1,
        pinned_buf,
        last_seen_seq,
        num_cold,
        t_src,
        t_dst,
        t_str,
        (cudaStream_t)main_stream_ptr,
        (cudaStream_t)dma_stream_ptr,
        (cudaEvent_t)slot_free_ev_ptr,
        (cudaEvent_t)dma_done_ev_ptr
    );
}

void* alloc_coherent_pinned_u64(int n_u64) {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, (size_t)n_u64 * sizeof(uint64_t), cudaHostAllocMapped) != cudaSuccess) {
        return nullptr;
    }
    memset(ptr, 0, (size_t)n_u64 * sizeof(uint64_t));
    return ptr;
}

void* get_device_ptr_for_pinned(void* host_ptr) {
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess) {
        return nullptr;
    }
    return dev_ptr;
}

void* sparse_ctx_create_v3(
    int layer_idx,
    uint64_t* pinned_buf,
    uint64_t* last_seen_seq,
    int num_cold,
    const uint8_t* src0, uint8_t* dst0, size_t stride0,
    const uint8_t* src1, uint8_t* dst1, size_t stride1,
    const uint8_t* src2, uint8_t* dst2, size_t stride2,
    const uint8_t* src3, uint8_t* dst3, size_t stride3,
    void* dma_stream_ptr,
    void* slot_free_ev_ptr,
    void* dma_done_ev_ptr
) {
    SparseColdCtx* ctx = new SparseColdCtx();
    ctx->layer_idx = layer_idx;
    ctx->pinned_buf = pinned_buf;
    ctx->last_seen_seq = last_seen_seq;
    ctx->num_cold = num_cold;
    ctx->src[0] = src0; ctx->dst[0] = dst0; ctx->stride[0] = stride0;
    ctx->src[1] = src1; ctx->dst[1] = dst1; ctx->stride[1] = stride1;
    ctx->src[2] = src2; ctx->dst[2] = dst2; ctx->stride[2] = stride2;
    ctx->src[3] = src3; ctx->dst[3] = dst3; ctx->stride[3] = stride3;
    ctx->dma_stream = (cudaStream_t)dma_stream_ptr;
    ctx->slot_free_ev = (cudaEvent_t)slot_free_ev_ptr;
    ctx->dma_done_ev = (cudaEvent_t)dma_done_ev_ptr;
    return (void*)ctx;
}

void* sparse_ctx_create(
    uint64_t* pinned_buf,
    uint64_t* last_seen_seq,
    int num_cold,
    const uint8_t* src0, uint8_t* dst0, size_t stride0,
    const uint8_t* src1, uint8_t* dst1, size_t stride1,
    const uint8_t* src2, uint8_t* dst2, size_t stride2,
    const uint8_t* src3, uint8_t* dst3, size_t stride3,
    void* dma_stream_ptr,
    void* slot_free_ev_ptr,
    void* dma_done_ev_ptr
) {
    return sparse_ctx_create_v3(
        -1, pinned_buf, last_seen_seq, num_cold,
        src0, dst0, stride0, src1, dst1, stride1,
        src2, dst2, stride2, src3, dst3, stride3,
        dma_stream_ptr, slot_free_ev_ptr, dma_done_ev_ptr
    );
}

int sparse_ctx_wait_and_dma(void* ctx_ptr, void* main_stream_ptr) {
    SparseColdCtx* c = (SparseColdCtx*)ctx_ptr;
    return run_layer_sparse_dma(
        c->layer_idx,
        c->pinned_buf,
        c->last_seen_seq,
        c->num_cold,
        c->src,
        c->dst,
        c->stride,
        (cudaStream_t)main_stream_ptr,
        c->dma_stream,
        c->slot_free_ev,
        c->dma_done_ev,
        0
    );
}

int sparse_ctx_wait_and_dma_v4(void* ctx_ptr, void* main_stream_ptr, int allow_wave1) {
    SparseColdCtx* c = (SparseColdCtx*)ctx_ptr;
    return run_layer_sparse_dma(
        c->layer_idx,
        c->pinned_buf,
        c->last_seen_seq,
        c->num_cold,
        c->src,
        c->dst,
        c->stride,
        (cudaStream_t)main_stream_ptr,
        c->dma_stream,
        c->slot_free_ev,
        c->dma_done_ev,
        allow_wave1
    );
}

int sparse_ctx_record_free(void* ctx_ptr, void* main_stream_ptr) {
    SparseColdCtx* c = (SparseColdCtx*)ctx_ptr;
    if (c->slot_free_ev == nullptr) return 0;
    return (int)cudaEventRecord(c->slot_free_ev, (cudaStream_t)main_stream_ptr);
}

// 128-bit vectorized fused 3-way BF16 in-place accumulate:
//   dst[i] = bf16(bf16(dst[i] + b[i]) + c[i])
// Preserves 100% bit-exact BF16 rounding order of `dst.add_(b); dst = c + dst`
// while eliminating a full 40 x 126 MB = 5.03 GB HBM round-trip at M=4,096!
__global__ void fused_add3_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    size_t num_vec8
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const uint4* c4 = reinterpret_cast<const uint4*>(c);
    for (size_t i = idx; i < num_vec8; i += stride) {
        uint4 va = dst4[i];
        uint4 vb = b4[i];
        uint4 vc = c4[i];
        __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&va);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vb);
        const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            // Exact BF16 rounding matching PyTorch CUDAFunctor_add<BFloat16>:
            // PyTorch casts bf16->float, adds in fp32, rounds back to bf16!
            float2 fa = __bfloat1622float2(a2[k]);
            float2 fb = __bfloat1622float2(b2[k]);
            float2 fc = __bfloat1622float2(c2[k]);
            __nv_bfloat162 ab = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
            float2 fab = __bfloat1622float2(ab);
            a2[k] = __floats2bfloat162_rn(fab.x + fc.x, fab.y + fc.y);
        }
        dst4[i] = va;
    }
}

__global__ void fused_add3_bf16_tail_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    size_t start,
    size_t numel
) {
    size_t i = start + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        __nv_bfloat16 ab = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(b[i]));
        dst[i] = __float2bfloat16_rn(__bfloat162float(ab) + __bfloat162float(c[i]));
    }
}

void launch_fused_add3_bf16(
    void* dst_ptr,
    const void* b_ptr,
    const void* c_ptr,
    size_t numel,
    void* stream_ptr
) {
    if (numel == 0) return;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
    const auto* b = reinterpret_cast<const __nv_bfloat16*>(b_ptr);
    const auto* c = reinterpret_cast<const __nv_bfloat16*>(c_ptr);
    bool aligned16 = ((((uintptr_t)dst | (uintptr_t)b | (uintptr_t)c) & 15) == 0);
    if (aligned16 && numel >= 8) {
        size_t nvec = numel / 8;
        int threads = 256;
        int blocks = (int)((nvec + threads - 1) / threads);
        if (blocks > 8192) blocks = 8192;
        fused_add3_bf16_vec8_kernel<<<blocks, threads, 0, stream>>>(dst, b, c, nvec);
        size_t rem = numel - nvec * 8;
        if (rem > 0) {
            fused_add3_bf16_tail_kernel<<<1, 32, 0, stream>>>(dst, b, c, nvec * 8, numel);
        }
    } else {
        int threads = 256;
        int blocks = (int)((numel + threads - 1) / threads);
        if (blocks > 8192) blocks = 8192;
        fused_add3_bf16_tail_kernel<<<blocks, threads, 0, stream>>>(dst, b, c, 0, numel);
    }
}

void sparse_ctx_destroy(void* ctx_ptr) {
    delete (SparseColdCtx*)ctx_ptr;
}

}  // extern "C"

// ============================================================================
// v4d: PDL-accelerated Fused Sparse Finalize + Hot/Shared Accumulate kernels
// ============================================================================
// Eliminates Cold `finalizeKernelWarpPerToken` (writing 62.9 MB/L of ~88% zeros!)
// and `fused_add3_bf16` (10.1 GB/step HBM round-trip) — and in Mode 2 eliminates
// Hot `finalizeKernelWarpPerToken` too (120 kernel launches -> 40, 12.0 -> 8.0
// row-equivalents of HBM3e traffic, 100% lossless FP32 accumulation!).

static constexpr int kFusedFinalizeMaxTopK = 16;
static constexpr int kFusedFinalizeThreads = 160;  // 160 * 4 = 640 uint4 = exact 5120 BF16!

template <typename EwT>
__device__ __forceinline__ float load_ew_as_float(const EwT* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_ew_as_float<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_ew_as_float<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

// Mode 1 (v4e): 1 CTA per token (160 threads x 4 uint4 = 640 uint4 = 5120 BF16).
// 5x fewer CTAs & metadata loads vs 5-CTA design, parallel metadata load, full 4x ILP!
template <typename EwT>
__global__ void fused_cold_finalize_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ sh,
    const __nv_bfloat16* __restrict__ cold_g2,
    const EwT* __restrict__ cold_ew,
    const int32_t* __restrict__ cold_e2p,
    int M,
    int num_vec8,
    int64_t stride_g2_vec8,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= M) return;
    int const tid = (int)threadIdx.x;

    __shared__ int32_t s_raw_perm[kFusedFinalizeMaxTopK];
    __shared__ float s_raw_w[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_perm[kFusedFinalizeMaxTopK];
    __shared__ float s_w[kFusedFinalizeMaxTopK];
    __shared__ int s_n_cold;

    if (tid < top_k) {
        int64_t const idx = (int64_t)tok * top_k + tid;
        int32_t const p = cold_e2p[idx];
        s_raw_perm[tid] = p;
        s_raw_w[tid] = (p >= 0) ? load_ew_as_float<EwT>(cold_ew, idx) : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int nc = 0;
        for (int k = 0; k < top_k; ++k) {
            if (s_raw_perm[k] >= 0) {
                s_perm[nc] = s_raw_perm[k];
                s_w[nc] = s_raw_w[k];
                ++nc;
            }
        }
        s_n_cold = nc;
    }
    __syncthreads();

    int const nc = s_n_cold;
    if (nc == 0 && sh == nullptr) return;

    uint4* dst4 = reinterpret_cast<uint4*>(dst) + (int64_t)tok * num_vec8;
    const uint4* sh4 = (sh != nullptr) ? (reinterpret_cast<const uint4*>(sh) + (int64_t)tok * num_vec8) : nullptr;
    const uint4* cg2_4 = reinterpret_cast<const uint4*>(cold_g2);

    if (num_vec8 == 640) {
        // Fast specialized 4x-unrolled H=5120 path: 4 concurrent uint4 loads per thread!
        uint4 vh[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) vh[u] = dst4[tid + u * 160];
        float acc[4][8];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vh[u]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(h2[k]);
                acc[u][2 * k]     = f.x;
                acc[u][2 * k + 1] = f.y;
            }
        }
        if (sh4 != nullptr) {
            uint4 vs[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vs[u] = sh4[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(s2[k]);
                    acc[u][2 * k]     += f.x;
                    acc[u][2 * k + 1] += f.y;
                }
            }
        }
        for (int i = 0; i < nc; ++i) {
            const uint4* row = cg2_4 + (int64_t)s_perm[i] * stride_g2_vec8;
            float const w = s_w[i];
            uint4 vc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vc[u] = row[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(c2[k]);
                    acc[u][2 * k]     = fmaf(w, f.x, acc[u][2 * k]);
                    acc[u][2 * k + 1] = fmaf(w, f.y, acc[u][2 * k + 1]);
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 vout;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                o2[k] = __floats2bfloat162_rn(acc[u][2 * k], acc[u][2 * k + 1]);
            }
            dst4[tid + u * 160] = vout;
        }
        return;
    }

    for (int vec = tid; vec < num_vec8; vec += kFusedFinalizeThreads) {
        uint4 vh = dst4[vec];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vh);
        float acc[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(h2[k]);
            acc[2 * k]     = f.x;
            acc[2 * k + 1] = f.y;
        }
        if (sh4 != nullptr) {
            uint4 vs = sh4[vec];
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(s2[k]);
                acc[2 * k]     += f.x;
                acc[2 * k + 1] += f.y;
            }
        }
        for (int i = 0; i < nc; ++i) {
            uint4 vc = cg2_4[(int64_t)s_perm[i] * stride_g2_vec8 + vec];
            float const w = s_w[i];
            const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(c2[k]);
                acc[2 * k]     = fmaf(w, f.x, acc[2 * k]);
                acc[2 * k + 1] = fmaf(w, f.y, acc[2 * k + 1]);
            }
        }
        uint4 vout;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o2[k] = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
        }
        dst4[vec] = vout;
    }
}

// Mode 2 (v4e): BOTH Hot and Cold ran with `do_finalize=False`!
// 1 CTA/token (160 threads x 4 uint4 = 5120 BF16), WRITE-ONLY `dst`, 4x ILP!
template <typename EwT>
__global__ void fused_hot_cold_finalize_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ sh,
    const __nv_bfloat16* __restrict__ hot_g2,
    const EwT* __restrict__ hot_ew,
    const int32_t* __restrict__ hot_e2p,
    int64_t stride_hot_g2_vec8,
    const __nv_bfloat16* __restrict__ cold_g2,
    const EwT* __restrict__ cold_ew,
    const int32_t* __restrict__ cold_e2p,
    int64_t stride_cold_g2_vec8,
    int M,
    int num_vec8,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= M) return;
    int const tid = (int)threadIdx.x;

    __shared__ int32_t s_raw_hp[kFusedFinalizeMaxTopK];
    __shared__ float s_raw_hw[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_raw_cp[kFusedFinalizeMaxTopK];
    __shared__ float s_raw_cw[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_hperm[kFusedFinalizeMaxTopK];
    __shared__ float s_hw[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_cperm[kFusedFinalizeMaxTopK];
    __shared__ float s_cw[kFusedFinalizeMaxTopK];
    __shared__ int s_nh;
    __shared__ int s_nc;

    if (tid < top_k) {
        int64_t const idx = (int64_t)tok * top_k + tid;
        int32_t const ph = hot_e2p[idx];
        s_raw_hp[tid] = ph;
        s_raw_hw[tid] = (ph >= 0) ? load_ew_as_float<EwT>(hot_ew, idx) : 0.0f;
        if (cold_g2 != nullptr) {
            int32_t const pc = cold_e2p[idx];
            s_raw_cp[tid] = pc;
            s_raw_cw[tid] = (pc >= 0) ? load_ew_as_float<EwT>(cold_ew, idx) : 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int nh = 0, nc = 0;
        for (int k = 0; k < top_k; ++k) {
            if (s_raw_hp[k] >= 0) {
                s_hperm[nh] = s_raw_hp[k];
                s_hw[nh] = s_raw_hw[k];
                ++nh;
            }
            if (cold_g2 != nullptr && s_raw_cp[k] >= 0) {
                s_cperm[nc] = s_raw_cp[k];
                s_cw[nc] = s_raw_cw[k];
                ++nc;
            }
        }
        s_nh = nh;
        s_nc = nc;
    }
    __syncthreads();

    uint4* dst4 = reinterpret_cast<uint4*>(dst) + (int64_t)tok * num_vec8;
    const uint4* sh4 = (sh != nullptr) ? (reinterpret_cast<const uint4*>(sh) + (int64_t)tok * num_vec8) : nullptr;
    const uint4* hg2_4 = reinterpret_cast<const uint4*>(hot_g2);
    const uint4* cg2_4 = reinterpret_cast<const uint4*>(cold_g2);
    int const nh = s_nh;
    int const nc = s_nc;

    if (num_vec8 == 640) {
        float acc[4][8];
        if (sh4 != nullptr) {
            uint4 vs[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vs[u] = sh4[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(s2[k]);
                    acc[u][2 * k]     = f.x;
                    acc[u][2 * k + 1] = f.y;
                }
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[u][e] = 0.0f;
            }
        }
        for (int i = 0; i < nh; ++i) {
            const uint4* row = hg2_4 + (int64_t)s_hperm[i] * stride_hot_g2_vec8;
            float const w = s_hw[i];
            uint4 vh[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vh[u] = row[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vh[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(h2[k]);
                    acc[u][2 * k]     = fmaf(w, f.x, acc[u][2 * k]);
                    acc[u][2 * k + 1] = fmaf(w, f.y, acc[u][2 * k + 1]);
                }
            }
        }
        for (int i = 0; i < nc; ++i) {
            const uint4* row = cg2_4 + (int64_t)s_cperm[i] * stride_cold_g2_vec8;
            float const w = s_cw[i];
            uint4 vc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vc[u] = row[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(c2[k]);
                    acc[u][2 * k]     = fmaf(w, f.x, acc[u][2 * k]);
                    acc[u][2 * k + 1] = fmaf(w, f.y, acc[u][2 * k + 1]);
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 vout;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                o2[k] = __floats2bfloat162_rn(acc[u][2 * k], acc[u][2 * k + 1]);
            }
            dst4[tid + u * 160] = vout;
        }
        return;
    }

    for (int vec = tid; vec < num_vec8; vec += kFusedFinalizeThreads) {
        float acc[8];
        if (sh4 != nullptr) {
            uint4 vs = sh4[vec];
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(s2[k]);
                acc[2 * k]     = f.x;
                acc[2 * k + 1] = f.y;
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
        }
        for (int i = 0; i < nh; ++i) {
            uint4 vh = hg2_4[(int64_t)s_hperm[i] * stride_hot_g2_vec8 + vec];
            float const w = s_hw[i];
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vh);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(h2[k]);
                acc[2 * k]     = fmaf(w, f.x, acc[2 * k]);
                acc[2 * k + 1] = fmaf(w, f.y, acc[2 * k + 1]);
            }
        }
        for (int i = 0; i < nc; ++i) {
            uint4 vc = cg2_4[(int64_t)s_cperm[i] * stride_cold_g2_vec8 + vec];
            float const w = s_cw[i];
            const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(c2[k]);
                acc[2 * k]     = fmaf(w, f.x, acc[2 * k]);
                acc[2 * k + 1] = fmaf(w, f.y, acc[2 * k + 1]);
            }
        }
        uint4 vout;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o2[k] = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
        }
        dst4[vec] = vout;
    }
}

template <typename KernelT, typename... Args>
static inline cudaError_t launch_with_pdl(
    KernelT kernel,
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    Args... args
) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, args...);
#else
    kernel<<<grid, block, 0, stream>>>(args...);
    return cudaGetLastError();
#endif
}

extern "C" {

int launch_fused_cold_finalize_add_bf16(
    void* dst_ptr,
    const void* sh_ptr,
    const void* cold_g2_ptr,
    const void* cold_ew_ptr,
    const int32_t* cold_e2p_ptr,
    int M,
    int H,
    int64_t stride_g2_elems,
    int top_k,
    int ew_is_fp32,
    void* stream_ptr
) {
    if (M <= 0 || H <= 0) return 0;
    if ((H & 7) != 0 || (stride_g2_elems & 7) != 0 || top_k <= 0 || top_k > kFusedFinalizeMaxTopK) {
        return (int)cudaErrorInvalidValue;
    }
    int const num_vec8 = H / 8;
    int64_t const stride_vec8 = stride_g2_elems / 8;
    dim3 grid((unsigned int)M, 1, 1);
    dim3 block(kFusedFinalizeThreads, 1, 1);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
    const auto* sh = reinterpret_cast<const __nv_bfloat16*>(sh_ptr);
    const auto* cg2 = reinterpret_cast<const __nv_bfloat16*>(cold_g2_ptr);
    cudaError_t err;
    if (ew_is_fp32) {
        err = launch_with_pdl(
            fused_cold_finalize_add_bf16_kernel<float>,
            grid, block, stream,
            dst, sh, cg2, reinterpret_cast<const float*>(cold_ew_ptr), cold_e2p_ptr,
            M, num_vec8, stride_vec8, top_k
        );
    } else {
        err = launch_with_pdl(
            fused_cold_finalize_add_bf16_kernel<__nv_bfloat16>,
            grid, block, stream,
            dst, sh, cg2, reinterpret_cast<const __nv_bfloat16*>(cold_ew_ptr), cold_e2p_ptr,
            M, num_vec8, stride_vec8, top_k
        );
    }
    return (int)err;
}

}  // extern "C"



// Mode 3 (v4h): 100% BIT-EXACT Fused Cold Finalize + Hot/Shared Add3!
//   Preserves the EXACT BF16 rounding sequence of:
//     1. cold_bf16 = finalizeKernelWarpPerToken(cold_g2, cold_ew, cold_e2p)
//     2. ab        = bf16(hot + cold_bf16)
//     3. dst       = bf16(ab + sh)
//   While eliminating the entire Cold `finalizeKernelWarpPerToken` write (78.6 MB/L @ M=7680)
//   AND `fused_add3_bf16_vec8_kernel` (314.6 MB/L), and skipping cold loads completely on the
//   ~65-85% of tokens with nc == 0!
template <typename EwT, bool kHasSh>
__global__ void fused_cold_finalize_add_bf16_exact_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ sh,
    const __nv_bfloat16* __restrict__ cold_g2,
    const EwT* __restrict__ cold_ew,
    const int32_t* __restrict__ cold_e2p,
    int M,
    int num_vec8,
    int64_t stride_g2_vec8,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= M) return;
    int const tid = (int)threadIdx.x;

    __shared__ int32_t s_perm[kFusedFinalizeMaxTopK];
    __shared__ float s_w[kFusedFinalizeMaxTopK];
    __shared__ int s_n_cold;

    // G199: Single-barrier warp-0 ballot compaction (eliminates 2nd __syncthreads & serial tid==0 loop,
    // strictly preserving ascending k=0..top_k-1 FP32 sum order -> 100.000% bit-exact!).
    if (tid < 32) {
        int32_t p = -1;
        float w = 0.0f;
        if (tid < top_k) {
            int64_t const idx = (int64_t)tok * top_k + tid;
            p = cold_e2p[idx];
            if (p >= 0) w = load_ew_as_float<EwT>(cold_ew, idx);
        }
        unsigned const mask = __ballot_sync(0xffffffffu, (tid < top_k) && (p >= 0));
        if (tid < top_k && p >= 0) {
            int const rank = __popc(mask & ((1u << tid) - 1u));
            s_perm[rank] = p;
            s_w[rank] = w;
        }
        if (tid == 0) {
            s_n_cold = __popc(mask);
        }
    }
    __syncthreads();

    int const nc = s_n_cold;
    if constexpr (!kHasSh) {
        if (nc == 0) return;
    }

    uint4* dst4 = reinterpret_cast<uint4*>(dst) + (int64_t)tok * num_vec8;
    const uint4* sh4 = kHasSh ? (reinterpret_cast<const uint4*>(sh) + (int64_t)tok * num_vec8) : nullptr;
    const uint4* cg2_4 = reinterpret_cast<const uint4*>(cold_g2);

    if (num_vec8 == 640) {
        if constexpr (kHasSh) {
            // Fast path: 0 cold experts on this token (~65-85% of rows!) -> pure dst = bf16(hot + sh)!
            if (nc == 0) {
                uint4 vh[4], vs[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) vh[u] = dst4[tid + u * 160];
                #pragma unroll
                for (int u = 0; u < 4; ++u) vs[u] = sh4[tid + u * 160];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&vh[u]);
                    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs[u]);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 fh = __bfloat1622float2(h2[k]);
                        float2 fs = __bfloat1622float2(s2[k]);
                        h2[k] = __floats2bfloat162_rn(fh.x + fs.x, fh.y + fs.y);
                    }
                    dst4[tid + u * 160] = vh[u];
                }
                return;
            }
        }

        // Active cold path: exact cold FP32 accumulation -> BF16 round -> hot+cold BF16 -> +sh BF16
        float c_acc[4][8];
        {
            const uint4* row0 = cg2_4 + (int64_t)s_perm[0] * stride_g2_vec8;
            float const w0 = s_w[0];
            uint4 vc0[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vc0[u] = row0[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc0[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(c2[k]);
                    c_acc[u][2 * k]     = w0 * f.x;
                    c_acc[u][2 * k + 1] = w0 * f.y;
                }
            }
        }
        for (int i = 1; i < nc; ++i) {
            const uint4* row = cg2_4 + (int64_t)s_perm[i] * stride_g2_vec8;
            float const w = s_w[i];
            uint4 vc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vc[u] = row[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(c2[k]);
                    c_acc[u][2 * k]     = fmaf(w, f.x, c_acc[u][2 * k]);
                    c_acc[u][2 * k + 1] = fmaf(w, f.y, c_acc[u][2 * k + 1]);
                }
            }
        }
        uint4 vh[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) vh[u] = dst4[tid + u * 160];
        if constexpr (kHasSh) {
            uint4 vs[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vs[u] = sh4[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&vh[u]);
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[u][2 * k], c_acc[u][2 * k + 1]);
                    float2 fc = __bfloat1622float2(c_bf16);
                    float2 fh = __bfloat1622float2(h2[k]);
                    __nv_bfloat162 ab = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
                    float2 fab = __bfloat1622float2(ab);
                    float2 fs = __bfloat1622float2(s2[k]);
                    h2[k] = __floats2bfloat162_rn(fab.x + fs.x, fab.y + fs.y);
                }
                dst4[tid + u * 160] = vh[u];
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&vh[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[u][2 * k], c_acc[u][2 * k + 1]);
                    float2 fc = __bfloat1622float2(c_bf16);
                    float2 fh = __bfloat1622float2(h2[k]);
                    h2[k] = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
                }
                dst4[tid + u * 160] = vh[u];
            }
        }
        return;
    }

    // Generic fallback for non-5120 H
    for (int vec = tid; vec < num_vec8; vec += kFusedFinalizeThreads) {
        float c_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < nc; ++i) {
            uint4 vc = cg2_4[(int64_t)s_perm[i] * stride_g2_vec8 + vec];
            float const w = s_w[i];
            const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(c2[k]);
                c_acc[2 * k]     = fmaf(w, f.x, c_acc[2 * k]);
                c_acc[2 * k + 1] = fmaf(w, f.y, c_acc[2 * k + 1]);
            }
        }
        uint4 vh = dst4[vec];
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&vh);
        if constexpr (kHasSh) {
            uint4 vs = sh4[vec];
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[2 * k], c_acc[2 * k + 1]);
                float2 fc = __bfloat1622float2(c_bf16);
                float2 fh = __bfloat1622float2(h2[k]);
                __nv_bfloat162 ab = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
                float2 fab = __bfloat1622float2(ab);
                float2 fs = __bfloat1622float2(s2[k]);
                h2[k] = __floats2bfloat162_rn(fab.x + fs.x, fab.y + fs.y);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[2 * k], c_acc[2 * k + 1]);
                float2 fc = __bfloat1622float2(c_bf16);
                float2 fh = __bfloat1622float2(h2[k]);
                h2[k] = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
            }
        }
        dst4[vec] = vh;
    }
}

extern "C" {

int launch_fused_cold_finalize_add_bf16_exact(
    void* dst_ptr,
    const void* sh_ptr,
    const void* cold_g2_ptr,
    const void* cold_ew_ptr,
    const int32_t* cold_e2p_ptr,
    int M,
    int H,
    int64_t stride_g2_elems,
    int top_k,
    int ew_is_fp32,
    void* stream_ptr
) {
    if (M <= 0 || H <= 0) return 0;
    if ((H & 7) != 0 || (stride_g2_elems & 7) != 0 || top_k <= 0 || top_k > kFusedFinalizeMaxTopK) {
        return (int)cudaErrorInvalidValue;
    }
    int const num_vec8 = H / 8;
    int64_t const stride_vec8 = stride_g2_elems / 8;
    dim3 grid((unsigned int)M, 1, 1);
    dim3 block(kFusedFinalizeThreads, 1, 1);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
    const auto* sh = reinterpret_cast<const __nv_bfloat16*>(sh_ptr);
    const auto* cg2 = reinterpret_cast<const __nv_bfloat16*>(cold_g2_ptr);
    cudaError_t err;
    if (sh != nullptr) {
        if (ew_is_fp32) {
            err = launch_with_pdl(
                fused_cold_finalize_add_bf16_exact_kernel<float, true>,
                grid, block, stream,
                dst, sh, cg2, reinterpret_cast<const float*>(cold_ew_ptr), cold_e2p_ptr,
                M, num_vec8, stride_vec8, top_k
            );
        } else {
            err = launch_with_pdl(
                fused_cold_finalize_add_bf16_exact_kernel<__nv_bfloat16, true>,
                grid, block, stream,
                dst, sh, cg2, reinterpret_cast<const __nv_bfloat16*>(cold_ew_ptr), cold_e2p_ptr,
                M, num_vec8, stride_vec8, top_k
            );
        }
    } else {
        if (ew_is_fp32) {
            err = launch_with_pdl(
                fused_cold_finalize_add_bf16_exact_kernel<float, false>,
                grid, block, stream,
                dst, sh, cg2, reinterpret_cast<const float*>(cold_ew_ptr), cold_e2p_ptr,
                M, num_vec8, stride_vec8, top_k
            );
        } else {
            err = launch_with_pdl(
                fused_cold_finalize_add_bf16_exact_kernel<__nv_bfloat16, false>,
                grid, block, stream,
                dst, sh, cg2, reinterpret_cast<const __nv_bfloat16*>(cold_ew_ptr), cold_e2p_ptr,
                M, num_vec8, stride_vec8, top_k
            );
        }
    }
    return (int)err;
}

int launch_fused_hot_cold_finalize_add_bf16(
    void* dst_ptr,
    const void* sh_ptr,
    const void* hot_g2_ptr,
    const void* hot_ew_ptr,
    const int32_t* hot_e2p_ptr,
    int64_t stride_hot_g2_elems,
    const void* cold_g2_ptr,
    const void* cold_ew_ptr,
    const int32_t* cold_e2p_ptr,
    int64_t stride_cold_g2_elems,
    int M,
    int H,
    int top_k,
    int ew_is_fp32,
    void* stream_ptr
) {
    if (M <= 0 || H <= 0) return 0;
    if ((H & 7) != 0 || (stride_hot_g2_elems & 7) != 0 || (cold_g2_ptr != nullptr && (stride_cold_g2_elems & 7) != 0) ||
        top_k <= 0 || top_k > kFusedFinalizeMaxTopK) {
        return (int)cudaErrorInvalidValue;
    }
    int const num_vec8 = H / 8;
    int64_t const stride_h_vec8 = stride_hot_g2_elems / 8;
    int64_t const stride_c_vec8 = stride_cold_g2_elems / 8;
    dim3 grid((unsigned int)M, 1, 1);
    dim3 block(kFusedFinalizeThreads, 1, 1);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
    const auto* sh = reinterpret_cast<const __nv_bfloat16*>(sh_ptr);
    const auto* hg2 = reinterpret_cast<const __nv_bfloat16*>(hot_g2_ptr);
    const auto* cg2 = reinterpret_cast<const __nv_bfloat16*>(cold_g2_ptr);
    cudaError_t err;
    if (ew_is_fp32) {
        err = launch_with_pdl(
            fused_hot_cold_finalize_add_bf16_kernel<float>,
            grid, block, stream,
            dst, sh, hg2, reinterpret_cast<const float*>(hot_ew_ptr), hot_e2p_ptr, stride_h_vec8,
            cg2, reinterpret_cast<const float*>(cold_ew_ptr), cold_e2p_ptr, stride_c_vec8,
            M, num_vec8, top_k
        );
    } else {
        err = launch_with_pdl(
            fused_hot_cold_finalize_add_bf16_kernel<__nv_bfloat16>,
            grid, block, stream,
            dst, sh, hg2, reinterpret_cast<const __nv_bfloat16*>(hot_ew_ptr), hot_e2p_ptr, stride_h_vec8,
            cg2, reinterpret_cast<const __nv_bfloat16*>(cold_ew_ptr), cold_e2p_ptr, stride_c_vec8,
            M, num_vec8, top_k
        );
    }
    return (int)err;
}

}  // extern "C"



// Mode 4 (v4o): 100% BIT-EXACT Register-Lean 320-Thread Fused Hot + Cold + Shared Finalize!
//   Uses 320 threads/CTA (10 warps, 2 uint4s/thread) and packs h_acc -> __nv_bfloat162[2][4] (8 regs)
//   BEFORE computing c_acc[2][8], eliminating the 104-reg spill of v4i while preserving exact BF16 rounding!
static constexpr int kFusedFinalizeThreadsHC = 320;
template <typename EwT>
__global__ void __launch_bounds__(320, 4) fused_hot_cold_finalize_add_bf16_exact_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ sh,
    const __nv_bfloat16* __restrict__ hot_g2,
    const EwT* __restrict__ hot_ew,
    const int32_t* __restrict__ hot_e2p,
    int64_t stride_hot_g2_vec8,
    const __nv_bfloat16* __restrict__ cold_g2,
    const EwT* __restrict__ cold_ew,
    const int32_t* __restrict__ cold_e2p,
    int64_t stride_cold_g2_vec8,
    int M,
    int num_vec8,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= M) return;
    int const tid = (int)threadIdx.x;

    __shared__ int32_t s_raw_hp[kFusedFinalizeMaxTopK];
    __shared__ float s_raw_hw[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_raw_cp[kFusedFinalizeMaxTopK];
    __shared__ float s_raw_cw[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_hperm[kFusedFinalizeMaxTopK];
    __shared__ float s_hw[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_cperm[kFusedFinalizeMaxTopK];
    __shared__ float s_cw[kFusedFinalizeMaxTopK];
    __shared__ int s_nh;
    __shared__ int s_nc;

    if (tid < top_k) {
        int64_t const idx = (int64_t)tok * top_k + tid;
        int32_t const ph = hot_e2p[idx];
        s_raw_hp[tid] = ph;
        s_raw_hw[tid] = (ph >= 0) ? load_ew_as_float<EwT>(hot_ew, idx) : 0.0f;
        if (cold_g2 != nullptr) {
            int32_t const pc = cold_e2p[idx];
            s_raw_cp[tid] = pc;
            s_raw_cw[tid] = (pc >= 0) ? load_ew_as_float<EwT>(cold_ew, idx) : 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int nh = 0, nc = 0;
        for (int k = 0; k < top_k; ++k) {
            if (s_raw_hp[k] >= 0) {
                s_hperm[nh] = s_raw_hp[k];
                s_hw[nh] = s_raw_hw[k];
                ++nh;
            }
            if (cold_g2 != nullptr && s_raw_cp[k] >= 0) {
                s_cperm[nc] = s_raw_cp[k];
                s_cw[nc] = s_raw_cw[k];
                ++nc;
            }
        }
        s_nh = nh;
        s_nc = nc;
    }
    __syncthreads();

    uint4* dst4 = reinterpret_cast<uint4*>(dst) + (int64_t)tok * num_vec8;
    const uint4* sh4 = (sh != nullptr) ? (reinterpret_cast<const uint4*>(sh) + (int64_t)tok * num_vec8) : nullptr;
    const uint4* hg2_4 = reinterpret_cast<const uint4*>(hot_g2);
    const uint4* cg2_4 = reinterpret_cast<const uint4*>(cold_g2);
    int const nh = s_nh;
    int const nc = s_nc;

    if (num_vec8 == 640) {
        __nv_bfloat162 h_bf16[2][4];
        {
            float h_acc[2][8];
            if (nh > 0) {
                const uint4* row0 = hg2_4 + (int64_t)s_hperm[0] * stride_hot_g2_vec8;
                float const w0 = s_hw[0];
                uint4 vh0[2];
                vh0[0] = row0[tid];
                vh0[1] = row0[tid + 320];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vh0[u]);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 f = __bfloat1622float2(h2[k]);
                        h_acc[u][2 * k]     = w0 * f.x;
                        h_acc[u][2 * k + 1] = w0 * f.y;
                    }
                }
                for (int i = 1; i < nh; ++i) {
                    const uint4* row = hg2_4 + (int64_t)s_hperm[i] * stride_hot_g2_vec8;
                    float const w = s_hw[i];
                    uint4 vh[2];
                    vh[0] = row[tid];
                    vh[1] = row[tid + 320];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vh[u]);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float2 f = __bfloat1622float2(h2[k]);
                            h_acc[u][2 * k]     = fmaf(w, f.x, h_acc[u][2 * k]);
                            h_acc[u][2 * k + 1] = fmaf(w, f.y, h_acc[u][2 * k + 1]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) h_acc[u][e] = 0.0f;
                }
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    h_bf16[u][k] = __floats2bfloat162_rn(h_acc[u][2 * k], h_acc[u][2 * k + 1]);
                }
            }
        }

        if (nc == 0) {
            if (sh4 != nullptr) {
                uint4 vs[2];
                vs[0] = sh4[tid];
                vs[1] = sh4[tid + 320];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    uint4 vout;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
                    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs[u]);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 fh = __bfloat1622float2(h_bf16[u][k]);
                        float2 fs = __bfloat1622float2(s2[k]);
                        o2[k] = __floats2bfloat162_rn(fh.x + fs.x, fh.y + fs.y);
                    }
                    dst4[tid + u * 320] = vout;
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    uint4 vout;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) o2[k] = h_bf16[u][k];
                    dst4[tid + u * 320] = vout;
                }
            }
            return;
        }

        float c_acc[2][8];
        {
            const uint4* row0 = cg2_4 + (int64_t)s_cperm[0] * stride_cold_g2_vec8;
            float const w0 = s_cw[0];
            uint4 vc0[2];
            vc0[0] = row0[tid];
            vc0[1] = row0[tid + 320];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc0[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(c2[k]);
                    c_acc[u][2 * k]     = w0 * f.x;
                    c_acc[u][2 * k + 1] = w0 * f.y;
                }
            }
        }
        for (int i = 1; i < nc; ++i) {
            const uint4* row = cg2_4 + (int64_t)s_cperm[i] * stride_cold_g2_vec8;
            float const w = s_cw[i];
            uint4 vc[2];
            vc[0] = row[tid];
            vc[1] = row[tid + 320];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(c2[k]);
                    c_acc[u][2 * k]     = fmaf(w, f.x, c_acc[u][2 * k]);
                    c_acc[u][2 * k + 1] = fmaf(w, f.y, c_acc[u][2 * k + 1]);
                }
            }
        }
        if (sh4 != nullptr) {
            uint4 vs[2];
            vs[0] = sh4[tid];
            vs[1] = sh4[tid + 320];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint4 vout;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[u][2 * k], c_acc[u][2 * k + 1]);
                    float2 fh = __bfloat1622float2(h_bf16[u][k]);
                    float2 fc = __bfloat1622float2(c_bf16);
                    __nv_bfloat162 ab = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
                    float2 fab = __bfloat1622float2(ab);
                    float2 fs = __bfloat1622float2(s2[k]);
                    o2[k] = __floats2bfloat162_rn(fab.x + fs.x, fab.y + fs.y);
                }
                dst4[tid + u * 320] = vout;
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint4 vout;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[u][2 * k], c_acc[u][2 * k + 1]);
                    float2 fh = __bfloat1622float2(h_bf16[u][k]);
                    float2 fc = __bfloat1622float2(c_bf16);
                    o2[k] = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
                }
                dst4[tid + u * 320] = vout;
            }
        }
        return;
    }

    for (int vec = tid; vec < num_vec8; vec += kFusedFinalizeThreadsHC) {
        float h_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < nh; ++i) {
            uint4 vh = hg2_4[(int64_t)s_hperm[i] * stride_hot_g2_vec8 + vec];
            float const w = s_hw[i];
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vh);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(h2[k]);
                h_acc[2 * k]     = fmaf(w, f.x, h_acc[2 * k]);
                h_acc[2 * k + 1] = fmaf(w, f.y, h_acc[2 * k + 1]);
            }
        }
        float c_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < nc; ++i) {
            uint4 vc = cg2_4[(int64_t)s_cperm[i] * stride_cold_g2_vec8 + vec];
            float const w = s_cw[i];
            const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(c2[k]);
                c_acc[2 * k]     = fmaf(w, f.x, c_acc[2 * k]);
                c_acc[2 * k + 1] = fmaf(w, f.y, c_acc[2 * k + 1]);
            }
        }
        uint4 vout;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
        uint4 vs = (sh4 != nullptr) ? sh4[vec] : uint4{0, 0, 0, 0};
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat162 h_bf16 = __floats2bfloat162_rn(h_acc[2 * k], h_acc[2 * k + 1]);
            __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[2 * k], c_acc[2 * k + 1]);
            float2 fh = __bfloat1622float2(h_bf16);
            float2 fc = __bfloat1622float2(c_bf16);
            __nv_bfloat162 ab = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
            if (sh4 != nullptr) {
                float2 fab = __bfloat1622float2(ab);
                float2 fs = __bfloat1622float2(s2[k]);
                o2[k] = __floats2bfloat162_rn(fab.x + fs.x, fab.y + fs.y);
            } else {
                o2[k] = ab;
            }
        }
        dst4[vec] = vout;
    }
}

extern "C" {

int launch_fused_hot_cold_finalize_add_bf16_exact(
    void* dst_ptr,
    const void* sh_ptr,
    const void* hot_g2_ptr,
    const void* hot_ew_ptr,
    const int32_t* hot_e2p_ptr,
    int64_t stride_hot_g2_elems,
    const void* cold_g2_ptr,
    const void* cold_ew_ptr,
    const int32_t* cold_e2p_ptr,
    int64_t stride_cold_g2_elems,
    int M,
    int H,
    int top_k,
    int ew_is_fp32,
    void* stream_ptr
) {
    if (M <= 0 || H <= 0) return 0;
    if ((H & 7) != 0 || (stride_hot_g2_elems & 7) != 0 || (cold_g2_ptr != nullptr && (stride_cold_g2_elems & 7) != 0) ||
        top_k <= 0 || top_k > kFusedFinalizeMaxTopK) {
        return (int)cudaErrorInvalidValue;
    }
    int const num_vec8 = H / 8;
    int64_t const stride_h_vec8 = stride_hot_g2_elems / 8;
    int64_t const stride_c_vec8 = stride_cold_g2_elems / 8;
    dim3 grid((unsigned int)M, 1, 1);
    dim3 block(kFusedFinalizeThreadsHC, 1, 1);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
    const auto* sh = reinterpret_cast<const __nv_bfloat16*>(sh_ptr);
    const auto* hg2 = reinterpret_cast<const __nv_bfloat16*>(hot_g2_ptr);
    const auto* cg2 = reinterpret_cast<const __nv_bfloat16*>(cold_g2_ptr);
    cudaError_t err;
    if (ew_is_fp32) {
        err = launch_with_pdl(
            fused_hot_cold_finalize_add_bf16_exact_kernel<float>,
            grid, block, stream,
            dst, sh, hg2, reinterpret_cast<const float*>(hot_ew_ptr), hot_e2p_ptr, stride_h_vec8,
            cg2, reinterpret_cast<const float*>(cold_ew_ptr), cold_e2p_ptr, stride_c_vec8,
            M, num_vec8, top_k
        );
    } else {
        err = launch_with_pdl(
            fused_hot_cold_finalize_add_bf16_exact_kernel<__nv_bfloat16>,
            grid, block, stream,
            dst, sh, hg2, reinterpret_cast<const __nv_bfloat16*>(hot_ew_ptr), hot_e2p_ptr, stride_h_vec8,
            cg2, reinterpret_cast<const __nv_bfloat16*>(cold_ew_ptr), cold_e2p_ptr, stride_c_vec8,
            M, num_vec8, top_k
        );
    }
    return (int)err;
}

}  // extern "C"



// ============================================================================
// v4f: 100% Bit-Exact Shared-Expert MXFP8 Quantization Fusion Kernels
// ============================================================================
// 1) swizzle_mxfp8_scale_128x4_kernel:
//    Swizzles the ALREADY-COMPUTED [M, K/32] linear UE8M0 scale from Hot+Cold
//    MoE (only 983 KB at M=6144, K=5120!) into FlashInfer's F8_128x4 layout so
//    shared_experts.gate_up_proj reuses x_fp8 directly (skips 40x full 5120-wide
//    MXFP8QuantizeSwizzledKernel -> saves ~0.72 ms/step, 100.000% bit-exact!).
// 2) fused_silu_mul_clamp_mxfp8_swizzled_kernel:
//    Fuses SiluAndMulWithClamp(gate_up [M, 2*I] bf16) + MXFP8 E4M3 quantization
//    + F8_128x4 scale swizzle into ONE 2-thread-per-SF-block kernel (skips 40x
//    act_and_mul_kernel + 40x MXFP8QuantizeSwizzledKernel(2304) -> saves ~0.83 ms/step!).

__device__ __forceinline__ int64_t sf_swizzle_128x4_idx(int row, int col, int num_k_tiles) {
    int const mt = row >> 7;
    int const r_in = row & 127;
    int const r_div32 = r_in >> 5;
    int const r_mod32 = r_in & 31;
    int const kt = col >> 2;
    int const c_mod4 = col & 3;
    return (((((int64_t)mt * num_k_tiles + kt) * 32 + r_mod32) * 4 + r_div32) * 4 + c_mod4);
}

__global__ void swizzle_mxfp8_scale_128x4_kernel(
    const uint8_t* __restrict__ src_linear,
    uint8_t* __restrict__ dst_swiz,
    int M,
    int m_padded,
    int scale_cols,
    int k_scale_padded,
    int num_k_tiles
) {
    // 1 thread copies a 4-byte k-tile (c_mod4 = 0..3) at (row, kt) -> 32-bit aligned store!
    int64_t const total_quads = (int64_t)m_padded * num_k_tiles;
    int64_t const tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t const stride = (int64_t)gridDim.x * blockDim.x;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_swiz);
    bool const cols_aligned4 = ((scale_cols & 3) == 0);
    for (int64_t idx = tid; idx < total_quads; idx += stride) {
        int const row = (int)(idx / num_k_tiles);
        int const kt = (int)(idx - (int64_t)row * num_k_tiles);
        int const c0 = kt * 4;
        uint32_t val = 0u;
        if (row < M) {
            if (cols_aligned4 && c0 + 4 <= scale_cols) {
                val = *reinterpret_cast<const uint32_t*>(src_linear + (int64_t)row * scale_cols + c0);
            } else {
                uint8_t b[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c0 + j < scale_cols) b[j] = src_linear[(int64_t)row * scale_cols + c0 + j];
                }
                val = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
            }
        }
        int64_t const d_byte = sf_swizzle_128x4_idx(row, c0, num_k_tiles);
        dst32[d_byte >> 2] = val;
    }
}

__device__ __forceinline__ uint8_t dsv41_float_to_ue8m0(float v) {
    if (!(v > 0.0f)) return 0u;
    uint32_t const bits = __float_as_uint(v);
    uint32_t const exp_b = (bits >> 23) & 0xFFu;
    uint32_t const mant = bits & 0x7FFFFFu;
    if (exp_b == 0u) {
        return (mant > 0x400000u) ? 1u : 0u;
    }
    uint32_t res = exp_b + (mant != 0u ? 1u : 0u);
    if (res > 254u) res = 254u;
    return (uint8_t)res;
}

__device__ __forceinline__ float dsv41_ue8m0_to_inv_scale(uint8_t sf) {
    return (sf == 0u) ? 0.0f : __uint_as_float((254u - (uint32_t)sf) << 23);
}

// 2 threads per 32-element MXFP8 block (16 elements/thread = 2 x uint4 BF16 loads -> 1 x uint4 E4M3 store!).
// Handles padded SF rows [M, m_padded) cleanly inside the same kernel (zero separate memset!).
__global__ void fused_silu_mul_clamp_mxfp8_swizzled_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_swiz,
    int M,
    int m_padded,
    int inter_size,
    int scale_cols,
    int num_k_tiles,
    float swiglu_limit,
    int has_limit
) {
    // 256 threads/CTA = 128 SF-blocks/CTA; lane_pair = threadIdx.x & 1 (0 = elems 0..15, 1 = elems 16..31)
    int64_t const sf_block_id = ((int64_t)blockIdx.x * (blockDim.x >> 1)) + (threadIdx.x >> 1);
    int64_t const total_sf_blocks = (int64_t)m_padded * scale_cols;
    if (sf_block_id >= total_sf_blocks) return;

    int const half = (int)(threadIdx.x & 1);
    int const row = (int)(sf_block_id / scale_cols);
    int const col_sf = (int)(sf_block_id - (int64_t)row * scale_cols);

    if (row >= M) {
        if (half == 0) {
            out_sf_swiz[sf_swizzle_128x4_idx(row, col_sf, num_k_tiles)] = 0u;
        }
        return;
    }

    int const col_elem = col_sf * 32 + half * 16;
    int64_t const row_in_base = (int64_t)row * (2 * inter_size);
    const uint4* g4 = reinterpret_cast<const uint4*>(gate_up + row_in_base + col_elem);
    const uint4* u4 = reinterpret_cast<const uint4*>(gate_up + row_in_base + inter_size + col_elem);

    uint4 vg0 = g4[0], vg1 = g4[1];
    uint4 vu0 = u4[0], vu1 = u4[1];
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&vg0);
    const __nv_bfloat162* g2b = reinterpret_cast<const __nv_bfloat162*>(&vg1);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&vu0);
    const __nv_bfloat162* u2b = reinterpret_cast<const __nv_bfloat162*>(&vu1);

    __nv_bfloat162 ob_arr[8];
    __nv_bfloat162 amax_pair = __bfloat162bfloat162(__ushort_as_bfloat16(0));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 fg = __bfloat1622float2(i < 4 ? g2[i] : g2b[i - 4]);
        float2 fu = __bfloat1622float2(i < 4 ? u2[i] : u2b[i - 4]);
        float gx = fg.x, gy = fg.y, ux = fu.x, uy = fu.y;
        if (has_limit) {
            gx = fminf(gx, swiglu_limit);
            gy = fminf(gy, swiglu_limit);
            ux = fmaxf(-swiglu_limit, fminf(ux, swiglu_limit));
            uy = fmaxf(-swiglu_limit, fminf(uy, swiglu_limit));
        }
        float sx = __bfloat162float(__float2bfloat16_rn(gx / (1.0f + expf(-gx))));
        float sy = __bfloat162float(__float2bfloat16_rn(gy / (1.0f + expf(-gy))));
        // Round through BF16 to match stock SiluAndMulWithClamp(bf16) -> mxfp8_quantize bit-identically!
        __nv_bfloat162 ob = __floats2bfloat162_rn(sx * ux, sy * uy);
        ob_arr[i] = ob;
        amax_pair = __hmax2(amax_pair, __habs2(ob));
    }

    __nv_bfloat16 const local_amax = __hmax(amax_pair.x, amax_pair.y);
    uint32_t const other_amax_u = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)__bfloat16_as_ushort(local_amax), 1);
    __nv_bfloat16 const block_amax = __hmax(local_amax, __ushort_as_bfloat16((uint16_t)other_amax_u));
    float const scaled_amax = __bfloat162float(block_amax) * (1.0f / 448.0f);
    uint32_t sf_u32;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("{ .reg .b16 sf; cvt.rp.satfinite.ue8m0x2.f32 sf, %1, %1; "
        "cvt.u32.u16 %0, sf; and.b32 %0, %0, 255; }"
        : "=r"(sf_u32) : "f"(scaled_amax));
#else
    sf_u32 = (uint32_t)dsv41_float_to_ue8m0(scaled_amax);
#endif
    uint8_t const sf = (uint8_t)sf_u32;
    __nv_bfloat16 const sf_inv_s = (sf_u32 == 0u)
        ? __ushort_as_bfloat16(0)
        : __ushort_as_bfloat16((uint16_t)((254u - sf_u32) << 7));
    __nv_bfloat162 const sf_inv = __bfloat162bfloat162(sf_inv_s);

    uint4 qout;
    qout.x = __nv_fp8x4_e4m3(__hmul2(ob_arr[0], sf_inv), __hmul2(ob_arr[1], sf_inv)).__x;
    qout.y = __nv_fp8x4_e4m3(__hmul2(ob_arr[2], sf_inv), __hmul2(ob_arr[3], sf_inv)).__x;
    qout.z = __nv_fp8x4_e4m3(__hmul2(ob_arr[4], sf_inv), __hmul2(ob_arr[5], sf_inv)).__x;
    qout.w = __nv_fp8x4_e4m3(__hmul2(ob_arr[6], sf_inv), __hmul2(ob_arr[7], sf_inv)).__x;
    *reinterpret_cast<uint4*>(out_fp8 + (int64_t)row * inter_size + col_elem) = qout;

    if (half == 0) {
        out_sf_swiz[sf_swizzle_128x4_idx(row, col_sf, num_k_tiles)] = sf;
    }
}

// v4o: Specialized 1-CTA-per-row 288-thread (9-warp) kernel for DeepSeek-V4.1 inter_size == 2304!
//   - 4 threads per 32-elem MXFP8 block (8 elems/thread = 1 uint4 gate + 1 uint4 up -> 1 uint2 E4M3!)
//   - ZERO integer division, 2x MUFU throughput for IEEE expf(), packed uint32_t F8_128x4 SF stores, FULL PDL!
__global__ void __launch_bounds__(288, 4) fused_silu_mul_clamp_mxfp8_swizzled_2304_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_swiz,
    int M,
    float swiglu_limit,
    int has_limit
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const row = (int)blockIdx.x;
    int const tid = (int)threadIdx.x;  // 0..287 (9 warps, 18 half-warps = 18 k-tiles!)
    uint32_t* sf32 = reinterpret_cast<uint32_t*>(out_sf_swiz);

    if (row >= M) {
        if (tid < 18) {
            int64_t const word_off =
                (((int64_t)(row >> 7) * 18 + tid) << 7) + ((row & 31) << 2) + ((row & 127) >> 5);
            sf32[word_off] = 0u;
        }
        return;
    }

    int64_t const row_in_base = (int64_t)row * 4608;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate_up + row_in_base);
    const uint4* u4 = reinterpret_cast<const uint4*>(gate_up + row_in_base + 2304);
    uint4 const vg = g4[tid];
    uint4 const vu = u4[tid];
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&vg);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&vu);

    __nv_bfloat162 ob_arr[4];
    __nv_bfloat162 amax_pair = __bfloat162bfloat162(__ushort_as_bfloat16(0));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg = __bfloat1622float2(g2[i]);
        float2 fu = __bfloat1622float2(u2[i]);
        float gx = fg.x, gy = fg.y, ux = fu.x, uy = fu.y;
        if (has_limit) {
            gx = fminf(gx, swiglu_limit);
            gy = fminf(gy, swiglu_limit);
            ux = fmaxf(-swiglu_limit, fminf(ux, swiglu_limit));
            uy = fmaxf(-swiglu_limit, fminf(uy, swiglu_limit));
        }
        float sx = __bfloat162float(__float2bfloat16_rn(gx / (1.0f + expf(-gx))));
        float sy = __bfloat162float(__float2bfloat16_rn(gy / (1.0f + expf(-gy))));
        __nv_bfloat162 ob = __floats2bfloat162_rn(sx * ux, sy * uy);
        ob_arr[i] = ob;
        amax_pair = __hmax2(amax_pair, __habs2(ob));
    }

    __nv_bfloat16 amax = __hmax(amax_pair.x, amax_pair.y);
    uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)__bfloat16_as_ushort(amax), 1);
    amax = __hmax(amax, __ushort_as_bfloat16((uint16_t)a1));
    uint32_t a2 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)__bfloat16_as_ushort(amax), 2);
    amax = __hmax(amax, __ushort_as_bfloat16((uint16_t)a2));

    float const scaled_amax = __bfloat162float(amax) * (1.0f / 448.0f);
    uint32_t sf_u32;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("{ .reg .b16 sf; cvt.rp.satfinite.ue8m0x2.f32 sf, %1, %1; "
        "cvt.u32.u16 %0, sf; and.b32 %0, %0, 255; }"
        : "=r"(sf_u32) : "f"(scaled_amax));
    if (sf_u32 > 254u) sf_u32 = 254u;
#else
    sf_u32 = (uint32_t)dsv41_float_to_ue8m0(scaled_amax);
#endif
    __nv_bfloat16 const sf_inv_s = (sf_u32 == 0u)
        ? __ushort_as_bfloat16(0)
        : __ushort_as_bfloat16((uint16_t)((254u - sf_u32) << 7));
    __nv_bfloat162 const sf_inv = __bfloat162bfloat162(sf_inv_s);

    uint2 qout;
    qout.x = __nv_fp8x4_e4m3(__hmul2(ob_arr[0], sf_inv), __hmul2(ob_arr[1], sf_inv)).__x;
    qout.y = __nv_fp8x4_e4m3(__hmul2(ob_arr[2], sf_inv), __hmul2(ob_arr[3], sf_inv)).__x;
    uint2* out_u2 = reinterpret_cast<uint2*>(out_fp8 + (int64_t)row * 2304);
    out_u2[tid] = qout;

    // Pack 4 consecutive group scales (threads 0,4,8,12 of each half-warp) -> 1 uint32_t F8_128x4 store!
    uint32_t const sf1 = __shfl_down_sync(0xFFFFFFFFu, sf_u32, 4);
    uint32_t const sf2 = __shfl_down_sync(0xFFFFFFFFu, sf_u32, 8);
    uint32_t const sf3 = __shfl_down_sync(0xFFFFFFFFu, sf_u32, 12);
    if ((tid & 15) == 0) {
        int const kt = tid >> 4;  // 0..17
        uint32_t const packed = sf_u32 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
        int64_t const word_off =
            (((int64_t)(row >> 7) * 18 + kt) << 7) + ((row & 31) << 2) + ((row & 127) >> 5);
        sf32[word_off] = packed;
    }
}

extern "C" {

int launch_swizzle_mxfp8_scale_128x4(
    const void* src_linear_ptr,
    void* dst_swiz_ptr,
    int M,
    int scale_cols,
    void* stream_ptr
) {
    if (M <= 0 || scale_cols <= 0) return 0;
    int const num_m_tiles = (M + 127) / 128;
    int const num_k_tiles = (scale_cols + 3) / 4;
    int const m_padded = num_m_tiles * 128;
    int const k_scale_padded = num_k_tiles * 4;
    int64_t const total_quads = (int64_t)m_padded * num_k_tiles;
    int const threads = 256;
    int blocks = (int)((total_quads + threads - 1) / threads);
    if (blocks > 8192) blocks = 8192;
    swizzle_mxfp8_scale_128x4_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(
        reinterpret_cast<const uint8_t*>(src_linear_ptr),
        reinterpret_cast<uint8_t*>(dst_swiz_ptr),
        M, m_padded, scale_cols, k_scale_padded, num_k_tiles
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_fused_silu_mul_clamp_mxfp8_swizzled_v4s(
    const void*, void*, void*, int, int, float, int, int, void*);

int launch_fused_silu_mul_clamp_mxfp8_swizzled(
    const void* gate_up_ptr,
    void* out_fp8_ptr,
    void* out_sf_swiz_ptr,
    int M,
    int inter_size,
    float swiglu_limit,
    int has_limit,
    void* stream_ptr
) {
    if (M <= 0 || inter_size <= 0) return 0;
    if ((inter_size & 31) != 0) return (int)cudaErrorInvalidValue;
    int const scale_cols = inter_size / 32;
    if ((scale_cols & 3) != 0) return (int)cudaErrorInvalidValue;  // 2304/32=72 (multiple of 4)
    int const num_m_tiles = (M + 127) / 128;
    int const m_padded = num_m_tiles * 128;
    if (inter_size == 2304 && (((uintptr_t)gate_up_ptr & 15u) == 0u) && (((uintptr_t)out_fp8_ptr & 7u) == 0u)) {
        if (((uintptr_t)out_sf_swiz_ptr & 15u) == 0u) {
            return launch_fused_silu_mul_clamp_mxfp8_swizzled_v4s(
                gate_up_ptr, out_fp8_ptr, out_sf_swiz_ptr, M, inter_size, swiglu_limit, has_limit, 1, stream_ptr
            );
        }
        cudaError_t err = launch_with_pdl(
            fused_silu_mul_clamp_mxfp8_swizzled_2304_kernel,
            dim3((unsigned int)m_padded, 1, 1),
            dim3(288, 1, 1),
            (cudaStream_t)stream_ptr,
            reinterpret_cast<const __nv_bfloat16*>(gate_up_ptr),
            reinterpret_cast<uint8_t*>(out_fp8_ptr),
            reinterpret_cast<uint8_t*>(out_sf_swiz_ptr),
            M, swiglu_limit, has_limit
        );
        return (int)err;
    }
    int const num_k_tiles = scale_cols / 4;
    int64_t const total_sf_blocks = (int64_t)m_padded * scale_cols;
    int const threads = 256;  // 128 SF blocks per CTA
    int const blocks = (int)((total_sf_blocks + 127) / 128);
    fused_silu_mul_clamp_mxfp8_swizzled_kernel<<<blocks, threads, 0, (cudaStream_t)stream_ptr>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up_ptr),
        reinterpret_cast<uint8_t*>(out_fp8_ptr),
        reinterpret_cast<uint8_t*>(out_sf_swiz_ptr),
        M, m_padded, inter_size, scale_cols, num_k_tiles, swiglu_limit, has_limit
    );
    return (int)cudaGetLastError();
}

}  // extern "C"

__device__ __forceinline__ void argmax_update(
    float v, int idx, float& best_v, int& best_i
) {
    if (isnan(v)) v = -INFINITY;
    if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
    }
}

__global__ void bf16_greedy_argmax_i64_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int64_t* __restrict__ out_ids,
    int vocab_size,
    int64_t row_stride
) {
    int const row = (int)blockIdx.x;
    const __nv_bfloat16* row_ptr = logits + (int64_t)row * row_stride;

    float best_v = -INFINITY;
    int best_i = vocab_size;

    // Fast path: 16-byte aligned uint4 (8 x bf16) vectorized scan
    uintptr_t const addr = reinterpret_cast<uintptr_t>(row_ptr);
    int const vec_count = ((addr & 15u) == 0u) ? (vocab_size >> 3) : 0;
    const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);

    for (int vi = (int)threadIdx.x; vi < vec_count; vi += (int)blockDim.x) {
        uint4 const raw = vec_ptr[vi];
        int const base = vi << 3;
        __nv_bfloat162 const p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 const p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        __nv_bfloat162 const p2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
        __nv_bfloat162 const p3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
        float2 const f0 = __bfloat1622float2(p0);
        float2 const f1 = __bfloat1622float2(p1);
        float2 const f2 = __bfloat1622float2(p2);
        float2 const f3 = __bfloat1622float2(p3);
        argmax_update(f0.x, base + 0, best_v, best_i);
        argmax_update(f0.y, base + 1, best_v, best_i);
        argmax_update(f1.x, base + 2, best_v, best_i);
        argmax_update(f1.y, base + 3, best_v, best_i);
        argmax_update(f2.x, base + 4, best_v, best_i);
        argmax_update(f2.y, base + 5, best_v, best_i);
        argmax_update(f3.x, base + 6, best_v, best_i);
        argmax_update(f3.y, base + 7, best_v, best_i);
    }

    int const tail_start = vec_count << 3;
    for (int i = tail_start + (int)threadIdx.x; i < vocab_size; i += (int)blockDim.x) {
        argmax_update(__bfloat162float(row_ptr[i]), i, best_v, best_i);
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float const ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int const oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    int const lane = (int)threadIdx.x & 31;
    int const warp = (int)threadIdx.x >> 5;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        int const n_warps = (int)blockDim.x >> 5;
        best_v = (lane < n_warps) ? s_val[lane] : -INFINITY;
        best_i = (lane < n_warps) ? s_idx[lane] : vocab_size;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float const ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            int const oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_ids[row] = (int64_t)((best_i < vocab_size) ? best_i : 0);
        }
    }
}

__global__ void bf16_greedy_argmax_streaming_i64_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int vocab_size,
    int64_t row_stride,
    int stripe_offset,
    int is_first
) {
    int const row = (int)blockIdx.x;
    const __nv_bfloat16* row_ptr = logits + (int64_t)row * row_stride;

    float best_v = -INFINITY;
    int best_i = vocab_size;

    int const vec_count = vocab_size >> 3;
    const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);
    for (int vi = (int)threadIdx.x; vi < vec_count; vi += (int)blockDim.x) {
        uint4 const raw = vec_ptr[vi];
        int const base = vi << 3;
        __nv_bfloat162 const p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 const p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        __nv_bfloat162 const p2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
        __nv_bfloat162 const p3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
        float2 const f0 = __bfloat1622float2(p0);
        float2 const f1 = __bfloat1622float2(p1);
        float2 const f2 = __bfloat1622float2(p2);
        float2 const f3 = __bfloat1622float2(p3);
        argmax_update(f0.x, base + 0, best_v, best_i);
        argmax_update(f0.y, base + 1, best_v, best_i);
        argmax_update(f1.x, base + 2, best_v, best_i);
        argmax_update(f1.y, base + 3, best_v, best_i);
        argmax_update(f2.x, base + 4, best_v, best_i);
        argmax_update(f2.y, base + 5, best_v, best_i);
        argmax_update(f3.x, base + 6, best_v, best_i);
        argmax_update(f3.y, base + 7, best_v, best_i);
    }

    int const tail_start = vec_count << 3;
    for (int i = tail_start + (int)threadIdx.x; i < vocab_size; i += (int)blockDim.x) {
        argmax_update(__bfloat162float(row_ptr[i]), i, best_v, best_i);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float const ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int const oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    int const lane = (int)threadIdx.x & 31;
    int const warp = (int)threadIdx.x >> 5;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        int const n_warps = (int)blockDim.x >> 5;
        best_v = (lane < n_warps) ? s_val[lane] : -INFINITY;
        best_i = (lane < n_warps) ? s_idx[lane] : vocab_size;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float const ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            int const oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            int64_t const g_idx = (int64_t)stripe_offset + (int64_t)((best_i < vocab_size) ? best_i : 0);
            if (is_first || best_v > out_vals[row]) {
                out_ids[row] = g_idx;
                out_vals[row] = best_v;
            }
        }
    }
}

extern "C" {

int launch_bf16_greedy_argmax_i64(
    const void* logits_ptr,
    void* out_ids_ptr,
    int num_rows,
    int vocab_size,
    int64_t row_stride,
    void* stream_ptr
) {
    if (num_rows <= 0 || vocab_size <= 0) return 0;
    bf16_greedy_argmax_i64_kernel<<<num_rows, 256, 0, (cudaStream_t)stream_ptr>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_ptr),
        reinterpret_cast<int64_t*>(out_ids_ptr),
        vocab_size,
        row_stride
    );
    return (int)cudaGetLastError();
}

int launch_bf16_greedy_argmax_streaming_i64(
    const void* logits_ptr,
    void* out_ids_ptr,
    void* out_vals_ptr,
    int num_rows,
    int vocab_size,
    int64_t row_stride,
    int stripe_offset,
    int is_first,
    void* stream_ptr
) {
    if (num_rows <= 0 || vocab_size <= 0) return 0;
    bf16_greedy_argmax_streaming_i64_kernel<<<num_rows, 256, 0, (cudaStream_t)stream_ptr>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_ptr),
        reinterpret_cast<int64_t*>(out_ids_ptr),
        reinterpret_cast<float*>(out_vals_ptr),
        vocab_size,
        row_stride,
        stripe_offset,
        is_first
    );
    return (int)cudaGetLastError();
}

}  // extern "C"

// ============================================================================
// SM103a HW-PTX Fused Q+KV RMSNorm + Swizzled F8_128x4 MXFP8 Q-Quantization
// Replaces Triton `_q_kv_norm_quant_kernel` (40x/step, 1.30ms -> ~0.42ms/step):
//   - Single 160-thread (5-warp) CTA per token for BOTH Q (1280) and KV (512)
//   - Zero wasted power-of-2 padding lanes (160*8 = 1280 exact, 64*8 = 512 exact)
//   - 2-shuffle intra-warp 4-thread (32-elem) amax + HW cvt.rp.satfinite.ue8m0x2
//   - Packed uint32_t F8_128x4 scale writes (4x fewer scale transactions!)
//   - Full PDL support (griddepcontrol.wait + launch_dependents)
// ============================================================================
template <bool kEarlyTrigger>
__global__ void __launch_bounds__(160, 4) fused_q_kv_rmsnorm_quant_bf16_1280_512_kernel(
    const __nv_bfloat16* __restrict__ qr,
    const __nv_bfloat16* __restrict__ kv,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kvw,
    uint8_t* __restrict__ qo,
    __nv_bfloat16* __restrict__ kvo,
    uint8_t* __restrict__ scales,
    int num_tokens,
    int64_t q_stride_elems,
    int64_t kv_stride_elems,
    float eps
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (kEarlyTrigger) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    if constexpr (!kEarlyTrigger) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#endif
    int const row = (int)blockIdx.x;
    int const tid = (int)threadIdx.x;  // 0..159 (5 warps)
    uint32_t* scales_u32 = reinterpret_cast<uint32_t*>(scales);

    // Zero-pad scale rows [num_tokens, padded_tokens)
    if (row >= num_tokens) {
        if (tid < 10) {
            int64_t const word_off =
                (((int64_t)(row >> 7) * 10 + tid) << 7) + ((row & 31) << 2) + ((row & 127) >> 5);
            scales_u32[word_off] = 0u;
        }
        return;
    }

    int const lane = tid & 31;
    int const warp = tid >> 5;

    // 1. Load Q (8 bf16 per thread across all 160 threads = 1280) and QW
    const uint4* qr_u4 = reinterpret_cast<const uint4*>(qr + (int64_t)row * q_stride_elems);
    const uint4* qw_u4 = reinterpret_cast<const uint4*>(qw);
    uint4 const raw_q = qr_u4[tid];
    uint4 const raw_qw = __ldg(&qw_u4[tid]);

    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&raw_q);
    const __nv_bfloat162* qw2 = reinterpret_cast<const __nv_bfloat162*>(&raw_qw);

    float qf[8], qwf[8];
    float sq_q = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fq = __bfloat1622float2(q2[k]);
        float2 fw = __bfloat1622float2(qw2[k]);
        qf[2 * k]     = fq.x;
        qf[2 * k + 1] = fq.y;
        qwf[2 * k]     = fw.x;
        qwf[2 * k + 1] = fw.y;
        sq_q = fmaf(fq.x, fq.x, sq_q);
        sq_q = fmaf(fq.y, fq.y, sq_q);
    }

    // 2. Overlap KV load & sq_kv on warps 0..1 (threads 0..63 = 64*8 = 512)
    float kvf[8], kvwf[8];
    float sq_kv = 0.0f;
    if (tid < 64) {
        const uint4* kv_u4 = reinterpret_cast<const uint4*>(kv + (int64_t)row * kv_stride_elems);
        const uint4* kvw_u4 = reinterpret_cast<const uint4*>(kvw);
        uint4 const raw_kv = kv_u4[tid];
        uint4 const raw_kvw = __ldg(&kvw_u4[tid]);
        const __nv_bfloat162* kv2 = reinterpret_cast<const __nv_bfloat162*>(&raw_kv);
        const __nv_bfloat162* kvw2 = reinterpret_cast<const __nv_bfloat162*>(&raw_kvw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fk = __bfloat1622float2(kv2[k]);
            float2 fkw = __bfloat1622float2(kvw2[k]);
            kvf[2 * k]     = fk.x;
            kvf[2 * k + 1] = fk.y;
            kvwf[2 * k]     = fkw.x;
            kvwf[2 * k + 1] = fkw.y;
            sq_kv = fmaf(fk.x, fk.x, sq_kv);
            sq_kv = fmaf(fk.y, fk.y, sq_kv);
        }
    }

    // Warp reductions for Q (all 5 warps) and KV (warps 0..1)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_q += __shfl_xor_sync(0xFFFFFFFFu, sq_q, off);
        if (warp < 2) {
            sq_kv += __shfl_xor_sync(0xFFFFFFFFu, sq_kv, off);
        }
    }

    __shared__ float s_q[5];
    __shared__ float s_kv[2];
    if (lane == 0) {
        s_q[warp] = sq_q;
        if (warp < 2) s_kv[warp] = sq_kv;
    }
    __syncthreads();

    // 3. Finish KV RMSNorm and write uint4 directly to kvo
    if (tid < 64) {
        float const rrms_kv = rsqrtf((s_kv[0] + s_kv[1]) * (1.0f / 512.0f) + eps);
        uint4 out_kv;
        __nv_bfloat162* ok2 = reinterpret_cast<__nv_bfloat162*>(&out_kv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            ok2[k] = __floats2bfloat162_rn(
                kvf[2 * k] * rrms_kv * kvwf[2 * k],
                kvf[2 * k + 1] * rrms_kv * kvwf[2 * k + 1]
            );
        }
        uint4* kvo_u4 = reinterpret_cast<uint4*>(kvo + (int64_t)row * 512);
        kvo_u4[tid] = out_kv;
    }

    // 4. Finish Q RMSNorm (round to bf16 to match query_quant.py:69) + 32-elem amax + HW UE8M0
    float const rrms_q = rsqrtf((s_q[0] + s_q[1] + s_q[2] + s_q[3] + s_q[4]) * (1.0f / 1280.0f) + eps);
    float yq[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        __nv_bfloat162 yb = __floats2bfloat162_rn(
            qf[2 * k] * rrms_q * qwf[2 * k],
            qf[2 * k + 1] * rrms_q * qwf[2 * k + 1]
        );
        float2 yf = __bfloat1622float2(yb);
        yq[2 * k]     = yf.x;
        yq[2 * k + 1] = yf.y;
        amax = fmaxf(amax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
    }

    // 4-thread (32-elem) amax via 2 warp shuffles
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    float const norm_amax = amax * (1.0f / 448.0f);
    uint32_t sf = 0u;
    if (norm_amax > 0.0f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        asm("{ .reg .b16 sf16; cvt.rp.satfinite.ue8m0x2.f32 sf16, %1, %1; "
            "cvt.u32.u16 %0, sf16; and.b32 %0, %0, 255; }"
            : "=r"(sf) : "f"(norm_amax));
        if (sf > 254u) sf = 254u;
#else
        uint32_t bits = __float_as_uint(norm_amax);
        uint32_t exp = (bits >> 23) & 0xffu;
        uint32_t man = bits & 0x7fffffu;
        uint32_t bump = (man != 0u) && !((exp == 0u) && (man <= 0x400000u));
        sf = exp + bump;
        if (sf > 254u) sf = 254u;
#endif
    }

    uint32_t const inv_bits = (sf == 0u) ? 0u : ((254u - sf) << 23);
    float const inv_s = __uint_as_float(inv_bits);

    // Quantize 8 floats -> 2x __nv_fp8x4_e4m3 (uint2 coalesced 8B store)
    __nv_fp8x4_e4m3 fp0(make_float4(yq[0] * inv_s, yq[1] * inv_s, yq[2] * inv_s, yq[3] * inv_s));
    __nv_fp8x4_e4m3 fp1(make_float4(yq[4] * inv_s, yq[5] * inv_s, yq[6] * inv_s, yq[7] * inv_s));
    uint2 out_q;
    out_q.x = *reinterpret_cast<const uint32_t*>(&fp0);
    out_q.y = *reinterpret_cast<const uint32_t*>(&fp1);
    uint2* qo_u2 = reinterpret_cast<uint2*>(qo + (int64_t)row * 1280);
    qo_u2[tid] = out_q;

    // Pack 4 consecutive group scales (threads 0,4,8,12 of each half-warp) -> 1 uint32_t F8_128x4 store
    uint32_t const sf1 = __shfl_down_sync(0xFFFFFFFFu, sf, 4);
    uint32_t const sf2 = __shfl_down_sync(0xFFFFFFFFu, sf, 8);
    uint32_t const sf3 = __shfl_down_sync(0xFFFFFFFFu, sf, 12);
    if ((lane & 15) == 0) {
        int const w = tid >> 4;  // 0..9
        uint32_t const packed = sf | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
        int64_t const word_off =
            (((int64_t)(row >> 7) * 10 + w) << 7) + ((row & 31) << 2) + ((row & 127) >> 5);
        scales_u32[word_off] = packed;
    }
}

extern "C" {

extern "C" int launch_fused_q_kv_rmsnorm_quant_bf16_1280_512_v4s(
    const void*, const void*, const void*, const void*, void*, void*, void*,
    int, int64_t, int64_t, float, int, void*);

int launch_fused_q_kv_rmsnorm_quant_bf16_1280_512(
    const void* qr_ptr,
    const void* kv_ptr,
    const void* qw_ptr,
    const void* kvw_ptr,
    void* qo_ptr,
    void* kvo_ptr,
    void* scales_ptr,
    int num_tokens,
    int64_t q_stride_elems,
    int64_t kv_stride_elems,
    float eps,
    int early_trigger,
    void* stream_ptr
) {
    if (num_tokens <= 0) return 0;
    if (((uintptr_t)scales_ptr & 15u) == 0u) {
        return launch_fused_q_kv_rmsnorm_quant_bf16_1280_512_v4s(
            qr_ptr, kv_ptr, qw_ptr, kvw_ptr, qo_ptr, kvo_ptr, scales_ptr,
            num_tokens, q_stride_elems, kv_stride_elems, eps, early_trigger, stream_ptr
        );
    }
    int const padded_tokens = ((num_tokens + 127) / 128) * 128;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(padded_tokens, 1, 1);
    cfg.blockDim = dim3(160, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t)stream_ptr;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto qr_p = reinterpret_cast<const __nv_bfloat16*>(qr_ptr);
    auto kv_p = reinterpret_cast<const __nv_bfloat16*>(kv_ptr);
    auto qw_p = reinterpret_cast<const __nv_bfloat16*>(qw_ptr);
    auto kvw_p = reinterpret_cast<const __nv_bfloat16*>(kvw_ptr);
    auto qo_p = reinterpret_cast<uint8_t*>(qo_ptr);
    auto kvo_p = reinterpret_cast<__nv_bfloat16*>(kvo_ptr);
    auto sc_p = reinterpret_cast<uint8_t*>(scales_ptr);
    cudaError_t err;
    if (early_trigger) {
        err = cudaLaunchKernelEx(
            &cfg, fused_q_kv_rmsnorm_quant_bf16_1280_512_kernel<true>,
            qr_p, kv_p, qw_p, kvw_p, qo_p, kvo_p, sc_p,
            num_tokens, q_stride_elems, kv_stride_elems, eps);
    } else {
        err = cudaLaunchKernelEx(
            &cfg, fused_q_kv_rmsnorm_quant_bf16_1280_512_kernel<false>,
            qr_p, kv_p, qw_p, kvw_p, qo_p, kvo_p, sc_p,
            num_tokens, q_stride_elems, kv_stride_elems, eps);
    }
    return (int)err;
}

}  // extern "C"


// ============================================================================
// v4q: Direct-MXFP8 Engram Lookup (Grace UVA FP8+E8M0 -> HBM3e FP8 + F8_128x4)
//      + 1-CTA-per-Token Fused Engram Post-WKV (single value read, 0 pad lanes)
// ============================================================================
// Eliminates on dp_size==1:
//   1. BF16 dequantization inside _engram_lookup_kernel (2x less HBM write!)
//   2. Separate MXFP8QuantizeSwizzledKernel before engram.wkv (2x/step!)
//   3. ~280-403 MiB of BF16 Engram staging HBM3e (+1,540..2,225 KV blocks!)
//   4. 3x redundant `value` reads + 37.5% padded Triton lanes in _fused_engram_post_wkv!
__global__ void __launch_bounds__(256, 4) engram_lookup_direct_mxfp8_128x4_kernel(
    const uint8_t* __restrict__ weight,      // [num_emb, 256] FP8 E4M3 (Grace UVA)
    const uint8_t* __restrict__ scales,      // [num_emb, 8] uint8 E8M0 (Grace UVA)
    const int32_t* __restrict__ ids,         // [num_tokens, 24] int32
    uint8_t* __restrict__ out_values,        // [num_tokens, 24, 256] FP8 E4M3
    uint8_t* __restrict__ out_scales,        // F8_128x4 swizzled bytes for [padded_tokens, 24*8=192]
    int64_t vocab_start,
    int64_t vocab_end,
    int num_tokens,
    int padded_tokens,
    int64_t ids_stride_t,
    int64_t ids_stride_h,
    int grid_stride_rows
) {
    // 16 threads per (token, head) row -> 16 rows per 256-thread CTA
    int const lane16 = (int)(threadIdx.x & 15);
    int const sub_row = (int)(threadIdx.x >> 4);
    int64_t const total_rows = (int64_t)padded_tokens * 24;
    uint32_t* out_sc32 = reinterpret_cast<uint32_t*>(out_scales);

    for (int64_t row = (int64_t)blockIdx.x * 16 + sub_row; row < total_rows; row += (int64_t)grid_stride_rows) {
        int const token = (int)(row / 24);
        int const head  = (int)(row - (int64_t)token * 24);

        if (token >= num_tokens) {
            if (lane16 < 2) {
                int const k_tile = (head << 1) + lane16;  // 0..47
                int64_t const word_off =
                    (((int64_t)(token >> 7) * 48 + k_tile) << 7) +
                    ((token & 31) << 2) + ((token & 127) >> 5);
                out_sc32[word_off] = 0u;
            }
            continue;
        }

        int32_t idx32 = 0;
        if (lane16 == 0) {
            idx32 = ids[(int64_t)token * ids_stride_t + (int64_t)head * ids_stride_h];
        }
        idx32 = __shfl_sync(0xFFFFFFFFu, idx32, threadIdx.x & ~15);
        int64_t const idx = (int64_t)idx32;
        bool const owned = (idx >= vocab_start) && (idx < vocab_end);
        int64_t const local = owned ? (idx - vocab_start) : 0;

        // Issue BOTH Grace C2C loads before HBM3e stores to overlap round-trip latency
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sv = 0u;
        if (owned) {
            v = reinterpret_cast<const uint4*>(weight + (local << 8))[lane16];
            if (lane16 < 2) {
                sv = reinterpret_cast<const uint32_t*>(scales + (local << 3))[lane16];
            }
        }

        reinterpret_cast<uint4*>(out_values + (row << 8))[lane16] = v;
        if (lane16 < 2) {
            int const k_tile = (head << 1) + lane16;
            int64_t const word_off =
                (((int64_t)(token >> 7) * 48 + k_tile) << 7) +
                ((token & 31) << 2) + ((token & 127) >> 5);
            out_sc32[word_off] = sv;
        }
    }
}

// v4u: 4-Row Unrolled High-ILP Direct-MXFP8 Engram Lookup (Grace UVA FP8+E8M0 -> HBM3e FP8 + F8_128x4)
// Issues 4 independent Grace C2C 256-byte row loads + scale loads back-to-back per half-warp
// BEFORE any HBM3e store (4x memory-level parallelism to hide ~1.5-2.0us C2C RTT and saturate 384 GB/s!).
// Run in prepare_embeddings() BEFORE Layer 0 when Mode-7 CE DMA is 100% idle -> zero C2C contention!
__global__ void __launch_bounds__(256, 4) engram_lookup_direct_mxfp8_128x4_v4u_kernel(
    const uint8_t* __restrict__ weight,      // [num_emb, 256] FP8 E4M3 (Grace UVA)
    const uint8_t* __restrict__ scales,      // [num_emb, 8] uint8 E8M0 (Grace UVA)
    const int32_t* __restrict__ ids,         // [num_tokens, 24] int32
    uint8_t* __restrict__ out_values,        // [num_tokens, 24, 256] FP8 E4M3
    uint8_t* __restrict__ out_scales,        // F8_128x4 swizzled bytes for [padded_tokens, 24*8=192]
    int64_t vocab_start,
    int64_t vocab_end,
    int num_tokens,
    int padded_tokens,
    int64_t ids_stride_t,
    int64_t ids_stride_h,
    int grid_stride_rows
) {
    // 16 threads per (token, head) row -> 16 rows per warp-pair, 4 unrolled rows = 64 rows/CTA/iter
    int const lane16  = (int)(threadIdx.x & 15);
    int const sub_row = (int)(threadIdx.x >> 4);
    int const bcast_src = (int)(threadIdx.x & ~15);
    int64_t const total_rows = (int64_t)padded_tokens * 24;
    uint32_t* out_sc32 = reinterpret_cast<uint32_t*>(out_scales);

    for (int64_t base = (int64_t)blockIdx.x * 64 + sub_row; base < total_rows; base += (int64_t)grid_stride_rows) {
        int64_t row[4];
        int tok[4], hd[4];
        bool in_bounds[4], is_pad[4], owned[4];
        int64_t local[4];

        // Phase 1: compute coordinates & fetch 4 hash IDs
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            row[u] = base + (int64_t)(u * 16);
            in_bounds[u] = (row[u] < total_rows);
            if (in_bounds[u]) {
                int const r32 = (int)row[u];
                tok[u] = r32 / 24;
                hd[u]  = r32 - tok[u] * 24;
                is_pad[u] = (tok[u] >= num_tokens);
                if (!is_pad[u]) {
                    int32_t idx32 = 0;
                    if (lane16 == 0) {
                        idx32 = ids[(int64_t)tok[u] * ids_stride_t + (int64_t)hd[u] * ids_stride_h];
                    }
                    idx32 = __shfl_sync(0xFFFFFFFFu, idx32, bcast_src);
                    int64_t const idx = (int64_t)idx32;
                    owned[u] = (idx >= vocab_start) && (idx < vocab_end);
                    local[u] = owned[u] ? (idx - vocab_start) : 0;
                } else {
                    owned[u] = false;
                    local[u] = 0;
                }
            } else {
                tok[u] = 0; hd[u] = 0; is_pad[u] = true; owned[u] = false; local[u] = 0;
            }
        }

        // Phase 2: issue ALL 4 Grace C2C uint4 + scale loads back-to-back before ANY store!
        uint4 v[4];
        uint32_t sv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            v[u]  = make_uint4(0u, 0u, 0u, 0u);
            sv[u] = 0u;
            if (owned[u]) {
                v[u] = reinterpret_cast<const uint4*>(weight + (local[u] << 8))[lane16];
                if (lane16 < 2) {
                    sv[u] = reinterpret_cast<const uint32_t*>(scales + (local[u] << 3))[lane16];
                }
            }
        }

        // Phase 3: store ALL 4 HBM3e FP8 rows + F8_128x4 swizzled scales
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (!in_bounds[u]) continue;
            if (!is_pad[u]) {
                reinterpret_cast<uint4*>(out_values + (row[u] << 8))[lane16] = v[u];
            }
            if (lane16 < 2) {
                int const k_tile = (hd[u] << 1) + lane16;
                int64_t const word_off =
                    (((int64_t)(tok[u] >> 7) * 48 + k_tile) << 7) +
                    ((tok[u] & 31) << 2) + ((tok[u] & 127) >> 5);
                out_sc32[word_off] = owned[u] ? sv[u] : 0u;
            }
        }
    }
}

template <bool HAS_MASK>
__global__ void __launch_bounds__(320, 4) fused_engram_post_wkv_bf16_5120_hc4_kernel(
    const __nv_bfloat16* __restrict__ hidden_states,  // [T, 4, 5120]
    const __nv_bfloat16* __restrict__ kv,             // [num_kv_tokens, 5*5120]
    const __nv_bfloat16* __restrict__ q_weight,       // [4, 5120]
    const __nv_bfloat16* __restrict__ k_weight,       // [4, 5120]
    const uint8_t* __restrict__ token_mask,           // [num_kv_tokens] or nullptr
    __nv_bfloat16* __restrict__ output,               // [T, 4, 5120]
    int num_tokens,
    int num_kv_tokens,
    int64_t hidden_stride_t,
    int64_t hidden_stride_h,
    int64_t kv_stride_t,
    int64_t q_stride_h,
    int64_t k_stride_h,
    int64_t mask_stride,
    int64_t out_stride_t,
    int64_t out_stride_h,
    float eps,
    float clamp_value
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= num_tokens) return;
    int const tid = (int)threadIdx.x;    // 0..319 (10 warps, 16 elems/thread = 5120 exact!)
    int const warp = tid >> 5;           // 0..9
    int const lane = tid & 31;
    int const col_u4 = tid << 1;         // uint4 index (each uint4 = 8 bf16)
    bool const src_valid = (tok < num_kv_tokens);

    bool mask_active = true;
    if constexpr (HAS_MASK) {
        mask_active = src_valid && (token_mask[(int64_t)tok * mask_stride] != 0);
    }

    // Load shared value vector ONCE into registers (16 floats/thread = 10 KiB across CTA)!
    float vf[16];
    if (src_valid) {
        const uint4* val_u4 = reinterpret_cast<const uint4*>(
            kv + (int64_t)tok * kv_stride_t + 4 * 5120);
        uint4 v0 = val_u4[col_u4];
        uint4 v1 = val_u4[col_u4 + 1];
        const __nv_bfloat162* v2a = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* v2b = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(v2a[i]);
            float2 fb = __bfloat1622float2(v2b[i]);
            vf[2 * i]     = fa.x;
            vf[2 * i + 1] = fa.y;
            vf[8 + 2 * i]     = fb.x;
            vf[8 + 2 * i + 1] = fb.y;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) vf[i] = 0.0f;
    }

    __shared__ float s_red[4][3][10];
    constexpr float kInvDim = 1.0f / 5120.0f;
    float const inv_sqrt_dim = rsqrtf(5120.0f);

    #pragma unroll
    for (int hc = 0; hc < 4; ++hc) {
        const uint4* h_u4 = reinterpret_cast<const uint4*>(
            hidden_states + (int64_t)tok * hidden_stride_t + (int64_t)hc * hidden_stride_h);
        const uint4* qw_u4 = reinterpret_cast<const uint4*>(q_weight + (int64_t)hc * q_stride_h);
        const uint4* kw_u4 = reinterpret_cast<const uint4*>(k_weight + (int64_t)hc * k_stride_h);

        uint4 hv0 = h_u4[col_u4], hv1 = h_u4[col_u4 + 1];
        uint4 qv0 = qw_u4[col_u4], qv1 = qw_u4[col_u4 + 1];
        uint4 kv0 = kw_u4[col_u4], kv1 = kw_u4[col_u4 + 1];
        uint4 key0 = make_uint4(0u, 0u, 0u, 0u), key1 = make_uint4(0u, 0u, 0u, 0u);
        if (src_valid) {
            const uint4* key_u4 = reinterpret_cast<const uint4*>(
                kv + (int64_t)tok * kv_stride_t + (int64_t)hc * 5120);
            key0 = key_u4[col_u4];
            key1 = key_u4[col_u4 + 1];
        }

        const __nv_bfloat162* h2a = reinterpret_cast<const __nv_bfloat162*>(&hv0);
        const __nv_bfloat162* h2b = reinterpret_cast<const __nv_bfloat162*>(&hv1);
        const __nv_bfloat162* q2a = reinterpret_cast<const __nv_bfloat162*>(&qv0);
        const __nv_bfloat162* q2b = reinterpret_cast<const __nv_bfloat162*>(&qv1);
        const __nv_bfloat162* kw2a = reinterpret_cast<const __nv_bfloat162*>(&kv0);
        const __nv_bfloat162* kw2b = reinterpret_cast<const __nv_bfloat162*>(&kv1);
        const __nv_bfloat162* k2a = reinterpret_cast<const __nv_bfloat162*>(&key0);
        const __nv_bfloat162* k2b = reinterpret_cast<const __nv_bfloat162*>(&key1);

        float hf[16];
        float sh2 = 0.0f, sk2 = 0.0f, sdot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fh0 = __bfloat1622float2(h2a[i]);
            float2 fq0 = __bfloat1622float2(q2a[i]);
            float2 fkw0 = __bfloat1622float2(kw2a[i]);
            float2 fk0 = __bfloat1622float2(k2a[i]);
            hf[2 * i]     = fh0.x;
            hf[2 * i + 1] = fh0.y;
            sh2  += fh0.x * fh0.x + fh0.y * fh0.y;
            sk2  += fk0.x * fk0.x + fk0.y * fk0.y;
            sdot += ((fh0.x * fq0.x) * fkw0.x) * fk0.x + ((fh0.y * fq0.y) * fkw0.y) * fk0.y;

            float2 fh1 = __bfloat1622float2(h2b[i]);
            float2 fq1 = __bfloat1622float2(q2b[i]);
            float2 fkw1 = __bfloat1622float2(kw2b[i]);
            float2 fk1 = __bfloat1622float2(k2b[i]);
            hf[8 + 2 * i]     = fh1.x;
            hf[8 + 2 * i + 1] = fh1.y;
            sh2  += fh1.x * fh1.x + fh1.y * fh1.y;
            sk2  += fk1.x * fk1.x + fk1.y * fk1.y;
            sdot += ((fh1.x * fq1.x) * fkw1.x) * fk1.x + ((fh1.y * fq1.y) * fkw1.y) * fk1.y;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sh2  += __shfl_xor_sync(0xFFFFFFFFu, sh2, off);
            sk2  += __shfl_xor_sync(0xFFFFFFFFu, sk2, off);
            sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, off);
        }
        if (lane == 0) {
            s_red[hc][0][warp] = sh2;
            s_red[hc][1][warp] = sk2;
            s_red[hc][2][warp] = sdot;
        }
        __syncthreads();

        float tot_h2 = 0.0f, tot_k2 = 0.0f, tot_dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 10; ++w) {
            tot_h2  += s_red[hc][0][w];
            tot_k2  += s_red[hc][1][w];
            tot_dot += s_red[hc][2][w];
        }

        float const h_rms = rsqrtf(tot_h2 * kInvDim + eps);
        float const k_rms = rsqrtf(tot_k2 * kInvDim + eps);
        float const dot = tot_dot * h_rms * k_rms * inv_sqrt_dim;
        float gate_in = sqrtf(fmaxf(fabsf(dot), clamp_value));
        if (dot < 0.0f) gate_in = -gate_in;
        float gate = 1.0f / (1.0f + expf(-gate_in));
        if constexpr (HAS_MASK) {
            if (!mask_active) gate = 0.0f;
        }

        uint4 out0, out1;
        __nv_bfloat162* o2a = reinterpret_cast<__nv_bfloat162*>(&out0);
        __nv_bfloat162* o2b = reinterpret_cast<__nv_bfloat162*>(&out1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o2a[i] = __floats2bfloat162_rn(
                hf[2 * i] + gate * vf[2 * i],
                hf[2 * i + 1] + gate * vf[2 * i + 1]
            );
            o2b[i] = __floats2bfloat162_rn(
                hf[8 + 2 * i] + gate * vf[8 + 2 * i],
                hf[8 + 2 * i + 1] + gate * vf[8 + 2 * i + 1]
            );
        }
        uint4* out_u4 = reinterpret_cast<uint4*>(
            output + (int64_t)tok * out_stride_t + (int64_t)hc * out_stride_h);
        out_u4[col_u4]     = out0;
        out_u4[col_u4 + 1] = out1;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

extern "C" {

int launch_engram_lookup_direct_mxfp8_128x4(
    const void* weight_ptr,
    const void* scales_ptr,
    const void* ids_ptr,
    void* out_values_ptr,
    void* out_scales_ptr,
    int64_t vocab_start,
    int64_t vocab_end,
    int num_tokens,
    int64_t ids_stride_t,
    int64_t ids_stride_h,
    int max_grid,
    void* stream_ptr
) {
    if (num_tokens <= 0) return 0;
    int const padded_tokens = ((num_tokens + 127) / 128) * 128;
    int64_t const total_rows = (int64_t)padded_tokens * 24;
    int const need_blocks = (int)((total_rows + 15) / 16);
    int const grid = (max_grid > 0 && need_blocks > max_grid) ? max_grid : need_blocks;
    int const grid_stride_rows = grid * 16;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    engram_lookup_direct_mxfp8_128x4_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(weight_ptr),
        reinterpret_cast<const uint8_t*>(scales_ptr),
        reinterpret_cast<const int32_t*>(ids_ptr),
        reinterpret_cast<uint8_t*>(out_values_ptr),
        reinterpret_cast<uint8_t*>(out_scales_ptr),
        vocab_start,
        vocab_end,
        num_tokens,
        padded_tokens,
        ids_stride_t,
        ids_stride_h,
        grid_stride_rows
    );
    return (int)cudaGetLastError();
}

int launch_engram_lookup_direct_mxfp8_128x4_v4u(
    const void* weight_ptr,
    const void* scales_ptr,
    const void* ids_ptr,
    void* out_values_ptr,
    void* out_scales_ptr,
    int64_t vocab_start,
    int64_t vocab_end,
    int num_tokens,
    int64_t ids_stride_t,
    int64_t ids_stride_h,
    int max_grid,
    void* stream_ptr
) {
    if (num_tokens <= 0) return 0;
    int const padded_tokens = ((num_tokens + 127) / 128) * 128;
    int64_t const total_rows = (int64_t)padded_tokens * 24;
    int const need_blocks = (int)((total_rows + 63) / 64);
    int const grid = (max_grid > 0 && need_blocks > max_grid) ? max_grid : need_blocks;
    int const grid_stride_rows = grid * 64;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    engram_lookup_direct_mxfp8_128x4_v4u_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(weight_ptr),
        reinterpret_cast<const uint8_t*>(scales_ptr),
        reinterpret_cast<const int32_t*>(ids_ptr),
        reinterpret_cast<uint8_t*>(out_values_ptr),
        reinterpret_cast<uint8_t*>(out_scales_ptr),
        vocab_start,
        vocab_end,
        num_tokens,
        padded_tokens,
        ids_stride_t,
        ids_stride_h,
        grid_stride_rows
    );
    return (int)cudaGetLastError();
}

int launch_fused_engram_post_wkv_bf16_5120_hc4(
    const void* hidden_ptr,
    const void* kv_ptr,
    const void* qw_ptr,
    const void* kw_ptr,
    const void* mask_ptr,
    void* out_ptr,
    int num_tokens,
    int num_kv_tokens,
    int64_t hidden_stride_t,
    int64_t hidden_stride_h,
    int64_t kv_stride_t,
    int64_t q_stride_h,
    int64_t k_stride_h,
    int64_t mask_stride,
    int64_t out_stride_t,
    int64_t out_stride_h,
    float eps,
    float clamp_value,
    void* stream_ptr
) {
    if (num_tokens <= 0) return 0;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(num_tokens, 1, 1);
    cfg.blockDim = dim3(320, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t)stream_ptr;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto h_p = reinterpret_cast<const __nv_bfloat16*>(hidden_ptr);
    auto kv_p = reinterpret_cast<const __nv_bfloat16*>(kv_ptr);
    auto qw_p = reinterpret_cast<const __nv_bfloat16*>(qw_ptr);
    auto kw_p = reinterpret_cast<const __nv_bfloat16*>(kw_ptr);
    auto m_p = reinterpret_cast<const uint8_t*>(mask_ptr);
    auto o_p = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    cudaError_t err;
    if (mask_ptr != nullptr) {
        err = cudaLaunchKernelEx(
            &cfg, fused_engram_post_wkv_bf16_5120_hc4_kernel<true>,
            h_p, kv_p, qw_p, kw_p, m_p, o_p,
            num_tokens, num_kv_tokens,
            hidden_stride_t, hidden_stride_h, kv_stride_t,
            q_stride_h, k_stride_h, mask_stride,
            out_stride_t, out_stride_h, eps, clamp_value);
    } else {
        err = cudaLaunchKernelEx(
            &cfg, fused_engram_post_wkv_bf16_5120_hc4_kernel<false>,
            h_p, kv_p, qw_p, kw_p, m_p, o_p,
            num_tokens, num_kv_tokens,
            hidden_stride_t, hidden_stride_h, kv_stride_t,
            q_stride_h, k_stride_h, mask_stride,
            out_stride_t, out_stride_h, eps, clamp_value);
    }
    return (int)err;
}

}  // extern "C"


// ============================================================================
// v4s: HBM3e-Roofline SM103a Kernels:
//   1. fused_silu_mul_clamp_mxfp8_swizzled_2304_4r_kernel:
//      - 4-row stride-32 (r, r+32, r+64, r+96) per 288-thread CTA -> 1 aligned
//        16B uint4 F8_128x4 SF store (4x fewer SF txns, 100% L2 coalesced!)
//      - Templated <kHasLimit, kFastMath>: HW MUFU __expf + __fdividef flips
//        31.7us compute-bound IEEE expf/div -> ~16-18us HBM3e-bound (>5.4 TB/s!)
//   2. fused_q_kv_rmsnorm_quant_bf16_1280_512_v4s_kernel:
//      - 7-warp (224-thread) split CTA: warps 0..4 Q (160*8=1280, bar.sync 0,160),
//        warps 5..6 KV (64*8=512, bar.sync 1,64) — ZERO idle warps, 2x fewer regs,
//        weights loaded ONCE per 4 rows, aligned 16B uint4 F8_128x4 SF store!
// ============================================================================
template <bool kHasLimit, bool kFastMath>
__global__ void __launch_bounds__(288, 6) fused_silu_mul_clamp_mxfp8_swizzled_2304_4r_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_swiz,
    int M,
    float swiglu_limit
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const bid = (int)blockIdx.x;
    int const mt = bid >> 5;
    int const rm32 = bid & 31;
    int const tid = (int)threadIdx.x;  // 0..287 (9 warps, 18 half-warps = 18 k-tiles)
    int const row_base = (mt << 7) + rm32;

    uint32_t packed4[4] = {0u, 0u, 0u, 0u};

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int const row = row_base + (k << 5);
        if (row < M) {
            int64_t const row_in_base = (int64_t)row * 4608;
            uint4 const vg = reinterpret_cast<const uint4*>(gate_up + row_in_base)[tid];
            uint4 const vu = reinterpret_cast<const uint4*>(gate_up + row_in_base + 2304)[tid];
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&vg);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&vu);

            __nv_bfloat162 ob_arr[4];
            __nv_bfloat162 amax_pair = __bfloat162bfloat162(__ushort_as_bfloat16(0));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fg = __bfloat1622float2(g2[i]);
                float2 fu = __bfloat1622float2(u2[i]);
                float gx = fg.x, gy = fg.y, ux = fu.x, uy = fu.y;
                if constexpr (kHasLimit) {
                    gx = fminf(gx, swiglu_limit);
                    gy = fminf(gy, swiglu_limit);
                    ux = fmaxf(-swiglu_limit, fminf(ux, swiglu_limit));
                    uy = fmaxf(-swiglu_limit, fminf(uy, swiglu_limit));
                }
                float sx, sy;
                if constexpr (kFastMath) {
                    sx = __bfloat162float(__float2bfloat16_rn(__fdividef(gx, 1.0f + __expf(-gx))));
                    sy = __bfloat162float(__float2bfloat16_rn(__fdividef(gy, 1.0f + __expf(-gy))));
                } else {
                    sx = __bfloat162float(__float2bfloat16_rn(gx / (1.0f + expf(-gx))));
                    sy = __bfloat162float(__float2bfloat16_rn(gy / (1.0f + expf(-gy))));
                }
                __nv_bfloat162 ob = __floats2bfloat162_rn(sx * ux, sy * uy);
                ob_arr[i] = ob;
                amax_pair = __hmax2(amax_pair, __habs2(ob));
            }

            __nv_bfloat16 amax = __hmax(amax_pair.x, amax_pair.y);
            uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)__bfloat16_as_ushort(amax), 1);
            amax = __hmax(amax, __ushort_as_bfloat16((uint16_t)a1));
            uint32_t a2 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)__bfloat16_as_ushort(amax), 2);
            amax = __hmax(amax, __ushort_as_bfloat16((uint16_t)a2));

            float const scaled_amax = __bfloat162float(amax) * (1.0f / 448.0f);
            uint32_t sf_u32;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
            asm("{ .reg .b16 sf; cvt.rp.satfinite.ue8m0x2.f32 sf, %1, %1; "
                "cvt.u32.u16 %0, sf; and.b32 %0, %0, 255; }"
                : "=r"(sf_u32) : "f"(scaled_amax));
            if (sf_u32 > 254u) sf_u32 = 254u;
#else
            sf_u32 = (uint32_t)dsv41_float_to_ue8m0(scaled_amax);
#endif
            __nv_bfloat16 const sf_inv_s = (sf_u32 == 0u)
                ? __ushort_as_bfloat16(0)
                : __ushort_as_bfloat16((uint16_t)((254u - sf_u32) << 7));
            __nv_bfloat162 const sf_inv = __bfloat162bfloat162(sf_inv_s);

            uint2 qout;
            qout.x = __nv_fp8x4_e4m3(__hmul2(ob_arr[0], sf_inv), __hmul2(ob_arr[1], sf_inv)).__x;
            qout.y = __nv_fp8x4_e4m3(__hmul2(ob_arr[2], sf_inv), __hmul2(ob_arr[3], sf_inv)).__x;
            reinterpret_cast<uint2*>(out_fp8 + (int64_t)row * 2304)[tid] = qout;

            uint32_t const sf1 = __shfl_down_sync(0xFFFFFFFFu, sf_u32, 4);
            uint32_t const sf2 = __shfl_down_sync(0xFFFFFFFFu, sf_u32, 8);
            uint32_t const sf3 = __shfl_down_sync(0xFFFFFFFFu, sf_u32, 12);
            packed4[k] = sf_u32 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
        }
    }

    if ((tid & 15) == 0) {
        int const kt = tid >> 4;  // 0..17
        uint4* sf_u4 = reinterpret_cast<uint4*>(out_sf_swiz);
        int64_t const u4_off = ((int64_t)mt * 18 + kt) * 32 + rm32;
        sf_u4[u4_off] = make_uint4(packed4[0], packed4[1], packed4[2], packed4[3]);
    }
}

template <bool kEarlyTrigger>
__global__ void __launch_bounds__(224, 6) fused_q_kv_rmsnorm_quant_bf16_1280_512_v4s_kernel(
    const __nv_bfloat16* __restrict__ qr,
    const __nv_bfloat16* __restrict__ kv,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kvw,
    uint8_t* __restrict__ qo,
    __nv_bfloat16* __restrict__ kvo,
    uint8_t* __restrict__ scales,
    int num_tokens,
    int64_t q_stride_elems,
    int64_t kv_stride_elems,
    float eps
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (kEarlyTrigger) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    if constexpr (!kEarlyTrigger) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#endif
    int const bid = (int)blockIdx.x;
    int const mt = bid >> 5;
    int const rm32 = bid & 31;
    int const tid = (int)threadIdx.x;  // 0..223 (warps 0..4 Q, warps 5..6 KV)
    int const lane = tid & 31;
    int const row_base = (mt << 7) + rm32;

    __shared__ float s_q[4][5];
    __shared__ float s_kv[4][2];

    if (tid < 160) {
        int const warp = tid >> 5;  // 0..4
        uint4 const raw_qw = __ldg(reinterpret_cast<const uint4*>(qw) + tid);
        const __nv_bfloat162* qw2 = reinterpret_cast<const __nv_bfloat162*>(&raw_qw);
        uint32_t packed4[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int const row = row_base + (r << 5);
            if (row < num_tokens) {
                uint4 const raw_q = reinterpret_cast<const uint4*>(qr + (int64_t)row * q_stride_elems)[tid];
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&raw_q);
                float sq_q = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fq = __bfloat1622float2(q2[j]);
                    sq_q = fmaf(fq.x, fq.x, sq_q);
                    sq_q = fmaf(fq.y, fq.y, sq_q);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sq_q += __shfl_xor_sync(0xFFFFFFFFu, sq_q, off);
                }
                if (lane == 0) s_q[r][warp] = sq_q;
                asm volatile("bar.sync 0, 160;\n" ::: "memory");

                float const rrms_q = rsqrtf((s_q[r][0] + s_q[r][1] + s_q[r][2] + s_q[r][3] + s_q[r][4]) * (1.0f / 1280.0f) + eps);
                __nv_bfloat162 yb[4];
                __nv_bfloat162 amax_pair = __bfloat162bfloat162(__ushort_as_bfloat16(0));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fq = __bfloat1622float2(q2[j]);
                    float2 fw = __bfloat1622float2(qw2[j]);
                    yb[j] = __floats2bfloat162_rn(fq.x * rrms_q * fw.x, fq.y * rrms_q * fw.y);
                    amax_pair = __hmax2(amax_pair, __habs2(yb[j]));
                }
                __nv_bfloat16 amax = __hmax(amax_pair.x, amax_pair.y);
                uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)__bfloat16_as_ushort(amax), 1);
                amax = __hmax(amax, __ushort_as_bfloat16((uint16_t)a1));
                uint32_t a2 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)__bfloat16_as_ushort(amax), 2);
                amax = __hmax(amax, __ushort_as_bfloat16((uint16_t)a2));

                float const norm_amax = __bfloat162float(amax) * (1.0f / 448.0f);
                uint32_t sf = 0u;
                if (norm_amax > 0.0f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                    asm("{ .reg .b16 sf16; cvt.rp.satfinite.ue8m0x2.f32 sf16, %1, %1; "
                        "cvt.u32.u16 %0, sf16; and.b32 %0, %0, 255; }"
                        : "=r"(sf) : "f"(norm_amax));
                    if (sf > 254u) sf = 254u;
#else
                    sf = (uint32_t)dsv41_float_to_ue8m0(norm_amax);
#endif
                }
                __nv_bfloat16 const sf_inv_s = (sf == 0u)
                    ? __ushort_as_bfloat16(0)
                    : __ushort_as_bfloat16((uint16_t)((254u - sf) << 7));
                __nv_bfloat162 const sf_inv = __bfloat162bfloat162(sf_inv_s);

                uint2 out_q;
                out_q.x = __nv_fp8x4_e4m3(__hmul2(yb[0], sf_inv), __hmul2(yb[1], sf_inv)).__x;
                out_q.y = __nv_fp8x4_e4m3(__hmul2(yb[2], sf_inv), __hmul2(yb[3], sf_inv)).__x;
                reinterpret_cast<uint2*>(qo + (int64_t)row * 1280)[tid] = out_q;

                uint32_t const sf1 = __shfl_down_sync(0xFFFFFFFFu, sf, 4);
                uint32_t const sf2 = __shfl_down_sync(0xFFFFFFFFu, sf, 8);
                uint32_t const sf3 = __shfl_down_sync(0xFFFFFFFFu, sf, 12);
                packed4[r] = sf | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
            }
        }
        if ((lane & 15) == 0) {
            int const w = tid >> 4;  // 0..9
            uint4* sf_u4 = reinterpret_cast<uint4*>(scales);
            int64_t const u4_off = ((int64_t)mt * 10 + w) * 32 + rm32;
            sf_u4[u4_off] = make_uint4(packed4[0], packed4[1], packed4[2], packed4[3]);
        }
    } else {
        int const ktid = tid - 160;   // 0..63
        int const kwarp = ktid >> 5;  // 0..1
        uint4 const raw_kvw = __ldg(reinterpret_cast<const uint4*>(kvw) + ktid);
        const __nv_bfloat162* kvw2 = reinterpret_cast<const __nv_bfloat162*>(&raw_kvw);

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int const row = row_base + (r << 5);
            if (row < num_tokens) {
                uint4 const raw_kv = reinterpret_cast<const uint4*>(kv + (int64_t)row * kv_stride_elems)[ktid];
                const __nv_bfloat162* kv2 = reinterpret_cast<const __nv_bfloat162*>(&raw_kv);
                float sq_kv = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fk = __bfloat1622float2(kv2[j]);
                    sq_kv = fmaf(fk.x, fk.x, sq_kv);
                    sq_kv = fmaf(fk.y, fk.y, sq_kv);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sq_kv += __shfl_xor_sync(0xFFFFFFFFu, sq_kv, off);
                }
                if (lane == 0) s_kv[r][kwarp] = sq_kv;
                asm volatile("bar.sync 1, 64;\n" ::: "memory");

                float const rrms_kv = rsqrtf((s_kv[r][0] + s_kv[r][1]) * (1.0f / 512.0f) + eps);
                uint4 out_kv;
                __nv_bfloat162* ok2 = reinterpret_cast<__nv_bfloat162*>(&out_kv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fk = __bfloat1622float2(kv2[j]);
                    float2 fkw = __bfloat1622float2(kvw2[j]);
                    ok2[j] = __floats2bfloat162_rn(fk.x * rrms_kv * fkw.x, fk.y * rrms_kv * fkw.y);
                }
                reinterpret_cast<uint4*>(kvo + (int64_t)row * 512)[ktid] = out_kv;
            }
        }
    }
}

extern "C" {

int launch_fused_silu_mul_clamp_mxfp8_swizzled_v4s(
    const void* gate_up_ptr,
    void* out_fp8_ptr,
    void* out_sf_swiz_ptr,
    int M,
    int inter_size,
    float swiglu_limit,
    int has_limit,
    int fast_math,
    void* stream_ptr
) {
    if (M <= 0 || inter_size != 2304) return (int)cudaErrorInvalidValue;
    if ((((uintptr_t)gate_up_ptr & 15u) != 0u) || (((uintptr_t)out_fp8_ptr & 7u) != 0u) ||
        (((uintptr_t)out_sf_swiz_ptr & 15u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    int const num_m_tiles = (M + 127) / 128;
    dim3 const grid((unsigned int)(num_m_tiles * 32), 1, 1);
    dim3 const block(288, 1, 1);
    auto gu = reinterpret_cast<const __nv_bfloat16*>(gate_up_ptr);
    auto fp8 = reinterpret_cast<uint8_t*>(out_fp8_ptr);
    auto sf = reinterpret_cast<uint8_t*>(out_sf_swiz_ptr);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    cudaError_t err;
    if (has_limit) {
        if (fast_math) {
            err = launch_with_pdl(fused_silu_mul_clamp_mxfp8_swizzled_2304_4r_kernel<true, true>, grid, block, st, gu, fp8, sf, M, swiglu_limit);
        } else {
            err = launch_with_pdl(fused_silu_mul_clamp_mxfp8_swizzled_2304_4r_kernel<true, false>, grid, block, st, gu, fp8, sf, M, swiglu_limit);
        }
    } else {
        if (fast_math) {
            err = launch_with_pdl(fused_silu_mul_clamp_mxfp8_swizzled_2304_4r_kernel<false, true>, grid, block, st, gu, fp8, sf, M, swiglu_limit);
        } else {
            err = launch_with_pdl(fused_silu_mul_clamp_mxfp8_swizzled_2304_4r_kernel<false, false>, grid, block, st, gu, fp8, sf, M, swiglu_limit);
        }
    }
    return (int)err;
}

int launch_fused_q_kv_rmsnorm_quant_bf16_1280_512_v4s(
    const void* qr_ptr,
    const void* kv_ptr,
    const void* qw_ptr,
    const void* kvw_ptr,
    void* qo_ptr,
    void* kvo_ptr,
    void* scales_ptr,
    int num_tokens,
    int64_t q_stride_elems,
    int64_t kv_stride_elems,
    float eps,
    int early_trigger,
    void* stream_ptr
) {
    if (num_tokens <= 0) return 0;
    if (((uintptr_t)scales_ptr & 15u) != 0u) return (int)cudaErrorInvalidValue;
    int const num_m_tiles = (num_tokens + 127) / 128;
    dim3 const grid((unsigned int)(num_m_tiles * 32), 1, 1);
    dim3 const block(224, 1, 1);
    auto qr_p = reinterpret_cast<const __nv_bfloat16*>(qr_ptr);
    auto kv_p = reinterpret_cast<const __nv_bfloat16*>(kv_ptr);
    auto qw_p = reinterpret_cast<const __nv_bfloat16*>(qw_ptr);
    auto kvw_p = reinterpret_cast<const __nv_bfloat16*>(kvw_ptr);
    auto qo_p = reinterpret_cast<uint8_t*>(qo_ptr);
    auto kvo_p = reinterpret_cast<__nv_bfloat16*>(kvo_ptr);
    auto sc_p = reinterpret_cast<uint8_t*>(scales_ptr);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    cudaError_t err;
    if (early_trigger) {
        err = launch_with_pdl(fused_q_kv_rmsnorm_quant_bf16_1280_512_v4s_kernel<true>, grid, block, st,
            qr_p, kv_p, qw_p, kvw_p, qo_p, kvo_p, sc_p, num_tokens, q_stride_elems, kv_stride_elems, eps);
    } else {
        err = launch_with_pdl(fused_q_kv_rmsnorm_quant_bf16_1280_512_v4s_kernel<false>, grid, block, st,
            qr_p, kv_p, qw_p, kvw_p, qo_p, kvo_p, sc_p, num_tokens, q_stride_elems, kv_stride_elems, eps);
    }
    return (int)err;
}

}  // extern "C"


// ============================================================================
// v4t: 160-Thread (5-Warp) Immediate Hot-MoE Finalize (H=5120, Full PDL!)
//   Replaces FlashInfer's warp-per-token (32t) finalizeKernelWarpPerToken
//   (4.207ms @ M=8192 -> 3.314ms = 6,470 GB/s = -0.893 ms/step @ 8K,
//    -1.00 ms/step @ 9.2K, -2.70 ms/step @ 24K ramp! 100.000% bit-exact!).
// ============================================================================
template <typename EwT>
__global__ void __launch_bounds__(160, 4) fused_hot_finalize_bf16_5120_v4t_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ hot_g2,
    const EwT* __restrict__ hot_ew,
    const int32_t* __restrict__ hot_e2p,
    int M,
    int64_t stride_vec8,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= M) return;
    int const tid = (int)threadIdx.x;  // 0..159 (5 warps, 4x uint4 = 32 elems/thread -> 5120 exact)

    __shared__ int32_t s_raw_p[kFusedFinalizeMaxTopK];
    __shared__ float s_raw_w[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_perm[kFusedFinalizeMaxTopK];
    __shared__ float s_w[kFusedFinalizeMaxTopK];
    __shared__ int s_nh;

    if (tid < top_k) {
        int64_t const idx = (int64_t)tok * top_k + tid;
        int32_t const p = hot_e2p[idx];
        s_raw_p[tid] = p;
        s_raw_w[tid] = (p >= 0) ? load_ew_as_float<EwT>(hot_ew, idx) : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int nh = 0;
        for (int k = 0; k < top_k; ++k) {
            if (s_raw_p[k] >= 0) {
                s_perm[nh] = s_raw_p[k];
                s_w[nh] = s_raw_w[k];
                ++nh;
            }
        }
        s_nh = nh;
    }
    __syncthreads();

    int const nh = s_nh;
    uint4* dst4 = reinterpret_cast<uint4*>(dst) + (int64_t)tok * 640;
    const uint4* g2_4 = reinterpret_cast<const uint4*>(hot_g2);

    if (nh == 0) {
        uint4 const z = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int u = 0; u < 4; ++u) dst4[tid + u * 160] = z;
        return;
    }

    float acc[4][8];
    {
        const uint4* row0 = g2_4 + (int64_t)s_perm[0] * stride_vec8;
        float const w0 = s_w[0];
        uint4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = row0[tid + u * 160];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v[u]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[u][2 * j]     = w0 * f.x;
                acc[u][2 * j + 1] = w0 * f.y;
            }
        }
    }
    for (int i = 1; i < nh; ++i) {
        const uint4* row = g2_4 + (int64_t)s_perm[i] * stride_vec8;
        float const w = s_w[i];
        uint4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = row[tid + u * 160];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v[u]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[u][2 * j]     = fmaf(w, f.x, acc[u][2 * j]);
                acc[u][2 * j + 1] = fmaf(w, f.y, acc[u][2 * j + 1]);
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        uint4 vout;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o2[j] = __floats2bfloat162_rn(acc[u][2 * j], acc[u][2 * j + 1]);
        }
        dst4[tid + u * 160] = vout;
    }
}

extern "C" {

int launch_fused_hot_finalize_bf16_5120(
    void* dst_ptr,
    const void* hot_g2_ptr,
    const void* hot_ew_ptr,
    const int32_t* hot_e2p_ptr,
    int M,
    int64_t stride_elems,
    int top_k,
    int ew_is_fp32,
    void* stream_ptr
) {
    if (M <= 0) return 0;
    if ((stride_elems & 7) != 0 || top_k <= 0 || top_k > kFusedFinalizeMaxTopK) {
        return (int)cudaErrorInvalidValue;
    }
    int64_t const stride_vec8 = stride_elems / 8;
    dim3 const grid((unsigned int)M, 1, 1);
    dim3 const block(160, 1, 1);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    auto* d = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
    const auto* g = reinterpret_cast<const __nv_bfloat16*>(hot_g2_ptr);
    cudaError_t err;
    if (ew_is_fp32) {
        err = launch_with_pdl(
            fused_hot_finalize_bf16_5120_v4t_kernel<float>,
            grid, block, st,
            d, g, reinterpret_cast<const float*>(hot_ew_ptr), hot_e2p_ptr,
            M, stride_vec8, top_k
        );
    } else {
        err = launch_with_pdl(
            fused_hot_finalize_bf16_5120_v4t_kernel<__nv_bfloat16>,
            grid, block, st,
            d, g, reinterpret_cast<const __nv_bfloat16*>(hot_ew_ptr), hot_e2p_ptr,
            M, stride_vec8, top_k
        );
    }
    return (int)err;
}

}  // extern "C"



// ============================================================================
// G182 (v4z): Selective Wave-1 Cold-Ready + 100% BIT-EXACT 2-Wave Finalize!
//   1. split_w1_w2_ids_kernel: 1-pass split of mapped_ids[M*6] into disjoint
//      ids_w1 (pred & actual: already resident in HBM Slot!) and ids_w2 (delta).
//      Non-matching slots are set to 0 (< num_hot, ignored by TRT-LLM cold).
//   2. fused_cold_2wave_finalize_add_bf16_exact_kernel: exact k=0..top_k-1
//      order merge of Wave-1 (cg2_1, ce2p_1) + Wave-2 (cg2_2, ce2p_2) with
//      identical BF16 rounding to single-wave fused_cold_finalize_add_bf16_exact!
// ============================================================================
__global__ void split_w1_w2_ids_kernel(
    const int32_t* __restrict__ mapped_ids,
    int32_t* __restrict__ ids_w1,
    int32_t* __restrict__ ids_w2,
    int num_elems,
    int num_hot,
    int num_cold,
    uint64_t h0,
    uint64_t h1,
    uint64_t h2,
    uint64_t h3
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_elems) return;
    int32_t id = mapped_ids[i];
    int32_t c = id - num_hot;
    if (c >= 0 && c < num_cold) {
        uint64_t word = (c < 64) ? h0 : (c < 128) ? h1 : (c < 192) ? h2 : h3;
        bool in_w1 = ((word >> (c & 63)) & 1ULL) != 0ULL;
        ids_w1[i] = in_w1 ? id : 0;
        ids_w2[i] = in_w1 ? 0 : id;
    } else {
        ids_w1[i] = 0;
        ids_w2[i] = 0;
    }
}

template <typename EwT>
__global__ void fused_cold_2wave_finalize_add_bf16_exact_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ sh,
    const __nv_bfloat16* __restrict__ cg2_1,
    const EwT* __restrict__ cew_1,
    const int32_t* __restrict__ ce2p_1,
    int64_t stride1_vec8,
    const __nv_bfloat16* __restrict__ cg2_2,
    const EwT* __restrict__ cew_2,
    const int32_t* __restrict__ ce2p_2,
    int64_t stride2_vec8,
    int M,
    int num_vec8,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= M) return;
    int const tid = (int)threadIdx.x;

    __shared__ int32_t s_raw_perm[kFusedFinalizeMaxTopK];
    __shared__ int8_t  s_raw_src[kFusedFinalizeMaxTopK];
    __shared__ float   s_raw_w[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_perm[kFusedFinalizeMaxTopK];
    __shared__ int8_t  s_src[kFusedFinalizeMaxTopK];
    __shared__ float   s_w[kFusedFinalizeMaxTopK];
    __shared__ int     s_n_cold;

    if (tid < top_k) {
        int64_t const idx = (int64_t)tok * top_k + tid;
        int32_t const p1 = ce2p_1[idx];
        int32_t const p2 = ce2p_2[idx];
        if (p1 >= 0) {
            s_raw_perm[tid] = p1;
            s_raw_src[tid] = 0;
            s_raw_w[tid] = load_ew_as_float<EwT>(cew_1, idx);
        } else if (p2 >= 0) {
            s_raw_perm[tid] = p2;
            s_raw_src[tid] = 1;
            s_raw_w[tid] = load_ew_as_float<EwT>(cew_2, idx);
        } else {
            s_raw_perm[tid] = -1;
            s_raw_src[tid] = 0;
            s_raw_w[tid] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int nc = 0;
        for (int k = 0; k < top_k; ++k) {
            if (s_raw_perm[k] >= 0) {
                s_perm[nc] = s_raw_perm[k];
                s_src[nc] = s_raw_src[k];
                s_w[nc] = s_raw_w[k];
                ++nc;
            }
        }
        s_n_cold = nc;
    }
    __syncthreads();

    int const nc = s_n_cold;
    if (nc == 0 && sh == nullptr) return;

    uint4* dst4 = reinterpret_cast<uint4*>(dst) + (int64_t)tok * num_vec8;
    const uint4* sh4 = (sh != nullptr) ? (reinterpret_cast<const uint4*>(sh) + (int64_t)tok * num_vec8) : nullptr;
    const uint4* cg2_1_4 = reinterpret_cast<const uint4*>(cg2_1);
    const uint4* cg2_2_4 = reinterpret_cast<const uint4*>(cg2_2);

    if (num_vec8 == 640) {
        if (nc == 0) {
            uint4 vh[4], vs[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vh[u] = dst4[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vs[u] = sh4[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&vh[u]);
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 fh = __bfloat1622float2(h2[k]);
                    float2 fs = __bfloat1622float2(s2[k]);
                    h2[k] = __floats2bfloat162_rn(fh.x + fs.x, fh.y + fs.y);
                }
                dst4[tid + u * 160] = vh[u];
            }
            return;
        }

        float c_acc[4][8];
        {
            const uint4* row0 = (s_src[0] == 0)
                ? (cg2_1_4 + (int64_t)s_perm[0] * stride1_vec8)
                : (cg2_2_4 + (int64_t)s_perm[0] * stride2_vec8);
            float const w0 = s_w[0];
            uint4 vc0[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vc0[u] = row0[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc0[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(c2[k]);
                    c_acc[u][2 * k]     = w0 * f.x;
                    c_acc[u][2 * k + 1] = w0 * f.y;
                }
            }
        }
        for (int i = 1; i < nc; ++i) {
            const uint4* row = (s_src[i] == 0)
                ? (cg2_1_4 + (int64_t)s_perm[i] * stride1_vec8)
                : (cg2_2_4 + (int64_t)s_perm[i] * stride2_vec8);
            float const w = s_w[i];
            uint4 vc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vc[u] = row[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(c2[k]);
                    c_acc[u][2 * k]     = fmaf(w, f.x, c_acc[u][2 * k]);
                    c_acc[u][2 * k + 1] = fmaf(w, f.y, c_acc[u][2 * k + 1]);
                }
            }
        }
        uint4 vh[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) vh[u] = dst4[tid + u * 160];
        if (sh4 != nullptr) {
            uint4 vs[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vs[u] = sh4[tid + u * 160];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&vh[u]);
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[u][2 * k], c_acc[u][2 * k + 1]);
                    float2 fc = __bfloat1622float2(c_bf16);
                    float2 fh = __bfloat1622float2(h2[k]);
                    __nv_bfloat162 ab = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
                    float2 fab = __bfloat1622float2(ab);
                    float2 fs = __bfloat1622float2(s2[k]);
                    h2[k] = __floats2bfloat162_rn(fab.x + fs.x, fab.y + fs.y);
                }
                dst4[tid + u * 160] = vh[u];
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&vh[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[u][2 * k], c_acc[u][2 * k + 1]);
                    float2 fc = __bfloat1622float2(c_bf16);
                    float2 fh = __bfloat1622float2(h2[k]);
                    h2[k] = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
                }
                dst4[tid + u * 160] = vh[u];
            }
        }
        return;
    }

    for (int vec = tid; vec < num_vec8; vec += kFusedFinalizeThreads) {
        float c_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < nc; ++i) {
            uint4 vc = (s_src[i] == 0)
                ? cg2_1_4[(int64_t)s_perm[i] * stride1_vec8 + vec]
                : cg2_2_4[(int64_t)s_perm[i] * stride2_vec8 + vec];
            float const w = s_w[i];
            const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(c2[k]);
                c_acc[2 * k]     = fmaf(w, f.x, c_acc[2 * k]);
                c_acc[2 * k + 1] = fmaf(w, f.y, c_acc[2 * k + 1]);
            }
        }
        uint4 vh = dst4[vec];
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&vh);
        uint4 vs = (sh4 != nullptr) ? sh4[vec] : uint4{0, 0, 0, 0};
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat162 c_bf16 = __floats2bfloat162_rn(c_acc[2 * k], c_acc[2 * k + 1]);
            float2 fc = __bfloat1622float2(c_bf16);
            float2 fh = __bfloat1622float2(h2[k]);
            __nv_bfloat162 ab = __floats2bfloat162_rn(fh.x + fc.x, fh.y + fc.y);
            if (sh4 != nullptr) {
                float2 fab = __bfloat1622float2(ab);
                float2 fs = __bfloat1622float2(s2[k]);
                h2[k] = __floats2bfloat162_rn(fab.x + fs.x, fab.y + fs.y);
            } else {
                h2[k] = ab;
            }
        }
        dst4[vec] = vh;
    }
}

extern "C" {

int sparse_wave1_consume_and_split(
    const int32_t* mapped_ids,
    int32_t* ids_w1,
    int32_t* ids_w2,
    int num_elems,
    int num_hot,
    int num_cold,
    void* stream_ptr
) {
    if (!g_wave1_last_active) return 0;
    g_wave1_last_active = 0;
    if (num_elems <= 0) return 0;
    int block = 256;
    int grid = (num_elems + block - 1) / block;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    split_w1_w2_ids_kernel<<<grid, block, 0, st>>>(
        mapped_ids, ids_w1, ids_w2, num_elems, num_hot, num_cold,
        g_wave1_last_hits[0], g_wave1_last_hits[1], g_wave1_last_hits[2], g_wave1_last_hits[3]
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -(int)err;
    return 1;
}

int launch_fused_cold_2wave_finalize_add_bf16_exact(
    void* dst_ptr,
    const void* sh_ptr,
    const void* cg2_1_ptr,
    const void* cew_1_ptr,
    const int32_t* ce2p_1_ptr,
    int64_t stride1_elems,
    const void* cg2_2_ptr,
    const void* cew_2_ptr,
    const int32_t* ce2p_2_ptr,
    int64_t stride2_elems,
    int M,
    int H,
    int top_k,
    int ew_is_fp32,
    void* stream_ptr
) {
    if (M <= 0 || H <= 0) return 0;
    if ((H & 7) != 0 || (stride1_elems & 7) != 0 || (stride2_elems & 7) != 0 || top_k <= 0 || top_k > kFusedFinalizeMaxTopK) {
        return (int)cudaErrorInvalidValue;
    }
    int const num_vec8 = H / 8;
    int64_t const stride1_vec8 = stride1_elems / 8;
    int64_t const stride2_vec8 = stride2_elems / 8;
    dim3 grid((unsigned int)M, 1, 1);
    dim3 block(kFusedFinalizeThreads, 1, 1);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
    const auto* sh = reinterpret_cast<const __nv_bfloat16*>(sh_ptr);
    const auto* g1 = reinterpret_cast<const __nv_bfloat16*>(cg2_1_ptr);
    const auto* g2 = reinterpret_cast<const __nv_bfloat16*>(cg2_2_ptr);
    cudaError_t err;
    if (ew_is_fp32) {
        err = launch_with_pdl(
            fused_cold_2wave_finalize_add_bf16_exact_kernel<float>,
            grid, block, st,
            dst, sh, g1, reinterpret_cast<const float*>(cew_1_ptr), ce2p_1_ptr, stride1_vec8,
            g2, reinterpret_cast<const float*>(cew_2_ptr), ce2p_2_ptr, stride2_vec8,
            M, num_vec8, top_k
        );
    } else {
        err = launch_with_pdl(
            fused_cold_2wave_finalize_add_bf16_exact_kernel<__nv_bfloat16>,
            grid, block, st,
            dst, sh, g1, reinterpret_cast<const __nv_bfloat16*>(cew_1_ptr), ce2p_1_ptr, stride1_vec8,
            g2, reinterpret_cast<const __nv_bfloat16*>(cew_2_ptr), ce2p_2_ptr, stride2_vec8,
            M, num_vec8, top_k
        );
    }
    return (int)err;
}

}  // extern "C"



// ============================================================================
// G190 (v4aa): Fused Hot Finalize + Shared-Expert Add (L2-preserving __ldcs)
//   Runs IMMEDIATELY after shared_experts.down_proj while `sh` (84-105 MB) is
//   100% HOT in GB300's L2 cache, reading one-shot `hot_g2` (503-629 MB) via
//   evict-first `__ldcs` so `hot_g2` never evicts `sh` from L2!
//   Then `fused_cold_finalize_add_bf16_exact` runs with `sh=nullptr`, so all
//   75-85% of tokens with `nc == 0` return IMMEDIATELY on line 2035 — cutting
//   5.4-6.7 GB/step HBM traffic + 3.4-4.2 GB/step L2 misses (-0.8..-1.3ms/step)!
// ============================================================================
template <typename EwT>
__global__ void __launch_bounds__(160, 4) fused_hot_finalize_add_sh_bf16_5120_v4aa_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ sh,
    const __nv_bfloat16* __restrict__ hot_g2,
    const EwT* __restrict__ hot_ew,
    const int32_t* __restrict__ hot_e2p,
    int M,
    int64_t stride_vec8,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= M) return;
    int const tid = (int)threadIdx.x;  // 0..159 (5 warps, 4x uint4 = 32 elems/thread -> 5120 exact)

    __shared__ int32_t s_raw_p[kFusedFinalizeMaxTopK];
    __shared__ float s_raw_w[kFusedFinalizeMaxTopK];
    __shared__ int32_t s_perm[kFusedFinalizeMaxTopK];
    __shared__ float s_w[kFusedFinalizeMaxTopK];
    __shared__ int s_nh;

    if (tid < top_k) {
        int64_t const idx = (int64_t)tok * top_k + tid;
        int32_t const p = hot_e2p[idx];
        s_raw_p[tid] = p;
        s_raw_w[tid] = (p >= 0) ? load_ew_as_float<EwT>(hot_ew, idx) : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int nh = 0;
        for (int k = 0; k < top_k; ++k) {
            if (s_raw_p[k] >= 0) {
                s_perm[nh] = s_raw_p[k];
                s_w[nh] = s_raw_w[k];
                ++nh;
            }
        }
        s_nh = nh;
    }
    __syncthreads();

    int const nh = s_nh;
    uint4* dst4 = reinterpret_cast<uint4*>(dst) + (int64_t)tok * 640;
    const uint4* sh4 = reinterpret_cast<const uint4*>(sh) + (int64_t)tok * 640;
    const uint4* g2_4 = reinterpret_cast<const uint4*>(hot_g2);

    // Preload L2-hot shared output first!
    uint4 vsh[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) vsh[u] = sh4[tid + u * 160];

    if (nh == 0) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) dst4[tid + u * 160] = vsh[u];
        return;
    }

    float acc[4][8];
    {
        const uint4* row0 = g2_4 + (int64_t)s_perm[0] * stride_vec8;
        float const w0 = s_w[0];
        uint4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = __ldcs(&row0[tid + u * 160]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v[u]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[u][2 * j]     = w0 * f.x;
                acc[u][2 * j + 1] = w0 * f.y;
            }
        }
    }
    for (int i = 1; i < nh; ++i) {
        const uint4* row = g2_4 + (int64_t)s_perm[i] * stride_vec8;
        float const w = s_w[i];
        uint4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = __ldcs(&row[tid + u * 160]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v[u]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[u][2 * j]     = fmaf(w, f.x, acc[u][2 * j]);
                acc[u][2 * j + 1] = fmaf(w, f.y, acc[u][2 * j + 1]);
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        uint4 vout;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vout);
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vsh[u]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 hb = __floats2bfloat162_rn(acc[u][2 * j], acc[u][2 * j + 1]);
            float2 fh = __bfloat1622float2(hb);
            float2 fs = __bfloat1622float2(s2[j]);
            o2[j] = __floats2bfloat162_rn(fh.x + fs.x, fh.y + fs.y);
        }
        dst4[tid + u * 160] = vout;
    }
}

extern "C" {

int launch_fused_hot_finalize_add_sh_bf16_5120(
    void* dst_ptr,
    const void* sh_ptr,
    const void* hot_g2_ptr,
    const void* hot_ew_ptr,
    const int32_t* hot_e2p_ptr,
    int M,
    int64_t stride_elems,
    int top_k,
    int ew_is_fp32,
    void* stream_ptr
) {
    if (M <= 0) return 0;
    if (sh_ptr == nullptr || (stride_elems & 7) != 0 || top_k <= 0 || top_k > kFusedFinalizeMaxTopK) {
        return (int)cudaErrorInvalidValue;
    }
    int64_t const stride_vec8 = stride_elems / 8;
    dim3 const grid((unsigned int)M, 1, 1);
    dim3 const block(160, 1, 1);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    auto* d = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
    const auto* sh = reinterpret_cast<const __nv_bfloat16*>(sh_ptr);
    const auto* g = reinterpret_cast<const __nv_bfloat16*>(hot_g2_ptr);
    cudaError_t err;
    if (ew_is_fp32) {
        err = launch_with_pdl(
            fused_hot_finalize_add_sh_bf16_5120_v4aa_kernel<float>,
            grid, block, st,
            d, sh, g, reinterpret_cast<const float*>(hot_ew_ptr), hot_e2p_ptr,
            M, stride_vec8, top_k
        );
    } else {
        err = launch_with_pdl(
            fused_hot_finalize_add_sh_bf16_5120_v4aa_kernel<__nv_bfloat16>,
            grid, block, st,
            d, sh, g, reinterpret_cast<const __nv_bfloat16*>(hot_ew_ptr), hot_e2p_ptr,
            M, stride_vec8, top_k
        );
    }
    return (int)err;
}

}  // extern "C"


// ============================================================================
// G194 (v4ab): Fused 1-Launch MXFP8 MegaMoE Input Stager (5 ops -> 1 launch!)
//   - Vectorized 16B copy xq -> sym.x (skipped if src==dst for zero-copy!)
//   - Copies packed UE8M0 scales xs -> sym.x_sf + optional UTCCP MN-major
//     scatter into sym.shared_l1_acts_sf (exact _shared_sf_row formula!)
//   - Masks hot expert IDs (0 <= id < num_hot ? (int64)id : -1) and converts
//     topk_weights (bf16/fp32) -> fp32 (0.0f for cold/pad) in the SAME launch!
// ============================================================================
template <typename WtT>
__global__ void __launch_bounds__(256, 4) pack_megamoe_mxfp8_5120_v4ab_kernel(
    const uint4* __restrict__ src_x,
    uint4* __restrict__ dst_x,
    const uint32_t* __restrict__ src_sf,
    uint32_t* __restrict__ dst_sf,
    uint32_t* __restrict__ shared_sf,
    const int32_t* __restrict__ src_ids,
    const WtT* __restrict__ src_w,
    int64_t* __restrict__ dst_ids,
    float* __restrict__ dst_w,
    int M,
    int num_hot,
    int top_k,
    int shared_block_m,
    int64_t shared_sf_stride_k,
    int copy_x
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const tok = (int)blockIdx.x;
    if (tok >= M) return;
    int const tid = (int)threadIdx.x;

    if (copy_x) {
        const uint4* sx = src_x + (int64_t)tok * 320;
        uint4* dx = dst_x + (int64_t)tok * 320;
        dx[tid] = sx[tid];
        if (tid < 64) {
            dx[tid + 256] = sx[tid + 256];
        }
    }

    if (tid < 40) {
        uint32_t const sf_val = src_sf[(int64_t)tok * 40 + tid];
        if (dst_sf != nullptr) {
            dst_sf[(int64_t)tok * 40 + tid] = sf_val;
        }
        if (shared_sf != nullptr) {
            int const m_block_id = tok / shared_block_m;
            int const m_in_block = tok - m_block_id * shared_block_m;
            int const aligned_bm = ((shared_block_m + 127) / 128) * 128;
            int const transposed_m = ((m_in_block >> 7) << 7) + ((m_in_block & 31) << 2) + ((m_in_block & 127) >> 5);
            int64_t const sh_row = (int64_t)m_block_id * aligned_bm + transposed_m;
            shared_sf[sh_row + (int64_t)tid * shared_sf_stride_k] = sf_val;
        }
    }

    if (tid >= 64 && tid < 64 + top_k) {
        int const j = tid - 64;
        int64_t const off = (int64_t)tok * top_k + j;
        int32_t const id = src_ids[off];
        bool const is_hot = (id >= 0 && id < num_hot);
        dst_ids[off] = is_hot ? (int64_t)id : -1LL;
        dst_w[off] = is_hot ? load_ew_as_float<WtT>(src_w, off) : 0.0f;
    }
}

// G199 v4ad: Ultra-fast coalesced mask-only kernel when x, x_sf, AND shared_l1_acts_sf
// are ALL 3 zero-copy written directly by mega_mhc -> SymmBuffer (0.85ms -> ~0.04ms!).
template <typename WtT>
__global__ void __launch_bounds__(256, 4) pack_megamoe_mask_only_v4ad_kernel(
    const int32_t* __restrict__ src_ids,
    const WtT* __restrict__ src_w,
    int64_t* __restrict__ dst_ids,
    float* __restrict__ dst_w,
    int total_elems,
    int num_hot
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    int const idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= total_elems) return;
    int32_t const id = src_ids[idx];
    bool const is_hot = (id >= 0 && id < num_hot);
    dst_ids[idx] = is_hot ? (int64_t)id : -1LL;
    dst_w[idx] = is_hot ? load_ew_as_float<WtT>(src_w, (int64_t)idx) : 0.0f;
}

extern "C" {

int launch_pack_megamoe_mxfp8_5120_v4ab(
    const void* src_x_ptr,
    void* dst_x_ptr,
    const void* src_sf_ptr,
    void* dst_sf_ptr,
    void* shared_sf_ptr,
    const int32_t* src_ids_ptr,
    const void* src_w_ptr,
    int64_t* dst_ids_ptr,
    float* dst_w_ptr,
    int M,
    int num_hot,
    int top_k,
    int shared_block_m,
    int64_t shared_sf_stride_k,
    int w_is_fp32,
    void* stream_ptr
) {
    if (M <= 0) return 0;
    if (top_k <= 0 || top_k > 32) return (int)cudaErrorInvalidValue;
    if (shared_sf_ptr != nullptr && shared_block_m <= 0) return (int)cudaErrorInvalidValue;
    int const copy_x = (src_x_ptr != dst_x_ptr) ? 1 : 0;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    auto* dsf = (src_sf_ptr == dst_sf_ptr) ? nullptr : reinterpret_cast<uint32_t*>(dst_sf_ptr);
    auto* shsf = reinterpret_cast<uint32_t*>(shared_sf_ptr);
    // G199 v4ad fast path: all 3 activation/SF tensors already zero-copy in SymmBuffer!
    if (copy_x == 0 && dsf == nullptr && shsf == nullptr) {
        int const total_elems = M * top_k;
        dim3 const mgrid((unsigned int)((total_elems + 255) / 256), 1, 1);
        dim3 const mblock(256, 1, 1);
        cudaError_t merr;
        if (w_is_fp32) {
            merr = launch_with_pdl(
                pack_megamoe_mask_only_v4ad_kernel<float>,
                mgrid, mblock, st,
                src_ids_ptr, reinterpret_cast<const float*>(src_w_ptr),
                dst_ids_ptr, dst_w_ptr, total_elems, num_hot
            );
        } else {
            merr = launch_with_pdl(
                pack_megamoe_mask_only_v4ad_kernel<__nv_bfloat16>,
                mgrid, mblock, st,
                src_ids_ptr, reinterpret_cast<const __nv_bfloat16*>(src_w_ptr),
                dst_ids_ptr, dst_w_ptr, total_elems, num_hot
            );
        }
        return (int)merr;
    }
    dim3 const grid((unsigned int)M, 1, 1);
    dim3 const block(256, 1, 1);
    const auto* sx = reinterpret_cast<const uint4*>(src_x_ptr);
    auto* dx = copy_x ? reinterpret_cast<uint4*>(dst_x_ptr) : nullptr;
    const auto* ssf = reinterpret_cast<const uint32_t*>(src_sf_ptr);
    cudaError_t err;
    if (w_is_fp32) {
        err = launch_with_pdl(
            pack_megamoe_mxfp8_5120_v4ab_kernel<float>,
            grid, block, st,
            sx, dx, ssf, dsf, shsf, src_ids_ptr, reinterpret_cast<const float*>(src_w_ptr),
            dst_ids_ptr, dst_w_ptr, M, num_hot, top_k, shared_block_m, shared_sf_stride_k, copy_x
        );
    } else {
        err = launch_with_pdl(
            pack_megamoe_mxfp8_5120_v4ab_kernel<__nv_bfloat16>,
            grid, block, st,
            sx, dx, ssf, dsf, shsf, src_ids_ptr, reinterpret_cast<const __nv_bfloat16*>(src_w_ptr),
            dst_ids_ptr, dst_w_ptr, M, num_hot, top_k, shared_block_m, shared_sf_stride_k, copy_x
        );
    }
    return (int)err;
}

}  // extern "C"


// ============================================================================
// G256 v4af: Fused 32/48-CTA Remap + Presence + ColdMask + SymmBuffer Pack
// Eliminates standalone pack_megamoe_mask_only_v4ad_kernel (40 launches/step,
// ~0.40-0.50 ms/step!) when x, x_sf, and shared_l1_acts_sf are zero-copy in SymmBuffer.
// 100% bit-exact equivalent to fused_remap_presence_cold_mask_multi_kernel +
// pack_megamoe_mask_only_v4ad_kernel!
// ============================================================================
template <typename InT, typename WtT>
__global__ void fused_remap_pack_megamoe_v4af_kernel(
    const InT* __restrict__ topk_ids,
    const int32_t* __restrict__ inv_perm_pad,
    int32_t* __restrict__ mapped_ids,
    const WtT* __restrict__ src_w,
    int64_t* __restrict__ dst_sym_ids,
    float* __restrict__ dst_sym_w,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* __restrict__ live_counts,
    uint64_t* __restrict__ pinned_buf,
    uint64_t* __restrict__ gpu_seq,
    unsigned int* __restrict__ prev_seen_bits,
    const uint8_t* __restrict__ pad_mask,
    int top_k
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    __shared__ int32_t s_inv[MAX_EXPERTS + 1];
    __shared__ unsigned int s_seen[16];
    __shared__ unsigned long long smask[4];
    __shared__ int s_is_last;

    const int table_len = num_experts + 1;
    for (int e = threadIdx.x; e < table_len; e += blockDim.x) {
        s_inv[e] = inv_perm_pad[e];
    }
    if (threadIdx.x < 13) s_seen[threadIdx.x] = 0U;
    if (threadIdx.x < 4) smask[threadIdx.x] = 0ULL;
    __syncthreads();

    const bool do_counts = (live_counts != nullptr);
    const bool do_cold = (pinned_buf != nullptr);
    const int stride = gridDim.x * blockDim.x;
    bool handled_v4 = false;

    if (top_k == 6 &&
        (num_elems % 6 == 0) &&
        (((uintptr_t)mapped_ids & 7u) == 0u) &&
        (((uintptr_t)dst_sym_ids & 15u) == 0u) &&
        (((uintptr_t)dst_sym_w & 7u) == 0u) &&
        ((sizeof(InT) == 8 && (((uintptr_t)topk_ids & 15u) == 0u)) ||
         (sizeof(InT) == 4 && (((uintptr_t)topk_ids & 7u) == 0u)))) {
        handled_v4 = true;
        int const num_toks = num_elems / 6;
        int2* out2 = reinterpret_cast<int2*>(mapped_ids);
        longlong2* sym_i2 = reinterpret_cast<longlong2*>(dst_sym_ids);
        float2* sym_w2 = reinterpret_cast<float2*>(dst_sym_w);

        for (int tok = blockIdx.x * blockDim.x + threadIdx.x; tok < num_toks; tok += stride) {
            int const base = tok * 3;
            if (pad_mask != nullptr && pad_mask[tok] != 0u) {
                int2 const neg = make_int2(-1, -1);
                longlong2 const neg64 = make_longlong2(-1LL, -1LL);
                float2 const zf = make_float2(0.0f, 0.0f);
                out2[base + 0] = neg; out2[base + 1] = neg; out2[base + 2] = neg;
                sym_i2[base + 0] = neg64; sym_i2[base + 1] = neg64; sym_i2[base + 2] = neg64;
                sym_w2[base + 0] = zf; sym_w2[base + 1] = zf; sym_w2[base + 2] = zf;
                continue;
            }
            int64_t vals[6];
            if constexpr (sizeof(InT) == 8) {
                const longlong2* in2 = reinterpret_cast<const longlong2*>(topk_ids);
                longlong2 const a0 = in2[base + 0];
                longlong2 const a1 = in2[base + 1];
                longlong2 const a2 = in2[base + 2];
                vals[0] = a0.x; vals[1] = a0.y;
                vals[2] = a1.x; vals[3] = a1.y;
                vals[4] = a2.x; vals[5] = a2.y;
            } else {
                const int2* in2 = reinterpret_cast<const int2*>(topk_ids);
                int2 const a0 = in2[base + 0];
                int2 const a1 = in2[base + 1];
                int2 const a2 = in2[base + 2];
                vals[0] = a0.x; vals[1] = a0.y;
                vals[2] = a1.x; vals[3] = a1.y;
                vals[4] = a2.x; vals[5] = a2.y;
            }
            float wv[6];
            if constexpr (sizeof(WtT) == 4) {
                const float2* w2 = reinterpret_cast<const float2*>(src_w);
                float2 const f0 = w2[base + 0];
                float2 const f1 = w2[base + 1];
                float2 const f2 = w2[base + 2];
                wv[0] = f0.x; wv[1] = f0.y;
                wv[2] = f1.x; wv[3] = f1.y;
                wv[4] = f2.x; wv[5] = f2.y;
            } else {
                int64_t const tbase = (int64_t)tok * 6LL;
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    wv[j] = load_ew_as_float<WtT>(src_w, tbase + j);
                }
            }
            int32_t res[6];
            int64_t hids[6];
            float hw[6];
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                int64_t r = vals[j];
                int clamped = (r < -1) ? -1 : ((r >= (int64_t)num_experts) ? (num_experts - 1) : (int)r);
                int idx = clamped + 1;
                int32_t m = s_inv[idx];
                res[j] = m;
                bool const is_hot = (m >= 0 && m < num_hot);
                hids[j] = is_hot ? (int64_t)m : -1LL;
                hw[j] = is_hot ? wv[j] : 0.0f;
                if (do_counts) {
                    unsigned int const bit = 1U << (idx & 31);
                    if ((s_seen[idx >> 5] & bit) == 0U) {
                        atomicOr(&s_seen[idx >> 5], bit);
                    }
                }
                if (do_cold && m >= num_hot) {
                    int c = m - num_hot;
                    if (c < num_cold) {
                        unsigned long long const cbit = 1ULL << (c & 63);
                        if ((smask[c >> 6] & cbit) == 0ULL) {
                            atomicOr(&smask[c >> 6], cbit);
                        }
                    }
                }
            }
            out2[base + 0] = make_int2(res[0], res[1]);
            out2[base + 1] = make_int2(res[2], res[3]);
            out2[base + 2] = make_int2(res[4], res[5]);
            sym_i2[base + 0] = make_longlong2(hids[0], hids[1]);
            sym_i2[base + 1] = make_longlong2(hids[2], hids[3]);
            sym_i2[base + 2] = make_longlong2(hids[4], hids[5]);
            sym_w2[base + 0] = make_float2(hw[0], hw[1]);
            sym_w2[base + 1] = make_float2(hw[2], hw[3]);
            sym_w2[base + 2] = make_float2(hw[4], hw[5]);
        }
    }

    if (!handled_v4) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += stride) {
            if (pad_mask != nullptr) {
                int const tok = (top_k == 6) ? (i / 6) : (i / top_k);
                if (pad_mask[tok] != 0u) {
                    mapped_ids[i] = -1;
                    dst_sym_ids[i] = -1LL;
                    dst_sym_w[i] = 0.0f;
                    continue;
                }
            }
            int64_t raw = (int64_t)topk_ids[i];
            int clamped = (raw < -1) ? -1 : ((raw >= num_experts) ? (num_experts - 1) : (int)raw);
            int idx = clamped + 1;
            int32_t m = s_inv[idx];
            mapped_ids[i] = m;
            bool const is_hot = (m >= 0 && m < num_hot);
            dst_sym_ids[i] = is_hot ? (int64_t)m : -1LL;
            dst_sym_w[i] = is_hot ? load_ew_as_float<WtT>(src_w, (int64_t)i) : 0.0f;
            if (do_counts) {
                unsigned int const bit = 1U << (idx & 31);
                if ((s_seen[idx >> 5] & bit) == 0U) {
                    atomicOr(&s_seen[idx >> 5], bit);
                }
            }
            if (do_cold && m >= num_hot) {
                int c = m - num_hot;
                if (c < num_cold) {
                    unsigned long long const cbit = 1ULL << (c & 63);
                    if ((smask[c >> 6] & cbit) == 0ULL) {
                        atomicOr(&smask[c >> 6], cbit);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (do_counts && threadIdx.x < 13 && s_seen[threadIdx.x] != 0U) {
        atomicOr(&g_remap_scratch.seen[threadIdx.x], s_seen[threadIdx.x]);
    }
    if (do_cold && threadIdx.x < 4 && smask[threadIdx.x] != 0ULL) {
        atomicOr(&g_remap_scratch.mask[threadIdx.x], smask[threadIdx.x]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence();
        unsigned int arrived = atomicAdd(&g_remap_scratch.arrive, 1U) + 1U;
        s_is_last = (arrived == (unsigned int)gridDim.x) ? 1 : 0;
    }
    __syncthreads();

    if (!s_is_last) return;

    if (threadIdx.x < 13) {
        s_seen[threadIdx.x] = do_counts ? atomicExch(&g_remap_scratch.seen[threadIdx.x], 0U) : 0U;
    }
    if (threadIdx.x < 4) {
        smask[threadIdx.x] = do_cold ? atomicExch(&g_remap_scratch.mask[threadIdx.x], 0ULL) : 0ULL;
    }
    if (threadIdx.x == 0) {
        atomicExch(&g_remap_scratch.arrive, 0U);
    }
    __syncthreads();

    if (do_counts) {
        if (prev_seen_bits != nullptr) {
            if (threadIdx.x < 13) {
                unsigned int const cur = s_seen[threadIdx.x];
                unsigned int const prev = prev_seen_bits[threadIdx.x];
                prev_seen_bits[threadIdx.x] = cur;
                s_seen[threadIdx.x] = cur | prev;
            }
            __syncthreads();
        }
        for (int e = threadIdx.x; e < table_len; e += blockDim.x) {
            if ((s_seen[e >> 5] >> (e & 31)) & 1U) {
                live_counts[e] += 1;
            }
        }
    }
    if (do_cold && threadIdx.x == 0) {
        pinned_buf[0] = (uint64_t)smask[0];
        pinned_buf[1] = (uint64_t)smask[1];
        pinned_buf[2] = (uint64_t)smask[2];
        pinned_buf[3] = (uint64_t)smask[3];
        __threadfence_system();
        uint64_t next_seq = (*gpu_seq) + 1ULL;
        *gpu_seq = next_seq;
        *((volatile uint64_t*)&pinned_buf[4]) = next_seq;
    }
}

extern "C" {

int launch_fused_remap_pack_megamoe_v4af_i32(
    const int32_t* topk_ids,
    const int32_t* inv_perm_pad,
    int32_t* mapped_ids,
    const void* src_w,
    int64_t* dst_sym_ids,
    float* dst_sym_w,
    int w_is_fp32,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* live_counts,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    unsigned int* prev_seen_bits,
    const uint8_t* pad_mask,
    int top_k,
    void* main_stream_ptr
) {
    if (num_experts <= 0 || num_experts > MAX_EXPERTS) return (int)cudaErrorInvalidValue;
    if (pinned_buf != nullptr && gpu_seq == nullptr) return (int)cudaErrorInvalidValue;
    if (top_k <= 0) top_k = 6;
    cudaStream_t stream = (cudaStream_t)main_stream_ptr;
    int blocks;
    if (top_k == 6 && (num_elems % 6 == 0)) {
        int const num_toks = num_elems / 6;
        blocks = (num_toks + 255) / 256;
        if (blocks > 48) blocks = 48;
        if (blocks < 1) blocks = 1;
    } else {
        blocks = (num_elems + 4095) / 4096;
        if (blocks > 32) blocks = 32;
        if (blocks < 1) blocks = 1;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned int)blocks, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (w_is_fp32) {
        return (int)cudaLaunchKernelEx(
            &cfg, fused_remap_pack_megamoe_v4af_kernel<int32_t, float>,
            topk_ids, inv_perm_pad, mapped_ids, reinterpret_cast<const float*>(src_w),
            dst_sym_ids, dst_sym_w, num_elems, num_experts, num_hot, num_cold,
            live_counts, pinned_buf, gpu_seq, prev_seen_bits, pad_mask, top_k
        );
    } else {
        return (int)cudaLaunchKernelEx(
            &cfg, fused_remap_pack_megamoe_v4af_kernel<int32_t, __nv_bfloat16>,
            topk_ids, inv_perm_pad, mapped_ids, reinterpret_cast<const __nv_bfloat16*>(src_w),
            dst_sym_ids, dst_sym_w, num_elems, num_experts, num_hot, num_cold,
            live_counts, pinned_buf, gpu_seq, prev_seen_bits, pad_mask, top_k
        );
    }
}

int launch_fused_remap_pack_megamoe_v4af_i64(
    const int64_t* topk_ids,
    const int32_t* inv_perm_pad,
    int32_t* mapped_ids,
    const void* src_w,
    int64_t* dst_sym_ids,
    float* dst_sym_w,
    int w_is_fp32,
    int num_elems,
    int num_experts,
    int num_hot,
    int num_cold,
    int32_t* live_counts,
    uint64_t* pinned_buf,
    uint64_t* gpu_seq,
    unsigned int* prev_seen_bits,
    const uint8_t* pad_mask,
    int top_k,
    void* main_stream_ptr
) {
    if (num_experts <= 0 || num_experts > MAX_EXPERTS) return (int)cudaErrorInvalidValue;
    if (pinned_buf != nullptr && gpu_seq == nullptr) return (int)cudaErrorInvalidValue;
    if (top_k <= 0) top_k = 6;
    cudaStream_t stream = (cudaStream_t)main_stream_ptr;
    int blocks;
    if (top_k == 6 && (num_elems % 6 == 0)) {
        int const num_toks = num_elems / 6;
        blocks = (num_toks + 255) / 256;
        if (blocks > 48) blocks = 48;
        if (blocks < 1) blocks = 1;
    } else {
        blocks = (num_elems + 4095) / 4096;
        if (blocks > 32) blocks = 32;
        if (blocks < 1) blocks = 1;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned int)blocks, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (w_is_fp32) {
        return (int)cudaLaunchKernelEx(
            &cfg, fused_remap_pack_megamoe_v4af_kernel<int64_t, float>,
            topk_ids, inv_perm_pad, mapped_ids, reinterpret_cast<const float*>(src_w),
            dst_sym_ids, dst_sym_w, num_elems, num_experts, num_hot, num_cold,
            live_counts, pinned_buf, gpu_seq, prev_seen_bits, pad_mask, top_k
        );
    } else {
        return (int)cudaLaunchKernelEx(
            &cfg, fused_remap_pack_megamoe_v4af_kernel<int64_t, __nv_bfloat16>,
            topk_ids, inv_perm_pad, mapped_ids, reinterpret_cast<const __nv_bfloat16*>(src_w),
            dst_sym_ids, dst_sym_w, num_elems, num_experts, num_hot, num_cold,
            live_counts, pinned_buf, gpu_seq, prev_seen_bits, pad_mask, top_k
        );
    }
}

}  // extern "C"
