// Sparse Selective Copy-Engine DMA for GB300 Hot-HBM / Cold-LPDDR5X MoE.
//
// 1. `launch_cold_mask_kernel` (1 CTA, ~1.5 us, CUDA-Graph capturable) scans
//    mapped_ids [M * topk] for cold expert IDs (>= num_hot), builds a 256-bit
//    active bitmask in shared memory, writes it to coherent pinned Grace RAM
//    with __threadfence_system(), and publishes an incrementing sequence counter.
// 2. While 144-SM Hot-HBM TRT-LLM MoE runs concurrently on main_stream (~700 us),
//    Grace CPU runs `sparse_dma_wait_and_launch` (<15 us): spins on the coherent
//    sequence flag, merges contiguous active cold experts, and submits ONE
//    CUDA 13.2 `cudaMemcpyBatchAsync` on dma_stream to copy ONLY the active
//    cold experts into HBM3e staging slot `slot` at ~370 GB/s!

#include <cuda_runtime.h>
#include <stdint.h>
#include <atomic>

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

extern "C" {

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

// Waits for coherent GPU bitmask publish (which happens BEFORE Hot-HBM MoE),
// copies ONLY active cold experts via a single cudaMemcpyBatchAsync on dma_stream,
// and synchronizes main_stream on dma_done_ev.
// Returns number of active cold experts copied (0..256), or negative cudaError_t on error.
int sparse_dma_wait_and_launch(
    uint64_t* pinned_buf,
    uint64_t* last_seen_seq,
    int num_cold,
    // 4 tensors: w1, w1s, w2, w2s (src in pinned Node-0 arena, dst in HBM slot)
    const uint8_t* src0, uint8_t* dst0, size_t stride0,
    const uint8_t* src1, uint8_t* dst1, size_t stride1,
    const uint8_t* src2, uint8_t* dst2, size_t stride2,
    const uint8_t* src3, uint8_t* dst3, size_t stride3,
    void* main_stream_ptr,
    void* dma_stream_ptr,
    void* slot_free_ev_ptr,
    void* dma_done_ev_ptr
) {
    cudaStream_t main_stream = (cudaStream_t)main_stream_ptr;
    cudaStream_t dma_stream = (cudaStream_t)dma_stream_ptr;
    cudaEvent_t slot_free_ev = (cudaEvent_t)slot_free_ev_ptr;
    cudaEvent_t dma_done_ev = (cudaEvent_t)dma_done_ev_ptr;

    // Spin on coherent Grace-visible flag until GPU bitmask kernel completes.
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

    uint64_t m[4] = {pinned_buf[0], pinned_buf[1], pinned_buf[2], pinned_buf[3]};
    if ((m[0] | m[1] | m[2] | m[3]) == 0ULL) {
        return 0;
    }

    // Coalesce contiguous runs of active cold experts [run_start, run_end) to cut descriptors.
    int runs_s[128];
    int runs_len[128];
    int n_runs = 0;
    int n_active = 0;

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
            e++;
        }
        runs_s[n_runs] = start;
        runs_len[n_runs] = e - start;
        n_active += (e - start);
        n_runs++;
    }

    if (n_active == 0) return 0;

    void* dsts[512];
    const void* srcs[512];
    size_t sizes[512];
    size_t count = 0;

    const uint8_t* t_src[4] = {src0, src1, src2, src3};
    uint8_t* t_dst[4] = {dst0, dst1, dst2, dst3};
    size_t t_str[4] = {stride0, stride1, stride2, stride3};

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
    if (slot_free_ev != nullptr) {
        err = cudaStreamWaitEvent(dma_stream, slot_free_ev, 0);
        if (err != cudaSuccess) return -(int)err;
    }

    cudaMemcpyAttributes attr = {};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attr_idx = 0;
    err = cudaMemcpyBatchAsync(dsts, srcs, sizes, count, &attr, &attr_idx, 1, dma_stream);
    if (err != cudaSuccess) return -(int)err;

    err = cudaEventRecord(dma_done_ev, dma_stream);
    if (err != cudaSuccess) return -(int)err;

    err = cudaStreamWaitEvent(main_stream, dma_done_ev, 0);
    if (err != cudaSuccess) return -(int)err;

    return n_active;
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

}  // extern "C"
