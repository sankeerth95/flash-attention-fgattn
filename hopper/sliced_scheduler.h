/******************************************************************************
 * Persistent longest-processing-time-first work scheduler for sliced attention
 * (FG-Attn, Sec. 5.4).
 ******************************************************************************/

#pragma once

#include <cub/block/block_scan.cuh>

#include "cutlass/fast_math.h"
#include "cutlass/arch/barrier.h"

#include "flash.h"
#include "named_barrier.hpp"
#include "tile_scheduler.hpp"
#include "cuda_check.h"

namespace flash {

// With sliced attention, each query tile attends to its own number of keys (kv_lengths), so tiles take very
// different amounts of time. The cost of a tile is the number of kBlockN key tiles it walks. Before the
// attention kernel, prepare_sliced_lpt_order sorts the (batch, head, m_block) tiles by decreasing cost into
// tile_order, on the GPU. The attention kernel is persistent: every CTA starts on tile_order[blockIdx.x] and
// then takes the next tile of tile_order from a global work queue (an atomic counter), so the longest
// remaining tile goes to the first CTA that becomes free.
//
// To keep K/V in L2, the order is longest-first within sections of heads whose K/V fit in L2 (as in
// DynamicPersistentTileScheduler), and section by section. A global longest-first order would have all
// CTAs reading the K/V of every head at once. Since the queue is dynamic, CTAs move on to the next section
// without waiting, and the run still ends on the shortest tiles of the last section.
//
// Same work-fetch protocol as DynamicPersistentTileScheduler: one producer thread does the atomicAdd while
// the CTA works on the current tile, and hands the result to the other warps through smem.
template<int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp,
         bool WarpSpecialized=true>
class SlicedLPTTileScheduler {

    static_assert(WarpSpecialized || NumProducerThreads == NumMmaThreads);
    static constexpr int NumThreads = WarpSpecialized ? NumMmaThreads + NumProducerThreads : NumMmaThreads;

public:
    using SharedStorage = int;

protected:
    SharedStorage* const tile_count_smem;

public:

    // Device side kernel params
    struct Params {
        int const total_blocks;
        cutlass::FastDivmod const m_block_divmod, head_divmod;
        int* const tile_count_semaphore;
        int const* const tile_order;  // tile ids (bidb * num_head + bidh) * num_blocks + m_block, by decreasing cost
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        assert(args.tile_count_semaphore != nullptr && args.sliced_tile_order != nullptr);
        return {args.num_blocks * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
                args.tile_count_semaphore, args.sliced_tile_order};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx;  // position in tile_order

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int block, bidh;
            int const bidb = params.head_divmod.divmod(bidh, params.m_block_divmod.divmod(block, params.tile_order[tile_idx]));
            return {block, bidh, bidb, 0 /*split_idx*/};
        }

    };

    CUTLASS_DEVICE
    SlicedLPTTileScheduler(SharedStorage* const smem_scheduler) : tile_count_smem(smem_scheduler) {};

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x)};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {
        if (WarpSpecialized || cutlass::canonical_warp_idx_sync() > 0) {
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
        }
    }

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
        if (threadIdx.x % NumProducerThreads == 0) {
            current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);
        }
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        if constexpr (IsProducerWarp) {
            // thread 0 already has the right tile_idx, just need to broadcast to the rest of warp 0
            int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0 /*lane*/);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            if (threadIdx.x % NumProducerThreads == 0) {
                *tile_count_smem = current_work.tile_idx;
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            return {new_tile_idx};
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            int tile_idx = *tile_count_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            return {tile_idx};
        }
    }

};

////////////////////////////////////////////////////////////////////////////////////////////////////

// One CTA per section of heads_per_section (batch, head) pairs sorts the section's tiles by decreasing cost
// with a counting sort: histogram of costs, exclusive scan from the largest cost down, then scatter. Costs are
// small integers (number of kBlockN key tiles, clamped to num_buckets - 1). The tiles of a section are a
// contiguous range of tile ids and stay in that range of tile_order. Tiles of equal cost may come out in any order.
template <int kBlockN, int kNumThreads=1024>
__global__ void __launch_bounds__(kNumThreads)
prepare_sliced_lpt_order_kernel(int const* __restrict__ kv_lengths, int64_t const kv_lengths_batch_stride,
                                int64_t const kv_lengths_head_stride, int const num_q_blocks_kv_lengths,
                                int const num_blocks, int const num_head, int const num_batch, int const qhead_per_khead,
                                int const heads_per_section, int const num_buckets,
                                int* __restrict__ tile_order, int* __restrict__ tile_count_semaphore) {
    extern __shared__ int bucket_start[];  // [num_buckets]: histogram, then the next free slot of each bucket
    using BlockScan = cub::BlockScan<int, kNumThreads>;
    __shared__ typename BlockScan::TempStorage scan_storage;

    int const tile_begin = blockIdx.x * heads_per_section * num_blocks;
    int const tile_end = min(tile_begin + heads_per_section * num_blocks, num_blocks * num_head * num_batch);
    if (blockIdx.x == 0 && threadIdx.x == 0) { *tile_count_semaphore = 0; }  // work queue of the attention kernel that follows
    auto tile_cost = [&](int const tile) {
        int const block = tile % num_blocks;
        int const bidhb = tile / num_blocks;
        int const bidh = bidhb % num_head, bidb = bidhb / num_head;
        if (block >= num_q_blocks_kv_lengths) { return 0; }
        int const kv_len = kv_lengths[bidb * kv_lengths_batch_stride + (bidh / qhead_per_khead) * kv_lengths_head_stride + block];
        return min((max(kv_len, 0) + kBlockN - 1) / kBlockN, num_buckets - 1);
    };

    for (int i = threadIdx.x; i < num_buckets; i += kNumThreads) { bucket_start[i] = 0; }
    __syncthreads();
    for (int t = tile_begin + threadIdx.x; t < tile_end; t += kNumThreads) { atomicAdd(&bucket_start[tile_cost(t)], 1); }
    __syncthreads();

    // Exclusive scan in decreasing cost: bucket c starts after all tiles of cost > c. Thread i owns the
    // contiguous run of reversed buckets r = i * per_thread .. (i + 1) * per_thread - 1, with c = num_buckets - 1 - r.
    int const per_thread = (num_buckets + kNumThreads - 1) / kNumThreads;
    int const r0 = threadIdx.x * per_thread;
    int local_sum = 0;
    for (int r = r0; r < min(r0 + per_thread, num_buckets); ++r) { local_sum += bucket_start[num_buckets - 1 - r]; }
    int offset;
    BlockScan(scan_storage).ExclusiveSum(local_sum, offset);
    offset += tile_begin;
    __syncthreads();  // every thread has read its counts before any are overwritten
    for (int r = r0; r < min(r0 + per_thread, num_buckets); ++r) {
        int const c = num_buckets - 1 - r;
        int const count = bucket_start[c];
        bucket_start[c] = offset;
        offset += count;
    }
    __syncthreads();

    for (int t = tile_begin + threadIdx.x; t < tile_end; t += kNumThreads) {
        tile_order[atomicAdd(&bucket_start[tile_cost(t)], 1)] = t;
    }
}

template <int kBlockN>
void run_prepare_sliced_lpt_order(Flash_fwd_params const& params, int const num_blocks, int const num_head,
                                  int const qhead_per_khead, cudaStream_t stream) {
    static constexpr int kNumThreads = 1024;
    // One bucket per possible number of key tiles; beyond 48 KB of smem, the longest tiles share the last bucket.
    int const num_buckets = std::min((params.seqlen_k + kBlockN - 1) / kBlockN + 1, int(48 * 1024 / sizeof(int)));
    // Sections of (batch, head) pairs whose K/V fit in L2, as in DynamicPersistentTileScheduler (rounded down to
    // a power of 2; without PackGQA the query heads sharing a kv head share its K/V).
    long long const size_one_kv_head = (long long)(params.seqlen_k) * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2);
    long long const size_l2 = 32 * 1024 * 1024;
    int heads_per_section = 1;
    while (2 * heads_per_section * size_one_kv_head <= size_l2) { heads_per_section *= 2; }
    heads_per_section *= qhead_per_khead;
    int const num_sections = (num_head * params.b + heads_per_section - 1) / heads_per_section;
    prepare_sliced_lpt_order_kernel<kBlockN, kNumThreads><<<num_sections, kNumThreads, num_buckets * sizeof(int), stream>>>(
        params.kv_lengths, params.kv_lengths_batch_stride, params.kv_lengths_head_stride, params.num_q_blocks,
        num_blocks, num_head, params.b, qhead_per_khead, heads_per_section, num_buckets,
        params.sliced_tile_order, params.tile_count_semaphore);
    CHECK_CUDA_KERNEL_LAUNCH();
}

} // namespace flash
