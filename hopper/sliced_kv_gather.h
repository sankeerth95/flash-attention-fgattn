/******************************************************************************
 * Gather-load of sparse key/value rows for sliced attention (FG-Attn, Sec. 5.1).
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"  // For cutlass::FastDivmod

#include "utils.h"

namespace flash {

using namespace cute;

// Sliced attention: for query tile m_block of (batch b, kv-head h), the keys/values it attends to are
// the slices kv_indices[b, h, m_block, 0 .. num_slices), each slice being `slice_size` consecutive
// rows of the ordinary (seqlen_k, d) K/V of that batch and head. Concatenated, these slices form a
// packed key sequence of kv_len = kv_lengths[b, h, m_block] tokens that the mainloop walks in tiles
// of kBlockN rows. Packed position p maps to key row
//     kv_indices[p / slice_size] * slice_size + p % slice_size.
//
// Each tile is gathered into smem by the producer warpgroup with the gather-load primitive:
//   1. every warp loads the indices of the rows it is responsible for, one row per lane
//      (coalesced, straight into registers);
//   2. for each row it copies, the warp broadcasts that row's key index from the owning lane to the
//      threads copying the row with __shfl_sync;
//   3. those threads compute the row address and issue cp.async for their 16-byte chunks.
// The copies are pipelined with the consumer warpgroups like any other K/V tile.
template <int kBlockN, int kHeadDim, int kHeadDimV, int NumThreads, typename Element, bool KV_Same_Iter=false>
struct SlicedKVGather {
    // If KV_Same_Iter=false, the producer does load_indices(0), load_K(0), load_indices(1), load_K(1),
    // load_V(0), load_indices(2), load_K(2), load_V(1), ... so V uses the indices of the previous tile.

    static constexpr bool SameHeadDim = (kHeadDim == kHeadDimV);
    static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);

    // Same cp.async tiling as the other non-TMA K/V loads: 16-byte loads, kGmemThreadsPerRow threads
    // cover 128 bytes of a row, and a warp covers kRowsPerWarpStep rows per step.
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
    static constexpr int kBytePerRow = kHeadDimGCD * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "Threads copying a row must be in the same warp");
    static_assert(NumThreads % cutlass::NumThreadsPerWarp == 0);
    using GmemCopyAtomCpAsync = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, Element>;
    using GmemLayoutAtomKVCpAsync = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                           Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyKVCpAsync = decltype(
        make_tiled_copy(GmemCopyAtomCpAsync{},
                        GmemLayoutAtomKVCpAsync{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load

    // Row ownership. Thread t copies rows m * kRowsPerStep + t / kGmemThreadsPerRow for m = 0 .. kSteps - 1,
    // so warp w copies, at step m, the kRowsPerWarpStep rows m * kRowsPerStep + w * kRowsPerWarpStep + j.
    // Lane l of warp w holds the key index of the warp's q-th row for q = l, l + 32, ...,
    // where row(q) = (q / kRowsPerWarpStep) * kRowsPerStep + w * kRowsPerWarpStep + q % kRowsPerWarpStep.
    static constexpr int kRowsPerStep = NumThreads / kGmemThreadsPerRow;
    static constexpr int kRowsPerWarpStep = cutlass::NumThreadsPerWarp / kGmemThreadsPerRow;
    static_assert(kBlockN % kRowsPerStep == 0, "kBlockN must be a multiple of the rows covered per copy step");
    static constexpr int kSteps = kBlockN / kRowsPerStep;
    static constexpr int kRowsPerWarp = kSteps * kRowsPerWarpStep;
    static constexpr int kIdxPerLane = cute::ceil_div(kRowsPerWarp, cutlass::NumThreadsPerWarp);
    // The rows of one step never straddle two index registers, so the register is known at compile time.
    static_assert(cutlass::NumThreadsPerWarp % kRowsPerWarpStep == 0);

    using ShapeKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapeKVIndices = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (batch, h_k, num_q_blocks, max_num_slices)
    using StrideKVIndices = cute::Stride<int64_t, int64_t, int64_t, _1>;

    using TensorKVIndices = decltype(make_tensor(make_gmem_ptr(static_cast<int const*>(nullptr)), ShapeKVIndices{}, StrideKVIndices{})(int(0), int(0), int(0), _));
    using GmemThrCopyKVCpAsync = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)));
    using TensortKcK = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{})));
    using TensortKpK = decltype(make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{}));
    using TensortVcV = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{})));
    using TensortVpV = decltype(make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{}));
    static_assert(CUTE_STATIC_V(size<1>(TensortKcK{})) == kSteps);
    using TensorIdx = decltype(make_tensor<int>(Shape<Int<kIdxPerLane>>{}));

    GmemTiledCopyKVCpAsync gmem_tiled_copy_kv;
    cutlass::FastDivmod const &slice_size_divmod;
    int const thread_idx;
    int const lane;
    int const warp_row_offset;  // w * kRowsPerWarpStep
    int const kv_len;
    GmemThrCopyKVCpAsync const gmem_thr_copy_kv;
    TensorKVIndices mKVIndices;
    // Address of key row 0 at this thread's first column, for K and V of (bidb, bidh). The address of row r is
    // base + r * row_stride_bytes: a single 32x32->64 multiply-add per row, with the thread's other column chunks
    // at compile-time offsets from it.
    char const* thr_K_base;
    char const* thr_V_base;
    uint32_t row_stride_K_bytes, row_stride_V_bytes;
    TensortKpK tKpK;
    TensortVpV tVpV;
    // Key row of an owned row = slice * slice_size + slice_offset. The loaded slice index is kept as is and only
    // combined when broadcast, so the index load is not waited on until the smem stage has been acquired.
    TensorIdx tKrSlice, tKrSliceOffset;  // tile being loaded into K
    TensorIdx tVrSlice, tVrSliceOffset;  // tile being loaded into V

    CUTLASS_DEVICE
    SlicedKVGather(int const* const ptr_kv_indices,
                   ShapeKVIndices const &shape_kv_indices, StrideKVIndices const &stride_kv_indices,
                   Element* const ptr_K, ShapeKV const &shape_K, StrideKV const &stride_K,
                   Element* const ptr_V, int const headdim_v, StrideKV const &stride_V,
                   cutlass::FastDivmod const &slice_size_divmod,
                   int const bidb, int const bidh, int const m_block, int const thread_idx, int const kv_len)
        : slice_size_divmod(slice_size_divmod)
        , thread_idx(thread_idx)
        , lane(thread_idx % cutlass::NumThreadsPerWarp)
        , warp_row_offset((thread_idx / cutlass::NumThreadsPerWarp) * kRowsPerWarpStep)
        , kv_len(kv_len)
        , gmem_thr_copy_kv(gmem_tiled_copy_kv.get_thread_slice(thread_idx))
    {
        mKVIndices = make_tensor(make_gmem_ptr(ptr_kv_indices), shape_kv_indices, stride_kv_indices)(bidb, bidh, m_block, _);
        Tensor mK = make_tensor(make_gmem_ptr(ptr_K), shape_K, stride_K)(_, _, bidh, bidb);
        auto shape_V = make_shape(get<0>(shape_K), headdim_v, get<2>(shape_K), get<3>(shape_K));
        Tensor mV = make_tensor(make_gmem_ptr(ptr_V), shape_V, stride_V)(_, _, bidh, bidb);
        tKpK = make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{});
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        #pragma unroll
        for (int k = 0; k < size<1>(tKpK); ++k) { tKpK(_0{}, k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(shape_K); }
        Tensor tVpV_ = make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{});
        Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
        #pragma unroll
        for (int k = 0; k < size<1>(tVpV_); ++k) { tVpV_(_0{}, k) = get<1>(tVcV(_0{}, _0{}, k)) < get<1>(shape_V); }
        tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);
        // The host checks that the row strides in bytes fit in an int.
        thr_K_base = reinterpret_cast<char const*>(&mK(0, get<1>(tKcK(_0{}, _0{}, _0{}))));
        thr_V_base = reinterpret_cast<char const*>(&mV(0, get<1>(tVcV(_0{}, _0{}, _0{}))));
        row_stride_K_bytes = uint32_t(get<0>(stride_K) * sizeof(Element));
        row_stride_V_bytes = uint32_t(get<0>(stride_V) * sizeof(Element));
    };

    // Rows are never negative, so an unsigned 32x32->64 multiply-add (one IMAD.WIDE.U32) gives the row address.
    CUTLASS_DEVICE
    static Element const* row_address(char const* thr_base, int const row_idx, uint32_t const row_stride_bytes) {
        return reinterpret_cast<Element const*>(thr_base + uint64_t(uint32_t(row_idx)) * row_stride_bytes);
    }

    // Step 1: each lane translates the packed positions of the rows it owns into key rows.
    // The index loads of a warp are to consecutive slices, so they are coalesced.
    template <bool Seqlenk_mask=false, bool First_iter=false>
    CUTLASS_DEVICE
    void load_indices(const int n_block) {
        #pragma unroll
        for (int i = 0; i < kIdxPerLane; ++i) {
            int const q = i * cutlass::NumThreadsPerWarp + lane;
            int const row = (q / kRowsPerWarpStep) * kRowsPerStep + warp_row_offset + q % kRowsPerWarpStep;
            int const pos = n_block * kBlockN + row;
            int slice_offset;
            int const slice = slice_size_divmod.divmod(slice_offset, pos);
            // The bound on q is known at compile time except for the last register.
            bool const valid = ((i + 1) * cutlass::NumThreadsPerWarp <= kRowsPerWarp || q < kRowsPerWarp)
                && (!Seqlenk_mask || pos < kv_len);
            // Rows past kv_len point at key row 0; they are either not loaded (K) or zero-filled (V).
            tKrSlice[i] = valid ? mKVIndices[slice] : 0;
            tKrSliceOffset[i] = valid ? slice_offset : 0;
        }
        if constexpr (First_iter && !KV_Same_Iter) { copy_K_indices_to_V(); }
    };

    CUTLASS_DEVICE
    void copy_K_indices_to_V() {
        #pragma unroll
        for (int i = 0; i < kIdxPerLane; ++i) { tVrSlice[i] = tKrSlice[i]; tVrSliceOffset[i] = tKrSliceOffset[i]; }
    }

    // Steps 2 and 3: broadcast the key row of step m from its owning lane, then cp.async the row chunks.
    CUTLASS_DEVICE
    int broadcast_row_idx(TensorIdx const &tSlice, TensorIdx const &tSliceOffset, int const m) const {
        int const q = m * kRowsPerWarpStep;  // first warp-local row of step m, compile-time after unrolling
        int const i = q / cutlass::NumThreadsPerWarp;
        return __shfl_sync(0xffffffff, tSlice[i] * slice_size_divmod.divisor + tSliceOffset[i],
                           q % cutlass::NumThreadsPerWarp + lane / kGmemThreadsPerRow);
    }

    template <bool Seqlenk_mask=false, typename TensorK>
    CUTLASS_DEVICE
    void load_K(const int n_block, TensorK &&sK) {
        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor tKsK = gmem_thr_copy_kv.partition_D(sK);
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);
        // Compare against thread 0's (compile-time) row indices by shifting the limit by this thread's first row.
        int const seqlenk_row_limit = kv_len - n_block * kBlockN - get<0>(tKcK(_0{}, _0{}, _0{}));
        #pragma unroll
        for (int m = 0; m < size<1>(tKsK); ++m) {
            bool const should_load = !Seqlenk_mask || get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
            int const row_idx = broadcast_row_idx(tKrSlice, tKrSliceOffset, m);
            Element const* k_ptr = row_address(thr_K_base, row_idx, row_stride_K_bytes);
            if (should_load) {
                #pragma unroll
                for (int k = 0; k < size<2>(tKsK); ++k) {
                    // This thread's k-th chunk is thread 0's k-th column (compile-time) past its first one.
                    Tensor gK_chunk = make_tensor(make_gmem_ptr(k_ptr + get<1>(t0KcK(_0{}, _0{}, k))), Shape<Int<kGmemElemsPerLoad>>{});
                    cute::copy(gmem_tiled_copy_kv.with(tKpK(_0{}, k)), gK_chunk, tKsK(_, m, k));
                }
            }  // Don't need to clear out the rest of the smem since we'll mask out the scores anyway
        }
    };

    template <bool Seqlenk_mask=false, typename TensorV>
    CUTLASS_DEVICE
    void load_V(const int n_block, TensorV &&sV) {
        if constexpr (KV_Same_Iter) { copy_K_indices_to_V(); }
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor tVsV = gmem_thr_copy_kv.partition_D(sV);
        Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
        Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);
        int const seqlenk_row_limit = kv_len - n_block * kBlockN - get<0>(tVcV(_0{}, _0{}, _0{}));
        #pragma unroll
        for (int m = 0; m < size<1>(tVsV); ++m) {
            // Rows past kv_len must be zero (P is 0 there, but 0 * garbage can be NaN), so we always issue
            // the cp.async and let its zero-fill clear them.
            bool const should_load = !Seqlenk_mask || get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
            int const row_idx = broadcast_row_idx(tVrSlice, tVrSliceOffset, m);
            Element const* v_ptr = row_address(thr_V_base, row_idx, row_stride_V_bytes);
            #pragma unroll
            for (int k = 0; k < size<2>(tVsV); ++k) {
                Tensor gV_chunk = make_tensor(make_gmem_ptr(v_ptr + get<1>(t0VcV(_0{}, _0{}, k))), Shape<Int<kGmemElemsPerLoad>>{});
                cute::copy(gmem_tiled_copy_kv.with(tVpV(_0{}, k) && should_load), gV_chunk, tVsV(_, m, k));
            }
        }
        if constexpr (!KV_Same_Iter) { copy_K_indices_to_V(); }
    };

};

} // namespace flash
