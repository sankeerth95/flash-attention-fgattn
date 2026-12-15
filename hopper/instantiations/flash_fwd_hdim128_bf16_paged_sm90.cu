// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// Splitting the different template instantiations to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#include "flash_fwd_launch_template.h"

#ifndef FLASHATTENTION_DISABLE_HDIM128
// sankeerth added: I set IsSliced to true for testing right here. Ideally I'm supposed to move it to a new file
// here, PackedGQA is true. this means multiple queries corresponding to a single head.
template void run_mha_fwd_<90, cutlass::bfloat16_t, 128, 128, false, true, false, true, false>(Flash_fwd_params &params, cudaStream_t stream);
template void run_mha_fwd_<90, cutlass::bfloat16_t, 128, 128, false, true, false, true, true>(Flash_fwd_params &params, cudaStream_t stream);
#endif
