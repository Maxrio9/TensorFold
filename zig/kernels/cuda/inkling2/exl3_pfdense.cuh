// Mini's dense prefill uses the shared EXL3 pipeline directly over the loader's strided weights.
#pragma once

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
#include "exl3_block/pfdense.cuh"

namespace ink2pfd {
using Config = dsv41_pfd::Cfg<64, 2, 2, 2, 3>;

#define TF_INK2_PFDENSE(K2)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128, 2) tf_ink2_exl3_pfdense_##K2(dsv41_pfd::Args args) {        \
        static_assert(dsv41_pfd::Lay<K2, false, Config>::MINB == 2);                                             \
        extern __shared__ __align__(128) unsigned char smem[];                                                 \
        dsv41_pfd::pfd_body<K2, false, Config>(args, smem);                                                      \
    }

TF_INK2_PFDENSE(8)
TF_INK2_PFDENSE(10)
TF_INK2_PFDENSE(12)
#undef TF_INK2_PFDENSE
}
#endif
