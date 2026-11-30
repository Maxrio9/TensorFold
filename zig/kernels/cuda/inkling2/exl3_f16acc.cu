// FP16 MMA folding idea: ExLlamaV3 b66aafc, hgemm_f16acc.cu, turboderp, MIT.
#include "exl3_grouped.cuh"

extern "C" __global__ void tf_ink2_exl3_f16acc_32(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_body<tf_exl3::CB_MUL1, 4, 4, tf_exl3::PLAIN, 2, 2>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}
extern "C" __global__ void tf_ink2_exl3_f16acc_64(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_body<tf_exl3::CB_MUL1, 4, 4, tf_exl3::PLAIN, 2, 4>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_ink2_exl3_f16acc_stats32(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_body<tf_exl3::CB_MUL1, 4, 4, tf_exl3::PLAIN, 2, 2, true>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_ink2_exl3_f16acc_stats64(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_body<tf_exl3::CB_MUL1, 4, 4, tf_exl3::PLAIN, 2, 4, true>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}
