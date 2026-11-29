// Planted launch-bound and LDS controls for the HIP attention contract.
#include <hip/hip_runtime.h>

// Gate 5: bounded to 256 threads a workgroup, which the registry says its launcher gives 512.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_bounded(const float* X, float* Y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Y[i] = X[i] * 2.0f;
}

// Gate 5 too: 40 KiB of static LDS, which the registry says its launcher adds 32 KiB of dynamic LDS to.
extern "C" __global__ void tf_ctl_big_lds(const float* X, float* Y) {
    __shared__ float fixed[10240];
    extern __shared__ float more[];
    const int t = threadIdx.x;
    for (int i = t; i < 10240; i += blockDim.x) fixed[i] = X[i];
    for (int i = t; i < 8192; i += blockDim.x) more[i] = X[i] * 3.0f;
    __syncthreads();
    Y[t] = fixed[(t * 37) % 10240] + more[(t * 11) % 8192];
}
