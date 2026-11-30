#pragma once

extern "C" __global__ void __launch_bounds__(128) tf_ink2_conv(const ConvArgs a) {
    ink2Conv(a);
}

struct ConvPart {
    float* state;
    float* hist;
    int row0, rows;
};

struct ConvParts {
    ConvPart part[16];
};

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_decode_conv(ConvArgs a, const __grid_constant__ ConvParts parts) {
    const ConvPart& p = parts.part[blockIdx.y];
    const size_t offset = size_t(p.row0) * a.C;
    a.x = static_cast<const char*>(a.x) + offset * (a.x_bf16 ? 2 : 4);
    a.state = p.state;
    a.hist = p.hist;
    a.rows = p.rows;
    if (a.base) a.base += offset;
    a.resid += offset;
    if (a.out) a.out += offset;
    ink2Conv(a);
}
