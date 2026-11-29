//! TensorFold's CUDA runtime: the driver, cuBLASLt and NCCL through dlopen, our kernels and Triton's, no Python.

pub const sm120_test_override = @import("sm120_test_override.zig");
pub const abi = @import("abi.zig");
pub const Driver = @import("driver.zig").Driver;
pub const priority_copies = @import("priority_copies.zig");
pub const copy_source = @import("copy_source.zig");
pub const completion = @import("completion.zig");
pub const paging_test_device = if (@import("builtin").is_test) @import("paging_test_device.zig") else struct {};
pub const Error = @import("driver.zig").Error;
pub const Context = @import("context.zig").Context;
pub const DeviceBuffer = @import("memory.zig").DeviceBuffer;
pub const HostBuffer = @import("memory.zig").HostBuffer;
pub const memory = @import("memory.zig");
pub const download_stage = @import("download_stage.zig");
pub const memory_receipt = @import("memory_receipt.zig");
pub const setAllocationLimit = @import("memory.zig").setAllocationLimit;
pub const usage = @import("memory.zig").usage;
pub const Usage = @import("memory.zig").Usage;
pub const carveout = @import("carveout.zig");
pub const Carveout = carveout.Carveout;
pub const Stream = @import("stream.zig").Stream;
pub const Event = @import("stream.zig").Event;
pub const Module = @import("module.zig").Module;
pub const Function = @import("module.zig").Function;
pub const launch = @import("launch.zig");
pub const Args = launch.Args;
pub const Config = launch.Config;
pub const Dim3 = launch.Dim3;
pub const graph = @import("graph.zig");
pub const cublaslt = @import("cublaslt.zig");
pub const nccl = @import("nccl.zig");
pub const roce_pair_rule = @import("roce_pair_rule.zig");
pub const triton = @import("triton.zig");
pub const aot = @import("aot.zig");
pub const kernels = @import("kernels.zig");
pub const qmmf_shared = @import("qmmf_shared.zig");
pub const qmmf = @import("qmmf.zig");
pub const fp8 = @import("fp8.zig");
pub const mxfp8 = @import("mxfp8.zig");
pub const segments = @import("segments.zig");
pub const grouped = @import("grouped.zig");
pub const vit = @import("vit.zig");
pub const act_rows = @import("act_rows.zig");
pub const sample = @import("sample.zig");
pub const relay_plan = @import("relay_plan.zig");
pub const tp_group = @import("tp_group.zig");
pub const tp_watch = @import("tp_watch.zig");
pub const rendezvous = @import("rendezvous.zig");
pub const startup_log = @import("startup_log.zig");
pub const startup_watch = @import("startup_watch.zig");
pub const p2p_report = @import("p2p_report.zig");
pub const modelopt = @import("modelopt.zig");
pub const dense_rows = @import("dense_rows.zig");
pub const exl3 = @import("exl3.zig");
pub const exl3_experts = @import("exl3_experts.zig");
pub const exl3_upload = @import("exl3_upload.zig");
pub const exl3_candidate = @import("exl3_candidate.zig");
pub const exl3_grouped = @import("exl3_grouped.zig");

pub const arena = @import("arena.zig");
pub const pack = @import("pack.zig");
pub const graph_cache = @import("graph_cache.zig");

test {
    _ = priority_copies;
    _ = nccl;
    _ = @import("p2p_nvml.zig");
    _ = @import("p2p_probe.zig");
    _ = @import("p2p_nccl_log_test.zig");
    _ = startup_log;
    _ = startup_watch;
    _ = @import("p2p_report_test.zig");
    _ = exl3_grouped;
    _ = @import("memory.zig");
    _ = @import("download_stage_test.zig");
    _ = memory_receipt;
    _ = @import("grouped.zig");
    _ = @import("vit.zig");
    _ = @import("act_rows.zig");
    _ = @import("exl3_candidate.zig");
    _ = @import("sample.zig");
    _ = @import("roce_nap.zig");
    _ = @import("roce_layout.zig");
    _ = @import("roce_pairs.zig");
    _ = @import("roce_pair_rule.zig");
    _ = @import("relay_plan.zig");
    _ = launch;
    _ = abi;
    _ = aot;
    _ = segments;
    _ = @import("qmmf.zig");
    _ = @import("qmmf_shared.zig");
    _ = @import("fp8.zig");
    _ = @import("mxfp8.zig");
    _ = carveout;
    _ = exl3;
    _ = exl3_experts;
    _ = exl3_upload;
    _ = @import("modelopt.zig");
    _ = @import("tp_watch.zig");
    _ = @import("rendezvous.zig");
    _ = @import("shared_test.zig");
    _ = @import("dense_rows.zig");
}

test {
    _ = tp_group;
    _ = arena;
    _ = pack;
    _ = graph_cache;
    _ = @import("graph_registry.zig");
    _ = @import("graph_cache_regression_test.zig");
    _ = @import("graph_cache_ranks_test.zig");
    _ = @import("graph_cache_shapes_test.zig");
}

test {
    _ = @import("context_health.zig");
}

test {
    _ = @import("graph_instantiate_failure_test.zig");
}
