//! kernel-contract's words (`only`): the kernels so named, and the suites that run after the gates on a full run.
const std = @import("std");
const g = @import("core").contract.gates;

/// Keeps the kernels whose name holds one of `only`'s words; empty keeps every one.
pub fn keep(kernels: *std.ArrayList(g.Kernel), only: []const []const u8) void {
    if (only.len == 0) return;
    var kept: usize = 0;
    for (kernels.items) |k| for (only) |w| if (std.mem.indexOf(u8, k.spec.name, w) != null) {
        kernels.items[kept] = k;
        kept += 1;
        break;
    };
    kernels.shrinkRetainingCapacity(kept);
}
