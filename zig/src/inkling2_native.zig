//! Module root for the Inkling 2 Mini native backend and its zig/src family dependencies.
pub const open = @import("native/inkling2.zig").open;
pub const refusal = @import("native/inkling2.zig").refusal;

pub const metal_launchers = @import("families/inkling2/metal/metal.zig");
pub const metal_dspark = @import("families/inkling2/metal/dspark_kernels.zig");
