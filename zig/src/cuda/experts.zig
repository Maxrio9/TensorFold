//! Grouped EXL3 and BF16 experts on the shared expert plan.
const Stream = @import("stream.zig").Stream;
const Plan = @import("grouped.zig").Plan;
pub const Bf16Experts = @import("experts_bf16.zig").Bf16Experts;

pub const Format = enum { exl3, bf16 };

pub const Layer = struct {
    format: Format,
    exl3: ?@import("exl3_experts.zig").Layer = null,
    up: u64,
    down: u64,
    width: usize,
    dims: usize,
    experts: usize,
    limit: f32 = 0,
    after: bool = false,
    relu2: bool = false,
    swiglu: bool = false,
};

/// A call's epilogue: up with the layer's activation, down to fp32 or to bf16 sums.
pub const Epi = enum { up, down_f32, down_bf16 };

/// The rows in: bf16 `x` rows `stride` apart; `up` reads token rows (`slots` pairs a row), down reads pair rows.
pub const Rows = struct { x: u64, stride: usize, slots: usize = 0 };

/// The kernels of every format a family loaded; a layer whose format is not loaded is refused.
pub const Grouped = struct {
    exl3: ?*@import("exl3_grouped.zig").Grouped = null,
    bf16: ?*const Bf16Experts = null,

    /// Decode rows: `items` bounds the plan, `pairs` its picks; `tile` 16 or 64 (EXL3 only); `skip` an expert or -1.
    pub fn decode(g: Grouped, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, pairs: usize, tile: usize, skip: i32) !void {
        if (l.after and l.format != .exl3) return error.OptionNotBuilt; // the clamp-after order is built for EXL3 only
        switch (l.format) {
            .exl3 => return (g.exl3 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, pairs, tile, skip),
            .bf16 => return (g.bf16 orelse return error.FormatNotLoaded).run(s, false, epi, in, l, p, out, items, skip),
        }
    }

    /// Prompt rows: `items` bounds the plan, `pairs` its picks; `tile` 16 or 64 (EXL3 only); `skip` an expert or -1.
    pub fn prompt(g: Grouped, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, pairs: usize, tile: usize, skip: i32) !void {
        if (l.after and l.format != .exl3) return error.OptionNotBuilt; // the clamp-after order is built for EXL3 only
        switch (l.format) {
            .exl3 => return (g.exl3 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, pairs, tile, skip),
            .bf16 => return (g.bf16 orelse return error.FormatNotLoaded).run(s, true, epi, in, l, p, out, items, skip),
        }
    }
};

test {
    _ = @import("experts_host_test.zig");
}
