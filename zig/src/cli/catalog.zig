//! The chat checkpoints the supported-models guide serves, with Hub sizes and the one-stream speeds our docs measured.
const Backend = @import("sys").machine.Backend;

/// One stream's decode tok/s with drafts as shipped (or `plain`), on the chip it ran on, and the doc that records it.
pub const Speed = struct { backend: Backend, chip: []const u8, tok_s: f32, plain: bool = false, src: []const u8 };

/// TensorFold Web's quality suite on this checkpoint (tools/quality_suite.py): items passed of those graded.
pub const Quality = struct { passed: u16, items: u16, receipt: []const u8 };

/// The suite every quality figure here was measured with; a run under another digest is not comparable.
pub const quality_digest = "d21a62442423";

pub const Entry = struct {
    title: []const u8,
    format: []const u8,
    repo: []const u8,
    revision: ?[]const u8 = null,
    drafter: ?[]const u8 = null,
    drafter_revision: ?[]const u8 = null,
    /// Installed with `hf download` into ~/models/DIR as its recipe does, not with `tensorfold pull`.
    hf_dir: ?[]const u8 = null,
    /// Safetensors bytes on the Hub, drafter included.
    download: u64,
    /// What the engine keeps resident, where the model guide documents a figure other than the download.
    resident: ?u64 = null,
    metal: bool = false,
    cuda: bool = false,
    /// Machines its recipe needs; GLM-5.3-Flash is served by a pair.
    machines: u8 = 1,
    /// `drafts`: M1-M4 serve it without its drafter (M5 tensor units); `only`: M1-M4 untested.
    m5: enum { any, drafts, only } = .any,
    speeds: []const Speed = &.{},
    quality: ?Quality = null,
    recipe: []const u8,

    pub fn residentBytes(e: *const Entry) u64 {
        return e.resident orelse e.download;
    }
};

pub const entries = [_]Entry{
    .{ .title = "Inkling 2 Mini", .format = "EXL3 3.3 bpw", .repo = "Maxrio/Inkling-2-Mini-exl3", .revision = "3.3bpw", .hf_dir = "inkling-mini-3.3bpw", .download = 13_703_358_272, .cuda = true, .recipe = "docs/supported-models.md" },
};
