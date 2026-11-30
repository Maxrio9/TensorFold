//! Frequency-ranked Mini draft vocabulary.
// knapcio/Inkling-2-Mini-1x-DGX-Spark @ 426bc92, hotvocab/inkling2-mini-hot-r2.json, Zbigniew Majewski, MIT.
const std = @import("std");

const ranked = @embedFile("hotvocab.bin");
pub const vocab = 200058;
pub const eos = 200006;

pub fn count() usize {
    const n = @import("sys").environment.read(usize, "TF_INKLING2_DFLASH2_HOT", 0) catch return 0;
    return switch (n) {
        32768, 49152, 65536 => n,
        else => 0,
    };
}

/// Hot IDs precede all remaining IDs in ascending token order.
pub fn mapping(a: std.mem.Allocator, n: usize, size: usize) ![]u32 {
    if (size != vocab or n > ranked.len / 4) return error.BadHotVocabulary;
    const out = try a.alloc(u32, size);
    errdefer a.free(out);
    const seen = try a.alloc(bool, size);
    defer a.free(seen);
    @memset(seen, false);
    for (0..n) |i| {
        const id = std.mem.readInt(u32, ranked[i * 4 ..][0..4], .little);
        if (id >= size or seen[id]) return error.BadHotVocabulary;
        seen[id] = true;
        out[i] = id;
    }
    if (n != 0 and out[0] != eos) return error.BadHotVocabulary;
    var next = n;
    for (seen, 0..) |present, id| if (!present) {
        out[next] = @intCast(id);
        next += 1;
    };
    return out;
}

test "ranked rows are valid and form a complete permutation" {
    const map = try mapping(std.testing.allocator, 65536, vocab);
    defer std.testing.allocator.free(map);
    const seen = try std.testing.allocator.alloc(bool, vocab);
    defer std.testing.allocator.free(seen);
    @memset(seen, false);
    for (map) |id| {
        try std.testing.expect(id < vocab and !seen[id]);
        seen[id] = true;
    }
    try std.testing.expectEqual(eos, map[0]);
}
