//! CPU scripted timing and actual Metal measurement wiring without importing a device module.

test {
    _ = @import("src/core/lanes/cost_rule.zig");
    _ = @import("src/core/lanes/cost_cache.zig");
}
