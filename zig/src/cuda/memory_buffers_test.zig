//! Device and pinned host buffer ownership and admission.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const memory = @import("memory.zig");
const DeviceBuffer = memory.DeviceBuffer;
const HostBuffer = memory.HostBuffer;
const setHook = memory.setHook;
const usage = memory.usage;
const setAllocationLimit = memory.setAllocationLimit;

test "freeing a borrowed span leaves the driver and the counts alone" {
    const before = usage(false);
    var b: DeviceBuffer = .{ .d = undefined, .ptr = 0x1000, .len = 4096, .borrowed = true };
    b.free();
    try std.testing.expectEqual(before.device, usage(false).device);
}

test "a buffer the hook owns is freed by the hook, never by the driver" {
    const Owner = struct {
        var frees: u32 = 0;
        fn alloc(_: *anyopaque, _: usize) ?abi.DevicePtr {
            return 0x2000;
        }
        fn free(_: *anyopaque, p: abi.DevicePtr) bool {
            frees += 1;
            return p == 0x2000;
        }
    };
    var ctx: u8 = 0;
    setHook(.{ .ctx = &ctx, .alloc = Owner.alloc, .free = Owner.free });
    defer setHook(null);
    var b = try DeviceBuffer.alloc(undefined, 4096);
    b.free();
    var c: DeviceBuffer = .{ .d = undefined, .ptr = 0x3000, .len = 64, .borrowed = true };
    c.free();
    try std.testing.expectEqual(@as(u32, 1), Owner.frees);
}

test "the driver allocation count follows cuMemAlloc and cuMemFree, not a hook's or a borrowed span's" {
    const Fake = struct {
        var next: abi.DevicePtr = 0x10_0000;
        fn alloc(p: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
            p.* = next;
            next += len;
            return abi.success;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            return abi.success;
        }
        fn hookAlloc(_: *anyopaque, len: usize) ?abi.DevicePtr {
            return if (len == 4096) 0x9000 else null; // the hook serves one size, the rest go to the driver
        }
        fn hookFree(_: *anyopaque, p: abi.DevicePtr) bool {
            return p == 0x9000;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    const before = usage(false).allocs;
    var a = try DeviceBuffer.alloc(&d, 1000);
    var b = try DeviceBuffer.alloc(&d, 2000);
    try std.testing.expectEqual(before + 2, usage(false).allocs);
    var ctx: u8 = 0;
    setHook(.{ .ctx = &ctx, .alloc = Fake.hookAlloc, .free = Fake.hookFree });
    var h = try DeviceBuffer.alloc(&d, 4096);
    var c = try DeviceBuffer.alloc(&d, 64);
    try std.testing.expectEqual(@as(abi.DevicePtr, 0x9000), h.ptr);
    try std.testing.expectEqual(before + 3, usage(false).allocs);
    h.free();
    c.free();
    setHook(null);
    var s: DeviceBuffer = .{ .d = &d, .ptr = a.ptr + 256, .len = 256, .borrowed = true };
    s.free();
    try std.testing.expectEqual(before + 2, usage(false).allocs);
    a.free();
    b.free();
    try std.testing.expectEqual(before, usage(false).allocs);
}

test "host-only mappings remain visible in pinned usage outside the device cap" {
    const Fake = struct {
        var storage: [32]u8 align(16) = undefined;
        fn alloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) abi.Result {
            out.* = &storage;
            return abi.success;
        }
        fn free(_: ?*anyopaque) callconv(.c) abi.Result {
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemHostAlloc = Fake.alloc;
    d.api.cuMemFreeHost = Fake.free;
    const before = usage(true);
    const cap = before.device + before.host;
    const previous = try setAllocationLimit(cap);
    defer _ = setAllocationLimit(previous) catch unreachable;
    try std.testing.expectError(error.OutOfDeviceMemory, HostBuffer.allocMapped(&d, 32));
    var mapped = try HostBuffer.allocMappedHostOnly(&d, 32);
    {
        defer mapped.free();
        try std.testing.expectEqual(before.host + 32, usage(false).host);
        try std.testing.expectEqual(cap, (try setAllocationLimit(cap)).?);
    }
    try std.testing.expectEqual(before.host, usage(false).host);
}
