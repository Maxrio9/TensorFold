//! What the native CUDA server refuses before any device work: flags no CUDA family serves, and --drafter per family.
const std = @import("std");
const api = @import("engine_api");
/// Flags refused whatever the family; null when `o` may open.
pub fn backend(o: api.Open) ?[]const u8 {
    if (o.mtp_confidence) |c| if (!(c >= 0 and c <= 1)) return "--mtp-confidence must be from 0 to 1";
    if (o.mtp_drafts != null or o.mtp_confidence != null)
        return "--mtp-drafts: this CUDA family's drafts are not tunable; serve it without --mtp-drafts or --mtp-confidence";
    if (o.policy.len > 0) return "--policy is not supported by this CUDA build";
    if (@import("disk_spill.zig").refusal(o, "")) |why| return why;
    if (o.rope_yarn != null)
        return "--rope-yarn: this CUDA family has no YaRN rope; serve it without --rope-yarn";
    if (o.learn != null and !o.learn_conversations) return "--learn learns shared prompt prefixes on Macs only; CUDA keeps conversation states on disk with --learn-conversations: serve with it, or without --learn, --learn-dir or --learn-gib";
    if (o.speed_up != null) return "--speed-up links two Macs: serve without --speed-up on CUDA";
    if (o.prompt_cache_over_cap) return "--prompt-cache-over-cap lifts a Mac's 70% cap: on CUDA the prompt cache takes at most the memory the weights and streams leave, so serve without it";
    return null;
}

pub const no_ranks = "this CUDA family has no tensor-parallel ranks: serve without --tp and --rank";

/// A given --rank below the world, as main's CLI refused it, and a world in the family's `worlds` when it lists them.
pub fn place(comptime F: type, a: std.mem.Allocator, o: api.Open) !?[]const u8 {
    if (o.given.rank and o.rank >= o.tp) return try std.fmt.allocPrint(a, "argument --rank: {d} is not below --tp {d}", .{ o.rank, o.tp });
    if (comptime @hasDecl(F, "worlds")) if (std.mem.indexOfScalar(u32, &F.worlds.ids, o.tp) == null) return F.worlds.refusal;
    return null;
}

/// Refuse options unsupported by the family before accessing a device.
pub fn family(comptime F: type, o: api.Open) ?[]const u8 {
    if (comptime @hasDecl(F, "kvHostRefusal")) if (F.kvHostRefusal(o)) |why| return why;
    if (o.vision != null and !(@hasDecl(F, "Options") and @hasField(F.Options, "vision")))
        return "--vision: this CUDA family reads no images; serve it without --vision";
    const ranked = @hasDecl(F, "Options") and @hasField(F.Options, "rank");
    if ((o.tp != 1 or (o.given.rank and o.rank != 0)) and !ranked) return no_ranks;
    if (o.spill == .evicted) return "--spill-gib: Inkling 2 Mini keeps no evicted states on disk";
    if (o.drafter != null and !(@hasDecl(F, "takes_drafter") and F.takes_drafter)) {
        if (@hasDecl(F, "drafter_refusal")) return F.drafter_refusal; // a family without an MTP head says so itself
        return "--drafter loads a separate drafter, and this CUDA family drafts with its own MTP head: serve without --drafter";
    }
    if (o.learn_conversations) return "--learn-conversations: Inkling 2 Mini keeps no conversation states on disk";
    if (o.kv8 and !(@hasDecl(F, "Options") and @hasField(F.Options, "kv8"))) return "--kv-cache fp8: this CUDA family keeps bf16 caches; serve without it";
    if (o.prompt_int8 and !(@hasDecl(F, "Options") and @hasField(F.Options, "prompt_int8"))) return "--prompt-precision int8: this CUDA family's prompt matmuls take bf16 inputs; serve without it";
    if (o.loops != null and !(@hasDecl(F, "Options") and @hasField(F.Options, "loops"))) return "--loops sets a looped model's recurrent passes: this CUDA family has none; serve without it";
    if (o.prompt_cache_gib != null and @import("cuda_kv_pool.zig").keepsNoPrompts(F)) return no_prompts;
    return null;
}

pub const no_prompts = "--prompt-cache-gib: this CUDA family keeps no prompt states; serve without it";
/// Validate CUDA settings and residency support before checkpoint or driver work at direct entry points.
pub fn startup(a: std.mem.Allocator, o: api.Open, problem: *[]const u8) !bool {
    const settings = @import("sys").environment;
    if (try settings.refusal(a, settings.Process{}, .{ .cuda = true, .slide = o.slide, .device = o.device, .segments = o.segments })) |why| {
        problem.* = why;
        return true;
    }
    if (o.fsrRefusal("cuda")) |why| {
        problem.* = why;
        return true;
    }
    return false;
}
