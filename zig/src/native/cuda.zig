//! CUDA family registration, device setup, memory admission and the native lane host.
const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");
const api = @import("engine_api");
const lanes = @import("lanes");
const family_memory = @import("cuda_family_memory.zig");
const pool = family_memory.pool;
const family_options = @import("cuda_options.zig");
const Allocator = std.mem.Allocator;
pub const budget = @import("cuda_memory.zig");
pub const mini_capacity = @import("cuda_mini_capacity.zig");
const lane_backend = @import("cuda_bound.zig");
const snaps = @import("cuda_snaps.zig");
pub const requestStepFor = snaps.requestStepFor;
const prompt_pages = @import("cuda_prompt_pages.zig");
const vision_offer = @import("cuda_vision_offer.zig");
const drafted = @import("cuda_drafted.zig");
const kv_pages = @import("cuda_kv_pool.zig");
const Mini = @import("inkling2").native;
const cuda_families = @import("cuda_families.zig");
/// CUDA families provide metadata, open their lane backend and explain their refusals.
pub const registry = cuda_families.registry;
pub const records = true; // --record opens here (engines.zig refuses it for a backend without this)
pub const unsupported = @import("no_backend.zig").message;
pub const backends: []const []const u8 = &.{"cuda"};
pub const serves: []const []const u8 = &.{"--checkpoint-slots"};
pub const families = cuda_families.families;
/// `tensorfold device`: the SMs this build's kernels are for, and every GPU the driver lists (cuda_device.zig).
pub const kernel_sms = cuda_device.kernel_sms;
pub const listGpus = cuda_device.list;
const gib: f64 = 1 << 30;
const cuda_device = @import("cuda_device.zig");
pub const chip = cuda_device.chip;
pub const deviceName = cuda_device.deviceName;
/// `capabilities --json`'s "p2p": NVML's GPUs and pairs on a host with two or more; null otherwise.
pub const p2p = cuda.p2p_report.compact;
pub const kernelSupport = cuda_device.kernelSupport;
const getenv = cuda_device.getenv;
const setting = cuda_device.setting;
const windows = @import("cuda_window.zig");
const contextWindow = windows.contextWindow;
/// A lone driver returns false at completion or true when yield hands it to the lane core.
const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;
/// The context a lane thread needs current: the lane host steps rounds on its own thread, CUDA binds per thread.
threadlocal var bound: ?*const cuda.Context = null;
pub const Gpu = struct { driver: cuda.Driver, ctx: cuda.Context };
pub const Host = struct { // One loaded model behind the lane host: everything the engine thread reads lives here.
    gpa: Allocator,
    gpu: ?*Gpu, // null in host tests: no context to bind
    family: *anyopaque,
    release: *const fn (*anyopaque) void,
    inner: lanes.backend.Backend,
    vtable: lanes.backend.Backend.VTable,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []u8 = &.{},
    lone: ?LoneRun = null, // the family's driver for a lone drafted stream, called with `family`
    store: ?*api.prompt_cache.Store = null,
    kv: kv_pages.Watch = .{}, // what the load ledger hears of the KV pool (cuda_kv_pool.zig)
    kv_count: ?*@import("core").kv_pool.Pool = null, // the paged pool the lane host's ledger admits (#1943)
    kv_plan: ?@import("cuda_ledger.zig").Plan = null, // the KV ledger's budget and cost, read by the lane host
    prompts: ?*prompt_pages.Adapter = null, // TF_KV_SHARE: the family's prompts as its pool's pages (no `store` then)
    learn: ?api.Learner = null, // the family's Sliding Weights learner (--slide), called with the context current
    slide: ?*anyopaque = null, // that learner's adapter, freed by slide_free before the family
    slide_free: ?*const fn (Allocator, *anyopaque) void = null,
    dir: []u8 = &.{}, // the model folder the learner writes its lessons into
    health: ?api.HealthSource = null,
    startup_phase: @import("cuda_startup_phase.zig").Hook = null,
    recording: ?*record.Recording = null, // --record: the recorder in front of the family's backend
    served: drafted.Served = .{ .backend = undefined, .facts = .{}, .stream_bytes = 0 }, // the family's backend, wrapped with --drafter's draft model when given
    const readiness = @import("cuda_startup_phase.zig").readiness;
    fn halt(ctx: *anyopaque, reason: []const u8) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.halt(reason);
    }
    pub fn close(p: *anyopaque) void {
        @import("cuda_host_close.zig").close(@as(*Host, @ptrCast(@alignCast(p))));
    }
    pub fn bind(p: *anyopaque) *Host {
        const h: *Host = @ptrCast(@alignCast(p));
        if (h.gpu) |g| if (bound != &g.ctx) {
            g.ctx.makeCurrent() catch |e| std.log.err("cuCtxSetCurrent on the lane thread: {s}", .{@errorName(e)});
            bound = &g.ctx;
        };
        return h;
    }
    fn initThread(ctx: *anyopaque) !void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        if (h.gpu) |g| {
            try g.ctx.makeCurrent();
            bound = &g.ctx;
        }
    }
    /// The round loop and the lane host over the family's backend, its thread started.
    pub fn serve(h: *Host, io: std.Io, facts: lanes.Model, rows: u32, info: api.Info, explain: ?api.Explain, warm_quiet: u64) !void {
        return @import("cuda_startup_phase.zig").serve(h, io, facts, rows, info, explain, warm_quiet, .{
            .bound = &bound,
            .backend = backend,
            .initThread = initThread,
            .loneRun = loneRun,
            .learner = learner,
        });
    }
    /// The family's learner, each call made with the context current on the lane thread.
    fn learner(h: *Host) api.Learner {
        return .{
            .ctx = h,
            .read_only_audit = h.learn.?.read_only_audit,
            .begin = struct {
                fn f(p: *anyopaque, request: *const api.LearnRequest, sink: api.LearnSink) anyerror!void {
                    const l = bind(p).learn.?;
                    return l.begin(l.ctx, request, sink);
                }
            }.f,
            .step = struct {
                fn f(p: *anyopaque) api.Learner.Step {
                    const l = bind(p).learn.?;
                    return l.step(l.ctx);
                }
            }.f,
            .abort = struct {
                fn f(p: *anyopaque) void {
                    const l = bind(p).learn.?;
                    l.abort(l.ctx);
                }
            }.f,
        };
    }
    /// The family's lone driver with the context current on the lane thread.
    fn loneRun(p: *anyopaque, s: *lanes.Stream, hooks: api.LoneHooks) anyerror!bool {
        const x = bind(p);
        return x.lone.?(x.family, s, hooks.ctx, hooks.committed, hooks.yield, hooks.resumed);
    }
    /// The family's backend, each call made with the context current on the calling thread.
    fn backend(h: *Host) lanes.backend.Backend {
        h.vtable = lane_backend.vtable(Host, h.inner.vtable.*);
        return .{ .ptr = h, .round_observer = h.inner.round_observer, .vtable = &h.vtable, .first_before_draft = h.inner.first_before_draft, .penalties = h.inner.penalties, .chunk_invariant = h.inner.chunk_invariant, .warm_images = h.inner.warm_images, .draft_grammar = h.inner.draft_grammar };
    }
};
const refusals = @import("cuda_refusal.zig");
const record = @import("cuda_record.zig");
/// The engine for `o.dir`, or null with `problem` set when `refusal` names a flag or no CUDA family reads it.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const report = platform.optional_libraries.atBoundary();
    defer report.deinit();
    if (!std.mem.eql(u8, o.model_type, Mini.model_type)) {
        problem.* = try unsupported(a, o.model_type);
        return null;
    }
    if (try refusals.startup(a, o, problem)) return null;
    if (@import("save_admission.zig").refused(io, o.dir, problem)) return null;
    if (refusals.backend(o)) |why| {
        problem.* = why;
        return null;
    }
    return openWith(Mini, a, gpa, io, o, problem);
}
fn openWith(comptime F: type, a: Allocator, gpa: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Opened {
    if (try refusals.place(F, a, asked)) |why| {
        problem.* = why;
        return null;
    }
    var o = family_memory.familyOpen(F, asked);
    if (refusals.family(F, o)) |why| {
        problem.* = why;
        return null;
    }
    const native = (try mini_capacity.modelContext(a, io, o.dir, problem)) orelse return null;
    var window = contextWindow(o.context, native, F.default_context) catch |e| {
        problem.* = switch (e) {
            error.Negative => try std.fmt.allocPrint(a, "--context {d}: a token count, or 0 for the model's window", .{o.context.?}),
            error.NoNative => "--context 0 asks for the model's window, and its config.json names none: give a token count",
            error.PastNative => try windows.pastModel(a, o.context.?, native),
        };
        return null;
    };
    if (o.slide) {
        problem.* = "--slide: inkling2_loop checkpoints do not learn on CUDA yet";
        return null;
    }
    const device = try setting(a, o.device, "TF_CUDA_DEVICE", 0, problem) orelse return null;
    const segments = try setting(a, o.segments, "TF_CUDA_SEGMENTS", 1, problem) orelse return null;
    if (segments < 1 or segments > F.max_segments) {
        const named = if (o.segments != null) "--segments " else "TF_CUDA_SEGMENTS=";
        problem.* = try std.fmt.allocPrint(a, "{s}{d}: whole prompt chunks a call, 1 to {d}", .{ named, segments, F.max_segments });
        return null;
    }
    const g = try gpa.create(Gpu);
    var opened = false;
    defer if (!opened) gpa.destroy(g);
    g.driver = cuda.Driver.open() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "no CUDA driver ({s})", .{@errorName(e)});
        return null;
    };
    defer if (!opened) g.driver.close();
    const count = try g.driver.deviceCount();
    if (device >= count) {
        const named = if (o.device != null) "--device " else "TF_CUDA_DEVICE=";
        problem.* = try std.fmt.allocPrint(a, "{s}{d}: this machine has {d} CUDA device{s} (0 to {d})", .{ named, device, count, if (count == 1) "" else "s", @max(count, 1) - 1 });
        return null;
    }
    g.ctx = try cuda.Context.init(&g.driver, @intCast(device));
    defer if (!opened) g.ctx.deinit();
    bound = &g.ctx;
    const capability = try g.ctx.capability();
    var name_buf: [256]u8 = undefined;
    const name = g.ctx.name(&name_buf) catch "GPU";
    const kernels: ?[]const u8 = switch (try cuda.aot.pick(a, io, getenv("TENSORFOLD_CUDA_KERNELS"), capability)) {
        .native => null,
        .captured => |dir| dir,
        .missing => |dir| {
            problem.* = try std.fmt.allocPrint(a, "TENSORFOLD_CUDA_KERNELS={s} holds no aot.json: give a captured set's folder, or native for our own kernels", .{dir});
            return null;
        },
    };
    const before = try pool(a, io, &g.ctx, problem) orelse return null;
    const weights = try family_memory.weights(F, a, io, o, problem) orelse return null; // TP counts this rank's share
    const held0 = cuda.usage(false).device;
    const Probe = struct {
        a: Allocator,
        io: std.Io,
        ctx: *const cuda.Context,
        held: u64,
        weights: u64,
        problem: *[]const u8,
        fn read(p: *anyopaque) ?u64 {
            const self: *@This() = @ptrCast(@alignCast(p));
            const now = (family_memory.poolCached(self.a, self.io, self.ctx, self.weights, self.problem) catch return null) orelse return null;
            family_memory.noteParked(now, "the room this rank reports");
            return now.room(cuda.usage(false).device - self.held);
        }
    };
    var probe: Probe = .{ .a = a, .io = io, .ctx = &g.ctx, .held = held0, .weights = weights, .problem = problem };
    var opts: F.Options = .{ .context = @intCast(window), .drafts = o.drafts, .segments = segments, .slide = o.slide };
    if (!family_options.set(F, o, &opts, problem)) return null;
    var mini_plan: mini_capacity.Startup = .{ .a = a, .io = io, .request = o, .before = before, .capability = capability, .problem = problem };
    if (!try mini_plan.admit(&opts)) return null;
    if (@hasField(F.Options, "room")) opts.room = .{ .ctx = &probe, .read = Probe.read };
    const offloaded = (opts.host_embed orelse false) and !before.unified;
    if (if (offloaded) null else try family_memory.weightRefusal(a, weights, before, held0)) |why| {
        problem.* = why;
        return null;
    }
    const loaded = F.open(gpa, io, &g.ctx, o.dir, kernels, opts) catch |e| {
        cuda.tp_watch.fail(@errorName(e)); // a family over hosts: its other ranks stop with this error
        if (@import("sys").optional_libraries.explain(e) orelse (if (@hasDecl(F, "explains_open")) F.explain(null, e) else null) orelse cuda.tp_watch.explain(e)) |text| {
            problem.* = text;
            return null;
        }
        switch (@as(anyerror, e)) { // every family's open: GLM's error set has no ModeloptNeedsSm90
            error.ModeloptNeedsSm80 => {
                problem.* = try std.fmt.allocPrint(
                    a,
                    "{s} is sm_{d}: FP8 and NVFP4 weights decode to bf16 for mma.sync: a ModelOpt checkpoint needs compute capability 8.0 or newer (the 4-bit checkpoints run on it)",
                    .{ name, capability },
                );
                return null;
            },
            else => {
                problem.* = try std.fmt.allocPrint(
                    a,
                    "the native CUDA engine cannot load {s} with {s} glue kernels ({s})",
                    .{ o.dir, kernels orelse "its own", @errorName(e) },
                );
                return null;
            },
        }
    };
    defer if (!opened) loaded.deinit(loaded.ctx);
    window = @intCast(loaded.context);
    if (comptime @hasField(@TypeOf(loaded), "auto_stream_limit")) {
        if (!o.lanes_fixed) o.lanes = @min(o.lanes, loaded.auto_stream_limit);
    }
    if (o.learn_conversations and kv_pages.ownCache(loaded)) {
        problem.* = "--learn-conversations writes the host prompt cache's states, and TF_QWEN_KV_SHARE keeps prompts as pool pages instead: serve with one of the two";
        return null;
    }
    const share = try prompt_pages.wanted(F, loaded);
    if (o.learn_conversations and share) {
        problem.* = "--learn-conversations writes the host prompt cache's states, and TF_KV_SHARE keeps prompts as pool pages instead: serve with one of the two";
        return null;
    }
    const taps = record.taps(loaded); // --record is refused before the host is made, so a refusal holds nothing
    if (o.record) |dir| if (try record.refusal(a, io, o.model_type, dir, taps)) |why| {
        problem.* = why;
        return null;
    };
    var served = try drafted.wrap(F, a, gpa, io, loaded, o, problem) orelse return null;
    defer if (!opened) served.close(gpa);
    const model = cuda.usage(false).device - held0;
    const after = try family_memory.poolCached(a, io, &g.ctx, weights, problem) orelse return null;
    family_memory.noteParked(after, "the CUDA memory budget");
    const L = @TypeOf(loaded); // a family's Loaded may leave out a learner and a lone driver
    const host_cache = try kv_pages.placeHost(F, a, loaded, o, after.room(model), @intCast(window), served.stream_bytes, problem) orelse return null;
    // The old floor sizes staging only; the final cache follows stream admission.
    const staging_budget = if (host_cache and @hasDecl(F, "snap_save")) budget.hostCacheBytes(a, io, o.prompt_cache_gib orelse 8, std.math.maxInt(u64), 0, false) else 0;
    var room = try @import("cuda_startup_costs.zig").room(a, served.prepare, try kv_pages.startupRoom(F, a, loaded, o, after.room(model), staging_budget, problem) orelse return null, problem) orelse return null;
    var low: []const u8 = ""; // names the rank whose room bounds the streams, when it is not this one
    if (@hasField(@TypeOf(loaded), "peer_room")) if (loaded.peer_room) |pr| if (pr.bytes < room) {
        room = pr.bytes;
        low = try std.fmt.allocPrint(a, " on rank {d}, the smallest room of the ranks", .{pr.rank});
    };
    const free = loaded.free_streams;
    const counted = try @import("cuda_streams.zig").count(F, a, loaded, o, .{ .room = room, .model = model, .reserve = after.reserve, .low = low, .window = window, .stream_bytes = served.stream_bytes, .host_cache = host_cache, .host_budget = staging_budget, .share = share }, problem) orelse return null;
    const streams = counted.streams;
    const held = served.stream_bytes * (streams -| free);
    const cache_room = @import("cuda_streams.zig").cacheRoom(room, served.stream_bytes, free, counted);
    const final_host_budget = if (host_cache and @hasDecl(F, "snap_save")) budget.hostCacheBytes(a, io, o.prompt_cache_gib, cache_room.room, cache_room.streams, after.unified) else 0;
    const layout = counted.layout;
    const paged = counted.paged;
    if (!try kv_pages.attach(F, a, loaded.ctx, paged, counted.planned, problem) or !try drafted.price(F, a, io, &g.ctx, o.dir, loaded.ctx, &served, problem)) return null;
    served.reserve(streams) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the native CUDA engine cannot reserve {d} streams' caches at a {d}-token window ({s}): serve fewer with --parallel, or lower --context", .{ streams, window, @errorName(e) });
        return null;
    };
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{ .gpa = gpa, .gpu = g, .family = loaded.ctx, .release = loaded.deinit, .inner = served.backend, .served = served, .vtable = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined, .lone = if (@hasField(L, "lone")) loaded.lone else null };
    h.readiness(F);
    h.kv_plan = counted.ledger; // a ledger's plan placed the cache already, beside --parallel full-window requests
    const kept = if (host_cache) kv_pages.kept(F, loaded, paged, o, room, held, final_host_budget, true) else if (counted.ledger) |lp| lp.kept else kv_pages.kept(F, loaded, paged, o, room, held, 0, false);
    if (h.kv_plan) |*lp| lp.kept = kept;
    const cache = kept.copied;
    const cache_capacity = kv_pages.capacity(F, loaded, kept, @intCast(window));
    try kv_pages.report(a, layout, paged);
    var shown = try kv_pages.text(F, a, served.stream_bytes, layout, paged, kv_pages.enginePaged(loaded), kv_pages.allOnPages(loaded), @intCast(window), kept, if (@hasField(F.Options, "kv8")) opts.kv8 else o.kv8);
    if (counted.ledger) |lp| shown[0] = try @import("cuda_ledger.zig").text(a, lp, window);
    const cache_text = try kv_pages.cacheText(a, kv_pages.ownCache(loaded) or share, counted.slots, paged, layout, counted.planned, shown[1]);
    h.startup = try std.fmt.allocPrint(gpa, @import("cuda_startup.zig").format, .{
        capability, device,                                                                                                       name, if (after.unified) ", memory shared with the host" else "", toGib(model), "", streams, if (streams == 1) "" else "s", shown[0], toGib(room), toGib(after.reserve), @import("cuda_startup.zig").rows(F, loaded), if (segments > 1) try std.fmt.allocPrint(a, ", {d} staggered segments a call", .{segments}) else "",
        cache_text, if (kernels) |dir| try std.fmt.allocPrint(a, "glue kernels captured at {s}", .{dir}) else "own glue kernels", "",
    });
    mini_capacity.reportStartup(loaded.paging, model, room, after.reserve, served.stream_bytes, window);
    errdefer gpa.free(h.startup);
    if (@hasDecl(F, "snap_save") and cache > 0 and !kv_pages.ownCache(loaded) and !share) {
        const pc = api.prompt_cache;
        const store = try gpa.create(pc.Store);
        errdefer gpa.destroy(store);
        // Rules and budget come from the family's snapshot declarations.
        const copies: pc.Snapshots = .{ .ptr = loaded.target, .vtable = &snaps.Snaps(F, null).vtable };
        var rules = snaps.passRules(F, @import("cuda_startup.zig").rows(F, loaded));
        if (o.tp != 1) rules.warm = .off; // no warm passes across ranks: the cache keeps as without warm turns
        store.* = pc.Store.init(gpa, copies, rules, if (@hasDecl(F, "snap_slots")) cache else try snaps.cacheBudget(F, loaded.target, cache));
        errdefer {
            const disk = store.disk;
            store.deinit();
            if (disk) |rows| rows.deinit();
            h.store = null;
        }
        try kv_pages.store(F, store, loaded, kept); // its snapshot slots, before a disk probe takes one
        h.store = store;
    }
    errdefer if (h.store) |store| kv_pages.closeStore(gpa, store);
    const share_limit = if (!share) 0 else prompt_pages.entryLimit(loaded) orelse if (counted.slots != null) paged.?.snaps else try @import("core").kv_prompts.sharing(); // what its slots hold
    if (comptime @hasDecl(F, "share_attach")) if (@import("cuda_streams.zig").opensStore(F, share, cache, share_limit)) {
        h.prompts = try prompt_pages.Adapter.openLimited(F, gpa, loaded.target, @intCast(layout.?.page_tokens), share_limit, prompt_pages.pageLimit(loaded));
    };
    errdefer if (h.prompts) |x| x.close();
    if (o.record) |dir| {
        const r = try record.open(gpa, io, dir, taps, served.backend);
        h.recording = r;
        h.inner = r.recorded.backend();
        h.lone = null; // every token through the lane rounds, where the recorder sees it
        std.log.info("recording each stream's rows under {s}/{s}", .{ dir, r.recorder.name });
    }
    errdefer if (h.recording) |r| r.free(gpa);
    const admit: ?api.Admit = if (comptime !@hasDecl(F, "fits")) null else if (paged != null) .{ .ctx = loaded.ctx, .fits = F.fits } else null;
    h.kv = kv_pages.watchOf(F, loaded, paged);
    h.kv_count = if (admit != null) kv_pages.ledgerPool(F, loaded) else null;
    const bench = if (@hasDecl(F, "benchmark")) F.benchmark(loaded.ctx) else api.Benchmark{ .ranks = 1 };
    const readouts: ?lanes.readout.Info = if (@hasField(@TypeOf(loaded), "readouts")) loaded.readouts else null;
    try h.serve(io, served.facts, loaded.rows, familyInfo(F, .{
        .benchmark_ranks = bench.ranks,
        .benchmark_group = bench.group,
        .lanes = streams,
        .draft_sources = .{ .drafter = served.source },
        .context_window = @intCast(window),
        .prefill_step = snaps.requestStep(F),
        .prefill_min_chunk = snaps.requestMinimum(F),
        .startup = h.startup,
        .policy = if (@hasField(@TypeOf(loaded), "policy")) loaded.policy else "",
        .prompt_cache = h.store != null or h.prompts != null,
        .decode_share = o.decode_share,
        .default_decode_share = 0.25, // #3397: shares long fills only (past Share.default_arm_rows); short prompts keep main's cells
        .prompt_cache_capacity = cache_capacity,
        .warm_turns = if (h.store) |s| s.rules.warm != .off else false, // a family's warm_quiet on one rank
        .logprobs = served.backend.vtable.first_row != null,
        .prompt_logprobs = served.backend.vtable.prompt_rows,
        .penalties = served.backend.penalties,
        .structures = served.backend.vtable.first_masked != null,
        .vision = if (@hasField(@TypeOf(loaded), "vision")) vision_offer.offer(loaded.vision, o.vision) else null,
        .admit = admit,
        .ledger = @import("cuda_ledger.zig").info(if (h.kv_plan) |*p| p else null),
        .readouts = readouts,
        .text_generation = readouts == null, // a readout engine answers its readouts only (Clef's /v1/systemone)
    }), .{ .ctx = loaded.ctx, .text = F.explain }, snaps.warmQuiet(F));
    opened = true;
    kv_pages.warnCapacity(cache_capacity, o.keep == 0 or o.prompt_cache_gib == 0 or share, if (paged) |p| p.taken else 0, std.log); // TF_KV_SHARE: no copied rows
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h, .halt = Host.halt };
}
const toGib = family_memory.toGib;

const familyInfo = @import("cuda_family_info.zig").familyInfo;

test {
    _ = @import("cuda_family_info.zig");
    _ = windows;
    _ = budget; // cuda_memory.zig's own tests, which no other test binary reaches
    _ = refusals;
    _ = lane_backend;
    _ = snaps;
    _ = prompt_pages;
    _ = cuda_device; // the device and variable tests
    _ = windows;
}

test "CUDA host preserves prefill_step, first-before-draft and chunk-invariance capability" {
    var target: lanes.fake.Fake = .{ .gpa = std.testing.allocator, .prefill_chunks = 3 };
    defer target.deinit();
    var h: Host = undefined;
    h.inner = target.stepped();
    try std.testing.expect(h.backend().vtable.prefill_step != null);
    try std.testing.expect(!h.backend().first_before_draft);
    h.inner.first_before_draft = true;
    try std.testing.expect(h.backend().first_before_draft);
    try std.testing.expect(!h.backend().penalties);
    h.inner.penalties = true;
    try std.testing.expect(h.backend().penalties);
    try std.testing.expect(h.backend().chunk_invariant); // the fake declares it; the wrapper must carry it
    h.inner.chunk_invariant = false;
    try std.testing.expect(!h.backend().chunk_invariant);
}

test "a cancel during a long prompt stops it, and the next request's reply is unchanged (#291)" {
    try @import("cuda_prompt_cancel_test.zig").check(Host, Host.serve);
}

test "family readiness reaches production lane admission without binding CUDA" {
    try @import("cuda_health_test.zig").check(Host, Host.readiness, Host.serve);
}

test {
    _ = @import("cuda_health_test.zig");
    _ = @import("cuda_vision_offer.zig");
    _ = @import("cuda_ledger.zig");
    _ = kv_pages;
    _ = drafted;
    _ = mini_capacity;
}
