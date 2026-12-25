//! Self-contained Apple Metal compute layer via Objective-C runtime (`dlopen` +
//! `objc_msgSend`) for dense dynamics matrix operations (PCA/TICA covariance,
//! time-lagged covariance, and ManiProt Gram/pairwise distance matrices).
//!
//! Adapted from zfold/src/metal.zig. Requires no Xcode SDK, no `metal` CLI tool,
//! and ZERO build-time framework link flags so 5-OS cibuildwheel and CLI builds
//! stay untouched. Non-Apple-Silicon targets compile cleanly with `enabled = false`.
//!
//! Precision note: Apple Silicon GPUs lack native FP64 compute shaders. All
//! kernels use full double-single (`float2` hi+lo, Knuth TwoSum + FMA TwoProd)
//! inputs, accumulation, and outputs (~48-bit mantissa, ~1e-14 relative error)
//! after f64 mean-centering on CPU. Naive FP32 covariance was observed to flip
//! numerical rank and produce spurious TICA eigenvalues > 1.0 on collinear
//! CA-distance features (e.g. `3tvj_I_R1.xtc` at `epsilon = 1e-6`).

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

const shader_source: [:0]const u8 = if (enabled) @embedFile("shaders.metal") else "";

pub const DeviceMode = enum {
    auto,
    metal,
    cuda,
    cpu,

    pub fn parse(s: []const u8) !DeviceMode {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "metal")) return .metal;
        if (std.mem.eql(u8, s, "cuda")) return .cuda;
        if (std.mem.eql(u8, s, "cpu")) return .cpu;
        return error.InvalidDevice;
    }

    pub fn name(self: DeviceMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .metal => "metal",
            .cuda => "cuda",
            .cpu => "cpu",
        };
    }
};

pub const Error = error{
    MetalUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const Diag = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
    }

    pub fn message(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }
};

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

const MatParams = extern struct {
    m: u32,
    d_rows: u32,
    d_cols: u32,
    symmetric: u32,
};

const Float2 = extern struct {
    hi: f32,
    lo: f32,
};

inline fn f64ToDs(v: f64) Float2 {
    const hi: f32 = @floatCast(v);
    const lo: f32 = @floatCast(v - @as(f64, hi));
    return .{ .hi = hi, .lo = lo };
}

inline fn dsToF64(ds: Float2) f64 {
    return @as(f64, ds.hi) + @as(f64, ds.lo);
}

/// Honest crossover thresholds for `--device auto` on Apple Silicon (calibrated on M5 Ultra).
/// Accounts for cold Metal runtime shader compilation (~60-115 ms per process).
/// Explicit `--device metal` bypasses these thresholds.
pub var auto_cov_min_flops: u64 = 250_000_000; // ~M*D*D >= 2.5e8 (e.g. T=2000, D=350 or T=1000, D=500)
pub var auto_cov_min_dim: usize = 128;
pub var auto_gram_min_flops: u64 = 250_000_000; // ~N*N*D >= 2.5e8 (e.g. N=1000, D=250)
pub var auto_gram_min_n: usize = 128;

pub fn shouldUseCov(n_frames: usize, dim: usize, mode: DeviceMode) bool {
    if (comptime !enabled) return false;
    return switch (mode) {
        .cpu, .cuda => false,
        .metal => n_frames >= 2 and dim >= 1,
        .auto => {
            if (dim < auto_cov_min_dim or n_frames < 4) return false;
            const d64: u64 = @intCast(dim);
            const t64: u64 = @intCast(n_frames);
            const flops = std.math.mul(u64, t64, std.math.mul(u64, d64, d64) catch return true) catch return true;
            return flops >= auto_cov_min_flops;
        },
    };
}

pub fn shouldUseCovDimOnly(dim: usize, mode: DeviceMode) bool {
    if (comptime !enabled) return false;
    return switch (mode) {
        .cpu, .cuda => false,
        .metal => dim >= 1,
        .auto => dim >= auto_cov_min_dim,
    };
}

pub fn shouldUseGram(n_frames: usize, dim: usize, mode: DeviceMode) bool {
    if (comptime !enabled) return false;
    return switch (mode) {
        .cpu, .cuda => false,
        .metal => n_frames >= 2 and dim >= 1,
        .auto => {
            if (n_frames < auto_gram_min_n or dim < 16) return false;
            const n64: u64 = @intCast(n_frames);
            const d64: u64 = @intCast(dim);
            const flops = std.math.mul(u64, std.math.mul(u64, n64, n64) catch return true, d64) catch return true;
            return flops >= auto_gram_min_flops;
        },
    };
}

// ============================================================================
// Objective-C / Metal dynamic runtime (`dlopen` + `objc_msgSend`)
// ============================================================================

const Id = *anyopaque;
const Sel = *anyopaque;

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=loading, 2=ready, 3=failed

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    while (true) {
        switch (runtime_state.load(.acquire)) {
            2 => return &runtime.?,
            3 => return null,
            0 => {
                if (runtime_state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) {
                    runtime = loadNow();
                    runtime_state.store(if (runtime != null) 2 else 3, .release);
                    return if (runtime) |*r| r else null;
                }
            },
            else => std.atomic.spinLoopHint(),
        }
    }
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

inline fn rt() *const Runtime {
    return &runtime.?;
}

inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

fn release(obj: Id) void {
    if (comptime !enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

fn nsText(s: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

fn nsString(text: [*:0]const u8) ?Id {
    if (comptime !enabled) return null;
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

fn errorText(err: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const e = err orelse return "no error object";
    return nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
}

const AutoreleasePool = struct {
    token: ?*anyopaque,

    fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        if (runtime_state.load(.acquire) != 2) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        if (self.token) |tok| rt().pool_pop(tok);
    }
};

const Buffer = struct {
    obj: Id,
    ptr: [*]u8,
    len: usize,

    fn deinit(self: Buffer) void {
        if (comptime enabled) release(self.obj);
    }

    fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }
};

const Pipeline = struct {
    obj: Id,

    fn deinit(self: Pipeline) void {
        if (comptime enabled) release(self.obj);
    }
};

pub const Context = struct {
    dev: ?Id = null,
    queue: ?Id = null,
    library: ?Id = null,
    p_cov_ds: ?Pipeline = null,
    p_gram_ds: ?Pipeline = null,
    max_buffer: usize = 0,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn open(diag: *Diag) Error!Context {
        if (comptime !enabled) {
            diag.set("Metal requires Apple silicon macOS (aarch64-macos)", .{});
            return error.MetalUnavailable;
        }
        if (load() == null) {
            diag.set("cannot load Metal.framework or libobjc", .{});
            return error.MetalUnavailable;
        }
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const dev = rt().create_device() orelse {
            diag.set("MTLCreateSystemDefaultDevice returned nil", .{});
            return error.MetalUnavailable;
        };
        errdefer release(dev);

        // MTLGPUFamilyApple7 = 1007 (M1 and later).
        const family_ok = send(fn (Id, Sel, isize) callconv(.c) bool)(dev, sel("supportsFamily:"), 1007);
        var ctx: Context = .{
            .dev = dev,
            .max_buffer = send(fn (Id, Sel) callconv(.c) usize)(dev, sel("maxBufferLength")),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        ctx.name_len = @min(dev_name.len, ctx.name_buf.len);
        @memcpy(ctx.name_buf[0..ctx.name_len], dev_name[0..ctx.name_len]);

        if (!family_ok) {
            diag.set("GPU '{s}' does not support Apple7 family", .{ctx.deviceName()});
            return error.MetalUnavailable;
        }

        const queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse {
            diag.set("cannot create Metal command queue", .{});
            return error.MetalUnavailable;
        };
        ctx.queue = queue;
        errdefer release(queue);

        const opts_cls = class("MTLCompileOptions") orelse return error.MetalUnavailable;
        const opts_alloc = send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")) orelse return error.MetalUnavailable;
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(opts_alloc, sel("init")) orelse return error.MetalUnavailable;
        defer release(opts);
        // Disable fast-math so error-free TwoSum/TwoProd transforms stay exact.
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);

        const src = nsString(shader_source.ptr) orelse {
            diag.set("cannot construct NSString for shader source", .{});
            return error.ShaderCompileFailed;
        };
        var err: ?Id = null;
        const lib = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(dev, sel("newLibraryWithSource:options:error:"), src, opts, &err) orelse {
            diag.set("Metal shader compile failed: {s}", .{errorText(err)});
            return error.ShaderCompileFailed;
        };
        ctx.library = lib;
        errdefer release(lib);

        ctx.p_cov_ds = try makePipeline(dev, lib, "cov_at_b_ds", diag);
        errdefer if (ctx.p_cov_ds) |p| p.deinit();
        ctx.p_gram_ds = try makePipeline(dev, lib, "gram_x_xt_ds", diag);
        errdefer if (ctx.p_gram_ds) |p| p.deinit();

        return ctx;
    }

    pub fn deinit(self: *Context) void {
        if (comptime !enabled) return;
        if (self.p_gram_ds) |p| p.deinit();
        if (self.p_cov_ds) |p| p.deinit();
        if (self.library) |lib| release(lib);
        if (self.queue) |q| release(q);
        if (self.dev) |d| release(d);
        self.* = undefined;
    }

    pub fn deviceName(self: *const Context) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    fn makePipeline(dev: Id, lib: Id, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        if (comptime !enabled) return error.MetalUnavailable;
        const fname = nsString(kernel.ptr) orelse return error.PipelineFailed;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(lib, sel("newFunctionWithName:"), fname) orelse {
            diag.set("Metal kernel '{s}' not found", .{kernel});
            return error.PipelineFailed;
        };
        defer release(func);
        var err: ?Id = null;
        const p = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(dev, sel("newComputePipelineStateWithFunction:error:"), func, &err) orelse {
            diag.set("cannot create pipeline '{s}': {s}", .{ kernel, errorText(err) });
            return error.PipelineFailed;
        };
        return .{ .obj = p };
    }

    fn allocBuffer(self: *const Context, len_bytes: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const n = @max(len_bytes, 16);
        if (n > self.max_buffer) {
            diag.set("Metal buffer of {d} bytes exceeds maxBufferLength ({d})", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.dev.?, sel("newBufferWithLength:options:"), n, 0) orelse {
            diag.set("cannot allocate Metal buffer of {d} bytes", .{n});
            return error.GpuOutOfMemory;
        };
        const p = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            return error.GpuOutOfMemory;
        };
        return .{ .obj = obj, .ptr = p, .len = n };
    }

    /// Compute full centered sample covariance C0 = (1/denom) Xc^T Xc and mean (in f64)
    /// using double-single (`float2` hi+lo) GPU arithmetic (~1e-14 relative error).
    pub fn computeCovariance(
        self: *const Context,
        allocator: std.mem.Allocator,
        data: []const f64,
        n_frames: usize,
        dim: usize,
        bessel: bool,
        diag: *Diag,
    ) !struct { mean: []f64, cov: []f64 } {
        if (comptime !enabled) return error.MetalUnavailable;
        const n_f: f64 = @floatFromInt(n_frames);
        const mean = try allocator.alloc(f64, dim);
        errdefer allocator.free(mean);
        @memset(mean, 0.0);

        for (0..n_frames) |t| {
            const row = data[t * dim .. (t + 1) * dim];
            for (0..dim) |j| mean[j] += row[j];
        }
        for (mean) |*m| m.* /= n_f;

        const n_elems = n_frames * dim;
        const buf_x = try self.allocBuffer(n_elems * @sizeOf(Float2), diag);
        defer buf_x.deinit();
        const x_dst = buf_x.slice(Float2)[0..n_elems];
        for (0..n_frames) |t| {
            const row = data[t * dim .. (t + 1) * dim];
            const dst = x_dst[t * dim .. (t + 1) * dim];
            for (0..dim) |j| dst[j] = f64ToDs(row[j] - mean[j]);
        }

        const out_elems = dim * dim;
        const buf_c = try self.allocBuffer(out_elems * @sizeOf(Float2), diag);
        defer buf_c.deinit();

        const params = MatParams{
            .m = @intCast(n_frames),
            .d_rows = @intCast(dim),
            .d_cols = @intCast(dim),
            .symmetric = 1,
        };

        {
            const pool = AutoreleasePool.push();
            defer pool.pop();

            const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue.?, sel("commandBufferWithUnretainedReferences")) orelse {
                diag.set("cannot create Metal command buffer", .{});
                return error.GpuCommandFailed;
            };
            const enc = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("computeCommandEncoder")) orelse {
                diag.set("cannot create Metal compute encoder", .{});
                return error.GpuCommandFailed;
            };

            send(fn (Id, Sel, Id) callconv(.c) void)(enc, sel("setComputePipelineState:"), self.p_cov_ds.?.obj);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x.obj, 0, 0);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x.obj, 0, 1);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_c.obj, 0, 2);
            send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(enc, sel("setBytes:length:atIndex:"), &params, @sizeOf(MatParams), 3);

            const groups = Size{
                .width = (dim + 15) / 16,
                .height = (dim + 15) / 16,
                .depth = 1,
            };
            send(fn (Id, Sel, Size, Size) callconv(.c) void)(enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, .{ .width = 16, .height = 16, .depth = 1 });
            send(fn (Id, Sel) callconv(.c) void)(enc, sel("endEncoding"));
            send(fn (Id, Sel) callconv(.c) void)(cb, sel("commit"));
            send(fn (Id, Sel) callconv(.c) void)(cb, sel("waitUntilCompleted"));

            const st = send(fn (Id, Sel) callconv(.c) usize)(cb, sel("status"));
            if (st != 4) {
                const err = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("error"));
                diag.set("Metal command buffer failed (status {d}: {s})", .{ st, errorText(err) });
                return error.GpuCommandFailed;
            }
        }

        const cov = try allocator.alloc(f64, out_elems);
        errdefer allocator.free(cov);
        const inv_denom: f64 = 1.0 / @as(f64, @floatFromInt(if (bessel) n_frames - 1 else n_frames));
        const c_src = buf_c.slice(Float2)[0..out_elems];
        for (c_src, 0..) |v, i| cov[i] = dsToF64(v) * inv_denom;

        return .{ .mean = mean, .cov = cov };
    }

    /// Compute lagged covariances (C00, C11, C01) in a single batched command buffer
    /// using double-single (`float2` hi+lo) GPU arithmetic (~1e-14 relative error).
    pub fn computeLaggedCov(
        self: *const Context,
        allocator: std.mem.Allocator,
        data: []const f64,
        n_frames: usize,
        dim: usize,
        lag: usize,
        reversible: bool,
        bessel: bool,
        diag: *Diag,
    ) !struct {
        mean0: []f64,
        mean1: []f64,
        c00: []f64,
        c11: []f64,
        c01: []f64,
        pair_count: usize,
    } {
        if (comptime !enabled) return error.MetalUnavailable;
        const m = n_frames - lag;
        const m_f: f64 = @floatFromInt(m);

        const mean0 = try allocator.alloc(f64, dim);
        errdefer allocator.free(mean0);
        const mean1 = try allocator.alloc(f64, dim);
        errdefer allocator.free(mean1);
        @memset(mean0, 0.0);
        @memset(mean1, 0.0);

        for (0..m) |t| {
            const r0 = data[t * dim .. (t + 1) * dim];
            const r1 = data[(t + lag) * dim .. (t + lag + 1) * dim];
            for (0..dim) |j| {
                mean0[j] += r0[j];
                mean1[j] += r1[j];
            }
        }
        for (0..dim) |j| {
            mean0[j] /= m_f;
            mean1[j] /= m_f;
        }

        if (reversible) {
            for (0..dim) |j| {
                const mu = 0.5 * (mean0[j] + mean1[j]);
                mean0[j] = mu;
                mean1[j] = mu;
            }
        }

        const n_elems = m * dim;
        const buf_x0 = try self.allocBuffer(n_elems * @sizeOf(Float2), diag);
        defer buf_x0.deinit();
        const buf_x1 = try self.allocBuffer(n_elems * @sizeOf(Float2), diag);
        defer buf_x1.deinit();

        const x0_dst = buf_x0.slice(Float2)[0..n_elems];
        const x1_dst = buf_x1.slice(Float2)[0..n_elems];
        for (0..m) |t| {
            const r0 = data[t * dim .. (t + 1) * dim];
            const r1 = data[(t + lag) * dim .. (t + lag + 1) * dim];
            const d0 = x0_dst[t * dim .. (t + 1) * dim];
            const d1 = x1_dst[t * dim .. (t + 1) * dim];
            for (0..dim) |j| {
                d0[j] = f64ToDs(r0[j] - mean0[j]);
                d1[j] = f64ToDs(r1[j] - mean1[j]);
            }
        }

        const out_elems = dim * dim;
        const buf_c00 = try self.allocBuffer(out_elems * @sizeOf(Float2), diag);
        defer buf_c00.deinit();
        const buf_c11 = try self.allocBuffer(out_elems * @sizeOf(Float2), diag);
        defer buf_c11.deinit();
        const buf_c01 = try self.allocBuffer(out_elems * @sizeOf(Float2), diag);
        defer buf_c01.deinit();

        const p_sym = MatParams{
            .m = @intCast(m),
            .d_rows = @intCast(dim),
            .d_cols = @intCast(dim),
            .symmetric = 1,
        };
        const p_asym = MatParams{
            .m = @intCast(m),
            .d_rows = @intCast(dim),
            .d_cols = @intCast(dim),
            .symmetric = 0,
        };

        // Encode all three matrix products into ONE command buffer.
        {
            const pool = AutoreleasePool.push();
            defer pool.pop();

            const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue.?, sel("commandBufferWithUnretainedReferences")) orelse {
                diag.set("cannot create Metal command buffer", .{});
                return error.GpuCommandFailed;
            };
            const enc = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("computeCommandEncoder")) orelse {
                diag.set("cannot create Metal compute encoder", .{});
                return error.GpuCommandFailed;
            };
            const groups = Size{
                .width = (dim + 15) / 16,
                .height = (dim + 15) / 16,
                .depth = 1,
            };
            const threads = Size{ .width = 16, .height = 16, .depth = 1 };
            send(fn (Id, Sel, Id) callconv(.c) void)(enc, sel("setComputePipelineState:"), self.p_cov_ds.?.obj);

            // C00 = X0^T X0
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x0.obj, 0, 0);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x0.obj, 0, 1);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_c00.obj, 0, 2);
            send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(enc, sel("setBytes:length:atIndex:"), &p_sym, @sizeOf(MatParams), 3);
            send(fn (Id, Sel, Size, Size) callconv(.c) void)(enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);

            // C11 = X1^T X1
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x1.obj, 0, 0);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x1.obj, 0, 1);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_c11.obj, 0, 2);
            send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(enc, sel("setBytes:length:atIndex:"), &p_sym, @sizeOf(MatParams), 3);
            send(fn (Id, Sel, Size, Size) callconv(.c) void)(enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);

            // C01 = X0^T X1
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x0.obj, 0, 0);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x1.obj, 0, 1);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_c01.obj, 0, 2);
            send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(enc, sel("setBytes:length:atIndex:"), &p_asym, @sizeOf(MatParams), 3);
            send(fn (Id, Sel, Size, Size) callconv(.c) void)(enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);

            send(fn (Id, Sel) callconv(.c) void)(enc, sel("endEncoding"));
            send(fn (Id, Sel) callconv(.c) void)(cb, sel("commit"));
            send(fn (Id, Sel) callconv(.c) void)(cb, sel("waitUntilCompleted"));

            const st = send(fn (Id, Sel) callconv(.c) usize)(cb, sel("status"));
            if (st != 4) {
                const err = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("error"));
                diag.set("Metal command buffer failed (status {d}: {s})", .{ st, errorText(err) });
                return error.GpuCommandFailed;
            }
        }

        const c00 = try allocator.alloc(f64, out_elems);
        errdefer allocator.free(c00);
        const c11 = try allocator.alloc(f64, out_elems);
        errdefer allocator.free(c11);
        const c01 = try allocator.alloc(f64, out_elems);
        errdefer allocator.free(c01);

        const s00 = buf_c00.slice(Float2)[0..out_elems];
        const s11 = buf_c11.slice(Float2)[0..out_elems];
        const s01 = buf_c01.slice(Float2)[0..out_elems];

        const denom: f64 = if (reversible)
            (if (bessel) (2.0 * m_f - 1.0) else (2.0 * m_f))
        else
            (if (bessel) (m_f - 1.0) else m_f);
        const inv_denom: f64 = 1.0 / denom;

        if (reversible) {
            for (0..dim) |i| {
                for (i..dim) |j| {
                    const v00 = (dsToF64(s00[i * dim + j]) + dsToF64(s11[i * dim + j])) * inv_denom;
                    const v01 = (dsToF64(s01[i * dim + j]) + dsToF64(s01[j * dim + i])) * inv_denom;
                    c00[i * dim + j] = v00;
                    c00[j * dim + i] = v00;
                    c11[i * dim + j] = v00;
                    c11[j * dim + i] = v00;
                    c01[i * dim + j] = v01;
                    c01[j * dim + i] = v01;
                }
            }
        } else {
            for (0..out_elems) |k| {
                c00[k] = dsToF64(s00[k]) * inv_denom;
                c11[k] = dsToF64(s11[k]) * inv_denom;
                c01[k] = dsToF64(s01[k]) * inv_denom;
            }
        }

        return .{
            .mean0 = mean0,
            .mean1 = mean1,
            .c00 = c00,
            .c11 = c11,
            .c01 = c01,
            .pair_count = m,
        };
    }

    /// Compute upper-triangle Euclidean pairwise distances using Gram matrix G = Xc Xc^T
    /// on GPU in double-single precision (`float2` hi+lo, ~1e-14 relative error).
    /// Centers X in f64 (distances are translation-invariant), computes row norms in f64,
    /// and refines near-zero pairs directly in f64 on CPU for guaranteed accuracy.
    pub fn computePairwiseDistances(
        self: *const Context,
        allocator: std.mem.Allocator,
        data: []const f64,
        n: usize,
        dim: usize,
        diag: *Diag,
    ) ![]f64 {
        if (comptime !enabled) return error.MetalUnavailable;
        const n_f: f64 = @floatFromInt(n);

        const mean = try allocator.alloc(f64, dim);
        defer allocator.free(mean);
        @memset(mean, 0.0);
        for (0..n) |i| {
            const row = data[i * dim .. (i + 1) * dim];
            for (0..dim) |d| mean[d] += row[d];
        }
        for (mean) |*m| m.* /= n_f;

        const n_elems = n * dim;
        const buf_x = try self.allocBuffer(n_elems * @sizeOf(Float2), diag);
        defer buf_x.deinit();
        const x_dst = buf_x.slice(Float2)[0..n_elems];

        const norm2 = try allocator.alloc(f64, n);
        defer allocator.free(norm2);

        for (0..n) |i| {
            const row = data[i * dim .. (i + 1) * dim];
            const dst = x_dst[i * dim .. (i + 1) * dim];
            var ns: f64 = 0.0;
            for (0..dim) |d| {
                const c = row[d] - mean[d];
                dst[d] = f64ToDs(c);
                ns += c * c;
            }
            norm2[i] = ns;
        }

        const out_elems = n * n;
        const buf_g = try self.allocBuffer(out_elems * @sizeOf(Float2), diag);
        defer buf_g.deinit();

        const params = MatParams{
            .m = @intCast(dim),
            .d_rows = @intCast(n),
            .d_cols = @intCast(n),
            .symmetric = 1,
        };

        {
            const pool = AutoreleasePool.push();
            defer pool.pop();

            const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue.?, sel("commandBufferWithUnretainedReferences")) orelse {
                diag.set("cannot create Metal command buffer", .{});
                return error.GpuCommandFailed;
            };
            const enc = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("computeCommandEncoder")) orelse {
                diag.set("cannot create Metal compute encoder", .{});
                return error.GpuCommandFailed;
            };

            send(fn (Id, Sel, Id) callconv(.c) void)(enc, sel("setComputePipelineState:"), self.p_gram_ds.?.obj);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_x.obj, 0, 0);
            send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(enc, sel("setBuffer:offset:atIndex:"), buf_g.obj, 0, 1);
            send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(enc, sel("setBytes:length:atIndex:"), &params, @sizeOf(MatParams), 2);

            const groups = Size{
                .width = (n + 15) / 16,
                .height = (n + 15) / 16,
                .depth = 1,
            };
            send(fn (Id, Sel, Size, Size) callconv(.c) void)(enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, .{ .width = 16, .height = 16, .depth = 1 });
            send(fn (Id, Sel) callconv(.c) void)(enc, sel("endEncoding"));
            send(fn (Id, Sel) callconv(.c) void)(cb, sel("commit"));
            send(fn (Id, Sel) callconv(.c) void)(cb, sel("waitUntilCompleted"));

            const st = send(fn (Id, Sel) callconv(.c) usize)(cb, sel("status"));
            if (st != 4) {
                const err = send(fn (Id, Sel) callconv(.c) ?Id)(cb, sel("error"));
                diag.set("Metal command buffer failed (status {d}: {s})", .{ st, errorText(err) });
                return error.GpuCommandFailed;
            }
        }

        const gram = buf_g.slice(Float2)[0..out_elems];
        const n_pairs = n * (n - 1) / 2;
        const out = try allocator.alloc(f64, n_pairs);
        errdefer allocator.free(out);

        var idx: usize = 0;
        for (0..n) |i| {
            const ni = norm2[i];
            const ri = data[i * dim .. (i + 1) * dim];
            for (i + 1..n) |j| {
                const nj = norm2[j];
                const d2 = ni + nj - 2.0 * dsToF64(gram[i * n + j]);
                const scale = ni + nj;
                if (d2 <= 1e-6 * scale) {
                    const rj = data[j * dim .. (j + 1) * dim];
                    var acc: f64 = 0.0;
                    for (0..dim) |c| {
                        const diff = ri[c] - rj[c];
                        acc += diff * diff;
                    }
                    out[idx] = @sqrt(acc);
                } else {
                    out[idx] = @sqrt(d2);
                }
                idx += 1;
            }
        }
        return out;
    }
};

// ============================================================================
// Tests
// ============================================================================

test "Metal: double-single covariance matches f64 CPU reference" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    var ctx = Context.open(&diag) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        std.debug.print("Metal open failed: {s}\n", .{diag.message()});
        return err;
    };
    defer ctx.deinit();

    const allocator = std.testing.allocator;
    const m: usize = 123;
    const dim: usize = 67; // Non-multiple of 16 to test boundary tiles.

    var prng = std.Random.DefaultPrng.init(12345);
    const rng = prng.random();

    const data = try allocator.alloc(f64, m * dim);
    defer allocator.free(data);
    for (0..m) |t| {
        for (0..dim) |j| {
            // Large constant offset per column to verify f64 centering + ds precision.
            data[t * dim + j] = rng.floatNorm(f64) + @as(f64, @floatFromInt(j)) * 100.0;
        }
    }

    const mean_ref = try allocator.alloc(f64, dim);
    defer allocator.free(mean_ref);
    @memset(mean_ref, 0.0);
    for (0..m) |t| {
        for (0..dim) |j| mean_ref[j] += data[t * dim + j];
    }
    for (mean_ref) |*v| v.* /= @as(f64, @floatFromInt(m));

    const cov_ref = try allocator.alloc(f64, dim * dim);
    defer allocator.free(cov_ref);
    @memset(cov_ref, 0.0);
    const denom: f64 = @floatFromInt(m - 1);
    for (0..m) |t| {
        for (0..dim) |i| {
            const di = data[t * dim + i] - mean_ref[i];
            for (0..dim) |j| {
                cov_ref[i * dim + j] += di * (data[t * dim + j] - mean_ref[j]);
            }
        }
    }
    for (cov_ref) |*v| v.* /= denom;

    const res_ds = try ctx.computeCovariance(allocator, data, m, dim, true, &diag);
    defer allocator.free(res_ds.mean);
    defer allocator.free(res_ds.cov);

    var max_err_ds: f64 = 0.0;
    for (cov_ref, 0..) |ref, k| {
        max_err_ds = @max(max_err_ds, @abs(ref - res_ds.cov[k]));
    }
    try std.testing.expect(max_err_ds < 1e-12);
}

test "Metal: double-single lagged covariance and Gram pairwise distances match f64 CPU" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    var ctx = Context.open(&diag) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();

    const allocator = std.testing.allocator;
    const t_len: usize = 95;
    const dim: usize = 49; // Non-multiple of 16.
    const lag: usize = 5;
    const m = t_len - lag;

    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();

    const data = try allocator.alloc(f64, t_len * dim);
    defer allocator.free(data);
    for (0..t_len * dim) |k| data[k] = rng.floatNorm(f64) * 2.0 + 500.0;
    // Duplicate one frame to test cancellation guard in pairwise distances.
    @memcpy(data[10 * dim .. 11 * dim], data[2 * dim .. 3 * dim]);

    const lag_gpu = try ctx.computeLaggedCov(allocator, data, t_len, dim, lag, false, false, &diag);
    defer allocator.free(lag_gpu.mean0);
    defer allocator.free(lag_gpu.mean1);
    defer allocator.free(lag_gpu.c00);
    defer allocator.free(lag_gpu.c11);
    defer allocator.free(lag_gpu.c01);

    const c01_ref = try allocator.alloc(f64, dim * dim);
    defer allocator.free(c01_ref);
    @memset(c01_ref, 0.0);
    for (0..m) |t| {
        for (0..dim) |i| {
            const d0 = data[t * dim + i] - lag_gpu.mean0[i];
            for (0..dim) |j| {
                c01_ref[i * dim + j] += d0 * (data[(t + lag) * dim + j] - lag_gpu.mean1[j]);
            }
        }
    }
    const inv_m = 1.0 / @as(f64, @floatFromInt(m));
    var max_c01_err: f64 = 0.0;
    for (c01_ref, 0..) |v, k| {
        max_c01_err = @max(max_c01_err, @abs(v * inv_m - lag_gpu.c01[k]));
    }
    try std.testing.expect(max_c01_err < 1e-12);

    const dists_gpu = try ctx.computePairwiseDistances(allocator, data, t_len, dim, &diag);
    defer allocator.free(dists_gpu);

    var idx: usize = 0;
    var max_dist_err: f64 = 0.0;
    for (0..t_len) |i| {
        for (i + 1..t_len) |j| {
            var acc: f64 = 0.0;
            for (0..dim) |c| {
                const diff = data[i * dim + c] - data[j * dim + c];
                acc += diff * diff;
            }
            const d_ref = @sqrt(acc);
            max_dist_err = @max(max_dist_err, @abs(d_ref - dists_gpu[idx]));
            idx += 1;
        }
    }
    try std.testing.expect(max_dist_err < 1e-12);
}
