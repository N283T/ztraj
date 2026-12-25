// Adapted from zprop/src/cuda.zig and zafdb/src/cuda.zig (N283T).
//! Self-contained NVIDIA CUDA compute layer via Driver API + NVRTC (`dlopen` at
//! run time) for dense dynamics matrix operations (PCA/TICA covariance,
//! time-lagged covariance, and ManiProt Gram/pairwise distance matrices).
//!
//! Uses full double-single (`float2` hi+lo, Knuth TwoSum + FMA TwoProd) kernels
//! matching `metal.zig` (~48-bit mantissa, ~1e-14 relative error) with pure
//! `cuMemAlloc` VRAM allocations and an on-disk PTX cache.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

const shader_source: [:0]const u8 = if (enabled) @embedFile("shaders.cu") else "";

pub const DeviceMode = metal.DeviceMode;
pub const Diag = metal.Diag;

pub const Error = error{
    CudaUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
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

pub fn shouldUseCov(n_frames: usize, dim: usize, mode: DeviceMode) bool {
    if (comptime !enabled) return false;
    return switch (mode) {
        .cpu, .metal => false,
        .cuda => n_frames >= 2 and dim >= 1,
        .auto => {
            if (dim < metal.auto_cov_min_dim or n_frames < 4) return false;
            const d64: u64 = @intCast(dim);
            const t64: u64 = @intCast(n_frames);
            const flops = std.math.mul(u64, t64, std.math.mul(u64, d64, d64) catch return true) catch return true;
            return flops >= metal.auto_cov_min_flops;
        },
    };
}

pub fn shouldUseCovDimOnly(dim: usize, mode: DeviceMode) bool {
    if (comptime !enabled) return false;
    return switch (mode) {
        .cpu, .metal => false,
        .cuda => dim >= 1,
        .auto => dim >= metal.auto_cov_min_dim,
    };
}

pub fn shouldUseGram(n_frames: usize, dim: usize, mode: DeviceMode) bool {
    if (comptime !enabled) return false;
    return switch (mode) {
        .cpu, .metal => false,
        .cuda => n_frames >= 2 and dim >= 1,
        .auto => {
            if (n_frames < metal.auto_gram_min_n or dim < 16) return false;
            const n64: u64 = @intCast(n_frames);
            const d64: u64 = @intCast(dim);
            const flops = std.math.mul(u64, std.math.mul(u64, n64, n64) catch return true, d64) catch return true;
            return flops >= metal.auto_gram_min_flops;
        },
    };
}

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUstream = *anyopaque;
const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const Runtime = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoDAsync: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
};

var runtime: ?Runtime = null;
var runtime_state: std.atomic.Value(u8) = .init(0);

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

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadNow() ?Runtime {
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemcpyHtoDAsync = sym(@FieldType(Runtime, "cuMemcpyHtoDAsync"), cu, "cuMemcpyHtoDAsync_v2") orelse return null,
        .cuMemcpyDtoHAsync = sym(@FieldType(Runtime, "cuMemcpyDtoHAsync"), cu, "cuMemcpyDtoHAsync_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

const DeviceBuffer = struct {
    ptr: CUdeviceptr = 0,
    len: usize = 0,

    fn alloc(len_bytes: usize, diag: *Diag) Error!DeviceBuffer {
        const n = @max(len_bytes, 16);
        var ptr: CUdeviceptr = 0;
        const res = rt().cuMemAlloc(&ptr, n);
        if (res != CU_SUCCESS) {
            diag.set("cuMemAlloc({d} bytes) failed: {s}", .{ n, cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        return .{ .ptr = ptr, .len = n };
    }

    fn deinit(self: DeviceBuffer) void {
        if (comptime !enabled) return;
        if (self.ptr != 0) _ = rt().cuMemFree(self.ptr);
    }
};

pub const Context = struct {
    dev: CUdevice = 0,
    cu_ctx: ?CUcontext = null,
    module: ?CUmodule = null,
    stream: ?CUstream = null,
    fn_cov_ds: ?CUfunction = null,
    fn_gram_ds: ?CUfunction = null,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn open(diag: *Diag) Error!Context {
        if (comptime !enabled) {
            diag.set("CUDA requires GNU Linux (linux-gnu)", .{});
            return error.CudaUnavailable;
        }
        const r = load() orelse {
            diag.set("cannot load libcuda.so.1 or libnvrtc.so", .{});
            return error.CudaUnavailable;
        };
        var res = r.cuInit(0);
        if (res != CU_SUCCESS) {
            diag.set("cuInit failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var count: c_int = 0;
        res = r.cuDeviceGetCount(&count);
        if (res != CU_SUCCESS or count <= 0) {
            diag.set("no CUDA device found (count={d})", .{count});
            return error.CudaUnavailable;
        }
        var dev: CUdevice = 0;
        res = r.cuDeviceGet(&dev, 0);
        if (res != CU_SUCCESS) {
            diag.set("cuDeviceGet(0) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var cu_ctx: ?CUcontext = null;
        res = r.cuDevicePrimaryCtxRetain(&cu_ctx, dev);
        if (res != CU_SUCCESS or cu_ctx == null) {
            diag.set("cuDevicePrimaryCtxRetain failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);

        res = r.cuCtxSetCurrent(cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }

        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const gpa = std.heap.smp_allocator;
        const ptx = try compilePtx(r, gpa, shader_source, cc_major, cc_minor, diag);
        defer gpa.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        res = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (res != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            diag.set("CUDA PTX load failed ({s}): {s}", .{ cuErrText(res), std.mem.sliceTo(err_log[0..log_len], 0) });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var fn_cov: ?CUfunction = null;
        var fn_gram: ?CUfunction = null;
        if (r.cuModuleGetFunction(&fn_cov, module.?, "cov_at_b_ds") != CU_SUCCESS or fn_cov == null) {
            diag.set("CUDA kernel 'cov_at_b_ds' not found", .{});
            return error.PipelineFailed;
        }
        if (r.cuModuleGetFunction(&fn_gram, module.?, "gram_x_xt_ds") != CU_SUCCESS or fn_gram == null) {
            diag.set("CUDA kernel 'gram_x_xt_ds' not found", .{});
            return error.PipelineFailed;
        }

        var stream: ?CUstream = null;
        res = r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        if (res != CU_SUCCESS or stream == null) {
            diag.set("cuStreamCreate failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }

        var self: Context = .{
            .dev = dev,
            .cu_ctx = cu_ctx,
            .module = module,
            .stream = stream,
            .fn_cov_ds = fn_cov,
            .fn_gram_ds = fn_gram,
            .cc_major = cc_major,
            .cc_minor = cc_minor,
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d})", .{ gpu_name, cc_major, cc_minor }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    pub fn deinit(self: *Context) void {
        if (comptime !enabled) return;
        const r = rt();
        if (self.stream) |s| {
            _ = r.cuStreamSynchronize(s);
            _ = r.cuStreamDestroy(s);
        }
        if (self.module) |m| _ = r.cuModuleUnload(m);
        if (self.cu_ctx != null) _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.* = undefined;
    }

    pub fn deviceName(self: *const Context) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn computeCovariance(
        self: *const Context,
        allocator: std.mem.Allocator,
        data: []const f64,
        n_frames: usize,
        dim: usize,
        bessel: bool,
        diag: *Diag,
    ) !struct { mean: []f64, cov: []f64 } {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        if (r.cuCtxSetCurrent(self.cu_ctx) != CU_SUCCESS) return error.GpuCommandFailed;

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
        const hx = try allocator.alloc(Float2, n_elems);
        defer allocator.free(hx);
        for (0..n_frames) |t| {
            const row = data[t * dim .. (t + 1) * dim];
            const dst = hx[t * dim .. (t + 1) * dim];
            for (0..dim) |j| dst[j] = f64ToDs(row[j] - mean[j]);
        }

        const out_elems = dim * dim;
        const d_x = try DeviceBuffer.alloc(n_elems * @sizeOf(Float2), diag);
        defer d_x.deinit();
        const d_c = try DeviceBuffer.alloc(out_elems * @sizeOf(Float2), diag);
        defer d_c.deinit();

        const stream = self.stream.?;
        if (r.cuMemcpyHtoDAsync(d_x.ptr, hx.ptr, n_elems * @sizeOf(Float2), stream) != CU_SUCCESS) {
            diag.set("CUDA HtoD upload failed", .{});
            return error.GpuCommandFailed;
        }

        var params = MatParams{
            .m = @intCast(n_frames),
            .d_rows = @intCast(dim),
            .d_cols = @intCast(dim),
            .symmetric = 1,
        };
        var p_x = d_x.ptr;
        var p_c = d_c.ptr;
        var args = [_]?*anyopaque{ &p_x, &p_x, &p_c, &params };
        const g: c_uint = @intCast((dim + 15) / 16);
        const lres = r.cuLaunchKernel(self.fn_cov_ds.?, g, g, 1, 16, 16, 1, 0, stream, &args, null);
        if (lres != CU_SUCCESS) {
            diag.set("CUDA cov_at_b_ds launch failed: {s}", .{cuErrText(lres)});
            return error.GpuCommandFailed;
        }

        const hc = try allocator.alloc(Float2, out_elems);
        defer allocator.free(hc);
        if (r.cuMemcpyDtoHAsync(hc.ptr, d_c.ptr, out_elems * @sizeOf(Float2), stream) != CU_SUCCESS or
            r.cuStreamSynchronize(stream) != CU_SUCCESS)
        {
            diag.set("CUDA DtoH/sync failed", .{});
            return error.GpuCommandFailed;
        }

        const cov = try allocator.alloc(f64, out_elems);
        errdefer allocator.free(cov);
        const inv_denom: f64 = 1.0 / @as(f64, @floatFromInt(if (bessel) n_frames - 1 else n_frames));
        for (hc, 0..) |v, i| cov[i] = dsToF64(v) * inv_denom;

        return .{ .mean = mean, .cov = cov };
    }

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
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        if (r.cuCtxSetCurrent(self.cu_ctx) != CU_SUCCESS) return error.GpuCommandFailed;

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
        const hx0 = try allocator.alloc(Float2, n_elems);
        defer allocator.free(hx0);
        const hx1 = try allocator.alloc(Float2, n_elems);
        defer allocator.free(hx1);
        for (0..m) |t| {
            const r0 = data[t * dim .. (t + 1) * dim];
            const r1 = data[(t + lag) * dim .. (t + lag + 1) * dim];
            const d0 = hx0[t * dim .. (t + 1) * dim];
            const d1 = hx1[t * dim .. (t + 1) * dim];
            for (0..dim) |j| {
                d0[j] = f64ToDs(r0[j] - mean0[j]);
                d1[j] = f64ToDs(r1[j] - mean1[j]);
            }
        }

        const out_elems = dim * dim;
        const d_x0 = try DeviceBuffer.alloc(n_elems * @sizeOf(Float2), diag);
        defer d_x0.deinit();
        const d_x1 = try DeviceBuffer.alloc(n_elems * @sizeOf(Float2), diag);
        defer d_x1.deinit();
        const d_c00 = try DeviceBuffer.alloc(out_elems * @sizeOf(Float2), diag);
        defer d_c00.deinit();
        const d_c11 = try DeviceBuffer.alloc(out_elems * @sizeOf(Float2), diag);
        defer d_c11.deinit();
        const d_c01 = try DeviceBuffer.alloc(out_elems * @sizeOf(Float2), diag);
        defer d_c01.deinit();

        const stream = self.stream.?;
        if (r.cuMemcpyHtoDAsync(d_x0.ptr, hx0.ptr, n_elems * @sizeOf(Float2), stream) != CU_SUCCESS or
            r.cuMemcpyHtoDAsync(d_x1.ptr, hx1.ptr, n_elems * @sizeOf(Float2), stream) != CU_SUCCESS)
        {
            diag.set("CUDA HtoD upload failed", .{});
            return error.GpuCommandFailed;
        }

        var p_sym = MatParams{ .m = @intCast(m), .d_rows = @intCast(dim), .d_cols = @intCast(dim), .symmetric = 1 };
        var p_asym = MatParams{ .m = @intCast(m), .d_rows = @intCast(dim), .d_cols = @intCast(dim), .symmetric = 0 };
        var px0 = d_x0.ptr;
        var px1 = d_x1.ptr;
        var pc00 = d_c00.ptr;
        var pc11 = d_c11.ptr;
        var pc01 = d_c01.ptr;
        const g: c_uint = @intCast((dim + 15) / 16);

        var a00 = [_]?*anyopaque{ &px0, &px0, &pc00, &p_sym };
        var a11 = [_]?*anyopaque{ &px1, &px1, &pc11, &p_sym };
        var a01 = [_]?*anyopaque{ &px0, &px1, &pc01, &p_asym };
        if (r.cuLaunchKernel(self.fn_cov_ds.?, g, g, 1, 16, 16, 1, 0, stream, &a00, null) != CU_SUCCESS or
            r.cuLaunchKernel(self.fn_cov_ds.?, g, g, 1, 16, 16, 1, 0, stream, &a11, null) != CU_SUCCESS or
            r.cuLaunchKernel(self.fn_cov_ds.?, g, g, 1, 16, 16, 1, 0, stream, &a01, null) != CU_SUCCESS)
        {
            diag.set("CUDA lagged cov launch failed", .{});
            return error.GpuCommandFailed;
        }

        const s00 = try allocator.alloc(Float2, out_elems);
        defer allocator.free(s00);
        const s11 = try allocator.alloc(Float2, out_elems);
        defer allocator.free(s11);
        const s01 = try allocator.alloc(Float2, out_elems);
        defer allocator.free(s01);
        if (r.cuMemcpyDtoHAsync(s00.ptr, d_c00.ptr, out_elems * @sizeOf(Float2), stream) != CU_SUCCESS or
            r.cuMemcpyDtoHAsync(s11.ptr, d_c11.ptr, out_elems * @sizeOf(Float2), stream) != CU_SUCCESS or
            r.cuMemcpyDtoHAsync(s01.ptr, d_c01.ptr, out_elems * @sizeOf(Float2), stream) != CU_SUCCESS or
            r.cuStreamSynchronize(stream) != CU_SUCCESS)
        {
            diag.set("CUDA lagged cov DtoH/sync failed", .{});
            return error.GpuCommandFailed;
        }

        const c00 = try allocator.alloc(f64, out_elems);
        errdefer allocator.free(c00);
        const c11 = try allocator.alloc(f64, out_elems);
        errdefer allocator.free(c11);
        const c01 = try allocator.alloc(f64, out_elems);
        errdefer allocator.free(c01);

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

        return .{ .mean0 = mean0, .mean1 = mean1, .c00 = c00, .c11 = c11, .c01 = c01, .pair_count = m };
    }

    pub fn computePairwiseDistances(
        self: *const Context,
        allocator: std.mem.Allocator,
        data: []const f64,
        n: usize,
        dim: usize,
        diag: *Diag,
    ) ![]f64 {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        if (r.cuCtxSetCurrent(self.cu_ctx) != CU_SUCCESS) return error.GpuCommandFailed;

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
        const hx = try allocator.alloc(Float2, n_elems);
        defer allocator.free(hx);
        const norm2 = try allocator.alloc(f64, n);
        defer allocator.free(norm2);

        for (0..n) |i| {
            const row = data[i * dim .. (i + 1) * dim];
            const dst = hx[i * dim .. (i + 1) * dim];
            var ns: f64 = 0.0;
            for (0..dim) |d| {
                const c = row[d] - mean[d];
                dst[d] = f64ToDs(c);
                ns += c * c;
            }
            norm2[i] = ns;
        }

        const out_elems = n * n;
        const d_x = try DeviceBuffer.alloc(n_elems * @sizeOf(Float2), diag);
        defer d_x.deinit();
        const d_g = try DeviceBuffer.alloc(out_elems * @sizeOf(Float2), diag);
        defer d_g.deinit();

        const stream = self.stream.?;
        if (r.cuMemcpyHtoDAsync(d_x.ptr, hx.ptr, n_elems * @sizeOf(Float2), stream) != CU_SUCCESS) {
            diag.set("CUDA HtoD upload failed", .{});
            return error.GpuCommandFailed;
        }

        var params = MatParams{ .m = @intCast(dim), .d_rows = @intCast(n), .d_cols = @intCast(n), .symmetric = 1 };
        var px = d_x.ptr;
        var pg = d_g.ptr;
        var args = [_]?*anyopaque{ &px, &pg, &params };
        const g: c_uint = @intCast((n + 15) / 16);
        if (r.cuLaunchKernel(self.fn_gram_ds.?, g, g, 1, 16, 16, 1, 0, stream, &args, null) != CU_SUCCESS) {
            diag.set("CUDA gram_x_xt_ds launch failed", .{});
            return error.GpuCommandFailed;
        }

        const gram = try allocator.alloc(Float2, out_elems);
        defer allocator.free(gram);
        if (r.cuMemcpyDtoHAsync(gram.ptr, d_g.ptr, out_elems * @sizeOf(Float2), stream) != CU_SUCCESS or
            r.cuStreamSynchronize(stream) != CU_SUCCESS)
        {
            diag.set("CUDA gram DtoH/sync failed", .{});
            return error.GpuCommandFailed;
        }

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

fn compilePtx(r: *const Runtime, gpa: std.mem.Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int, diag: *Diag) Error![:0]u8 {
    var nvrtc_maj: c_int = 0;
    var nvrtc_min: c_int = 0;
    if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);

    var cache_dir_buf: [512]u8 = undefined;
    var cache_path_buf: [640]u8 = undefined;
    var cache_dir: ?[:0]const u8 = null;
    var cache_path: ?[:0]const u8 = null;

    var hasher = std.hash.Wyhash.init(0);
    hasher.update(source);
    hasher.update(std.mem.asBytes(&cc_major));
    hasher.update(std.mem.asBytes(&cc_minor));
    hasher.update(std.mem.asBytes(&nvrtc_maj));
    hasher.update(std.mem.asBytes(&nvrtc_min));
    const h = hasher.final();

    const dir_slice: ?[]const u8 = blk: {
        if (std.c.getenv("XDG_CACHE_HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/ztraj\x00", .{s}) catch null;
        }
        if (std.c.getenv("HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/ztraj\x00", .{s}) catch null;
        }
        break :blk null;
    };
    if (dir_slice) |ds| {
        cache_dir = ds[0 .. ds.len - 1 :0];
        if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
            cache_path = ps[0 .. ps.len - 1 :0];
            if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
        } else |_| {}
    }

    var arch_buf: [48]u8 = @splat(0);
    const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
    const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
    const attempts = [_][1][*:0]const u8{ .{arch_flag}, .{"--gpu-architecture=compute_80"} };
    for (attempts, 0..) |flags, idx| {
        var prog: ?nvrtcProgram = null;
        if (r.nvrtcCreateProgram(&prog, source.ptr, "shaders.cu", 0, null, null) != NVRTC_SUCCESS or prog == null) {
            diag.set("nvrtcCreateProgram failed", .{});
            return error.ShaderCompileFailed;
        }
        defer _ = r.nvrtcDestroyProgram(&prog);

        var fp = [_][*:0]const u8{flags[0]};
        const comp = r.nvrtcCompileProgram(prog.?, 1, &fp);
        if (comp != NVRTC_SUCCESS) {
            if (idx == 0 and comp == 5) continue;
            var log_sz: usize = 0;
            _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
            const lb = gpa.alloc(u8, @max(log_sz, 1)) catch return error.ShaderCompileFailed;
            defer gpa.free(lb);
            if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, lb.ptr);
            diag.set("CUDA NVRTC compile failed: {s}", .{if (log_sz > 0) std.mem.sliceTo(lb[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp))});
            return error.ShaderCompileFailed;
        }

        var ptx_sz: usize = 0;
        if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) {
            diag.set("nvrtcGetPTXSize failed", .{});
            return error.ShaderCompileFailed;
        }
        const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return error.GpuOutOfMemory;
        errdefer gpa.free(ptx);
        if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) {
            diag.set("nvrtcGetPTX failed", .{});
            return error.ShaderCompileFailed;
        }
        if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
        return ptx;
    }
    unreachable;
}

fn readCachedPtx(gpa: std.mem.Allocator, path: [:0]const u8) ?[:0]u8 {
    const S = struct {
        extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
        extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
        extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
    };
    const fd = S.open(path.ptr, 0);
    if (fd < 0) return null;
    defer _ = S.close(fd);
    const end = S.lseek(fd, 0, 2);
    if (end <= 0 or end > 16 * 1024 * 1024) return null;
    if (S.lseek(fd, 0, 0) != 0) return null;
    const sz: usize = @intCast(end);
    const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
    var off: usize = 0;
    while (off < sz) {
        const n = S.read(fd, buf.ptr + off, sz - off);
        if (n <= 0) {
            gpa.free(buf);
            return null;
        }
        off += @intCast(n);
    }
    return buf;
}

fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
    const S = struct {
        extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
        extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
        extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
        extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
        extern "c" fn unlink(p: [*:0]const u8) c_int;
        extern "c" fn getpid() c_int;
    };
    var parent_buf: [512]u8 = undefined;
    if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
        if (slash < parent_buf.len) {
            @memcpy(parent_buf[0..slash], dir[0..slash]);
            parent_buf[slash] = 0;
            _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
        }
    };
    _ = S.mkdir(dir.ptr, 0o755);
    var tmp_buf: [700]u8 = undefined;
    const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
    const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
    const fd = S.open(tmp_z.ptr, 577, 0o644);
    if (fd < 0) return;
    var off: usize = 0;
    var ok = true;
    while (off < ptx.len) {
        const n = S.write(fd, ptx.ptr + off, ptx.len - off);
        if (n <= 0) {
            ok = false;
            break;
        }
        off += @intCast(n);
    }
    _ = S.close(fd);
    if (ok) {
        if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
    } else {
        _ = S.unlink(tmp_z.ptr);
    }
}

test "CUDA: double-single covariance matches f64 CPU reference" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    var ctx = Context.open(&diag) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        std.debug.print("CUDA open failed: {s}\n", .{diag.message()});
        return err;
    };
    defer ctx.deinit();

    const allocator = std.testing.allocator;
    const m: usize = 123;
    const dim: usize = 67;

    var prng = std.Random.DefaultPrng.init(12345);
    const rng = prng.random();

    const data = try allocator.alloc(f64, m * dim);
    defer allocator.free(data);
    for (0..m) |t| {
        for (0..dim) |j| {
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

test "CUDA: double-single lagged covariance and Gram pairwise distances match f64 CPU" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    var ctx = Context.open(&diag) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();

    const allocator = std.testing.allocator;
    const t_len: usize = 95;
    const dim: usize = 49;
    const lag: usize = 5;
    const m = t_len - lag;

    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();

    const data = try allocator.alloc(f64, t_len * dim);
    defer allocator.free(data);
    for (0..t_len * dim) |k| data[k] = rng.floatNorm(f64) * 2.0 + 500.0;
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
