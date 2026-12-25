//! ManiProt-style representation comparison metrics.
//!
//! Compares multiple structural representations (e.g., `ca-dist`, `torsions`,
//! `orient`, `coords`) extracted from the same trajectory via:
//! 1. VAMP-2 score at lag `tau` (after optional TICA/AMUSE whitening).
//! 2. kNN neighborhood preservation `J_k` (mean Jaccard index between k-nearest
//!    neighbor sets of frames across representation pairs).
//! 3. Pairwise frame-distance Spearman rank correlation (Mantel statistic)
//!    across representation pairs.
//!
//! Reference: ibmm-unibe-ch/ManiProt (MIT License, arXiv:2604.00580v1).

const std = @import("std");
const linalg = @import("linalg.zig");
const tica = @import("tica.zig");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

pub const RepresentationInput = struct {
    name: []const u8,
    /// Feature matrix row-major (n_frames x dim).
    data: []const f64,
    dim: usize,
};

pub const ManiprotOptions = struct {
    lag: usize = 1,
    reversible: bool = true,
    /// Number of non-constant modes for VAMP-2 score (0 = all retained rank).
    vamp_dim: usize = 0,
    /// Regularization epsilon for covariance whitening.
    epsilon: f64 = 1e-6,
    /// Number of neighbors for kNN Jaccard preservation J_k.
    k_neighbors: usize = 10,
    /// Maximum number of frames used for O(N^2) pairwise metrics (0 = all frames;
    /// if n_frames > max_pairwise_frames, uses evenly spaced stride).
    max_pairwise_frames: usize = 400,
    /// Compute device for dense covariance & Gram/pairwise distance matrices (auto, metal, or cpu).
    device: metal.DeviceMode = .auto,
};

pub const ManiprotResult = struct {
    n_reps: usize,
    n_frames: usize,
    n_pairwise_frames: usize,
    k_neighbors: usize,
    names: [][]const u8,
    dims: []usize,
    /// Total VAMP-2 score (1 + sum sigma_i^2) per representation.
    vamp2: []f64,
    /// Non-constant VAMP-2 score (sum sigma_i^2) per representation.
    vamp2_nonconst: []f64,
    /// Symmetric (n_reps x n_reps) mean kNN Jaccard index J_k.
    knn_jaccard: []f64,
    /// Symmetric (n_reps x n_reps) Spearman correlation of pairwise frame distances (Mantel).
    mantel_spearman: []f64,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *ManiprotResult) void {
        self.allocator.free(self.names);
        self.allocator.free(self.dims);
        self.allocator.free(self.vamp2);
        self.allocator.free(self.vamp2_nonconst);
        self.allocator.free(self.knn_jaccard);
        self.allocator.free(self.mantel_spearman);
    }
};

/// Compute upper-triangle Euclidean pairwise distances for row-major matrix X (n x d).
/// Output length is n * (n - 1) / 2. Caller owns slice.
pub fn pairwiseDistances(
    allocator: std.mem.Allocator,
    data: []const f64,
    n: usize,
    d: usize,
) ![]f64 {
    if (data.len != n * d) return error.DimensionMismatch;
    const n_pairs = n * (n - 1) / 2;
    const out = try allocator.alloc(f64, n_pairs);
    var idx: usize = 0;
    for (0..n) |i| {
        const ri = data[i * d .. (i + 1) * d];
        for (i + 1..n) |j| {
            const rj = data[j * d .. (j + 1) * d];
            var acc: f64 = 0.0;
            for (0..d) |c| {
                const diff = ri[c] - rj[c];
                acc += diff * diff;
            }
            out[idx] = @sqrt(acc);
            idx += 1;
        }
    }
    return out;
}

/// Compute upper-triangle Euclidean pairwise distances for row-major matrix X (n x d),
/// optionally using Metal or CUDA GPU Gram matrix G = Xc Xc^T.
pub fn pairwiseDistancesWithDevice(
    allocator: std.mem.Allocator,
    data: []const f64,
    n: usize,
    d: usize,
    device: metal.DeviceMode,
    ctx_opt: ?*const metal.Context,
) ![]f64 {
    return pairwiseDistancesWithContexts(allocator, data, n, d, device, ctx_opt, null);
}

pub fn pairwiseDistancesWithContexts(
    allocator: std.mem.Allocator,
    data: []const f64,
    n: usize,
    d: usize,
    device: metal.DeviceMode,
    ctx_opt: ?*const metal.Context,
    cuda_ctx_opt: ?*const cuda.Context,
) ![]f64 {
    if (data.len != n * d) return error.DimensionMismatch;

    if (metal.shouldUseGram(n, d, device)) {
        var diag: metal.Diag = .{};
        var owned_ctx: ?metal.Context = null;
        defer if (owned_ctx) |*c| c.deinit();

        const ctx_ptr: ?*const metal.Context = if (ctx_opt) |c| c else blk: {
            if (metal.Context.open(&diag)) |c| {
                owned_ctx = c;
                break :blk &owned_ctx.?;
            } else |err| {
                if (device == .metal) return err;
                break :blk null;
            }
        };

        if (ctx_ptr) |ctx| {
            if (ctx.computePairwiseDistances(allocator, data, n, d, &diag)) |dists| {
                return dists;
            } else |err| {
                if (device == .metal) return err;
            }
        }
    } else if (device == .metal and !metal.enabled) {
        return error.MetalUnavailable;
    } else if (cuda.shouldUseGram(n, d, device)) {
        var diag: cuda.Diag = .{};
        var owned_ctx: ?cuda.Context = null;
        defer if (owned_ctx) |*c| c.deinit();

        const ctx_ptr: ?*const cuda.Context = if (cuda_ctx_opt) |c| c else blk: {
            if (cuda.Context.open(&diag)) |c| {
                owned_ctx = c;
                break :blk &owned_ctx.?;
            } else |err| {
                if (device == .cuda) return err;
                break :blk null;
            }
        };

        if (ctx_ptr) |ctx| {
            if (ctx.computePairwiseDistances(allocator, data, n, d, &diag)) |dists| {
                return dists;
            } else |err| {
                if (device == .cuda) return err;
            }
        }
    } else if (device == .cuda and !cuda.enabled) {
        return error.CudaUnavailable;
    }

    return pairwiseDistances(allocator, data, n, d);
}

/// Compute k-nearest neighbor indices (excluding self) for each of `n` points
/// given upper-triangle pairwise distances (length n*(n-1)/2).
/// Returned slice has shape (n x k) row-major. Caller owns slice.
pub fn knnFromPairwise(
    allocator: std.mem.Allocator,
    dists_upper: []const f64,
    n: usize,
    k: usize,
) ![]usize {
    if (n <= 1 or k == 0) return error.InvalidArguments;
    const k_eff = @min(k, n - 1);
    const out = try allocator.alloc(usize, n * k_eff);
    errdefer allocator.free(out);

    const row_d = try allocator.alloc(f64, n);
    defer allocator.free(row_d);
    const order = try allocator.alloc(usize, n - 1);
    defer allocator.free(order);

    for (0..n) |i| {
        var idx: usize = 0;
        for (0..n) |j| {
            if (i == j) continue;
            row_d[j] = getUpperDist(dists_upper, n, i, j);
            order[idx] = j;
            idx += 1;
        }
        const Ctx = struct {
            d: []const f64,
            pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
                if (ctx.d[a] != ctx.d[b]) return ctx.d[a] < ctx.d[b];
                return a < b;
            }
        };
        std.mem.sort(usize, order, Ctx{ .d = row_d }, Ctx.lessThan);
        @memcpy(out[i * k_eff .. (i + 1) * k_eff], order[0..k_eff]);
    }
    return out;
}

fn getUpperDist(dists_upper: []const f64, n: usize, a: usize, b: usize) f64 {
    std.debug.assert(a != b);
    const i = @min(a, b);
    const j = @max(a, b);
    // Offset for row i in upper triangle: i*n - i*(i+1)/2 + (j - i - 1).
    const offset = i * n - (i * (i + 1)) / 2 + (j - i - 1);
    return dists_upper[offset];
}

/// Mean Jaccard index J_k between two kNN index tables of shape (n x k).
pub fn knnJaccard(
    knn_a: []const usize,
    knn_b: []const usize,
    n: usize,
    k: usize,
) f64 {
    std.debug.assert(knn_a.len == n * k and knn_b.len == n * k);
    if (n == 0 or k == 0) return 0.0;

    var sum_j: f64 = 0.0;
    for (0..n) |i| {
        const ra = knn_a[i * k .. (i + 1) * k];
        const rb = knn_b[i * k .. (i + 1) * k];
        var inter: usize = 0;
        for (ra) |a| {
            for (rb) |b| {
                if (a == b) {
                    inter += 1;
                    break;
                }
            }
        }
        const uni = 2 * k - inter;
        if (uni > 0) {
            sum_j += @as(f64, @floatFromInt(inter)) / @as(f64, @floatFromInt(uni));
        }
    }
    return sum_j / @as(f64, @floatFromInt(n));
}

/// Compare multiple representations extracted from the same trajectory.
pub fn compareRepresentations(
    allocator: std.mem.Allocator,
    reps: []const RepresentationInput,
    n_frames: usize,
    opts: ManiprotOptions,
) !ManiprotResult {
    const r = reps.len;
    if (r == 0) return error.EmptyRepresentations;
    if (n_frames < 2) return error.TooFewFrames;

    const names = try allocator.alloc([]const u8, r);
    errdefer allocator.free(names);
    const dims = try allocator.alloc(usize, r);
    errdefer allocator.free(dims);
    const vamp2 = try allocator.alloc(f64, r);
    errdefer allocator.free(vamp2);
    const vamp2_nc = try allocator.alloc(f64, r);
    errdefer allocator.free(vamp2_nc);
    const jac = try allocator.alloc(f64, r * r);
    errdefer allocator.free(jac);
    const mantel = try allocator.alloc(f64, r * r);
    errdefer allocator.free(mantel);

    // Subsample indices for O(N^2) pairwise metrics if needed.
    const n_sub: usize = if (opts.max_pairwise_frames > 0 and n_frames > opts.max_pairwise_frames)
        opts.max_pairwise_frames
    else
        n_frames;
    const k_eff = @min(opts.k_neighbors, n_sub - 1);

    const sub_idx = try allocator.alloc(usize, n_sub);
    defer allocator.free(sub_idx);
    if (n_sub == n_frames) {
        for (0..n_sub) |i| sub_idx[i] = i;
    } else {
        for (0..n_sub) |i| {
            sub_idx[i] = (i * (n_frames - 1)) / (n_sub - 1);
        }
    }

    const dist_vecs = try allocator.alloc([]f64, r);
    defer allocator.free(dist_vecs);
    for (0..r) |i| dist_vecs[i] = &.{};
    defer for (dist_vecs) |dv| {
        if (dv.len > 0) allocator.free(dv);
    };

    const knn_vecs = try allocator.alloc([]usize, r);
    defer allocator.free(knn_vecs);
    for (0..r) |i| knn_vecs[i] = &.{};
    defer for (knn_vecs) |kv| {
        if (kv.len > 0) allocator.free(kv);
    };

    // Open a single Metal or CUDA context once across all representations when any step qualifies.
    var metal_ctx_owned: ?metal.Context = null;
    defer if (metal_ctx_owned) |*c| c.deinit();
    var cuda_ctx_owned: ?cuda.Context = null;
    defer if (cuda_ctx_owned) |*c| c.deinit();
    if (opts.device != .cpu) {
        var need_metal = false;
        var need_cuda = false;
        if (opts.device == .metal) {
            if (!metal.enabled) return error.MetalUnavailable;
            need_metal = true;
        } else if (opts.device == .cuda) {
            if (!cuda.enabled) return error.CudaUnavailable;
            need_cuda = true;
        } else {
            for (reps) |rep| {
                if (metal.shouldUseCov(n_frames -| opts.lag, rep.dim, opts.device) or
                    metal.shouldUseGram(n_sub, rep.dim, opts.device))
                {
                    need_metal = true;
                    break;
                }
                if (cuda.shouldUseCov(n_frames -| opts.lag, rep.dim, opts.device) or
                    cuda.shouldUseGram(n_sub, rep.dim, opts.device))
                {
                    need_cuda = true;
                    break;
                }
            }
        }
        if (need_metal) {
            var diag: metal.Diag = .{};
            if (metal.Context.open(&diag)) |ctx| {
                metal_ctx_owned = ctx;
            } else |err| {
                if (opts.device == .metal) return err;
            }
        } else if (need_cuda) {
            var diag: cuda.Diag = .{};
            if (cuda.Context.open(&diag)) |ctx| {
                cuda_ctx_owned = ctx;
            } else |err| {
                if (opts.device == .cuda) return err;
            }
        }
    }
    const ctx_ptr: ?*const metal.Context = if (metal_ctx_owned) |*c| c else null;
    const cuda_ctx_ptr: ?*const cuda.Context = if (cuda_ctx_owned) |*c| c else null;

    for (reps, 0..) |rep, ri| {
        if (rep.data.len != n_frames * rep.dim) return error.DimensionMismatch;
        names[ri] = rep.name;
        dims[ri] = rep.dim;

        // 1. VAMP-2 score via TICA/VAMP on full trajectory.
        var t_res = try tica.fitTicaFromMatrixWithContexts(allocator, rep.data, n_frames, rep.dim, .{
            .lag = opts.lag,
            .reversible = opts.reversible,
            .epsilon = opts.epsilon,
            .vamp_dim = opts.vamp_dim,
            .device = opts.device,
        }, ctx_ptr, cuda_ctx_ptr);
        defer t_res.deinit();
        vamp2[ri] = t_res.vamp2;
        vamp2_nc[ri] = t_res.vamp2_nonconst;

        // 2. Pairwise distances on subsampled matrix.
        const sub_mat = try allocator.alloc(f64, n_sub * rep.dim);
        defer allocator.free(sub_mat);
        for (sub_idx, 0..) |src_t, dst_t| {
            @memcpy(
                sub_mat[dst_t * rep.dim .. (dst_t + 1) * rep.dim],
                rep.data[src_t * rep.dim .. (src_t + 1) * rep.dim],
            );
        }
        dist_vecs[ri] = try pairwiseDistancesWithContexts(allocator, sub_mat, n_sub, rep.dim, opts.device, ctx_ptr, cuda_ctx_ptr);
        knn_vecs[ri] = try knnFromPairwise(allocator, dist_vecs[ri], n_sub, k_eff);
    }

    for (0..r) |i| {
        jac[i * r + i] = 1.0;
        mantel[i * r + i] = 1.0;
        for (i + 1..r) |j| {
            const jk = knnJaccard(knn_vecs[i], knn_vecs[j], n_sub, k_eff);
            const sp = try linalg.spearmanCorrelation(allocator, dist_vecs[i], dist_vecs[j]);
            jac[i * r + j] = jk;
            jac[j * r + i] = jk;
            mantel[i * r + j] = sp;
            mantel[j * r + i] = sp;
        }
    }

    return .{
        .n_reps = r,
        .n_frames = n_frames,
        .n_pairwise_frames = n_sub,
        .k_neighbors = k_eff,
        .names = names,
        .dims = dims,
        .vamp2 = vamp2,
        .vamp2_nonconst = vamp2_nc,
        .knn_jaccard = jac,
        .mantel_spearman = mantel,
        .allocator = allocator,
    };
}

// ============================================================================
// Tests
// ============================================================================

test "knnJaccard and Mantel Spearman equal 1.0 for scaled duplicate" {
    const allocator = std.testing.allocator;
    const x = [_]f64{
        0.0, 0.0,
        1.0, 0.0,
        0.0, 2.0,
        3.0, 4.0,
        5.0, 1.0,
        2.0, 3.0,
    };
    var y: [12]f64 = undefined;
    for (x, 0..) |v, i| y[i] = 3.5 * v + 10.0;

    const reps = [_]RepresentationInput{
        .{ .name = "x", .data = &x, .dim = 2 },
        .{ .name = "y", .data = &y, .dim = 2 },
    };
    var res = try compareRepresentations(allocator, &reps, 6, .{
        .lag = 1,
        .k_neighbors = 2,
    });
    defer res.deinit();

    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.knn_jaccard[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.mantel_spearman[1], 1e-12);
    try std.testing.expectApproxEqAbs(res.vamp2[0], res.vamp2[1], 1e-10);
}
