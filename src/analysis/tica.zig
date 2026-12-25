//! Streaming online PCA, TICA (reversible & non-reversible), and VAMP-2 scoring.
//!
//! All covariances are accumulated in f64 using Chan/Welford's single-pass
//! recurrence so large offsets do not suffer catastrophic cancellation.
//! For lagged covariances C(tau), a ring buffer of length `tau + 1` keeps
//! memory usage O(tau * d + d^2).

const std = @import("std");
const linalg = @import("linalg.zig");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

/// Online single-pass accumulator for mean and sample covariance C(0).
pub const OnlineCov = struct {
    dim: usize,
    count: usize,
    mean: []f64,
    sum_sq: []f64,
    delta: []f64,
    delta_new: []f64,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, dim: usize) !OnlineCov {
        const mean = try allocator.alloc(f64, dim);
        errdefer allocator.free(mean);
        @memset(mean, 0.0);
        const sum_sq = try allocator.alloc(f64, dim * dim);
        errdefer allocator.free(sum_sq);
        @memset(sum_sq, 0.0);
        const delta = try allocator.alloc(f64, dim);
        errdefer allocator.free(delta);
        const delta_new = try allocator.alloc(f64, dim);
        errdefer allocator.free(delta_new);
        return .{
            .dim = dim,
            .count = 0,
            .mean = mean,
            .sum_sq = sum_sq,
            .delta = delta,
            .delta_new = delta_new,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *OnlineCov) void {
        self.allocator.free(self.mean);
        self.allocator.free(self.sum_sq);
        self.allocator.free(self.delta);
        self.allocator.free(self.delta_new);
    }

    pub fn push(self: *OnlineCov, x: []const f64) void {
        std.debug.assert(x.len == self.dim);
        self.count += 1;
        const inv_n = 1.0 / @as(f64, @floatFromInt(self.count));
        const d = self.dim;

        for (0..d) |i| {
            const di = x[i] - self.mean[i];
            self.delta[i] = di;
            self.mean[i] += di * inv_n;
            self.delta_new[i] = x[i] - self.mean[i];
        }
        for (0..d) |i| {
            const di = self.delta[i];
            if (di == 0.0) continue;
            for (i..d) |j| {
                self.sum_sq[i * d + j] += di * self.delta_new[j];
            }
        }
    }

    /// Return symmetric covariance matrix (dim x dim). Caller owns slice.
    pub fn covariance(self: *const OnlineCov, allocator: std.mem.Allocator, bessel: bool) ![]f64 {
        if (self.count < 2) return error.TooFewFrames;
        const denom: f64 = @floatFromInt(if (bessel) self.count - 1 else self.count);
        const d = self.dim;
        const cov = try allocator.alloc(f64, d * d);
        for (0..d) |i| {
            for (i..d) |j| {
                const v = self.sum_sq[i * d + j] / denom;
                cov[i * d + j] = v;
                cov[j * d + i] = v;
            }
        }
        return cov;
    }
};

/// Online single-pass accumulator for lagged covariances C(0), C(tau), C(tau, tau).
pub const LaggedCovAccumulator = struct {
    dim: usize,
    lag: usize,
    frame_count: usize,
    pair_count: usize,
    ring: []f64,
    ring_pos: usize,
    mean0: []f64,
    mean1: []f64,
    s00: []f64,
    s11: []f64,
    s01: []f64,
    d0: []f64,
    d1: []f64,
    d0_new: []f64,
    d1_new: []f64,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, dim: usize, lag: usize) !LaggedCovAccumulator {
        if (lag == 0) return error.InvalidLag;
        const ring_len = lag;
        const ring = try allocator.alloc(f64, ring_len * dim);
        errdefer allocator.free(ring);
        @memset(ring, 0.0);

        const mean0 = try allocator.alloc(f64, dim);
        errdefer allocator.free(mean0);
        @memset(mean0, 0.0);
        const mean1 = try allocator.alloc(f64, dim);
        errdefer allocator.free(mean1);
        @memset(mean1, 0.0);

        const s00 = try allocator.alloc(f64, dim * dim);
        errdefer allocator.free(s00);
        @memset(s00, 0.0);
        const s11 = try allocator.alloc(f64, dim * dim);
        errdefer allocator.free(s11);
        @memset(s11, 0.0);
        const s01 = try allocator.alloc(f64, dim * dim);
        errdefer allocator.free(s01);
        @memset(s01, 0.0);

        const d0 = try allocator.alloc(f64, dim);
        errdefer allocator.free(d0);
        const d1 = try allocator.alloc(f64, dim);
        errdefer allocator.free(d1);
        const d0_new = try allocator.alloc(f64, dim);
        errdefer allocator.free(d0_new);
        const d1_new = try allocator.alloc(f64, dim);
        errdefer allocator.free(d1_new);

        return .{
            .dim = dim,
            .lag = lag,
            .frame_count = 0,
            .pair_count = 0,
            .ring = ring,
            .ring_pos = 0,
            .mean0 = mean0,
            .mean1 = mean1,
            .s00 = s00,
            .s11 = s11,
            .s01 = s01,
            .d0 = d0,
            .d1 = d1,
            .d0_new = d0_new,
            .d1_new = d1_new,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *LaggedCovAccumulator) void {
        self.allocator.free(self.ring);
        self.allocator.free(self.mean0);
        self.allocator.free(self.mean1);
        self.allocator.free(self.s00);
        self.allocator.free(self.s11);
        self.allocator.free(self.s01);
        self.allocator.free(self.d0);
        self.allocator.free(self.d1);
        self.allocator.free(self.d0_new);
        self.allocator.free(self.d1_new);
    }

    pub fn push(self: *LaggedCovAccumulator, x: []const f64) void {
        const d = self.dim;
        std.debug.assert(x.len == d);

        if (self.frame_count >= self.lag) {
            const x0 = self.ring[self.ring_pos * d .. (self.ring_pos + 1) * d];
            self.pushPair(x0, x);
        }

        const slot = self.ring[self.ring_pos * d .. (self.ring_pos + 1) * d];
        @memcpy(slot, x);
        self.ring_pos = (self.ring_pos + 1) % self.lag;
        self.frame_count += 1;
    }

    pub fn pushPair(self: *LaggedCovAccumulator, x0: []const f64, x1: []const f64) void {
        const d = self.dim;
        self.pair_count += 1;
        const inv_n = 1.0 / @as(f64, @floatFromInt(self.pair_count));

        for (0..d) |i| {
            const di0 = x0[i] - self.mean0[i];
            const di1 = x1[i] - self.mean1[i];
            self.d0[i] = di0;
            self.d1[i] = di1;
            self.mean0[i] += di0 * inv_n;
            self.mean1[i] += di1 * inv_n;
            self.d0_new[i] = x0[i] - self.mean0[i];
            self.d1_new[i] = x1[i] - self.mean1[i];
        }

        for (0..d) |i| {
            const a0 = self.d0[i];
            const a1 = self.d1[i];
            for (0..d) |j| {
                self.s01[i * d + j] += a0 * self.d1_new[j];
            }
            for (i..d) |j| {
                self.s00[i * d + j] += a0 * self.d0_new[j];
                self.s11[i * d + j] += a1 * self.d1_new[j];
            }
        }
    }

    pub fn finalize(self: *const LaggedCovAccumulator, allocator: std.mem.Allocator, reversible: bool, bessel: bool) !CovSummary {
        if (self.pair_count < 2) return error.TooFewFrames;
        const d = self.dim;
        const m_f: f64 = @floatFromInt(self.pair_count);

        const mean_out = try allocator.alloc(f64, d);
        errdefer allocator.free(mean_out);
        const mean1_out = try allocator.alloc(f64, d);
        errdefer allocator.free(mean1_out);
        const c00 = try allocator.alloc(f64, d * d);
        errdefer allocator.free(c00);
        const c11 = try allocator.alloc(f64, d * d);
        errdefer allocator.free(c11);
        const c01 = try allocator.alloc(f64, d * d);
        errdefer allocator.free(c01);

        if (reversible) {
            const denom: f64 = if (bessel) (2.0 * m_f - 1.0) else (2.0 * m_f);
            for (0..d) |i| {
                const mu = 0.5 * (self.mean0[i] + self.mean1[i]);
                mean_out[i] = mu;
                mean1_out[i] = mu;
            }
            for (0..d) |i| {
                const di = 0.5 * (self.mean0[i] - self.mean1[i]);
                for (i..d) |j| {
                    const dj = 0.5 * (self.mean0[j] - self.mean1[j]);
                    const shift = 2.0 * m_f * di * dj;
                    const v00 = (self.s00[i * d + j] + self.s11[i * d + j] + shift) / denom;
                    const v01 = (self.s01[i * d + j] + self.s01[j * d + i] - shift) / denom;
                    c00[i * d + j] = v00;
                    c00[j * d + i] = v00;
                    c11[i * d + j] = v00;
                    c11[j * d + i] = v00;
                    c01[i * d + j] = v01;
                    c01[j * d + i] = v01;
                }
            }
        } else {
            const denom: f64 = if (bessel) (m_f - 1.0) else m_f;
            @memcpy(mean_out, self.mean0);
            @memcpy(mean1_out, self.mean1);
            for (0..d) |i| {
                for (i..d) |j| {
                    const v00 = self.s00[i * d + j] / denom;
                    const v11 = self.s11[i * d + j] / denom;
                    c00[i * d + j] = v00;
                    c00[j * d + i] = v00;
                    c11[i * d + j] = v11;
                    c11[j * d + i] = v11;
                }
                for (0..d) |j| {
                    c01[i * d + j] = self.s01[i * d + j] / denom;
                }
            }
        }

        return .{
            .dim = d,
            .pair_count = self.pair_count,
            .reversible = reversible,
            .mean0 = mean_out,
            .mean1 = mean1_out,
            .c00 = c00,
            .c11 = c11,
            .c01 = c01,
            .allocator = allocator,
        };
    }
};

pub const CovSummary = struct {
    dim: usize,
    pair_count: usize,
    reversible: bool,
    mean0: []f64,
    mean1: []f64,
    c00: []f64,
    c11: []f64,
    c01: []f64,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *CovSummary) void {
        self.allocator.free(self.mean0);
        self.allocator.free(self.mean1);
        self.allocator.free(self.c00);
        self.allocator.free(self.c11);
        self.allocator.free(self.c01);
    }
};

pub const PcaResult = struct {
    dim: usize,
    n_components: usize,
    n_frames: usize,
    mean: []f64,
    /// Descending eigenvalues (length n_components).
    eigenvalues: []f64,
    /// Explained variance ratio (length n_components).
    explained_variance_ratio: []f64,
    /// Loadings (dim x n_components) row-major.
    components: []f64,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *PcaResult) void {
        self.allocator.free(self.mean);
        self.allocator.free(self.eigenvalues);
        self.allocator.free(self.explained_variance_ratio);
        self.allocator.free(self.components);
    }
};

pub const PcaOptions = struct {
    bessel: bool = false,
    n_components: usize = 0,
    device: metal.DeviceMode = .auto,
};

pub const TicaOptions = struct {
    lag: usize = 1,
    reversible: bool = true,
    /// Numerical rank cutoff for C(0) eigenvalues (matches deeptime default epsilon=1e-6).
    epsilon: f64 = 1e-6,
    /// If true, keep eigenvalues > epsilon * max(eigenvalue). Otherwise absolute cutoff.
    relative_eps: bool = false,
    /// Optional covariance regularization (Tikhonov or Ledoit-Wolf shrinkage).
    reg: linalg.Regularization = .none,
    /// Use Bessel correction (m-1 / 2m-1) or biased MLE (m / 2m).
    bessel: bool = false,
    /// Number of components to keep (0 = keep all valid rank).
    n_components: usize = 0,
    /// Number of non-constant modes for VAMP-2 score (0 = all retained).
    vamp_dim: usize = 0,
    /// Compute device for dense covariance accumulation (auto, metal, or cpu).
    device: metal.DeviceMode = .auto,
};

pub const TicaResult = struct {
    dim: usize,
    rank: usize,
    n_components: usize,
    lag: usize,
    reversible: bool,
    pair_count: usize,
    mean0: []f64,
    mean1: []f64,
    /// TICA eigenvalues (reversible) or singular values (non-reversible), descending (length n_components).
    eigenvalues: []f64,
    /// Full spectrum of singular values of K = C00^{-1/2} C01 C11^{-1/2} (length rank).
    singular_values: []f64,
    /// Implied timescales -lag / ln(|lambda_i|), or +inf if |lambda_i| >= 1 or 0 (length n_components).
    timescales: []f64,
    /// Transformation matrix W (dim x n_components) row-major: projects (x - mean0)^T W.
    components: []f64,
    /// VAMP-2 score of non-constant modes: sum_{i < k} sigma_i^2.
    vamp2_nonconst: f64,
    /// Total VAMP-2 score including constant mode: 1 + sum_{i < k} sigma_i^2 (matches deeptime VAMP-2).
    vamp2: f64,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *TicaResult) void {
        self.allocator.free(self.mean0);
        self.allocator.free(self.mean1);
        self.allocator.free(self.eigenvalues);
        self.allocator.free(self.singular_values);
        self.allocator.free(self.timescales);
        self.allocator.free(self.components);
    }
};

/// Fit PCA from precomputed mean (dim) and symmetric covariance matrix (dim x dim).
pub fn fitPcaFromMeanAndCov(
    allocator: std.mem.Allocator,
    mean_in: []const f64,
    cov: []const f64,
    dim: usize,
    n_frames: usize,
    n_components: usize,
) !PcaResult {
    var eig = try linalg.eighSymmetric(allocator, cov, dim);
    defer eig.deinit();

    var total_var: f64 = 0.0;
    for (eig.eigenvalues) |ev| {
        if (ev > 0.0) total_var += ev;
    }

    const k = if (n_components == 0 or n_components > dim) dim else n_components;

    const mean = try allocator.alloc(f64, dim);
    errdefer allocator.free(mean);
    @memcpy(mean, mean_in);

    const evals = try allocator.alloc(f64, k);
    errdefer allocator.free(evals);
    const evr = try allocator.alloc(f64, k);
    errdefer allocator.free(evr);
    const comps = try allocator.alloc(f64, dim * k);
    errdefer allocator.free(comps);

    for (0..k) |j| {
        const val = @max(0.0, eig.eigenvalues[j]);
        evals[j] = val;
        evr[j] = if (total_var > 0.0) val / total_var else 0.0;
        for (0..dim) |r| {
            comps[r * k + j] = eig.eigenvectors[r * dim + j];
        }
    }

    return .{
        .dim = dim,
        .n_components = k,
        .n_frames = n_frames,
        .mean = mean,
        .eigenvalues = evals,
        .explained_variance_ratio = evr,
        .components = comps,
        .allocator = allocator,
    };
}

/// Fit PCA from an OnlineCov accumulator.
pub fn fitPcaFromOnlineCov(
    allocator: std.mem.Allocator,
    acc: *const OnlineCov,
    bessel: bool,
    n_components: usize,
) !PcaResult {
    const cov = try acc.covariance(allocator, bessel);
    defer allocator.free(cov);
    return fitPcaFromMeanAndCov(allocator, acc.mean, cov, acc.dim, acc.count, n_components);
}

/// Fit PCA from a dense row-major matrix X (n_frames x dim) with device selection.
pub fn fitPcaFromMatrixWithOptions(
    allocator: std.mem.Allocator,
    data: []const f64,
    n_frames: usize,
    dim: usize,
    opts: PcaOptions,
) !PcaResult {
    if (data.len != n_frames * dim) return error.DimensionMismatch;
    if (n_frames < 2) return error.TooFewFrames;

    if (metal.shouldUseCov(n_frames, dim, opts.device)) {
        var diag: metal.Diag = .{};
        if (metal.Context.open(&diag)) |ctx_val| {
            var ctx = ctx_val;
            defer ctx.deinit();
            if (ctx.computeCovariance(allocator, data, n_frames, dim, opts.bessel, &diag)) |gpu| {
                defer allocator.free(gpu.mean);
                defer allocator.free(gpu.cov);
                return fitPcaFromMeanAndCov(allocator, gpu.mean, gpu.cov, dim, n_frames, opts.n_components);
            } else |err| {
                if (opts.device == .metal) return err;
            }
        } else |err| {
            if (opts.device == .metal) return err;
        }
    } else if (opts.device == .metal and !metal.enabled) {
        return error.MetalUnavailable;
    } else if (cuda.shouldUseCov(n_frames, dim, opts.device)) {
        var diag: cuda.Diag = .{};
        if (cuda.Context.open(&diag)) |ctx_val| {
            var ctx = ctx_val;
            defer ctx.deinit();
            if (ctx.computeCovariance(allocator, data, n_frames, dim, opts.bessel, &diag)) |gpu| {
                defer allocator.free(gpu.mean);
                defer allocator.free(gpu.cov);
                return fitPcaFromMeanAndCov(allocator, gpu.mean, gpu.cov, dim, n_frames, opts.n_components);
            } else |err| {
                if (opts.device == .cuda) return err;
            }
        } else |err| {
            if (opts.device == .cuda) return err;
        }
    } else if (opts.device == .cuda and !cuda.enabled) {
        return error.CudaUnavailable;
    }

    var acc = try OnlineCov.init(allocator, dim);
    defer acc.deinit();
    for (0..n_frames) |t| {
        acc.push(data[t * dim .. (t + 1) * dim]);
    }
    return fitPcaFromOnlineCov(allocator, &acc, opts.bessel, opts.n_components);
}

/// Fit PCA from a dense row-major matrix X (n_frames x dim).
pub fn fitPcaFromMatrix(
    allocator: std.mem.Allocator,
    data: []const f64,
    n_frames: usize,
    dim: usize,
    bessel: bool,
    n_components: usize,
) !PcaResult {
    return fitPcaFromMatrixWithOptions(allocator, data, n_frames, dim, .{
        .bessel = bessel,
        .n_components = n_components,
        .device = .auto,
    });
}

/// Fit reversible or non-reversible TICA from precomputed CovSummary.
pub fn fitTicaFromCov(
    allocator: std.mem.Allocator,
    cov: *const CovSummary,
    opts: TicaOptions,
) !TicaResult {
    const d = cov.dim;

    // Determine effective eigenvalue cutoff for C00.
    const reg_c00 = try linalg.regularizeCovariance(allocator, cov.c00, d, opts.reg);
    defer allocator.free(reg_c00);

    var eff_eps = opts.epsilon;
    if (opts.relative_eps) {
        var e_tmp = try linalg.eighSymmetric(allocator, reg_c00, d);
        defer e_tmp.deinit();
        if (e_tmp.eigenvalues.len > 0 and e_tmp.eigenvalues[0] > 0.0) {
            eff_eps = opts.epsilon * e_tmp.eigenvalues[0];
        }
    }

    var w0 = try linalg.symmetricInvSqrt(allocator, cov.c00, d, eff_eps, opts.reg);
    defer w0.deinit();

    const r0 = w0.rank;
    if (r0 == 0) return error.RankDeficient;

    const mean0_copy = try allocator.alloc(f64, d);
    errdefer allocator.free(mean0_copy);
    @memcpy(mean0_copy, cov.mean0);
    const mean1_copy = try allocator.alloc(f64, d);
    errdefer allocator.free(mean1_copy);
    @memcpy(mean1_copy, cov.mean1);

    if (opts.reversible) {
        // K = W0^T * C01 * W0  (r0 x r0 symmetric)
        const tmp = try allocator.alloc(f64, d * r0);
        defer allocator.free(tmp);
        linalg.matMul(cov.c01, w0.matrix, tmp, d, d, r0);

        const k_mat = try allocator.alloc(f64, r0 * r0);
        defer allocator.free(k_mat);
        linalg.matMulATB(w0.matrix, tmp, k_mat, r0, d, r0);

        var eig_k = try linalg.eighSymmetric(allocator, k_mat, r0);
        defer eig_k.deinit();

        // Sort descending by eigenvalue (reversible TICA convention for slow modes).
        // Already sorted descending by eighSymmetric.
        const sing = try allocator.alloc(f64, r0);
        errdefer allocator.free(sing);
        for (0..r0) |i| {
            sing[i] = @abs(eig_k.eigenvalues[i]);
        }
        // Sort singular values descending for VAMP-2 top-k computation.
        std.mem.sort(f64, sing, {}, std.sort.desc(f64));

        const vamp_k = if (opts.vamp_dim == 0 or opts.vamp_dim > r0) r0 else opts.vamp_dim;
        var vamp2_nonconst: f64 = 0.0;
        for (0..vamp_k) |i| vamp2_nonconst += sing[i] * sing[i];

        const nc = if (opts.n_components == 0 or opts.n_components > r0) r0 else opts.n_components;
        const evals = try allocator.alloc(f64, nc);
        errdefer allocator.free(evals);
        const ts = try allocator.alloc(f64, nc);
        errdefer allocator.free(ts);
        const comps = try allocator.alloc(f64, d * nc);
        errdefer allocator.free(comps);

        for (0..nc) |j| {
            const ev = eig_k.eigenvalues[j];
            evals[j] = ev;
            ts[j] = impliedTimescale(ev, opts.lag);
        }

        // W = W0 * V_nc (dim x nc)
        const v_nc = try allocator.alloc(f64, r0 * nc);
        defer allocator.free(v_nc);
        for (0..r0) |r| {
            for (0..nc) |c| {
                v_nc[r * nc + c] = eig_k.eigenvectors[r * r0 + c];
            }
        }
        linalg.matMul(w0.matrix, v_nc, comps, d, r0, nc);

        return .{
            .dim = d,
            .rank = r0,
            .n_components = nc,
            .lag = opts.lag,
            .reversible = true,
            .pair_count = cov.pair_count,
            .mean0 = mean0_copy,
            .mean1 = mean1_copy,
            .eigenvalues = evals,
            .singular_values = sing,
            .timescales = ts,
            .components = comps,
            .vamp2_nonconst = vamp2_nonconst,
            .vamp2 = 1.0 + vamp2_nonconst,
            .allocator = allocator,
        };
    } else {
        // Non-reversible TICA / VAMP via SVD of K = C00^{-1/2} C01 C11^{-1/2}.
        var eff_eps1 = opts.epsilon;
        if (opts.relative_eps) {
            const reg_c11 = try linalg.regularizeCovariance(allocator, cov.c11, d, opts.reg);
            defer allocator.free(reg_c11);
            var e_tmp = try linalg.eighSymmetric(allocator, reg_c11, d);
            defer e_tmp.deinit();
            if (e_tmp.eigenvalues.len > 0 and e_tmp.eigenvalues[0] > 0.0) {
                eff_eps1 = opts.epsilon * e_tmp.eigenvalues[0];
            }
        }
        var w1 = try linalg.symmetricInvSqrt(allocator, cov.c11, d, eff_eps1, opts.reg);
        defer w1.deinit();
        const r1 = w1.rank;
        if (r1 == 0) return error.RankDeficient;

        const tmp = try allocator.alloc(f64, d * r1);
        defer allocator.free(tmp);
        linalg.matMul(cov.c01, w1.matrix, tmp, d, d, r1);

        const k_mat = try allocator.alloc(f64, r0 * r1);
        defer allocator.free(k_mat);
        linalg.matMulATB(w0.matrix, tmp, k_mat, r0, d, r1);

        var svd = try linalg.svdJacobi(allocator, k_mat, r0, r1);
        defer svd.deinit();

        const r_min = svd.k;
        const sing = try allocator.alloc(f64, r_min);
        errdefer allocator.free(sing);
        @memcpy(sing, svd.singular_values);

        const vamp_k = if (opts.vamp_dim == 0 or opts.vamp_dim > r_min) r_min else opts.vamp_dim;
        var vamp2_nonconst: f64 = 0.0;
        for (0..vamp_k) |i| vamp2_nonconst += sing[i] * sing[i];

        const nc = if (opts.n_components == 0 or opts.n_components > r_min) r_min else opts.n_components;
        const evals = try allocator.alloc(f64, nc);
        errdefer allocator.free(evals);
        const ts = try allocator.alloc(f64, nc);
        errdefer allocator.free(ts);
        const comps = try allocator.alloc(f64, d * nc);
        errdefer allocator.free(comps);

        for (0..nc) |j| {
            evals[j] = sing[j];
            ts[j] = impliedTimescale(sing[j], opts.lag);
        }

        // Left projection vectors W = W0 * U_nc
        const u_nc = try allocator.alloc(f64, r0 * nc);
        defer allocator.free(u_nc);
        for (0..r0) |r| {
            for (0..nc) |c| {
                u_nc[r * nc + c] = svd.u[r * r_min + c];
            }
        }
        linalg.matMul(w0.matrix, u_nc, comps, d, r0, nc);

        return .{
            .dim = d,
            .rank = r_min,
            .n_components = nc,
            .lag = opts.lag,
            .reversible = false,
            .pair_count = cov.pair_count,
            .mean0 = mean0_copy,
            .mean1 = mean1_copy,
            .eigenvalues = evals,
            .singular_values = sing,
            .timescales = ts,
            .components = comps,
            .vamp2_nonconst = vamp2_nonconst,
            .vamp2 = 1.0 + vamp2_nonconst,
            .allocator = allocator,
        };
    }
}

/// Fit TICA from a dense row-major matrix X (n_frames x dim), optionally reusing a Metal context.
pub fn fitTicaFromMatrixWithContext(
    allocator: std.mem.Allocator,
    data: []const f64,
    n_frames: usize,
    dim: usize,
    opts: TicaOptions,
    ctx_opt: ?*const metal.Context,
) !TicaResult {
    return fitTicaFromMatrixWithContexts(allocator, data, n_frames, dim, opts, ctx_opt, null);
}

/// Fit TICA from a dense row-major matrix X (n_frames x dim), optionally reusing a Metal or CUDA context.
pub fn fitTicaFromMatrixWithContexts(
    allocator: std.mem.Allocator,
    data: []const f64,
    n_frames: usize,
    dim: usize,
    opts: TicaOptions,
    ctx_opt: ?*const metal.Context,
    cuda_ctx_opt: ?*const cuda.Context,
) !TicaResult {
    if (data.len != n_frames * dim) return error.DimensionMismatch;
    if (n_frames <= opts.lag + 1) return error.TooFewFrames;

    if (metal.shouldUseCov(n_frames - opts.lag, dim, opts.device)) {
        var diag: metal.Diag = .{};
        var owned_ctx: ?metal.Context = null;
        defer if (owned_ctx) |*c| c.deinit();

        const ctx_ptr: ?*const metal.Context = if (ctx_opt) |c| c else blk: {
            if (metal.Context.open(&diag)) |c| {
                owned_ctx = c;
                break :blk &owned_ctx.?;
            } else |err| {
                if (opts.device == .metal) return err;
                break :blk null;
            }
        };

        if (ctx_ptr) |ctx| {
            if (ctx.computeLaggedCov(allocator, data, n_frames, dim, opts.lag, opts.reversible, opts.bessel, &diag)) |gpu| {
                var cov = CovSummary{
                    .dim = dim,
                    .pair_count = gpu.pair_count,
                    .reversible = opts.reversible,
                    .mean0 = gpu.mean0,
                    .mean1 = gpu.mean1,
                    .c00 = gpu.c00,
                    .c11 = gpu.c11,
                    .c01 = gpu.c01,
                    .allocator = allocator,
                };
                defer cov.deinit();
                return fitTicaFromCov(allocator, &cov, opts);
            } else |err| {
                if (opts.device == .metal) return err;
            }
        }
    } else if (opts.device == .metal and !metal.enabled) {
        return error.MetalUnavailable;
    } else if (cuda.shouldUseCov(n_frames - opts.lag, dim, opts.device)) {
        var diag: cuda.Diag = .{};
        var owned_ctx: ?cuda.Context = null;
        defer if (owned_ctx) |*c| c.deinit();

        const ctx_ptr: ?*const cuda.Context = if (cuda_ctx_opt) |c| c else blk: {
            if (cuda.Context.open(&diag)) |c| {
                owned_ctx = c;
                break :blk &owned_ctx.?;
            } else |err| {
                if (opts.device == .cuda) return err;
                break :blk null;
            }
        };

        if (ctx_ptr) |ctx| {
            if (ctx.computeLaggedCov(allocator, data, n_frames, dim, opts.lag, opts.reversible, opts.bessel, &diag)) |gpu| {
                var cov = CovSummary{
                    .dim = dim,
                    .pair_count = gpu.pair_count,
                    .reversible = opts.reversible,
                    .mean0 = gpu.mean0,
                    .mean1 = gpu.mean1,
                    .c00 = gpu.c00,
                    .c11 = gpu.c11,
                    .c01 = gpu.c01,
                    .allocator = allocator,
                };
                defer cov.deinit();
                return fitTicaFromCov(allocator, &cov, opts);
            } else |err| {
                if (opts.device == .cuda) return err;
            }
        }
    } else if (opts.device == .cuda and !cuda.enabled) {
        return error.CudaUnavailable;
    }

    var acc = try LaggedCovAccumulator.init(allocator, dim, opts.lag);
    defer acc.deinit();
    for (0..n_frames) |t| {
        acc.push(data[t * dim .. (t + 1) * dim]);
    }

    var cov = try acc.finalize(allocator, opts.reversible, opts.bessel);
    defer cov.deinit();
    return fitTicaFromCov(allocator, &cov, opts);
}

/// Fit TICA from a dense row-major matrix X (n_frames x dim).
pub fn fitTicaFromMatrix(
    allocator: std.mem.Allocator,
    data: []const f64,
    n_frames: usize,
    dim: usize,
    opts: TicaOptions,
) !TicaResult {
    return fitTicaFromMatrixWithContext(allocator, data, n_frames, dim, opts, null);
}

/// Project feature matrix X (n_frames x dim) using mean (dim) and components (dim x n_comp).
/// Returns row-major matrix (n_frames x n_comp). Caller owns slice.
pub fn projectMatrix(
    allocator: std.mem.Allocator,
    data: []const f64,
    n_frames: usize,
    dim: usize,
    mean: []const f64,
    components: []const f64,
    n_comp: usize,
) ![]f64 {
    if (data.len != n_frames * dim or mean.len != dim or components.len != dim * n_comp) {
        return error.DimensionMismatch;
    }
    const out = try allocator.alloc(f64, n_frames * n_comp);
    @memset(out, 0.0);

    for (0..n_frames) |t| {
        const row = data[t * dim .. (t + 1) * dim];
        const dst = out[t * n_comp .. (t + 1) * n_comp];
        for (0..dim) |i| {
            const centered = row[i] - mean[i];
            if (centered == 0.0) continue;
            for (0..n_comp) |j| {
                dst[j] += centered * components[i * n_comp + j];
            }
        }
    }
    return out;
}

pub fn impliedTimescale(eigenvalue: f64, lag: usize) f64 {
    const a = @abs(eigenvalue);
    if (a <= 0.0) return 0.0;
    if (a >= 1.0) return std.math.inf(f64);
    return -@as(f64, @floatFromInt(lag)) / @log(a);
}

// ============================================================================
// Tests
// ============================================================================

test "OnlineCov matches direct batch covariance with large offset" {
    const allocator = std.testing.allocator;
    const pts = [_]f64{
        1e6 + 1.0, 2e6 + 2.0,
        1e6 + 2.0, 2e6 + 4.0,
        1e6 + 3.0, 2e6 + 5.0,
        1e6 + 4.0, 2e6 + 4.0,
        1e6 + 5.0, 2e6 + 5.0,
    };
    var acc = try OnlineCov.init(allocator, 2);
    defer acc.deinit();
    for (0..5) |i| acc.push(pts[i * 2 .. (i + 1) * 2]);

    const cov = try acc.covariance(allocator, true);
    defer allocator.free(cov);

    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cov[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), cov[1], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), cov[2], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), cov[3], 1e-9);
}

test "TICA separates slow AR(1) mode from fast mode" {
    const allocator = std.testing.allocator;
    const n_frames: usize = 2000;
    var data = try allocator.alloc(f64, n_frames * 2);
    defer allocator.free(data);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    var s: f64 = 0.0;
    var f: f64 = 0.0;
    for (0..n_frames) |t| {
        s = 0.95 * s + rng.floatNorm(f64) * 0.2;
        f = 0.10 * f + rng.floatNorm(f64) * 1.0;
        // Mix axes slightly
        data[t * 2 + 0] = 0.8 * s + 0.6 * f;
        data[t * 2 + 1] = -0.6 * s + 0.8 * f;
    }

    var res = try fitTicaFromMatrix(allocator, data, n_frames, 2, .{
        .lag = 1,
        .reversible = true,
    });
    defer res.deinit();

    try std.testing.expect(res.eigenvalues[0] > 0.85);
    try std.testing.expect(res.eigenvalues[1] < 0.25);
    try std.testing.expect(res.vamp2 > 1.7);
    try std.testing.expect(res.timescales[0] > res.timescales[1]);
}

test "TICA non-reversible VAMP-2 is finite and non-negative" {
    const allocator = std.testing.allocator;
    const n_frames: usize = 400;
    var data = try allocator.alloc(f64, n_frames * 3);
    defer allocator.free(data);

    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    var x: f64 = 0.0;
    var y: f64 = 0.0;
    for (0..n_frames) |t| {
        const nx = 0.8 * x - 0.3 * y + 0.2 * rng.floatNorm(f64);
        const ny = 0.3 * x + 0.8 * y + 0.2 * rng.floatNorm(f64);
        x = nx;
        y = ny;
        data[t * 3 + 0] = x;
        data[t * 3 + 1] = y;
        data[t * 3 + 2] = rng.floatNorm(f64);
    }

    var res = try fitTicaFromMatrix(allocator, data, n_frames, 3, .{
        .lag = 2,
        .reversible = false,
    });
    defer res.deinit();

    try std.testing.expect(res.vamp2_nonconst >= 0.0);
    try std.testing.expect(res.vamp2 >= 1.0);
    try std.testing.expect(res.eigenvalues[0] >= res.eigenvalues[1]);
}
