//! Linear algebra routines in f64 for dynamics and dimensionality reduction.
//!
//! Includes:
//! - Symmetric eigendecomposition via Householder tridiagonalization and
//!   implicit QR iteration with Wilkinson shifts.
//! - Symmetric whitening C(0)^{-1/2} with optional Tikhonov or Ledoit-Wolf
//!   shrinkage.
//! - Thin SVD via one-sided Jacobi orthogonalization.
//! - Linear system solver (Gaussian elimination with partial pivoting).
//! - Ranking and Spearman correlation helpers for ManiProt analysis.

const std = @import("std");

pub const EighResult = struct {
    /// Eigenvalues sorted in descending order (length n).
    eigenvalues: []f64,
    /// Eigenvectors stored row-major as (n x n), where column j is the
    /// eigenvector for eigenvalues[j]: eigenvectors[row * n + col].
    eigenvectors: []f64,
    n: usize,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *EighResult) void {
        self.allocator.free(self.eigenvalues);
        self.allocator.free(self.eigenvectors);
    }
};

pub const SvdResult = struct {
    /// Singular values sorted in descending order (length min(m, n)).
    singular_values: []f64,
    /// Left singular vectors U stored row-major (m x k), k = min(m, n).
    u: []f64,
    /// Right singular vectors V stored row-major (n x k), k = min(m, n).
    v: []f64,
    m: usize,
    n: usize,
    k: usize,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *SvdResult) void {
        self.allocator.free(self.singular_values);
        self.allocator.free(self.u);
        self.allocator.free(self.v);
    }
};

pub const Regularization = union(enum) {
    none,
    /// Add `lambda` to the diagonal of C(0).
    tikhonov: f64,
    /// Shrink toward scaled identity: (1 - alpha) * C(0) + alpha * (tr(C)/d) * I.
    ledoit_wolf_fixed: f64,
};

pub const WhiteningResult = struct {
    /// Whitening matrix C(0)^{-1/2} stored row-major (d x rank).
    /// Columns are scaled eigenvectors U_r * diag(lam_r^{-1/2}).
    matrix: []f64,
    /// Kept eigenvalues of regularized C(0) in descending order (length rank).
    kept_eigenvalues: []f64,
    /// Original dimension d.
    dim: usize,
    /// Effective rank (number of retained modes).
    rank: usize,
    /// Applied shrinkage alpha (0 for none/tikhonov).
    shrinkage: f64,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *WhiteningResult) void {
        self.allocator.free(self.matrix);
        self.allocator.free(self.kept_eigenvalues);
    }
};

/// Compute eigenvalues and eigenvectors of a real symmetric (n x n) matrix
/// stored in row-major order. Returns eigenvalues in descending order and
/// orthonormal eigenvectors as columns of `eigenvectors` (row-major).
///
/// Algorithm: Householder reduction to symmetric tridiagonal form followed by
/// implicit symmetric QR iteration with Wilkinson shifts (Golub & Van Loan,
/// Algorithm 8.3.1 / TQL2).
pub fn eighSymmetric(
    allocator: std.mem.Allocator,
    matrix: []const f64,
    n: usize,
) !EighResult {
    if (matrix.len != n * n) return error.DimensionMismatch;

    const evals = try allocator.alloc(f64, n);
    errdefer allocator.free(evals);
    const evecs = try allocator.alloc(f64, n * n);
    errdefer allocator.free(evecs);

    if (n == 0) {
        return .{ .eigenvalues = evals, .eigenvectors = evecs, .n = 0, .allocator = allocator };
    }

    // Copy symmetrized input into evecs (Z in TRED2).
    for (0..n) |i| {
        evecs[i * n + i] = matrix[i * n + i];
        for (i + 1..n) |j| {
            const sym = 0.5 * (matrix[i * n + j] + matrix[j * n + i]);
            evecs[i * n + j] = sym;
            evecs[j * n + i] = sym;
        }
    }

    if (n == 1) {
        evals[0] = evecs[0];
        evecs[0] = 1.0;
        return .{ .eigenvalues = evals, .eigenvectors = evecs, .n = 1, .allocator = allocator };
    }

    const e = try allocator.alloc(f64, n);
    defer allocator.free(e);
    @memset(e, 0.0);

    // --- Step 1: Householder tridiagonalization (TRED2) ---
    var ii: usize = n - 1;
    while (ii > 0) : (ii -= 1) {
        const l = ii - 1;
        var h: f64 = 0.0;
        var scale: f64 = 0.0;

        if (l > 0) {
            for (0..l + 1) |k| {
                scale += @abs(evecs[ii * n + k]);
            }
            if (scale == 0.0) {
                e[ii] = evecs[ii * n + l];
            } else {
                for (0..l + 1) |k| {
                    evecs[ii * n + k] /= scale;
                    h += evecs[ii * n + k] * evecs[ii * n + k];
                }
                var f = evecs[ii * n + l];
                const g = if (f >= 0.0) -@sqrt(h) else @sqrt(h);
                e[ii] = scale * g;
                h -= f * g;
                evecs[ii * n + l] = f - g;
                f = 0.0;
                for (0..l + 1) |j| {
                    evecs[j * n + ii] = evecs[ii * n + j] / h;
                    var g2: f64 = 0.0;
                    for (0..j + 1) |k| {
                        g2 += evecs[j * n + k] * evecs[ii * n + k];
                    }
                    for (j + 1..l + 1) |k| {
                        g2 += evecs[k * n + j] * evecs[ii * n + k];
                    }
                    e[j] = g2 / h;
                    f += e[j] * evecs[ii * n + j];
                }
                const hh = f / (h + h);
                for (0..l + 1) |j| {
                    f = evecs[ii * n + j];
                    const g2 = e[j] - hh * f;
                    e[j] = g2;
                    for (0..j + 1) |k| {
                        evecs[j * n + k] -= (f * e[k] + g2 * evecs[ii * n + k]);
                    }
                }
            }
        } else {
            e[ii] = evecs[ii * n + l];
        }
        evals[ii] = h;
    }

    evals[0] = 0.0;
    e[0] = 0.0;

    // Accumulate orthogonal transformations in evecs.
    for (0..n) |i| {
        if (evals[i] != 0.0) {
            for (0..i) |j| {
                var g: f64 = 0.0;
                for (0..i) |k| {
                    g += evecs[i * n + k] * evecs[k * n + j];
                }
                for (0..i) |k| {
                    evecs[k * n + j] -= g * evecs[k * n + i];
                }
            }
        }
        evals[i] = evecs[i * n + i];
        evecs[i * n + i] = 1.0;
        for (0..i) |j| {
            evecs[j * n + i] = 0.0;
            evecs[i * n + j] = 0.0;
        }
    }

    // --- Step 2: Implicit QL algorithm with Wilkinson shifts (TQL2) ---
    for (1..n) |i| {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    var f_shift: f64 = 0.0;
    var tst1: f64 = 0.0;
    const eps: f64 = std.math.floatEps(f64);

    for (0..n) |l| {
        tst1 = @max(tst1, @abs(evals[l]) + @abs(e[l]));
        var m = l;
        while (m < n) : (m += 1) {
            if (@abs(e[m]) <= eps * tst1) break;
        }
        if (m == n) m = n - 1;

        if (m > l) {
            var iter: usize = 0;
            while (true) {
                if (iter >= 60 * n) return error.ConvergenceFailure;
                iter += 1;

                // Compute implicit Wilkinson shift.
                var g = evals[l];
                var p = (evals[l + 1] - g) / (2.0 * e[l]);
                var r = std.math.hypot(p, 1.0);
                if (p < 0.0) r = -r;
                evals[l] = e[l] / (p + r);
                evals[l + 1] = e[l] * (p + r);
                const dl1 = evals[l + 1];
                var h = g - evals[l];
                for (l + 2..n) |i| {
                    evals[i] -= h;
                }
                f_shift += h;

                // Implicit QL transformation.
                p = evals[m];
                var c: f64 = 1.0;
                var c2: f64 = c;
                var c3: f64 = c;
                const el1 = e[l + 1];
                var s: f64 = 0.0;
                var s2: f64 = 0.0;

                var i = m;
                while (i > l) {
                    i -= 1;
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = std.math.hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * evals[i] - s * g;
                    evals[i + 1] = h + s * (c * g + s * evals[i]);

                    // Accumulate eigenvector rotations.
                    for (0..n) |k| {
                        h = evecs[k * n + (i + 1)];
                        evecs[k * n + (i + 1)] = s * evecs[k * n + i] + c * h;
                        evecs[k * n + i] = c * evecs[k * n + i] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                evals[l] = c * p;

                if (@abs(e[l]) <= eps * tst1) break;
            }
        }
        evals[l] += f_shift;
        e[l] = 0.0;
    }

    // --- Step 3: Sort eigenvalues descending (and permute columns of evecs) ---
    for (0..n) |i| {
        var max_idx = i;
        var max_val = evals[i];
        for (i + 1..n) |j| {
            if (evals[j] > max_val) {
                max_val = evals[j];
                max_idx = j;
            }
        }
        if (max_idx != i) {
            evals[max_idx] = evals[i];
            evals[i] = max_val;
            for (0..n) |r| {
                const tmp = evecs[r * n + i];
                evecs[r * n + i] = evecs[r * n + max_idx];
                evecs[r * n + max_idx] = tmp;
            }
        }
    }

    return .{
        .eigenvalues = evals,
        .eigenvectors = evecs,
        .n = n,
        .allocator = allocator,
    };
}

/// Apply Tikhonov or fixed Ledoit-Wolf shrinkage to a symmetric covariance matrix.
/// Returns a newly allocated regularized copy.
pub fn regularizeCovariance(
    allocator: std.mem.Allocator,
    cov: []const f64,
    dim: usize,
    reg: Regularization,
) ![]f64 {
    if (cov.len != dim * dim) return error.DimensionMismatch;
    const out = try allocator.alloc(f64, dim * dim);
    @memcpy(out, cov);

    switch (reg) {
        .none => {},
        .tikhonov => |lambda| {
            for (0..dim) |i| {
                out[i * dim + i] += lambda;
            }
        },
        .ledoit_wolf_fixed => |alpha_raw| {
            const alpha = std.math.clamp(alpha_raw, 0.0, 1.0);
            var trace: f64 = 0.0;
            for (0..dim) |i| {
                trace += cov[i * dim + i];
            }
            const mu = if (dim > 0) trace / @as(f64, @floatFromInt(dim)) else 0.0;
            const one_minus = 1.0 - alpha;
            for (0..dim) |i| {
                for (0..dim) |j| {
                    out[i * dim + j] = one_minus * cov[i * dim + j];
                }
                out[i * dim + i] += alpha * mu;
            }
        },
    }

    return out;
}

/// Estimate the Ledoit-Wolf (2004) optimal shrinkage intensity alpha in [0, 1]
/// for centered data matrix `centered` (n_samples x dim, row-major) with sample
/// covariance `cov = (1 / n_samples) * X^T X`.
pub fn estimateLedoitWolfShrinkage(
    centered: []const f64,
    n_samples: usize,
    dim: usize,
    cov: []const f64,
) f64 {
    if (n_samples < 2 or dim == 0) return 0.0;

    const n_f: f64 = @floatFromInt(n_samples);
    const d_f: f64 = @floatFromInt(dim);

    var trace: f64 = 0.0;
    for (0..dim) |i| trace += cov[i * dim + i];
    const mu = trace / d_f;

    // delta^2 = ||S - mu I||_F^2 / d
    var delta_sq: f64 = 0.0;
    for (0..dim) |i| {
        for (0..dim) |j| {
            const target = if (i == j) mu else 0.0;
            const diff = cov[i * dim + j] - target;
            delta_sq += diff * diff;
        }
    }
    if (delta_sq == 0.0) return 0.0;

    // beta_hat^2 = (1 / n^2) sum_t ||x_t x_t^T - S||_F^2
    //            = (1 / n^2) sum_t (||x_t||^4 - 2 x_t^T S x_t + ||S||_F^2)
    // Using exact expanded form avoids O(n * d^2) temporary storage.
    var beta_sum: f64 = 0.0;
    var cov_fro_sq: f64 = 0.0;
    for (cov) |v| cov_fro_sq += v * v;

    for (0..n_samples) |t| {
        const row = centered[t * dim .. (t + 1) * dim];
        var norm_sq: f64 = 0.0;
        for (row) |v| norm_sq += v * v;

        var quad: f64 = 0.0;
        for (0..dim) |i| {
            const ri = row[i];
            if (ri == 0.0) continue;
            var acc: f64 = 0.0;
            for (0..dim) |j| {
                acc += cov[i * dim + j] * row[j];
            }
            quad += ri * acc;
        }

        const term = norm_sq * norm_sq - 2.0 * quad + cov_fro_sq;
        beta_sum += term;
    }

    const beta_sq = @max(0.0, beta_sum / (n_f * n_f));
    const alpha = beta_sq / delta_sq;
    return std.math.clamp(alpha, 0.0, 1.0);
}

/// Compute symmetric whitening matrix C(0)^{-1/2} of shape (dim x rank).
/// Retains all eigenmodes with eigenvalue > eps.
/// If `max_eval_rel_eps` is true, threshold is `eps * max_eval` (matches deeptime
/// / relative numerical rank cutoff).
pub fn symmetricInvSqrt(
    allocator: std.mem.Allocator,
    cov: []const f64,
    dim: usize,
    eps: f64,
    reg: Regularization,
) !WhiteningResult {
    const reg_cov = try regularizeCovariance(allocator, cov, dim, reg);
    defer allocator.free(reg_cov);

    var eig = try eighSymmetric(allocator, reg_cov, dim);
    defer eig.deinit();

    var rank: usize = 0;
    for (eig.eigenvalues) |ev| {
        if (ev > eps) rank += 1;
    }

    const w_mat = try allocator.alloc(f64, dim * rank);
    errdefer allocator.free(w_mat);
    const kept = try allocator.alloc(f64, rank);
    errdefer allocator.free(kept);

    var col_out: usize = 0;
    for (eig.eigenvalues, 0..) |ev, col| {
        if (ev <= eps) continue;
        const inv_sqrt = 1.0 / @sqrt(ev);
        kept[col_out] = ev;
        for (0..dim) |r| {
            w_mat[r * rank + col_out] = eig.eigenvectors[r * dim + col] * inv_sqrt;
        }
        col_out += 1;
    }

    const shrinkage: f64 = switch (reg) {
        .ledoit_wolf_fixed => |a| std.math.clamp(a, 0.0, 1.0),
        else => 0.0,
    };

    return .{
        .matrix = w_mat,
        .kept_eigenvalues = kept,
        .dim = dim,
        .rank = rank,
        .shrinkage = shrinkage,
        .allocator = allocator,
    };
}

/// Matrix multiply C = A * B where A is (m x k), B is (k x n), C is (m x n),
/// all row-major.
pub fn matMul(
    a: []const f64,
    b: []const f64,
    c: []f64,
    m: usize,
    k: usize,
    n: usize,
) void {
    std.debug.assert(a.len == m * k);
    std.debug.assert(b.len == k * n);
    std.debug.assert(c.len == m * n);
    @memset(c, 0.0);

    for (0..m) |i| {
        for (0..k) |p| {
            const a_ip = a[i * k + p];
            if (a_ip == 0.0) continue;
            for (0..n) |j| {
                c[i * n + j] += a_ip * b[p * n + j];
            }
        }
    }
}

/// Matrix multiply C = A^T * B where A is (k x m), B is (k x n), C is (m x n),
/// all row-major.
pub fn matMulATB(
    a: []const f64,
    b: []const f64,
    c: []f64,
    m: usize,
    k: usize,
    n: usize,
) void {
    std.debug.assert(a.len == k * m);
    std.debug.assert(b.len == k * n);
    std.debug.assert(c.len == m * n);
    @memset(c, 0.0);

    for (0..k) |p| {
        for (0..m) |i| {
            const a_pi = a[p * m + i];
            if (a_pi == 0.0) continue;
            for (0..n) |j| {
                c[i * n + j] += a_pi * b[p * n + j];
            }
        }
    }
}

/// Thin SVD of A (m x n, row-major) using one-sided Jacobi orthogonalization.
/// If m < n, computes SVD of A^T and swaps U and V so the working matrix always
/// has rows >= cols.
pub fn svdJacobi(
    allocator: std.mem.Allocator,
    a: []const f64,
    m: usize,
    n: usize,
) !SvdResult {
    if (a.len != m * n) return error.DimensionMismatch;

    const k = @min(m, n);
    if (k == 0) {
        return .{
            .singular_values = try allocator.alloc(f64, 0),
            .u = try allocator.alloc(f64, 0),
            .v = try allocator.alloc(f64, 0),
            .m = m,
            .n = n,
            .k = 0,
            .allocator = allocator,
        };
    }

    if (m < n) {
        const at = try allocator.alloc(f64, n * m);
        defer allocator.free(at);
        for (0..m) |i| {
            for (0..n) |j| {
                at[j * m + i] = a[i * n + j];
            }
        }
        const res_t = try svdJacobi(allocator, at, n, m);
        return .{
            .singular_values = res_t.singular_values,
            .u = res_t.v,
            .v = res_t.u,
            .m = m,
            .n = n,
            .k = k,
            .allocator = allocator,
        };
    }

    // Working copy B (m x n), will hold U * diag(sigma).
    const b = try allocator.alloc(f64, m * n);
    defer allocator.free(b);
    @memcpy(b, a);

    // Right singular vectors V (n x n), initialized to identity.
    const v = try allocator.alloc(f64, n * n);
    errdefer allocator.free(v);
    @memset(v, 0.0);
    for (0..n) |i| v[i * n + i] = 1.0;

    const tol: f64 = 1e-15;
    const max_sweeps: usize = 60;

    var sweep: usize = 0;
    while (sweep < max_sweeps) : (sweep += 1) {
        var converged = true;
        for (0..n) |p| {
            for (p + 1..n) |q| {
                var alpha: f64 = 0.0;
                var beta: f64 = 0.0;
                var gamma: f64 = 0.0;
                for (0..m) |i| {
                    const bp = b[i * n + p];
                    const bq = b[i * n + q];
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }

                const scale = @sqrt(alpha * beta);
                if (scale == 0.0 or @abs(gamma) <= tol * scale) continue;
                converged = false;

                const zeta = (beta - alpha) / (2.0 * gamma);
                const t = if (zeta >= 0.0)
                    1.0 / (zeta + std.math.hypot(1.0, zeta))
                else
                    -1.0 / (-zeta + std.math.hypot(1.0, zeta));
                const c = 1.0 / std.math.hypot(1.0, t);
                const s = c * t;

                for (0..m) |i| {
                    const bp = b[i * n + p];
                    const bq = b[i * n + q];
                    b[i * n + p] = c * bp - s * bq;
                    b[i * n + q] = s * bp + c * bq;
                }
                for (0..n) |i| {
                    const vp = v[i * n + p];
                    const vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if (converged) break;
    }

    const sigma = try allocator.alloc(f64, k);
    errdefer allocator.free(sigma);
    const u = try allocator.alloc(f64, m * k);
    errdefer allocator.free(u);

    for (0..k) |j| {
        var norm_sq: f64 = 0.0;
        for (0..m) |i| {
            const val = b[i * n + j];
            norm_sq += val * val;
        }
        const s_val = @sqrt(norm_sq);
        sigma[j] = s_val;
        if (s_val > 1e-15) {
            for (0..m) |i| {
                u[i * k + j] = b[i * n + j] / s_val;
            }
        } else {
            for (0..m) |i| u[i * k + j] = 0.0;
        }
    }

    // Sort singular values descending.
    for (0..k) |i| {
        var max_idx = i;
        var max_val = sigma[i];
        for (i + 1..k) |j| {
            if (sigma[j] > max_val) {
                max_val = sigma[j];
                max_idx = j;
            }
        }
        if (max_idx != i) {
            sigma[max_idx] = sigma[i];
            sigma[i] = max_val;
            for (0..m) |r| {
                const tmp = u[r * k + i];
                u[r * k + i] = u[r * k + max_idx];
                u[r * k + max_idx] = tmp;
            }
            for (0..n) |r| {
                const tmp = v[r * n + i];
                v[r * n + i] = v[r * n + max_idx];
                v[r * n + max_idx] = tmp;
            }
        }
    }

    return .{
        .singular_values = sigma,
        .u = u,
        .v = v,
        .m = m,
        .n = n,
        .k = k,
        .allocator = allocator,
    };
}

/// Solve dense linear system A * x = b (n x n) via Gaussian elimination with
/// partial pivoting. Does not mutate inputs. Caller owns returned slice.
pub fn solveLinear(
    allocator: std.mem.Allocator,
    a: []const f64,
    b: []const f64,
    n: usize,
) ![]f64 {
    if (a.len != n * n or b.len != n) return error.DimensionMismatch;

    const m = try allocator.alloc(f64, n * n);
    defer allocator.free(m);
    @memcpy(m, a);

    const rhs = try allocator.alloc(f64, n);
    errdefer allocator.free(rhs);
    @memcpy(rhs, b);

    for (0..n) |col| {
        var pivot_row = col;
        var max_abs = @abs(m[col * n + col]);
        for (col + 1..n) |r| {
            const val = @abs(m[r * n + col]);
            if (val > max_abs) {
                max_abs = val;
                pivot_row = r;
            }
        }
        if (max_abs <= 1e-15) return error.SingularMatrix;

        if (pivot_row != col) {
            for (col..n) |j| {
                const tmp = m[col * n + j];
                m[col * n + j] = m[pivot_row * n + j];
                m[pivot_row * n + j] = tmp;
            }
            const tmp_b = rhs[col];
            rhs[col] = rhs[pivot_row];
            rhs[pivot_row] = tmp_b;
        }

        const diag = m[col * n + col];
        for (col + 1..n) |r| {
            const factor = m[r * n + col] / diag;
            m[r * n + col] = 0.0;
            for (col + 1..n) |j| {
                m[r * n + j] -= factor * m[col * n + j];
            }
            rhs[r] -= factor * rhs[col];
        }
    }

    var i = n;
    while (i > 0) {
        i -= 1;
        var sum = rhs[i];
        for (i + 1..n) |j| {
            sum -= m[i * n + j] * rhs[j];
        }
        rhs[i] = sum / m[i * n + i];
    }

    return rhs;
}

/// Compute average-tie ranks (1-based) for `values`. Caller owns output slice.
pub fn averageRanks(
    allocator: std.mem.Allocator,
    values: []const f64,
) ![]f64 {
    const n = values.len;
    const ranks = try allocator.alloc(f64, n);
    errdefer allocator.free(ranks);
    if (n == 0) return ranks;

    const order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    for (0..n) |i| order[i] = i;

    const Ctx = struct {
        vals: []const f64,
        pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            return ctx.vals[a] < ctx.vals[b];
        }
    };
    std.mem.sort(usize, order, Ctx{ .vals = values }, Ctx.lessThan);

    var i: usize = 0;
    while (i < n) {
        var j = i + 1;
        while (j < n and values[order[j]] == values[order[i]]) : (j += 1) {}
        const avg_rank = 0.5 * (@as(f64, @floatFromInt(i + 1)) + @as(f64, @floatFromInt(j)));
        for (i..j) |k| {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }

    return ranks;
}

/// Pearson correlation coefficient between two equal-length slices.
pub fn pearsonCorrelation(a: []const f64, b: []const f64) f64 {
    std.debug.assert(a.len == b.len);
    const n = a.len;
    if (n < 2) return 0.0;

    var mean_a: f64 = 0.0;
    var mean_b: f64 = 0.0;
    for (0..n) |i| {
        mean_a += a[i];
        mean_b += b[i];
    }
    const n_f: f64 = @floatFromInt(n);
    mean_a /= n_f;
    mean_b /= n_f;

    var num: f64 = 0.0;
    var da2: f64 = 0.0;
    var db2: f64 = 0.0;
    for (0..n) |i| {
        const da = a[i] - mean_a;
        const db = b[i] - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    const denom = @sqrt(da2 * db2);
    if (denom == 0.0) return 0.0;
    return num / denom;
}

/// Spearman rank correlation coefficient between two equal-length slices.
pub fn spearmanCorrelation(
    allocator: std.mem.Allocator,
    a: []const f64,
    b: []const f64,
) !f64 {
    if (a.len != b.len) return error.DimensionMismatch;
    if (a.len < 2) return 0.0;

    const ra = try averageRanks(allocator, a);
    defer allocator.free(ra);
    const rb = try averageRanks(allocator, b);
    defer allocator.free(rb);

    return pearsonCorrelation(ra, rb);
}

// ============================================================================
// Tests
// ============================================================================

test "eighSymmetric: known 3x3 symmetric matrix" {
    const allocator = std.testing.allocator;
    const mat = [_]f64{
        4.0,  1.0, -2.0,
        1.0,  2.0, 0.0,
        -2.0, 0.0, 3.0,
    };

    var res = try eighSymmetric(allocator, &mat, 3);
    defer res.deinit();

    // Verify descending order and A * v = lambda * v for each eigenpair.
    try std.testing.expect(res.eigenvalues[0] >= res.eigenvalues[1]);
    try std.testing.expect(res.eigenvalues[1] >= res.eigenvalues[2]);

    for (0..3) |col| {
        const lam = res.eigenvalues[col];
        for (0..3) |r| {
            var av: f64 = 0.0;
            for (0..3) |c| {
                av += mat[r * 3 + c] * res.eigenvectors[c * 3 + col];
            }
            try std.testing.expectApproxEqAbs(lam * res.eigenvectors[r * 3 + col], av, 1e-12);
        }
    }

    // Verify orthonormality V^T V = I.
    for (0..3) |i| {
        for (0..3) |j| {
            var dot: f64 = 0.0;
            for (0..3) |r| {
                dot += res.eigenvectors[r * 3 + i] * res.eigenvectors[r * 3 + j];
            }
            const expected: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, dot, 1e-12);
        }
    }
}

test "eighSymmetric: degenerate eigenvalues" {
    const allocator = std.testing.allocator;
    const mat = [_]f64{
        2.0, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 5.0,
    };
    var res = try eighSymmetric(allocator, &mat, 3);
    defer res.deinit();

    try std.testing.expectApproxEqAbs(@as(f64, 5.0), res.eigenvalues[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), res.eigenvalues[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), res.eigenvalues[2], 1e-12);
}

test "symmetricInvSqrt: W^T C_reg W = I" {
    const allocator = std.testing.allocator;
    const cov = [_]f64{
        3.0, 1.0,
        1.0, 2.0,
    };
    var w = try symmetricInvSqrt(allocator, &cov, 2, 1e-12, .{ .tikhonov = 0.1 });
    defer w.deinit();

    try std.testing.expectEqual(@as(usize, 2), w.rank);

    const reg_cov = try regularizeCovariance(allocator, &cov, 2, .{ .tikhonov = 0.1 });
    defer allocator.free(reg_cov);

    var tmp: [4]f64 = undefined;
    var prod: [4]f64 = undefined;
    matMul(reg_cov, w.matrix, &tmp, 2, 2, 2);
    matMulATB(w.matrix, &tmp, &prod, 2, 2, 2);

    try std.testing.expectApproxEqAbs(@as(f64, 1.0), prod[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), prod[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), prod[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), prod[3], 1e-12);
}

test "svdJacobi: reconstruction A = U diag(s) V^T" {
    const allocator = std.testing.allocator;
    const a = [_]f64{
        1.0, 2.0,
        3.0, 4.0,
        5.0, 6.0,
    };
    var res = try svdJacobi(allocator, &a, 3, 2);
    defer res.deinit();

    try std.testing.expect(res.singular_values[0] >= res.singular_values[1]);
    for (0..3) |i| {
        for (0..2) |j| {
            var recon: f64 = 0.0;
            for (0..2) |p| {
                recon += res.u[i * 2 + p] * res.singular_values[p] * res.v[j * 2 + p];
            }
            try std.testing.expectApproxEqAbs(a[i * 2 + j], recon, 1e-12);
        }
    }
}

test "solveLinear: 3x3 system" {
    const allocator = std.testing.allocator;
    const a = [_]f64{
        2.0,  1.0,  -1.0,
        -3.0, -1.0, 2.0,
        -2.0, 1.0,  2.0,
    };
    const b = [_]f64{ 8.0, -11.0, -3.0 };
    const x = try solveLinear(allocator, &a, &b, 3);
    defer allocator.free(x);

    try std.testing.expectApproxEqAbs(@as(f64, 2.0), x[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), x[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), x[2], 1e-12);
}

test "spearmanCorrelation: monotone and reversed" {
    const allocator = std.testing.allocator;
    const a = [_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    const b = [_]f64{ 10.0, 20.0, 100.0, 200.0, 500.0 };
    const c = [_]f64{ 5.0, 4.0, 3.0, 2.0, 1.0 };

    try std.testing.expectApproxEqAbs(@as(f64, 1.0), try spearmanCorrelation(allocator, &a, &b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), try spearmanCorrelation(allocator, &a, &c), 1e-12);
}
