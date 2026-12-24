//! Markov State Model (MSM) estimation in pure Zig (f64).
//!
//! Features:
//! - Deterministic seeded k-means++ clustering.
//! - Count matrix C(tau) construction from discrete trajectories.
//! - Largest strongly connected component (Tarjan's algorithm).
//! - Reversible MLE transition matrix T and stationary distribution pi
//!   (Prinz et al. 2011 / Trendelkamp-Schroer et al. 2015 fixed-point iteration).
//! - Non-reversible MLE transition matrix T.
//! - Real eigenspectrum via symmetrized operator S = D^{1/2} T D^{-1/2}
//!   and implied timescales.
//! - Chapman-Kolmogorov (CK) consistency test.
//! - Exact Mean First Passage Time (MFPT) matrix via linear solve.

const std = @import("std");
const linalg = @import("linalg.zig");

pub const KMeansResult = struct {
    n_samples: usize,
    dim: usize,
    n_clusters: usize,
    /// Cluster centers row-major (n_clusters x dim).
    centers: []f64,
    /// Cluster assignment per sample (length n_samples).
    labels: []u32,
    /// Sum of squared distances to assigned centers.
    inertia: f64,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *KMeansResult) void {
        self.allocator.free(self.centers);
        self.allocator.free(self.labels);
    }
};

/// Deterministic seeded k-means++ clustering (Lloyd iterations after k-means++ init).
pub fn kmeansPlusPlus(
    allocator: std.mem.Allocator,
    data: []const f64,
    n_samples: usize,
    dim: usize,
    n_clusters: usize,
    max_iter: usize,
    seed: u64,
) !KMeansResult {
    if (data.len != n_samples * dim) return error.DimensionMismatch;
    if (n_clusters == 0 or n_samples == 0 or dim == 0) return error.InvalidArguments;
    if (n_clusters > n_samples) return error.TooManyClusters;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    const centers = try allocator.alloc(f64, n_clusters * dim);
    errdefer allocator.free(centers);
    const labels = try allocator.alloc(u32, n_samples);
    errdefer allocator.free(labels);
    @memset(labels, 0);

    const min_d2 = try allocator.alloc(f64, n_samples);
    defer allocator.free(min_d2);

    // Pick first center uniformly at random.
    const first = rng.uintLessThan(usize, n_samples);
    @memcpy(centers[0..dim], data[first * dim .. (first + 1) * dim]);

    for (0..n_samples) |i| {
        min_d2[i] = sqDist(data[i * dim .. (i + 1) * dim], centers[0..dim]);
    }

    // Pick remaining centers with probability proportional to D^2.
    for (1..n_clusters) |c| {
        var total: f64 = 0.0;
        for (min_d2) |d2| total += d2;

        var chosen: usize = 0;
        if (total <= 0.0) {
            chosen = rng.uintLessThan(usize, n_samples);
        } else {
            const target = rng.float(f64) * total;
            var cum: f64 = 0.0;
            chosen = n_samples - 1;
            for (0..n_samples) |i| {
                cum += min_d2[i];
                if (cum >= target) {
                    chosen = i;
                    break;
                }
            }
        }

        const dst = centers[c * dim .. (c + 1) * dim];
        @memcpy(dst, data[chosen * dim .. (chosen + 1) * dim]);

        for (0..n_samples) |i| {
            const d2 = sqDist(data[i * dim .. (i + 1) * dim], dst);
            if (d2 < min_d2[i]) min_d2[i] = d2;
        }
    }

    // Lloyd iterations.
    const sums = try allocator.alloc(f64, n_clusters * dim);
    defer allocator.free(sums);
    const counts = try allocator.alloc(usize, n_clusters);
    defer allocator.free(counts);

    var inertia: f64 = 0.0;
    for (0..max_iter) |_| {
        var changed = false;
        inertia = 0.0;
        @memset(sums, 0.0);
        @memset(counts, 0);

        for (0..n_samples) |i| {
            const row = data[i * dim .. (i + 1) * dim];
            var best_c: usize = 0;
            var best_d2 = sqDist(row, centers[0..dim]);
            for (1..n_clusters) |c| {
                const d2 = sqDist(row, centers[c * dim .. (c + 1) * dim]);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_c = c;
                }
            }
            const best_u32: u32 = @intCast(best_c);
            if (labels[i] != best_u32) {
                labels[i] = best_u32;
                changed = true;
            }
            inertia += best_d2;
            counts[best_c] += 1;
            for (0..dim) |j| {
                sums[best_c * dim + j] += row[j];
            }
        }

        for (0..n_clusters) |c| {
            if (counts[c] > 0) {
                const inv = 1.0 / @as(f64, @floatFromInt(counts[c]));
                for (0..dim) |j| {
                    centers[c * dim + j] = sums[c * dim + j] * inv;
                }
            }
        }

        if (!changed) break;
    }

    return .{
        .n_samples = n_samples,
        .dim = dim,
        .n_clusters = n_clusters,
        .centers = centers,
        .labels = labels,
        .inertia = inertia,
        .allocator = allocator,
    };
}

fn sqDist(a: []const f64, b: []const f64) f64 {
    var acc: f64 = 0.0;
    for (a, b) |x, y| {
        const d = x - y;
        acc += d * d;
    }
    return acc;
}

/// Build raw count matrix C(lag) of shape (n_states x n_states) from a single
/// discrete trajectory (sliding window count).
pub fn countMatrix(
    allocator: std.mem.Allocator,
    dtraj: []const u32,
    n_states: usize,
    lag: usize,
) ![]f64 {
    if (lag == 0) return error.InvalidLag;
    const c = try allocator.alloc(f64, n_states * n_states);
    @memset(c, 0.0);
    if (dtraj.len <= lag) return c;

    for (0..dtraj.len - lag) |t| {
        const i = dtraj[t];
        const j = dtraj[t + lag];
        if (i >= n_states or j >= n_states) return error.StateOutOfRange;
        c[@as(usize, i) * n_states + @as(usize, j)] += 1.0;
    }
    return c;
}

/// Return sorted state indices belonging to the largest strongly connected
/// component of the directed graph with edges C[i, j] > 0.
pub fn largestConnectedSet(
    allocator: std.mem.Allocator,
    counts: []const f64,
    n_states: usize,
) ![]u32 {
    if (counts.len != n_states * n_states) return error.DimensionMismatch;

    const undef: i64 = -1;
    const indices = try allocator.alloc(i64, n_states);
    defer allocator.free(indices);
    @memset(indices, undef);

    const lowlink = try allocator.alloc(i64, n_states);
    defer allocator.free(lowlink);
    @memset(lowlink, 0);

    const on_stack = try allocator.alloc(bool, n_states);
    defer allocator.free(on_stack);
    @memset(on_stack, false);

    var stack = std.ArrayList(u32).empty;
    defer stack.deinit(allocator);

    var best_scc = std.ArrayList(u32).empty;
    errdefer best_scc.deinit(allocator);

    // Iterative Tarjan DFS to avoid stack overflow on large state counts.
    const Frame = struct { v: u32, next_neighbor: usize };
    var call_stack = std.ArrayList(Frame).empty;
    defer call_stack.deinit(allocator);

    var cur_index: i64 = 0;
    for (0..n_states) |start| {
        if (indices[start] != undef) continue;

        indices[start] = cur_index;
        lowlink[start] = cur_index;
        cur_index += 1;
        try stack.append(allocator, @intCast(start));
        on_stack[start] = true;
        try call_stack.append(allocator, .{ .v = @intCast(start), .next_neighbor = 0 });

        while (call_stack.items.len > 0) {
            const top = &call_stack.items[call_stack.items.len - 1];
            const v = top.v;
            var pushed = false;

            while (top.next_neighbor < n_states) {
                const w = top.next_neighbor;
                top.next_neighbor += 1;
                if (counts[@as(usize, v) * n_states + w] <= 0.0) continue;

                if (indices[w] == undef) {
                    indices[w] = cur_index;
                    lowlink[w] = cur_index;
                    cur_index += 1;
                    try stack.append(allocator, @intCast(w));
                    on_stack[w] = true;
                    try call_stack.append(allocator, .{ .v = @intCast(w), .next_neighbor = 0 });
                    pushed = true;
                    break;
                } else if (on_stack[w]) {
                    if (indices[w] < lowlink[v]) lowlink[v] = indices[w];
                }
            }

            if (!pushed) {
                if (lowlink[v] == indices[v]) {
                    var scc = std.ArrayList(u32).empty;
                    defer scc.deinit(allocator);
                    while (true) {
                        const w = stack.pop().?;
                        on_stack[w] = false;
                        try scc.append(allocator, w);
                        if (w == v) break;
                    }
                    if (scc.items.len > best_scc.items.len) {
                        best_scc.clearRetainingCapacity();
                        try best_scc.appendSlice(allocator, scc.items);
                    }
                }
                _ = call_stack.pop();
                if (call_stack.items.len > 0) {
                    const parent = call_stack.items[call_stack.items.len - 1].v;
                    if (lowlink[v] < lowlink[parent]) lowlink[parent] = lowlink[v];
                }
            }
        }
    }

    std.mem.sort(u32, best_scc.items, {}, std.sort.asc(u32));
    return best_scc.toOwnedSlice(allocator);
}

pub const MsmOptions = struct {
    lag: usize = 1,
    reversible: bool = true,
    max_iter: usize = 10_000,
    tol: f64 = 1e-12,
};

pub const MsmResult = struct {
    n_states_total: usize,
    n_active: usize,
    lag: usize,
    reversible: bool,
    /// Sorted active state indices (length n_active).
    active_set: []u32,
    /// Active count matrix (n_active x n_active).
    count_matrix: []f64,
    /// Transition matrix T (n_active x n_active), row-stochastic.
    transition_matrix: []f64,
    /// Stationary distribution pi (length n_active), sums to 1.
    stationary_dist: []f64,
    /// Real eigenvalues of T sorted descending (for reversible MSM; length n_active).
    eigenvalues: []f64,
    /// Implied timescales -lag / ln(|lambda_i|) for i = 1..n_active-1 (length n_active - 1).
    timescales: []f64,
    /// All-pairs Mean First Passage Time matrix (n_active x n_active) in lag-step units.
    mfpt_matrix: []f64,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *MsmResult) void {
        self.allocator.free(self.active_set);
        self.allocator.free(self.count_matrix);
        self.allocator.free(self.transition_matrix);
        self.allocator.free(self.stationary_dist);
        self.allocator.free(self.eigenvalues);
        self.allocator.free(self.timescales);
        self.allocator.free(self.mfpt_matrix);
    }
};

pub const MleEstimate = struct {
    transition_matrix: []f64,
    stationary_dist: []f64,
};

/// Estimate reversible MLE transition matrix T and stationary distribution pi
/// from an irreducible count matrix C (n x n) using the Prinz et al. (2011) /
/// Trendelkamp-Schroer et al. (2015) self-consistent fixed-point iteration.
pub fn estimateReversibleMle(
    allocator: std.mem.Allocator,
    counts: []const f64,
    n: usize,
    max_iter: usize,
    tol: f64,
) !MleEstimate {
    if (counts.len != n * n) return error.DimensionMismatch;
    if (n == 0) return error.EmptyMatrix;

    const c_row = try allocator.alloc(f64, n);
    defer allocator.free(c_row);
    const sym = try allocator.alloc(f64, n * n);
    defer allocator.free(sym);

    var total_c: f64 = 0.0;
    for (0..n) |i| {
        var rs: f64 = 0.0;
        for (0..n) |j| {
            rs += counts[i * n + j];
            sym[i * n + j] = counts[i * n + j] + counts[j * n + i];
        }
        c_row[i] = rs;
        total_c += rs;
    }

    const pi = try allocator.alloc(f64, n);
    errdefer allocator.free(pi);
    const pi_new = try allocator.alloc(f64, n);
    defer allocator.free(pi_new);

    // Initialize x_i proportional to row sums (symmetric count total gives smooth start).
    const x = try allocator.alloc(f64, n);
    defer allocator.free(x);
    if (total_c <= 0.0) {
        const u = 1.0 / @as(f64, @floatFromInt(n));
        @memset(pi, u);
    } else {
        for (0..n) |i| {
            x[i] = if (c_row[i] > 0.0) c_row[i] else 1e-12;
            pi[i] = x[i] / total_c;
        }
    }

    const x_new = try allocator.alloc(f64, n);
    defer allocator.free(x_new);

    var iter: usize = 0;
    while (iter < max_iter) : (iter += 1) {
        var x_sum: f64 = 0.0;
        for (0..n) |i| {
            var acc: f64 = 0.0;
            const ci_over_xi = if (x[i] > 0.0) c_row[i] / x[i] else 0.0;
            for (0..n) |j| {
                const s_ij = sym[i * n + j];
                if (s_ij <= 0.0) continue;
                const cj_over_xj = if (x[j] > 0.0) c_row[j] / x[j] else 0.0;
                const denom = ci_over_xi + cj_over_xj;
                if (denom > 0.0) {
                    acc += s_ij / denom;
                }
            }
            x_new[i] = acc;
            x_sum += acc;
        }

        if (x_sum <= 0.0) break;
        const scale = total_c / x_sum;
        var max_diff: f64 = 0.0;
        for (0..n) |i| {
            const xi = x_new[i] * scale;
            const p_i = xi / total_c;
            const diff = @abs(p_i - pi[i]);
            if (diff > max_diff) max_diff = diff;
            x[i] = xi;
            pi[i] = p_i;
            pi_new[i] = p_i;
        }
        if (max_diff < tol) break;
    }

    const t_mat = try allocator.alloc(f64, n * n);
    errdefer allocator.free(t_mat);
    @memset(t_mat, 0.0);

    var pi_sum: f64 = 0.0;
    for (0..n) |i| {
        var row_sum: f64 = 0.0;
        const ci_over_xi = if (x[i] > 0.0) c_row[i] / x[i] else 0.0;
        for (0..n) |j| {
            const s_ij = sym[i * n + j];
            if (s_ij <= 0.0) continue;
            const cj_over_xj = if (x[j] > 0.0) c_row[j] / x[j] else 0.0;
            const denom = ci_over_xi + cj_over_xj;
            if (denom > 0.0) {
                const x_ij = s_ij / denom;
                t_mat[i * n + j] = x_ij;
                row_sum += x_ij;
            }
        }
        if (row_sum > 0.0) {
            for (0..n) |j| t_mat[i * n + j] /= row_sum;
            pi[i] = row_sum;
            pi_sum += row_sum;
        } else {
            t_mat[i * n + i] = 1.0;
        }
    }
    if (pi_sum > 0.0) {
        for (0..n) |i| pi[i] /= pi_sum;
    }

    return .{ .transition_matrix = t_mat, .stationary_dist = pi };
}

/// Estimate non-reversible MLE transition matrix T and stationary distribution pi
/// (power iteration on T^T).
pub fn estimateNonReversibleMle(
    allocator: std.mem.Allocator,
    counts: []const f64,
    n: usize,
    max_iter: usize,
    tol: f64,
) !MleEstimate {
    if (counts.len != n * n) return error.DimensionMismatch;
    const t_mat = try allocator.alloc(f64, n * n);
    errdefer allocator.free(t_mat);
    for (0..n) |i| {
        var rs: f64 = 0.0;
        for (0..n) |j| rs += counts[i * n + j];
        if (rs > 0.0) {
            for (0..n) |j| t_mat[i * n + j] = counts[i * n + j] / rs;
        } else {
            for (0..n) |j| t_mat[i * n + j] = if (i == j) 1.0 else 0.0;
        }
    }

    const pi = try allocator.alloc(f64, n);
    errdefer allocator.free(pi);
    const pi_new = try allocator.alloc(f64, n);
    defer allocator.free(pi_new);
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    @memset(pi, inv_n);

    for (0..max_iter) |_| {
        @memset(pi_new, 0.0);
        for (0..n) |i| {
            const p = pi[i];
            for (0..n) |j| {
                pi_new[j] += p * t_mat[i * n + j];
            }
        }
        var sum: f64 = 0.0;
        for (pi_new) |v| sum += v;
        var max_diff: f64 = 0.0;
        for (0..n) |i| {
            const next = if (sum > 0.0) pi_new[i] / sum else inv_n;
            const d = @abs(next - pi[i]);
            if (d > max_diff) max_diff = d;
            pi[i] = next;
        }
        if (max_diff < tol) break;
    }

    return .{ .transition_matrix = t_mat, .stationary_dist = pi };
}

/// Compute all-pairs Mean First Passage Time matrix MFPT[i, j] (in units of lag)
/// by solving (I - T_{j^c, j^c}) m = 1 for each target state j.
pub fn computeMfptMatrix(
    allocator: std.mem.Allocator,
    t_mat: []const f64,
    n: usize,
    lag: usize,
) ![]f64 {
    if (t_mat.len != n * n) return error.DimensionMismatch;
    const mfpt = try allocator.alloc(f64, n * n);
    errdefer allocator.free(mfpt);
    @memset(mfpt, 0.0);

    if (n <= 1) return mfpt;

    const m = n - 1;
    const a = try allocator.alloc(f64, m * m);
    defer allocator.free(a);
    const b = try allocator.alloc(f64, m);
    defer allocator.free(b);
    @memset(b, @as(f64, @floatFromInt(lag)));

    for (0..n) |target| {
        var r_out: usize = 0;
        for (0..n) |i| {
            if (i == target) continue;
            var c_out: usize = 0;
            for (0..n) |j| {
                if (j == target) continue;
                const ident: f64 = if (i == j) 1.0 else 0.0;
                a[r_out * m + c_out] = ident - t_mat[i * n + j];
                c_out += 1;
            }
            r_out += 1;
        }
        const sol = linalg.solveLinear(allocator, a, b, m) catch {
            // If reducible for this target, leave inf for unreachable states.
            for (0..n) |i| {
                if (i != target) mfpt[i * n + target] = std.math.inf(f64);
            }
            continue;
        };
        defer allocator.free(sol);

        var idx: usize = 0;
        for (0..n) |i| {
            if (i == target) {
                mfpt[i * n + target] = 0.0;
            } else {
                mfpt[i * n + target] = sol[idx];
                idx += 1;
            }
        }
    }

    return mfpt;
}

/// Fit an MSM directly from a count matrix C (n_states x n_states).
pub fn fitMsmFromCounts(
    allocator: std.mem.Allocator,
    counts_full: []const f64,
    n_states: usize,
    opts: MsmOptions,
) !MsmResult {
    const active = try largestConnectedSet(allocator, counts_full, n_states);
    errdefer allocator.free(active);
    const n_act = active.len;
    if (n_act == 0) return error.EmptyConnectedSet;

    const c_act = try allocator.alloc(f64, n_act * n_act);
    errdefer allocator.free(c_act);
    for (0..n_act) |i| {
        const si: usize = active[i];
        for (0..n_act) |j| {
            const sj: usize = active[j];
            c_act[i * n_act + j] = counts_full[si * n_states + sj];
        }
    }

    const est = if (opts.reversible)
        try estimateReversibleMle(allocator, c_act, n_act, opts.max_iter, opts.tol)
    else
        try estimateNonReversibleMle(allocator, c_act, n_act, opts.max_iter, opts.tol);
    errdefer allocator.free(est.transition_matrix);
    errdefer allocator.free(est.stationary_dist);

    // Symmetrized operator S = D^{1/2} T D^{-1/2} (reversible) or 0.5*(S + S^T).
    const s_mat = try allocator.alloc(f64, n_act * n_act);
    defer allocator.free(s_mat);
    for (0..n_act) |i| {
        const si = @sqrt(@max(1e-30, est.stationary_dist[i]));
        for (0..n_act) |j| {
            const sj = @sqrt(@max(1e-30, est.stationary_dist[j]));
            s_mat[i * n_act + j] = si * est.transition_matrix[i * n_act + j] / sj;
        }
    }
    var eig = try linalg.eighSymmetric(allocator, s_mat, n_act);
    defer eig.deinit();

    const evals = try allocator.alloc(f64, n_act);
    errdefer allocator.free(evals);
    @memcpy(evals, eig.eigenvalues);

    const n_ts = if (n_act > 1) n_act - 1 else 0;
    const ts = try allocator.alloc(f64, n_ts);
    errdefer allocator.free(ts);
    for (0..n_ts) |i| {
        const a = @abs(evals[i + 1]);
        ts[i] = if (a <= 0.0)
            0.0
        else if (a >= 1.0)
            std.math.inf(f64)
        else
            -@as(f64, @floatFromInt(opts.lag)) / @log(a);
    }

    const mfpt = try computeMfptMatrix(allocator, est.transition_matrix, n_act, opts.lag);
    errdefer allocator.free(mfpt);

    return .{
        .n_states_total = n_states,
        .n_active = n_act,
        .lag = opts.lag,
        .reversible = opts.reversible,
        .active_set = active,
        .count_matrix = c_act,
        .transition_matrix = est.transition_matrix,
        .stationary_dist = est.stationary_dist,
        .eigenvalues = evals,
        .timescales = ts,
        .mfpt_matrix = mfpt,
        .allocator = allocator,
    };
}

/// Fit an MSM from a discrete trajectory.
pub fn fitMsmFromDtraj(
    allocator: std.mem.Allocator,
    dtraj: []const u32,
    n_states: usize,
    opts: MsmOptions,
) !MsmResult {
    const counts = try countMatrix(allocator, dtraj, n_states, opts.lag);
    defer allocator.free(counts);
    return fitMsmFromCounts(allocator, counts, n_states, opts);
}

pub const CkEntry = struct {
    multiple: usize,
    frobenius_error: f64,
    max_abs_error: f64,
};

/// Chapman-Kolmogorov test: compare T(tau)^k vs directly estimated T(k * tau)
/// on the active state set of the base MSM.
pub fn chapmanKolmogorov(
    allocator: std.mem.Allocator,
    dtraj: []const u32,
    msm: *const MsmResult,
    multiples: []const usize,
) ![]CkEntry {
    const n = msm.n_active;
    const n_tot = msm.n_states_total;
    const out = try allocator.alloc(CkEntry, multiples.len);
    errdefer allocator.free(out);

    const t_pow = try allocator.alloc(f64, n * n);
    defer allocator.free(t_pow);
    const t_tmp = try allocator.alloc(f64, n * n);
    defer allocator.free(t_tmp);

    for (multiples, 0..) |k, mi| {
        if (k == 0) {
            out[mi] = .{ .multiple = 0, .frobenius_error = 0.0, .max_abs_error = 0.0 };
            continue;
        }
        // Compute T(tau)^k.
        @memset(t_pow, 0.0);
        for (0..n) |i| t_pow[i * n + i] = 1.0;
        for (0..k) |_| {
            linalg.matMul(t_pow, msm.transition_matrix, t_tmp, n, n, n);
            @memcpy(t_pow, t_tmp);
        }

        // Estimate T(k * tau) directly on the same active states.
        const c_k_full = try countMatrix(allocator, dtraj, n_tot, k * msm.lag);
        defer allocator.free(c_k_full);

        const c_k = try allocator.alloc(f64, n * n);
        defer allocator.free(c_k);
        for (0..n) |i| {
            const si: usize = msm.active_set[i];
            for (0..n) |j| {
                const sj: usize = msm.active_set[j];
                c_k[i * n + j] = c_k_full[si * n_tot + sj];
            }
        }

        const est_k = if (msm.reversible)
            try estimateReversibleMle(allocator, c_k, n, 2000, 1e-10)
        else
            try estimateNonReversibleMle(allocator, c_k, n, 2000, 1e-10);
        defer allocator.free(est_k.transition_matrix);
        defer allocator.free(est_k.stationary_dist);

        var fro_sq: f64 = 0.0;
        var max_err: f64 = 0.0;
        for (0..n * n) |idx| {
            const diff = @abs(t_pow[idx] - est_k.transition_matrix[idx]);
            fro_sq += diff * diff;
            if (diff > max_err) max_err = diff;
        }
        out[mi] = .{
            .multiple = k,
            .frobenius_error = @sqrt(fro_sq),
            .max_abs_error = max_err,
        };
    }

    return out;
}

// ============================================================================
// Tests
// ============================================================================

test "estimateReversibleMle satisfies detailed balance and row-stochasticity" {
    const allocator = std.testing.allocator;
    const counts = [_]f64{
        100.0, 20.0, 2.0,
        15.0,  80.0, 25.0,
        3.0,   30.0, 90.0,
    };
    const res = try estimateReversibleMle(allocator, &counts, 3, 10_000, 1e-13);
    defer allocator.free(res.transition_matrix);
    defer allocator.free(res.stationary_dist);

    var pi_sum: f64 = 0.0;
    for (0..3) |i| {
        pi_sum += res.stationary_dist[i];
        var rs: f64 = 0.0;
        for (0..3) |j| {
            rs += res.transition_matrix[i * 3 + j];
            const lhs = res.stationary_dist[i] * res.transition_matrix[i * 3 + j];
            const rhs = res.stationary_dist[j] * res.transition_matrix[j * 3 + i];
            try std.testing.expectApproxEqAbs(lhs, rhs, 1e-12);
        }
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), rs, 1e-12);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), pi_sum, 1e-12);
}

test "MSM MFPT analytical 2-state chain" {
    const allocator = std.testing.allocator;
    // Symmetric 2-state chain: T = [[0.9, 0.1], [0.2, 0.8]]
    // Expected MFPT(0->1) = 1/0.1 = 10, MFPT(1->0) = 1/0.2 = 5 (for lag=1).
    const t_mat = [_]f64{
        0.9, 0.1,
        0.2, 0.8,
    };
    const mfpt = try computeMfptMatrix(allocator, &t_mat, 2, 1);
    defer allocator.free(mfpt);

    try std.testing.expectApproxEqAbs(@as(f64, 0.0), mfpt[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), mfpt[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), mfpt[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), mfpt[3], 1e-12);
}

test "kmeansPlusPlus is deterministic for fixed seed" {
    const allocator = std.testing.allocator;
    const data = [_]f64{
        0.0,  0.0,
        0.1,  -0.1,
        10.0, 10.0,
        10.2, 9.8,
    };
    var r1 = try kmeansPlusPlus(allocator, &data, 4, 2, 2, 50, 12345);
    defer r1.deinit();
    var r2 = try kmeansPlusPlus(allocator, &data, 4, 2, 2, 50, 12345);
    defer r2.deinit();

    for (r1.labels, r2.labels) |a, b| try std.testing.expectEqual(a, b);
    try std.testing.expectEqual(r1.labels[0], r1.labels[1]);
    try std.testing.expectEqual(r1.labels[2], r1.labels[3]);
    try std.testing.expect(r1.labels[0] != r1.labels[2]);
}

test "largestConnectedSet drops disconnected transient state" {
    const allocator = std.testing.allocator;
    // States 0 and 1 form SCC; state 2 only goes to 0.
    const counts = [_]f64{
        5.0, 2.0, 0.0,
        3.0, 4.0, 0.0,
        1.0, 0.0, 0.0,
    };
    const active = try largestConnectedSet(allocator, &counts, 3);
    defer allocator.free(active);

    try std.testing.expectEqual(@as(usize, 2), active.len);
    try std.testing.expectEqual(@as(u32, 0), active[0]);
    try std.testing.expectEqual(@as(u32, 1), active[1]);
}
