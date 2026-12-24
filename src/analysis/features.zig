//! Streaming trajectory featurizers for TICA, PCA, MSM, and ManiProt analysis.
//!
//! Supported representations:
//! - `ca-dist`: upper-triangle pairwise C-alpha distances (Å), with configurable
//!   minimum sequence separation (`min_seq_sep`).
//! - `torsions`: backbone sin/cos(phi), sin/cos(psi), and optionally sin/cos(omega).
//! - `orient`: ManiProt-style SO(3) backbone orientation features (arXiv:2604.00580v1,
//!   MIT reference: ibmm-unibe-ch/ManiProt). Per residue with (N, CA, C), constructs
//!   the right-handed local coordinate system R = [u | n | v] where:
//!     u = normalize(N - CA)
//!     t = normalize(C - CA)
//!     n = normalize(u x t)
//!     v = normalize(n x u)
//!   Frames are Kabsch/QCP-aligned to the reference frame to remove global rigid-body
//!   motion, then mapped to tangent vectors log(R_ref^T R_t) in so(3) ~= R^3.
//!   Supports either frame-0 reference (`ref_mode = .first_frame`) or per-residue
//!   Fréchet/Karcher mean (`ref_mode = .intrinsic_mean`).
//! - `coords`: Kabsch/QCP-aligned C-alpha coordinates (x, y, z) in Å.

const std = @import("std");
const types = @import("zbiokit_traj").types;
const dihedrals = @import("../geometry/dihedrals.zig");
const superpose = @import("../geometry/superpose.zig");

pub const FeatureKind = enum {
    ca_dist,
    torsions,
    orient,
    coords,

    pub fn parse(s: []const u8) !FeatureKind {
        if (std.mem.eql(u8, s, "ca-dist") or std.mem.eql(u8, s, "ca_dist")) return .ca_dist;
        if (std.mem.eql(u8, s, "torsions") or std.mem.eql(u8, s, "torsion")) return .torsions;
        if (std.mem.eql(u8, s, "orient") or std.mem.eql(u8, s, "orientation")) return .orient;
        if (std.mem.eql(u8, s, "coords") or std.mem.eql(u8, s, "ca-coords")) return .coords;
        return error.UnknownFeatureKind;
    }

    pub fn name(self: FeatureKind) []const u8 {
        return switch (self) {
            .ca_dist => "ca-dist",
            .torsions => "torsions",
            .orient => "orient",
            .coords => "coords",
        };
    }
};

pub const OrientRefMode = enum {
    first_frame,
    intrinsic_mean,
};

pub const FeatureOptions = struct {
    /// Minimum residue index separation for `ca-dist` (default 1 = all pairs i < j).
    min_seq_sep: usize = 1,
    /// Include omega backbone torsion in `torsions` (default true).
    include_omega: bool = true,
    /// Reference mode for SO(3) `orient` features.
    orient_ref_mode: OrientRefMode = .first_frame,
    /// Riemannian gradient descent parameters for intrinsic mean (`orient_ref_mode = .intrinsic_mean`).
    mean_lr: f64 = 0.1,
    mean_tol: f64 = 1e-3,
    mean_max_steps: usize = 256,
};

pub const BackboneResidue = struct {
    res_index: u32,
    n_idx: u32,
    ca_idx: u32,
    c_idx: u32,
};

/// Precomputed topology index plan for 1-pass streaming featurization.
pub const FeaturePlan = struct {
    kind: FeatureKind,
    options: FeatureOptions,
    ca_indices: []u32,
    backbone: []BackboneResidue,
    phi_quartets: [][4]u32,
    psi_quartets: [][4]u32,
    omega_quartets: [][4]u32,
    dim: usize,
    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        topology: types.Topology,
        kind: FeatureKind,
        options: FeatureOptions,
    ) !FeaturePlan {
        var ca_list = std.ArrayList(u32).empty;
        errdefer ca_list.deinit(allocator);
        var bb_list = std.ArrayList(BackboneResidue).empty;
        errdefer bb_list.deinit(allocator);
        var phi_list = std.ArrayList([4]u32).empty;
        errdefer phi_list.deinit(allocator);
        var psi_list = std.ArrayList([4]u32).empty;
        errdefer psi_list.deinit(allocator);
        var omega_list = std.ArrayList([4]u32).empty;
        errdefer omega_list.deinit(allocator);

        const n_res: u32 = @intCast(topology.residues.len);
        for (0..n_res) |ri| {
            const r: u32 = @intCast(ri);
            const n_atom = findAtom(topology, r, "N");
            const ca_atom = findAtom(topology, r, "CA");
            const c_atom = findAtom(topology, r, "C");

            if (ca_atom) |ca| {
                try ca_list.append(allocator, ca);
            }
            if (n_atom != null and ca_atom != null and c_atom != null) {
                try bb_list.append(allocator, .{
                    .res_index = r,
                    .n_idx = n_atom.?,
                    .ca_idx = ca_atom.?,
                    .c_idx = c_atom.?,
                });
            }

            if (kind == .torsions) {
                if (r > 0 and sameChain(topology, r - 1, r)) {
                    const c_prev = findAtom(topology, r - 1, "C");
                    if (c_prev != null and n_atom != null and ca_atom != null and c_atom != null) {
                        try phi_list.append(allocator, .{ c_prev.?, n_atom.?, ca_atom.?, c_atom.? });
                    }
                }
                if (r + 1 < n_res and sameChain(topology, r, r + 1)) {
                    const n_next = findAtom(topology, r + 1, "N");
                    if (n_atom != null and ca_atom != null and c_atom != null and n_next != null) {
                        try psi_list.append(allocator, .{ n_atom.?, ca_atom.?, c_atom.?, n_next.? });
                    }
                    if (options.include_omega) {
                        const ca_next = findAtom(topology, r + 1, "CA");
                        if (ca_atom != null and c_atom != null and n_next != null and ca_next != null) {
                            try omega_list.append(allocator, .{ ca_atom.?, c_atom.?, n_next.?, ca_next.? });
                        }
                    }
                }
            }
        }

        const ca_indices = try ca_list.toOwnedSlice(allocator);
        errdefer allocator.free(ca_indices);
        const backbone = try bb_list.toOwnedSlice(allocator);
        errdefer allocator.free(backbone);
        const phi_quartets = try phi_list.toOwnedSlice(allocator);
        errdefer allocator.free(phi_quartets);
        const psi_quartets = try psi_list.toOwnedSlice(allocator);
        errdefer allocator.free(psi_quartets);
        const omega_quartets = try omega_list.toOwnedSlice(allocator);
        errdefer allocator.free(omega_quartets);

        const dim: usize = switch (kind) {
            .ca_dist => countPairs(ca_indices.len, options.min_seq_sep),
            .torsions => 2 * (phi_quartets.len + psi_quartets.len + omega_quartets.len),
            .orient => 3 * backbone.len,
            .coords => 3 * ca_indices.len,
        };

        if (dim == 0) return error.EmptyFeatures;

        return .{
            .kind = kind,
            .options = options,
            .ca_indices = ca_indices,
            .backbone = backbone,
            .phi_quartets = phi_quartets,
            .psi_quartets = psi_quartets,
            .omega_quartets = omega_quartets,
            .dim = dim,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *FeaturePlan) void {
        self.allocator.free(self.ca_indices);
        self.allocator.free(self.backbone);
        self.allocator.free(self.phi_quartets);
        self.allocator.free(self.psi_quartets);
        self.allocator.free(self.omega_quartets);
    }
};

fn countPairs(n: usize, min_sep: usize) usize {
    const sep = @max(@as(usize, 1), min_sep);
    if (n <= sep) return 0;
    const m = n - sep;
    return m * (m + 1) / 2;
}

fn findAtom(topology: types.Topology, res_idx: u32, name: []const u8) ?u32 {
    const res = topology.residues[res_idx];
    const end = res.atom_range.end();
    var a: u32 = res.atom_range.start;
    while (a < end) : (a += 1) {
        if (topology.atoms[a].name.eqlSlice(name)) return a;
    }
    return null;
}

fn sameChain(topology: types.Topology, r1: u32, r2: u32) bool {
    for (topology.chains) |chain| {
        const start = chain.residue_range.start;
        const end = chain.residue_range.end();
        const in1 = r1 >= start and r1 < end;
        const in2 = r2 >= start and r2 < end;
        if (in1 and in2) return true;
        if (in1 or in2) return false;
    }
    return false;
}

// ============================================================================
// SO(3) helpers matching ManiProt (lcs.py, log.py, exp.py, intrinsic_mean.py)
// ============================================================================

pub const Mat3 = [9]f64;
pub const Vec3 = [3]f64;

fn vec3Sub(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn vec3Cross(a: Vec3, b: Vec3) Vec3 {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

fn vec3Normalize(v: Vec3) Vec3 {
    const len = @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len < 1e-12) return .{ 1.0, 0.0, 0.0 };
    return .{ v[0] / len, v[1] / len, v[2] / len };
}

/// Right-handed local coordinate system R = [u | v | n] in SO(3) stored row-major.
/// From `ibmm-unibe-ch/ManiProt/maniprot/core/helpers/lcs.py`:
///   u = normalize(N - CA)
///   t = normalize(C - CA)
///   n = normalize(u x t)
///   v = normalize(n x u)
/// Columns [u | v | n] satisfy u x v = n and det(R) = +1 (strictly in SO(3)).
pub fn backboneLcs(n_pos: Vec3, ca_pos: Vec3, c_pos: Vec3) Mat3 {
    const u = vec3Normalize(vec3Sub(n_pos, ca_pos));
    const t = vec3Normalize(vec3Sub(c_pos, ca_pos));
    const n_vec = vec3Normalize(vec3Cross(u, t));
    const v = vec3Normalize(vec3Cross(n_vec, u));
    // Columns are [u | v | n] in row-major storage so det(R) = +1.
    return .{
        u[0], v[0], n_vec[0],
        u[1], v[1], n_vec[1],
        u[2], v[2], n_vec[2],
    };
}

/// Compute A^T * B for 3x3 row-major matrices.
pub fn mat3MulATB(a: Mat3, b: Mat3) Mat3 {
    var out: Mat3 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            out[i * 3 + j] = a[0 * 3 + i] * b[0 * 3 + j] +
                a[1 * 3 + i] * b[1 * 3 + j] +
                a[2 * 3 + i] * b[2 * 3 + j];
        }
    }
    return out;
}

/// Compute A * B for 3x3 row-major matrices.
pub fn mat3Mul(a: Mat3, b: Mat3) Mat3 {
    var out: Mat3 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            out[i * 3 + j] = a[i * 3 + 0] * b[0 * 3 + j] +
                a[i * 3 + 1] * b[1 * 3 + j] +
                a[i * 3 + 2] * b[2 * 3 + j];
        }
    }
    return out;
}

/// Exponential map so(3) -> SO(3) via Rodrigues formula.
pub fn so3Exp(v: Vec3) Mat3 {
    const vx = v[0];
    const vy = v[1];
    const vz = v[2];
    const theta_sq = vx * vx + vy * vy + vz * vz;

    // Skew-symmetric matrix K = [v]_x
    const k = Mat3{
        0.0, -vz, vy,
        vz,  0.0, -vx,
        -vy, vx,  0.0,
    };
    const k2 = mat3Mul(k, k);

    var a: f64 = undefined;
    var b: f64 = undefined;
    if (theta_sq < 1e-6) {
        a = 1.0 - theta_sq / 6.0;
        b = 0.5 - theta_sq / 24.0;
    } else {
        const theta = @sqrt(theta_sq);
        a = @sin(theta) / theta;
        b = (1.0 - @cos(theta)) / theta_sq;
    }

    var out: Mat3 = undefined;
    for (0..9) |i| {
        const ident: f64 = if (i == 0 or i == 4 or i == 8) 1.0 else 0.0;
        out[i] = ident + a * k[i] + b * k2[i];
    }
    return out;
}

/// Logarithm map SO(3) -> so(3) (returns axis-angle vector in R^3).
/// Handles small-angle, regular, and antipodal (theta ~= pi) branches.
pub fn so3Log(r: Mat3) Vec3 {
    const tr = r[0] + r[4] + r[8];
    const cos_theta = std.math.clamp(0.5 * (tr - 1.0), -1.0, 1.0);
    const sin_arg = @max(0.0, (3.0 - tr) * (1.0 + tr));
    const sin_half_2 = 0.5 * @sqrt(sin_arg);
    const theta = std.math.atan2(sin_half_2, cos_theta);

    const skew = Vec3{
        0.5 * (r[7] - r[5]), // M21 - M12
        0.5 * (r[2] - r[6]), // M02 - M20
        0.5 * (r[3] - r[1]), // M10 - M01
    };

    if (theta < 1e-3) {
        return skew;
    } else if (theta < std.math.pi - 1e-5) {
        const scale = theta / @sin(theta);
        return .{ scale * skew[0], scale * skew[1], scale * skew[2] };
    } else {
        // Antipodal branch (theta ~= pi): extract unit axis from symmetric part.
        const denom = @max(1e-12, 3.0 - tr);
        const s00 = r[0] + r[0] + (1.0 - tr);
        const s11 = r[4] + r[4] + (1.0 - tr);
        const s22 = r[8] + r[8] + (1.0 - tr);

        var n0 = @sqrt(@max(0.0, s00) / denom);
        var n1 = @sqrt(@max(0.0, s11) / denom);
        var n2 = @sqrt(@max(0.0, s22) / denom);

        // Determine relative signs from off-diagonal symmetric entries.
        if (n0 >= n1 and n0 >= n2) {
            if (r[1] + r[3] < 0.0) n1 = -n1;
            if (r[2] + r[6] < 0.0) n2 = -n2;
        } else if (n1 >= n0 and n1 >= n2) {
            if (r[1] + r[3] < 0.0) n0 = -n0;
            if (r[5] + r[7] < 0.0) n2 = -n2;
        } else {
            if (r[2] + r[6] < 0.0) n0 = -n0;
            if (r[5] + r[7] < 0.0) n1 = -n1;
        }

        // Consistent sign with skew vector if non-negligible.
        const dot_skew = n0 * skew[0] + n1 * skew[1] + n2 * skew[2];
        if (dot_skew < 0.0) {
            n0 = -n0;
            n1 = -n1;
            n2 = -n2;
        }

        const norm = @sqrt(n0 * n0 + n1 * n1 + n2 * n2);
        if (norm < 1e-12) return .{ theta, 0.0, 0.0 };
        const scale = theta / norm;
        return .{ scale * n0, scale * n1, scale * n2 };
    }
}

/// Compute the Fréchet / Karcher intrinsic mean of a sequence of SO(3) matrices
/// using Riemannian gradient descent.
pub fn so3IntrinsicMean(
    rotations: []const Mat3,
    lr: f64,
    tol: f64,
    max_steps: usize,
) Mat3 {
    if (rotations.len == 0) {
        return .{ 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 };
    }
    var mean = rotations[0];
    const inv_n = 1.0 / @as(f64, @floatFromInt(rotations.len));

    for (0..max_steps) |_| {
        var gx: f64 = 0.0;
        var gy: f64 = 0.0;
        var gz: f64 = 0.0;
        for (rotations) |r| {
            const dr = mat3MulATB(mean, r);
            const v = so3Log(dr);
            gx += v[0];
            gy += v[1];
            gz += v[2];
        }
        gx *= inv_n;
        gy *= inv_n;
        gz *= inv_n;
        const g_norm = @sqrt(gx * gx + gy * gy + gz * gz);
        if (g_norm < tol) break;
        mean = mat3Mul(mean, so3Exp(.{ lr * gx, lr * gy, lr * gz }));
    }
    return mean;
}

// ============================================================================
// Frame Extraction
// ============================================================================

/// Extract one frame's feature vector into `out` (length == plan.dim).
/// For `coords` and `orient`, `ref_frame` is used for QCP alignment and (in
/// `first_frame` mode) reference LCS matrices `ref_lcs`.
pub fn extractFrame(
    allocator: std.mem.Allocator,
    plan: *const FeaturePlan,
    frame: types.Frame,
    ref_frame: ?types.Frame,
    ref_lcs: ?[]const Mat3,
    out: []f64,
) !void {
    std.debug.assert(out.len == plan.dim);

    switch (plan.kind) {
        .ca_dist => {
            const cas = plan.ca_indices;
            const sep = @max(@as(usize, 1), plan.options.min_seq_sep);
            var idx: usize = 0;
            for (0..cas.len) |i| {
                const ai = cas[i];
                const xi: f64 = frame.x[ai];
                const yi: f64 = frame.y[ai];
                const zi: f64 = frame.z[ai];
                if (i + sep >= cas.len) break;
                for (i + sep..cas.len) |j| {
                    const aj = cas[j];
                    const dx = xi - @as(f64, frame.x[aj]);
                    const dy = yi - @as(f64, frame.y[aj]);
                    const dz = zi - @as(f64, frame.z[aj]);
                    out[idx] = @sqrt(dx * dx + dy * dy + dz * dz);
                    idx += 1;
                }
            }
        },
        .torsions => {
            var idx: usize = 0;
            const groups = [_][][4]u32{ plan.phi_quartets, plan.psi_quartets, plan.omega_quartets };
            for (groups) |q_slice| {
                if (q_slice.len == 0) continue;
                const angles = try allocator.alloc(f32, q_slice.len);
                defer allocator.free(angles);
                dihedrals.compute(frame.x, frame.y, frame.z, q_slice, angles);
                for (angles) |ang| {
                    const a: f64 = ang;
                    out[idx] = @sin(a);
                    out[idx + 1] = @cos(a);
                    idx += 2;
                }
            }
        },
        .coords => {
            const ref = ref_frame orelse frame;
            var aligned = try superpose.superpose(
                allocator,
                ref.x,
                ref.y,
                ref.z,
                frame.x,
                frame.y,
                frame.z,
                plan.ca_indices,
            );
            defer aligned.deinit();
            for (plan.ca_indices, 0..) |ai, i| {
                out[i * 3 + 0] = @as(f64, aligned.x[ai]);
                out[i * 3 + 1] = @as(f64, aligned.y[ai]);
                out[i * 3 + 2] = @as(f64, aligned.z[ai]);
            }
        },
        .orient => {
            const ref = ref_frame orelse frame;
            var aligned = try superpose.superpose(
                allocator,
                ref.x,
                ref.y,
                ref.z,
                frame.x,
                frame.y,
                frame.z,
                plan.ca_indices,
            );
            defer aligned.deinit();
            for (plan.backbone, 0..) |bb, i| {
                const n_pos = Vec3{ aligned.x[bb.n_idx], aligned.y[bb.n_idx], aligned.z[bb.n_idx] };
                const ca_pos = Vec3{ aligned.x[bb.ca_idx], aligned.y[bb.ca_idx], aligned.z[bb.ca_idx] };
                const c_pos = Vec3{ aligned.x[bb.c_idx], aligned.y[bb.c_idx], aligned.z[bb.c_idx] };
                const r = backboneLcs(n_pos, ca_pos, c_pos);
                const r_ref = if (ref_lcs) |rl| rl[i] else backboneLcs(
                    .{ ref.x[bb.n_idx], ref.y[bb.n_idx], ref.z[bb.n_idx] },
                    .{ ref.x[bb.ca_idx], ref.y[bb.ca_idx], ref.z[bb.ca_idx] },
                    .{ ref.x[bb.c_idx], ref.y[bb.c_idx], ref.z[bb.c_idx] },
                );
                const v = so3Log(mat3MulATB(r_ref, r));
                out[i * 3 + 0] = v[0];
                out[i * 3 + 1] = v[1];
                out[i * 3 + 2] = v[2];
            }
        },
    }
}

/// Extract feature matrix of shape (n_frames x plan.dim) in row-major order.
/// Caller owns returned slice.
pub fn extractMatrix(
    allocator: std.mem.Allocator,
    plan: *const FeaturePlan,
    frames: []const types.Frame,
) ![]f64 {
    if (frames.len == 0) return error.TooFewFrames;

    const n_frames = frames.len;
    const dim = plan.dim;
    const out = try allocator.alloc(f64, n_frames * dim);
    errdefer allocator.free(out);

    const ref = frames[0];

    if (plan.kind == .orient and plan.options.orient_ref_mode == .intrinsic_mean) {
        // Compute aligned LCS matrices for all frames, then Fréchet mean per residue.
        const n_bb = plan.backbone.len;
        const all_r = try allocator.alloc(Mat3, n_frames * n_bb);
        defer allocator.free(all_r);

        for (frames, 0..) |frame, fi| {
            var aligned = try superpose.superpose(
                allocator,
                ref.x,
                ref.y,
                ref.z,
                frame.x,
                frame.y,
                frame.z,
                plan.ca_indices,
            );
            defer aligned.deinit();
            for (plan.backbone, 0..) |bb, bi| {
                all_r[fi * n_bb + bi] = backboneLcs(
                    .{ aligned.x[bb.n_idx], aligned.y[bb.n_idx], aligned.z[bb.n_idx] },
                    .{ aligned.x[bb.ca_idx], aligned.y[bb.ca_idx], aligned.z[bb.ca_idx] },
                    .{ aligned.x[bb.c_idx], aligned.y[bb.c_idx], aligned.z[bb.c_idx] },
                );
            }
        }

        const res_rots = try allocator.alloc(Mat3, n_frames);
        defer allocator.free(res_rots);
        for (0..n_bb) |bi| {
            for (0..n_frames) |fi| {
                res_rots[fi] = all_r[fi * n_bb + bi];
            }
            const mean_r = so3IntrinsicMean(
                res_rots,
                plan.options.mean_lr,
                plan.options.mean_tol,
                plan.options.mean_max_steps,
            );
            for (0..n_frames) |fi| {
                const v = so3Log(mat3MulATB(mean_r, all_r[fi * n_bb + bi]));
                out[fi * dim + bi * 3 + 0] = v[0];
                out[fi * dim + bi * 3 + 1] = v[1];
                out[fi * dim + bi * 3 + 2] = v[2];
            }
        }
        return out;
    }

    var ref_lcs_buf: ?[]Mat3 = null;
    defer if (ref_lcs_buf) |rl| allocator.free(rl);

    if (plan.kind == .orient) {
        const rl = try allocator.alloc(Mat3, plan.backbone.len);
        for (plan.backbone, 0..) |bb, i| {
            rl[i] = backboneLcs(
                .{ ref.x[bb.n_idx], ref.y[bb.n_idx], ref.z[bb.n_idx] },
                .{ ref.x[bb.ca_idx], ref.y[bb.ca_idx], ref.z[bb.ca_idx] },
                .{ ref.x[bb.c_idx], ref.y[bb.c_idx], ref.z[bb.c_idx] },
            );
        }
        ref_lcs_buf = rl;
    }

    for (frames, 0..) |frame, fi| {
        try extractFrame(allocator, plan, frame, ref, ref_lcs_buf, out[fi * dim .. (fi + 1) * dim]);
    }
    return out;
}

/// Callback-based 1-pass streaming reader for XTC/TRR/PDB/GRO/DCD/NC trajectories.
/// Calls `callback(ctx, feature_vec)` for each frame without materializing all frames.
pub fn streamTrajectory(
    io_handle: std.Io,
    allocator: std.mem.Allocator,
    traj_path: []const u8,
    topology: types.Topology,
    plan: *const FeaturePlan,
    ctx: anytype,
    comptime callback: fn (@TypeOf(ctx), usize, []const f64) anyerror!void,
) !usize {
    const trajio = @import("../io/root.zig");
    const n_atoms = topology.atoms.len;

    const feat_buf = try allocator.alloc(f64, plan.dim);
    defer allocator.free(feat_buf);

    var ref_frame: ?types.Frame = null;
    defer if (ref_frame) |*rf| rf.deinit();

    var ref_lcs_buf: ?[]Mat3 = null;
    defer if (ref_lcs_buf) |rl| allocator.free(rl);

    const needs_ref = (plan.kind == .coords or plan.kind == .orient);

    const State = struct {
        fn processFrame(
            alloc: std.mem.Allocator,
            p: *const FeaturePlan,
            f: types.Frame,
            fi: usize,
            rf_slot: *?types.Frame,
            rl_slot: *?[]Mat3,
            need_ref: bool,
            buf: []f64,
            cb_ctx: @TypeOf(ctx),
        ) !void {
            if (need_ref and rf_slot.* == null) {
                var copy = try types.Frame.init(alloc, f.nAtoms());
                @memcpy(copy.x, f.x);
                @memcpy(copy.y, f.y);
                @memcpy(copy.z, f.z);
                copy.time = f.time;
                copy.step = f.step;
                copy.box_vectors = f.box_vectors;
                rf_slot.* = copy;

                if (p.kind == .orient) {
                    const rl = try alloc.alloc(Mat3, p.backbone.len);
                    for (p.backbone, 0..) |bb, i| {
                        rl[i] = backboneLcs(
                            .{ f.x[bb.n_idx], f.y[bb.n_idx], f.z[bb.n_idx] },
                            .{ f.x[bb.ca_idx], f.y[bb.ca_idx], f.z[bb.ca_idx] },
                            .{ f.x[bb.c_idx], f.y[bb.c_idx], f.z[bb.c_idx] },
                        );
                    }
                    rl_slot.* = rl;
                }
            }
            try extractFrame(alloc, p, f, rf_slot.*, rl_slot.*, buf);
            try callback(cb_ctx, fi, buf);
        }
    };

    var count: usize = 0;
    if (endsWithCI(traj_path, ".xtc")) {
        var reader = try trajio.xtc.XtcReader.open(io_handle, allocator, traj_path);
        defer reader.deinit();
        if (reader.nAtoms() != n_atoms) return error.InvalidAtomCount;
        while (try reader.next()) |fp| {
            try State.processFrame(allocator, plan, fp.*, count, &ref_frame, &ref_lcs_buf, needs_ref, feat_buf, ctx);
            count += 1;
        }
    } else if (endsWithCI(traj_path, ".trr")) {
        var reader = try trajio.trr.TrrReader.open(io_handle, allocator, traj_path);
        defer reader.deinit();
        if (reader.nAtoms() != n_atoms) return error.InvalidAtomCount;
        while (try reader.next()) |fp| {
            try State.processFrame(allocator, plan, fp.*, count, &ref_frame, &ref_lcs_buf, needs_ref, feat_buf, ctx);
            count += 1;
        }
    } else if (endsWithCI(traj_path, ".dcd")) {
        var reader = try trajio.dcd.DcdReader.open(io_handle, allocator, traj_path);
        defer reader.deinit();
        if (reader.nAtoms() != n_atoms) return error.InvalidAtomCount;
        while (try reader.next()) |fp| {
            try State.processFrame(allocator, plan, fp.*, count, &ref_frame, &ref_lcs_buf, needs_ref, feat_buf, ctx);
            count += 1;
        }
    } else if (endsWithCI(traj_path, ".nc") or endsWithCI(traj_path, ".ncdf")) {
        var reader = try trajio.nc.NcReader.open(io_handle, allocator, traj_path);
        defer reader.deinit();
        if (reader.nAtoms() != n_atoms) return error.InvalidAtomCount;
        while (try reader.next()) |fp| {
            try State.processFrame(allocator, plan, fp.*, count, &ref_frame, &ref_lcs_buf, needs_ref, feat_buf, ctx);
            count += 1;
        }
    } else {
        const data = try std.Io.Dir.cwd().readFileAlloc(io_handle, traj_path, allocator, .limited(512 * 1024 * 1024));
        defer allocator.free(data);
        var pr: types.ParseResult = if (endsWithCI(traj_path, ".pdb"))
            try trajio.pdb.parse(allocator, data)
        else if (endsWithCI(traj_path, ".gro"))
            try trajio.gro.parse(allocator, data)
        else if (endsWithCI(traj_path, ".cif") or endsWithCI(traj_path, ".mmcif"))
            try trajio.mmcif.parse(allocator, data)
        else
            return error.UnsupportedFormat;
        defer pr.deinit();
        if (pr.frame.nAtoms() != n_atoms) return error.InvalidAtomCount;
        try State.processFrame(allocator, plan, pr.frame, 0, &ref_frame, &ref_lcs_buf, needs_ref, feat_buf, ctx);
        count = 1;
    }

    return count;
}

fn endsWithCI(s: []const u8, suffix: []const u8) bool {
    if (s.len < suffix.len) return false;
    const tail = s[s.len - suffix.len ..];
    for (tail, suffix) |a, b| {
        if (std.ascii.toLower(a) != std.ascii.toLower(b)) return false;
    }
    return true;
}

// ============================================================================
// Tests
// ============================================================================

test "so3Log/so3Exp roundtrip including small-angle and antipodal" {
    const vectors = [_]Vec3{
        .{ 0.0, 0.0, 0.0 },
        .{ 1e-4, -2e-4, 3e-4 },
        .{ 0.4, -0.7, 1.1 },
        .{ std.math.pi - 1e-6, 0.0, 0.0 },
        .{ 0.0, std.math.pi, 0.0 },
    };

    for (vectors) |v| {
        const r = so3Exp(v);
        const v2 = so3Log(r);
        const r2 = so3Exp(v2);
        for (0..9) |i| {
            try std.testing.expectApproxEqAbs(r[i], r2[i], 1e-6);
        }
    }
}

test "backboneLcs is right-handed SO(3)" {
    const r = backboneLcs(
        .{ 1.46, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 },
        .{ -0.5, 1.43, 0.0 },
    );
    // det(R) = +1
    const det = r[0] * (r[4] * r[8] - r[5] * r[7]) -
        r[1] * (r[3] * r[8] - r[5] * r[6]) +
        r[2] * (r[3] * r[7] - r[4] * r[6]);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), det, 1e-12);
    // R^T R = I
    const prod = mat3MulATB(r, r);
    for (0..3) |i| {
        for (0..3) |j| {
            const expected: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, prod[i * 3 + j], 1e-12);
        }
    }
}

test "so3IntrinsicMean recovers common rotation" {
    const target = so3Exp(.{ 0.3, -0.5, 0.2 });
    const rots = [_]Mat3{
        mat3Mul(target, so3Exp(.{ 0.05, 0.0, 0.0 })),
        mat3Mul(target, so3Exp(.{ -0.05, 0.0, 0.0 })),
        mat3Mul(target, so3Exp(.{ 0.0, 0.04, 0.0 })),
        mat3Mul(target, so3Exp(.{ 0.0, -0.04, 0.0 })),
    };
    const mean = so3IntrinsicMean(&rots, 0.2, 1e-6, 200);
    for (0..9) |i| {
        try std.testing.expectApproxEqAbs(target[i], mean[i], 1e-4);
    }
}
