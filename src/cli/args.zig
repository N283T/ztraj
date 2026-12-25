//! CLI argument types and parser.

const std = @import("std");
const ztraj = @import("ztraj");
const output = ztraj.output;

// ============================================================================
// Subcommand enum
// ============================================================================

pub const Subcommand = enum {
    rmsd,
    rmsf,
    distances,
    angles,
    dihedrals,
    rg,
    center,
    inertia,
    hbonds,
    contacts,
    rdf,
    sasa,
    all,
    dssp,
    phi,
    psi,
    omega,
    chi,
    summary,
    convert,
    pca,
    tica,
    msm,
    maniprot,
};

// ============================================================================
// Parsed CLI arguments
// ============================================================================

pub const Args = struct {
    subcommand: Subcommand,
    /// Trajectory or single-structure file path.
    traj_path: []const u8,
    /// Topology file path (PDB or mmCIF).
    top_path: ?[]const u8 = null,
    /// Output file path (null = stdout).
    output_path: ?[]const u8 = null,
    /// Output format.
    format: output.Format = .json,
    /// Atom selection string.
    select_str: ?[]const u8 = null,
    /// Reference frame index for RMSD.
    ref_frame: usize = 0,
    /// Pair specification for distances ("i-j,k-l").
    pairs_spec: ?[]const u8 = null,
    /// Triplet specification for angles ("i-j-k").
    triplets_spec: ?[]const u8 = null,
    /// Quartet specification for dihedrals ("i-j-k-l").
    quartets_spec: ?[]const u8 = null,
    /// First selection for RDF.
    sel1: ?[]const u8 = null,
    /// Second selection for RDF.
    sel2: ?[]const u8 = null,
    /// RDF: maximum distance in Angstroms.
    rmax: f32 = 10.0,
    /// RDF: number of bins.
    rdf_bins: u32 = 100,
    /// H-bond distance cutoff (Angstroms).
    hbond_dist_cutoff: f32 = 2.5,
    /// H-bond angle cutoff (degrees).
    hbond_angle_cutoff: f32 = 120.0,
    /// Contacts: scheme name.
    contacts_scheme: []const u8 = "closest_heavy",
    /// Contacts: distance cutoff (Angstroms).
    contacts_cutoff: f32 = 5.0,
    /// Number of threads (0 = auto-detect CPU count).
    n_threads: usize = 0,
    /// Dynamics/ManiProt feature kind ("ca-dist", "torsions", "orient", "coords").
    features: []const u8 = "ca-dist",
    /// Comma-separated representations for maniprot.
    reps: []const u8 = "ca-dist,torsions,orient,coords",
    /// Lag time in frames for TICA/MSM/ManiProt.
    lag: usize = 1,
    /// Number of components for PCA/TICA (0 = all).
    n_components: usize = 2,
    /// Number of k-means++ clusters for MSM.
    n_clusters: usize = 10,
    /// Deterministic RNG seed for k-means++.
    seed: u64 = 42,
    /// Reversible estimator toggle for TICA/MSM/ManiProt.
    reversible: bool = true,
    /// Covariance regularization ("none", "tikhonov", "lw").
    reg: []const u8 = "none",
    /// Regularization strength (lambda for tikhonov, alpha for lw).
    reg_val: f64 = 1e-6,
    /// Whitening eigenvalue cutoff.
    eps: f64 = 1e-6,
    /// Relative eigenvalue cutoff (eps * max_eval).
    rel_eps: bool = false,
    /// Use Bessel correction for covariance estimation.
    bessel: bool = false,
    /// Number of non-constant modes for VAMP-2 score (0 = all).
    vamp_dim: usize = 0,
    /// Number of neighbors for ManiProt kNN Jaccard J_k.
    knn: usize = 10,
    /// Max frames for O(N^2) pairwise metrics in ManiProt (0 = all).
    max_pairwise: usize = 400,
    /// Minimum sequence separation for ca-dist features.
    min_sep: usize = 1,
    /// Include omega torsion in torsions features.
    include_omega: bool = true,
    /// Reference mode for SO(3) orient features ("first" or "mean").
    orient_ref: []const u8 = "first",
    /// Comma-separated integer multiples for Chapman-Kolmogorov test.
    ck_lags: []const u8 = "1,2,3,4,5",
    /// Max iterations for k-means++.
    max_iter: usize = 200,
    /// Include per-frame projections / discrete trajectory in JSON output.
    include_proj: bool = false,
    /// Optional CSV matrix input for PCA/TICA (bypasses topology/trajectory featurization).
    csv_input: bool = false,
    /// Compute device for dense dynamics matrices in PCA/TICA/ManiProt (auto, metal, cpu).
    device: ztraj.analysis.metal.DeviceMode = .auto,
};

// ============================================================================
// Usage / help
// ============================================================================

pub fn printUsage(prog: []const u8) void {
    const name = std.fs.path.basename(prog);
    std.debug.print(
        \\Usage: {s} <command> <traj> [options]
        \\
        \\Commands:
        \\  rmsd        Compute RMSD per frame vs reference (QCP algorithm)
        \\  rmsf        Compute per-atom RMSF over trajectory
        \\  distances   Pairwise atom distances per frame
        \\  angles      Bond angles per frame
        \\  dihedrals   Dihedral (torsion) angles per frame
        \\  rg          Radius of gyration per frame
        \\  center      Center of mass per frame [x, y, z]
        \\  inertia     Principal moments of inertia per frame
        \\  hbonds      Hydrogen bond detection per frame
        \\  contacts    Residue-residue contacts per frame
        \\  rdf         Radial distribution function g(r)
        \\  sasa        Solvent accessible surface area (Shrake-Rupley)
        \\  all         Combined analysis (RMSD, RMSF, Rg, SASA, COM, hbonds, contacts)
        \\  dssp        Secondary structure assignment (DSSP algorithm)
        \\  phi         Backbone phi dihedral angles per residue
        \\  psi         Backbone psi dihedral angles per residue
        \\  omega       Backbone omega dihedral angles per residue
        \\  chi         Side-chain chi dihedral angles per residue
        \\  summary     Show structure/trajectory summary (atoms, residues, chains, box)
        \\  convert     Convert between structure formats (PDB, GRO)
        \\  pca         Streaming PCA (eigenvalues, explained variance, projections)
        \\  tica        Streaming TICA (reversible/non-reversible, timescales, VAMP-2)
        \\  msm         Markov State Model (k-means++, reversible MLE, pi, T, CK, MFPT)
        \\  maniprot    Compare representations via VAMP-2, kNN J_k, and Mantel Spearman
        \\
        \\Common options:
        \\  --top <file>           Topology file (PDB or mmCIF); required unless traj is PDB/CIF
        \\  --select <expr>        Atom selection: backbone|protein|water|name <name>|index <spec>
        \\  --format <fmt>         Output format: json (default), csv, tsv
        \\  --output <file>        Write output to file (default: stdout)
        \\  --threads <n>          Number of threads (0 = auto-detect, default: 0)
        \\
        \\Per-command options:
        \\  rmsd      --ref <n>                   Reference frame index (default: 0)
        \\  distances --pairs <i-j,k-l,...>        Atom index pairs (0-based)
        \\  angles    --triplets <i-j-k,...>       Atom index triplets (0-based)
        \\  dihedrals --quartets <i-j-k-l,...>     Atom index quartets (0-based)
        \\  rdf       --sel1 <sel> --sel2 <sel> --rmax <f> --bins <n>
        \\  hbonds    --dist-cutoff <f>  --angle-cutoff <f>
        \\  contacts  --scheme <closest|ca|closest_heavy>  --cutoff <f>
        \\  pca/tica  --features <ca-dist|torsions|orient|coords> --lag <n> --components <n>
        \\            --reversible | --non-reversible --reg <none|tikhonov|lw> --reg-val <f>
        \\            --eps <f> --rel-eps --bessel --vamp-dim <n> --proj --csv-input
        \\            --device <auto|cuda|metal|cpu>
        \\  msm       --features <kind> --lag <n> --clusters <n> --seed <n> --ck-lags <1,2,...>
        \\            --reversible | --non-reversible --proj --csv-input
        \\  maniprot  --reps <ca-dist,torsions,orient,coords> --lag <n> --knn <n>
        \\            --max-pairwise <n> --no-omega --orient-ref <first|mean>
        \\            --device <auto|cuda|metal|cpu>
        \\
        \\Examples:
        \\  {s} rmsd traj.xtc --top top.pdb --ref 0 --select backbone
        \\  {s} rg traj.xtc --top top.pdb --select protein
        \\  {s} distances traj.xtc --top top.pdb --pairs "0-10,1-20"
        \\  {s} rdf traj.xtc --top top.pdb --sel1 "O" --sel2 "H" --rmax 8.0 --bins 200
        \\  {s} hbonds top.pdb
        \\
        \\  -V, --version    Print version and exit
        \\  -h, --help       Print this help and exit
        \\
    , .{ name, name, name, name, name, name });
}

// ============================================================================
// Argument parsing
// ============================================================================

pub const ParseArgsError = error{
    MissingSubcommand,
    MissingTrajectory,
    UnknownSubcommand,
    UnknownFlag,
    MissingValue,
    InvalidFormat,
    InvalidDevice,
    InvalidNumber,
};

pub fn parseArgs(raw: []const []const u8) ParseArgsError!Args {
    if (raw.len < 2) return ParseArgsError.MissingSubcommand;

    const sub_str = raw[1];
    const subcmd: Subcommand = blk: {
        if (std.mem.eql(u8, sub_str, "rmsd")) break :blk .rmsd;
        if (std.mem.eql(u8, sub_str, "rmsf")) break :blk .rmsf;
        if (std.mem.eql(u8, sub_str, "distances")) break :blk .distances;
        if (std.mem.eql(u8, sub_str, "angles")) break :blk .angles;
        if (std.mem.eql(u8, sub_str, "dihedrals")) break :blk .dihedrals;
        if (std.mem.eql(u8, sub_str, "rg")) break :blk .rg;
        if (std.mem.eql(u8, sub_str, "center")) break :blk .center;
        if (std.mem.eql(u8, sub_str, "inertia")) break :blk .inertia;
        if (std.mem.eql(u8, sub_str, "hbonds")) break :blk .hbonds;
        if (std.mem.eql(u8, sub_str, "contacts")) break :blk .contacts;
        if (std.mem.eql(u8, sub_str, "rdf")) break :blk .rdf;
        if (std.mem.eql(u8, sub_str, "sasa")) break :blk .sasa;
        if (std.mem.eql(u8, sub_str, "all")) break :blk .all;
        if (std.mem.eql(u8, sub_str, "dssp")) break :blk .dssp;
        if (std.mem.eql(u8, sub_str, "phi")) break :blk .phi;
        if (std.mem.eql(u8, sub_str, "psi")) break :blk .psi;
        if (std.mem.eql(u8, sub_str, "omega")) break :blk .omega;
        if (std.mem.eql(u8, sub_str, "chi")) break :blk .chi;
        if (std.mem.eql(u8, sub_str, "summary")) break :blk .summary;
        if (std.mem.eql(u8, sub_str, "convert")) break :blk .convert;
        if (std.mem.eql(u8, sub_str, "pca")) break :blk .pca;
        if (std.mem.eql(u8, sub_str, "tica")) break :blk .tica;
        if (std.mem.eql(u8, sub_str, "msm")) break :blk .msm;
        if (std.mem.eql(u8, sub_str, "maniprot")) break :blk .maniprot;
        return ParseArgsError.UnknownSubcommand;
    };

    var traj_path: ?[]const u8 = null;
    var args = Args{
        .subcommand = subcmd,
        .traj_path = undefined,
    };

    var i: usize = 2;
    while (i < raw.len) : (i += 1) {
        const arg = raw[i];

        if (std.mem.eql(u8, arg, "--top")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.top_path = raw[i];
        } else if (std.mem.eql(u8, arg, "--output")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.output_path = raw[i];
        } else if (std.mem.eql(u8, arg, "--format")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            const fmt = raw[i];
            if (std.mem.eql(u8, fmt, "json")) {
                args.format = .json;
            } else if (std.mem.eql(u8, fmt, "csv")) {
                args.format = .csv;
            } else if (std.mem.eql(u8, fmt, "tsv")) {
                args.format = .tsv;
            } else {
                return ParseArgsError.InvalidFormat;
            }
        } else if (std.mem.eql(u8, arg, "--select") or std.mem.eql(u8, arg, "--atoms")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.select_str = raw[i];
        } else if (std.mem.eql(u8, arg, "--ref")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.ref_frame = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--pairs")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.pairs_spec = raw[i];
        } else if (std.mem.eql(u8, arg, "--triplets")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.triplets_spec = raw[i];
        } else if (std.mem.eql(u8, arg, "--quartets")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.quartets_spec = raw[i];
        } else if (std.mem.eql(u8, arg, "--sel1")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.sel1 = raw[i];
        } else if (std.mem.eql(u8, arg, "--sel2")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.sel2 = raw[i];
        } else if (std.mem.eql(u8, arg, "--rmax")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.rmax = std.fmt.parseFloat(f32, raw[i]) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--bins")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.rdf_bins = std.fmt.parseInt(u32, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--dist-cutoff")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.hbond_dist_cutoff = std.fmt.parseFloat(f32, raw[i]) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--angle-cutoff")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.hbond_angle_cutoff = std.fmt.parseFloat(f32, raw[i]) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--scheme")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.contacts_scheme = raw[i];
        } else if (std.mem.eql(u8, arg, "--cutoff")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.contacts_cutoff = std.fmt.parseFloat(f32, raw[i]) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.n_threads = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--features")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.features = raw[i];
        } else if (std.mem.eql(u8, arg, "--reps")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.reps = raw[i];
        } else if (std.mem.eql(u8, arg, "--lag")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.lag = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--components")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.n_components = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--clusters")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.n_clusters = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--seed")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.seed = std.fmt.parseInt(u64, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--reversible")) {
            args.reversible = true;
        } else if (std.mem.eql(u8, arg, "--non-reversible")) {
            args.reversible = false;
        } else if (std.mem.eql(u8, arg, "--reg")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.reg = raw[i];
        } else if (std.mem.eql(u8, arg, "--reg-val")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.reg_val = std.fmt.parseFloat(f64, raw[i]) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--eps")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.eps = std.fmt.parseFloat(f64, raw[i]) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--rel-eps")) {
            args.rel_eps = true;
        } else if (std.mem.eql(u8, arg, "--bessel")) {
            args.bessel = true;
        } else if (std.mem.eql(u8, arg, "--vamp-dim")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.vamp_dim = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--knn")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.knn = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--max-pairwise")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.max_pairwise = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--min-sep")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.min_sep = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--no-omega")) {
            args.include_omega = false;
        } else if (std.mem.eql(u8, arg, "--orient-ref")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.orient_ref = raw[i];
        } else if (std.mem.eql(u8, arg, "--ck-lags")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.ck_lags = raw[i];
        } else if (std.mem.eql(u8, arg, "--max-iter")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.max_iter = std.fmt.parseInt(usize, raw[i], 10) catch return ParseArgsError.InvalidNumber;
        } else if (std.mem.eql(u8, arg, "--proj")) {
            args.include_proj = true;
        } else if (std.mem.eql(u8, arg, "--csv-input")) {
            args.csv_input = true;
        } else if (std.mem.eql(u8, arg, "--device")) {
            i += 1;
            if (i >= raw.len) return ParseArgsError.MissingValue;
            args.device = ztraj.analysis.metal.DeviceMode.parse(raw[i]) catch return ParseArgsError.InvalidDevice;
        } else if (std.mem.startsWith(u8, arg, "--")) {
            return ParseArgsError.UnknownFlag;
        } else {
            // Positional argument: trajectory path.
            if (traj_path == null) {
                traj_path = arg;
            }
        }
    }

    args.traj_path = traj_path orelse return ParseArgsError.MissingTrajectory;
    return args;
}
