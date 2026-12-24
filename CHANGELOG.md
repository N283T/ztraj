# Changelog

## [Unreleased]

## [0.11.0] - 2026-12-25

### Added
- Apple Metal GPU acceleration (`src/analysis/metal.zig`, `src/analysis/shaders.metal`) via self-contained `dlopen`/`objc_msgSend` runtime dispatch (zero build-time framework link flags; non-Apple-Silicon targets compile with `enabled = false`):
  - Full double-single (`float2` hi+lo, Knuth TwoSum + FMA TwoProd) kernels for dense covariance `C0 = X^T X`, time-lagged covariances `(C00, C11, C01)` batched into a single command buffer, and ManiProt Gram matrix `G = X X^T` (with CPU f64 mean-centering and cancellation-guarded refinement for near-zero pairs)
  - Achieves ~`1e-13`–`1e-15` relative error vs f64 CPU reference (avoiding rank flips and spurious `> 1.0` TICA eigenvalues observed with naive FP32 covariance on collinear CA-distance features such as `3tvj_I_R1.xtc` at `epsilon = 1e-6`)
  - `--device auto|metal|cpu` CLI flag on `pca`, `tica`, and `maniprot` (wired through `PcaOptions`, `TicaOptions`, and `ManiprotOptions`). `--device auto` uses conservative crossover thresholds (`2.5e8` FLOPs) calibrated to account for cold MSL runtime compilation (~97 ms on Apple M5 Ultra)
- #121 Dynamics analysis suite and formal invariants:
  - Streaming online PCA, TICA (reversible & non-reversible), VAMP-2 scoring, and implied timescales (`src/analysis/tica.zig`, `src/analysis/linalg.zig`)
  - Markov State Model (k-means++, reversible/non-reversible MLE, stationary distribution, transition matrix, MFPT, Chapman-Kolmogorov test) (`src/analysis/msm.zig`)
  - ManiProt representation comparison (VAMP-2, kNN Jaccard `J_k`, Mantel Spearman) (`src/analysis/maniprot.zig`) and trajectory featurizer (`ca-dist`, `torsions`, `orient`, `coords`) (`src/analysis/features.zig`)
  - Pure Lean 4 invariants (`proofs/DynamicsInvariants.lean`) and numerical oracle verification script (`scripts/verify_dynamics_oracle.py`)
- #114 `XtcReader.fromBytes`, `TrrReader.fromBytes` and `DcdReader.fromBytes` read a trajectory that is already in memory, with no `std.Io` and no file system (for WebAssembly in a browser, for example). The low-level `xdr.XtcReader` and `xdr.TrrReader` have the same entry point. File and memory input share one code path through `io.source.Source`
- #115 `XtcReader.skip()` passes a frame over without unpacking it, for the frames a stride or a start frame leaves out: an XTC frame says how many bytes it is, so a skipped frame costs a seek. The low-level `xdr.XtcReader.skipFrame()` does the work. A frame the data ends inside is still an error

### Changed
- #120 Consume trajectory/topology I/O (`xtc`, `trr`, `dcd`, `nc`, `gro`, `prmtop`, `xdr`, `source`, `types`, `element`) from `zbiokit-commons` and drop the `io_only` cycle workaround
- #117 Skip heavy CI jobs on docs-only changes; #113 tolerate slow Zig mirrors and key the Zig cache on `build.zig.zon`; #116 trim `CLAUDE.md`

### Fixed
- #121 `superpose.zig`: transpose quaternion-to-rotation matrix so `R * (mobile - c_mob)` maps mobile onto reference (eigenvector of `K` for `S = Ref^T * Mobile` encodes `R^T`)
- #119 Backport bool-mask bitcast, Windows mmap free, and thread-pool join fixes
- XTC, TRR and DCD readers: damaged or truncated input is refused with an error instead of crashing. Found by garbling and cutting test files: a run of small atoms at the end of an XTC frame wrote past the frame, the XTC bit decoder could read past its buffer, coordinate bounds and TRR/DCD header sizes overflowed or were used unchecked, and an atom count larger than the data could hold asked for gigabytes of buffers
- XTC reader: packed integers are decoded with unsigned arithmetic as xdrfile does, so sizes close to 2^24 no longer go through a negative intermediate value
- `XtcReader.open` and `TrrReader.open` closed the file twice when the frame buffer could not be allocated

## [0.10.0] - 2026-11-26

### Changed
- Build with Zig 0.17.1 (`minimum_zig_version` 0.17.1); Zig 0.16 is no longer supported. CI, wheels and docs pin Zig 0.17.1. Results are unchanged: the 0.16 and 0.17 CLIs give byte-identical output across the analysis commands and format conversions
- SASA: bump zsasa 0.12.0 → 0.13.0 (main at `c78a20b`, its Zig 0.17 port). Per-atom areas are unchanged
- `run` step forwards arguments with `addPassthruArgs()`; `builtin.os`/`builtin.cpu` use `builtin.target`; `@typeInfo` field access uses the struct-of-arrays layout

### Fixed
- `superpose`: the SIMD store of rotated coordinates did not compile (it was never reached by a build or test before)

## [0.9.0] - 2026-11-20

### Fixed
- DCD reader: a file that ends inside a frame now fails with `DcdError.TruncatedFrame` instead of being treated as a clean end of file; only an end between frames returns `null`
- DCD reader: frame time is now `(istart + i * nsavc) * delta * 0.04888821` ps (AKMA to ps), consistent with `step` and with XTC; it was `i * delta` in raw AKMA units
- DCD reader: unit-cell angles are no longer dropped. CHARMM files that store cosines are converted to degrees, and `box_vectors` is triclinic for non-orthogonal cells

### Added
- `DcdReader.box_lengths` and `DcdReader.box_angles` (degrees, alpha/beta/gamma) for the most recent frame, `null` without a unit cell
- `DcdReader.framesRead()` so callers can compare against `nFrames()` when the header frame count is non-zero
- `ztraj-io` Zig module (`src/io_root.zig`): the structure/trajectory readers and writers plus `types` and `element`, with no `zsasa` dependency. Consumers pass `.io_only = true` to `b.dependency("ztraj", ...)` to get only this module without fetching zsasa

### Changed
- `zsasa` is now a lazy dependency; it is fetched only when the full `ztraj` module, the CLI or the shared library is configured
- SASA: bump zsasa v0.2.11 → 0.12.0 (main at `4fcecc1`) and pass the coordinates through zsasa's `AtomsGen` entry points. Each frame is gathered once from ztraj's f32 x/y/z arrays into zsasa's f64 positions, instead of into three f64 arrays that zsasa copied again. Per-atom areas are unchanged
- SASA: a non-finite coordinate or a probe radius zsasa rejects is reported as `ZTRAJ_ERROR_INVALID_INPUT` by `ztraj_compute_sasa` (it was reported as out of memory); without a selection, more coordinates than topology atoms is `error.IndexOutOfBounds`

## [0.8.0] - 2026-05-20

### Added
- #103 Integrate XDR trajectory I/O into ztraj
  - Move XDR/XTC/TRR low-level implementation into `src/io/` and remove the external `zxdrfile` Zig dependency
  - Preserve high-level `ztraj.io.xtc` and `ztraj.io.trr` reader/writer APIs
  - Add third-party BSD 2-Clause notices to Zig and Python package distributions

### Changed
- #104 Ignore local Zig package cache

## [0.7.0] - 2026-04-26

### Changed
- #100 Migrate to Zig 0.16
  - Bump `minimum_zig_version` 0.15.2 → 0.16.0; update CI matrix and README
  - Bump dependencies: zxdrfile v0.2.0 → v0.4.0, zsasa v0.2.4 → v0.2.11
  - "Juicy Main": `pub fn main(init: std.process.Init)` threads `std.Io` through CLI runners and trajectory readers/writers
  - C API exposes a process-global `Io.Threaded` lazily (FFI/Python consumers don't need to provide an `Io`)
  - All `std.fs.{File,Dir,cwd}` migrated to `std.Io.{File,Dir.cwd()}`; file ops now take an `io` argument
  - DCD and NC native readers/writers now use buffered `std.Io.File.Reader`/`.Writer`
  - `ArrayList(u8).writer(allocator)` call sites replaced with `std.Io.Writer.Allocating`
  - 0.16-specific fixes: SIMD `@Vector(N, T)` annotations in `simd/lee_richards.zig`; darwin `vm_prot_t` packed-struct `.{ .READ = true }` in `mmap_reader.zig`

### BREAKING CHANGES
- Building from source now requires Zig 0.16.0 or later (previously 0.15.2+)
- Zig API: `XtcReader.open`, `XtcWriter.open`, `TrrReader.open`, `TrrWriter.open`, `DcdReader.open`, `NcReader.open`, `NcWriter.open` now take `io: std.Io` as the first argument
- Zig API: `cli/loader.loadTopology`, `loadAllFrames`, `loadAllFramesWithProgress`, `loadTrajectoryInfo` and all CLI runner functions now take `io: std.Io` as the first argument
- The Python (pyztraj) and CLI surfaces are unchanged

## [0.6.2] - 2026-04-13

### Added
- #90 AMBER PRMTOP topology parser (.prmtop, .parm7, .top)
  - Atom names, residues, bonds, partial charges, force-field masses
  - ATOMIC_NUMBER element assignment (amber12+) with fallback heuristic
  - Chamber-style topology detection with clear error
- #91 AMBER NetCDF trajectory reader (.nc, .ncdf)
  - NetCDF-3 classic and 64-bit offset format (no external dependency)
  - Streaming NcReader API matching XtcReader/DcdReader/TrrReader pattern
  - Coordinates, time, cell_lengths/cell_angles with triclinic box conversion
- #93 Python bindings for AMBER formats
  - `pyztraj.load_prmtop()`: topology loading with masses and charges
  - `pyztraj.open_nc()` / `NcReader`: streaming NetCDF trajectory reader
  - C API: `ztraj_load_prmtop`, `ztraj_open_nc`, `ztraj_read_nc_frame`, `ztraj_close_nc`
- #96 AMBER NetCDF trajectory writer (.nc)
  - NcWriter with open/writeFrame/close API, orthogonal and triclinic box support
  - CLI `ztraj convert` supports .nc output (NC ↔ XTC/TRR/DCD)
  - Python `NcWriter` class and C API (`ztraj_open_nc_writer`, etc.)

### Changed
- Topology gains optional `charges` and `explicit_masses` fields (null when absent)
- `Topology.masses()` prefers explicit force-field masses over element-derived values
- `Topology.validate()` checks charges/explicit_masses length consistency

### Fixed
- `ztraj_get_n_atoms` C API uses topology atom count (was frame count, returned 0 for topology-only formats)
- Analysis C API functions validate n_atoms against topology (was frame, broke prmtop workflow)

## [0.6.0] - 2026-03-29

### Added
- #78 Interactive marimo notebook for trajectory analysis
- #88 CLAUDE.md with project conventions and build instructions

### Fixed
- #79 Infer D-H bonds when topology lacks bond records
- #85 Address review findings across CLI, FFI, packaging, and CI
  - Extract duplicate validation helpers to shared module
  - Replace `std.process.exit(1)` with proper error returns
  - Add `n_atoms` validation to C API dihedral/DSSP exports
  - Fix contacts reallocation path
  - Add Windows CI support
  - Tighten publish workflow tag pattern
- #87 Handle DSSP compute errors individually instead of catch-all

## [0.5.1] - 2026-03-26

### Added
- #75 Progress reporting for CLI frame loading and per-frame analysis (`std.Progress`)

## [0.5.0] - 2026-03-26

### Added
- #68 Multi-threading for distances, RMSF, contacts with `--threads` CLI flag
- #69 Multi-threading for RDF, MSD, hydrogen bonds
- #70 Multi-threading for PCA covariance matrix
- #71 SASA bitmask algorithm option (`shrake_rupley_bitmask`)
- #73 Expose SASA bitmask algorithm in C API and Python (`algorithm` parameter)

### Performance
- #67 SIMD vectorize geometry modules (center, rg, distances, rmsd, superpose)
- #68 SIMD inner loop for RMSF computation
- #69 SIMD inner loops for RDF distance computation and MSD displacement
- #70 SIMD outer product vectorization for PCA covariance matrix
- #70 DSSP near-pair finding reduced from O(n_res^2) to O(n_res) via cell-list spatial indexing
- #72 Spatial cell list for hydrogen bond acceptor lookup (50-100x for large proteins)
- #72 SIMD batch distance testing in neighbor list construction

### Changed
- #66 Update GitHub Actions to Node.js 24

## [0.4.2] - 2026-03-25

### Fixed
- #64 fix: use basename for program name in CLI help

### Changed
- #63 docs: clarify PyPI vs source installation

## [0.4.1] - 2026-03-24

### Added
- Python bindings for all I/O formats: `load_gro`, `load_mmcif`, `open_trr`, `open_dcd`
- Python file writers: `write_pdb`, `write_gro`, `XtcWriter`, `TrrWriter` context managers
- Python protein dihedral functions: `compute_phi`, `compute_psi`, `compute_omega`, `compute_chi`
- Python DSSP secondary structure: `compute_dssp`
- Python atom selection: `Structure.select()` method (backbone, protein, water, by name)
- C API: structure loaders (`ztraj_load_gro`, `ztraj_load_mmcif`)
- C API: trajectory readers (`ztraj_open_trr/dcd` + read/close)
- C API: file writers (`ztraj_write_pdb/gro`, `ztraj_open_xtc/trr_writer` + write/close)
- C API: protein dihedrals (`ztraj_compute_phi/psi/omega/chi`)
- C API: DSSP (`ztraj_compute_dssp`)
- C API: atom selection (`ztraj_select_keyword`, `ztraj_select_name`)

### Fixed
- Analysis functions now work with GRO/mmCIF-loaded structures (format-aware topology reloading)
- Writer close errors properly surfaced in Python (not silently discarded)
- ResourceWarning for unclosed trajectory writers

### Changed
- pyproject.toml version bumped to 0.4.1
- Refactored `_load_structure` helper and `_TrajectoryReader`/`_TrajectoryWriter` base classes

## [0.4.0] - 2026-03-23

### Added
- GRO (GROMACS) format support for topology and coordinate reading
  - Dynamic coordinate field width detection (handles variable precision)
  - Orthogonal and triclinic box vector support
  - Automatic nm-to-Angstrom unit conversion
- `summary` CLI command: show structure/trajectory overview (atoms, residues, chains, box, elements)
- `convert` CLI command: convert between structure and trajectory formats
  - PDB and GRO file writers for structure format conversion
  - XTC and TRR writers for trajectory format conversion (via zxdrfile v0.2.0)
  - Auto-detects output format from file extension

### Fixed
- GRO element inference for ions and metals (Fe, Zn, Na, Cl, Mg, etc.)
  - Uses residue name context to distinguish from protein atom names
  - Supports GROMACS, CHARMM (SOD/CLA/POT), and AMBER naming conventions

### Changed
- Upgraded zxdrfile dependency from v0.1.1 to v0.2.0

## [0.3.0] - 2026-03-21

### Added
- Native DSSP secondary structure assignment (replaced vendored zdssp)
- Protein-specific dihedrals: phi, psi, omega, chi1-chi4 CLI commands
- Structural superposition (QCP-based optimal alignment with `Frame.initView`)
- PBC support: wrap coordinates, minimum image distance, make molecules whole
- TRR trajectory format support (GROMACS)
- Native contacts Q value (hard-cut and soft-cut)
- MSD (Mean Square Displacement) for diffusion analysis
- PCA (Principal Component Analysis) of coordinate fluctuations
- Validation suite expanded to 14 tests (pytest-based, vs mdtraj references)
  - Added phi/psi, superposition, PBC distance, DSSP, SASA validations
- `Frame.initView()` for safe non-owning views over const coordinate slices

### Changed
- DSSP: native implementation using ztraj types (atom indices into Frame)
  instead of vendored zdssp copy (removed 9058 lines)
- Validation suite moved from PEP 723 script to pytest
- Python `_pack_frames` helper extracted to eliminate 3× duplication
- CI validation job uses pytest instead of standalone script

### Fixed
- Superposition S matrix convention (was transposed vs rmsd.zig)
- PBC box validation (reject zero/negative diagonals)
- PCA dimension overflow guard (reject dim > 30,000)
- Native contacts bounds check on atom indices
- `@constCast` eliminated from C API via `Frame.initView()`

## [0.2.0] - 2026-03-19

### Added
- SASA computation via zsasa dependency (Shrake-Rupley algorithm, element-based VdW radii)
- `all` command: combined analysis (RMSD, RMSF, Rg, SASA, COM, hbonds, contacts) in one pass
- Python `analyze_all()` convenience function for batch trajectory analysis
- `compute_sasa()` Python API with per-atom and total SASA

### Changed
- Split monolithic `core.py` (1080 lines) into focused modules:
  `_helpers.py`, `io.py`, `geometry.py`, `analysis.py`, `combined.py`
- External Python API unchanged (all re-exported from `__init__.py`)

### Fixed
- PyPI publish action: use tag instead of SHA for Docker-based action

## [0.1.0] - 2026-03-18

### Added
- Python bindings package `pyztraj` with CFFI-based NumPy API
  - I/O: `load_pdb`, `open_xtc` (streaming XTC reader)
  - Geometry: `compute_distances`, `compute_angles`, `compute_dihedrals`,
    `compute_rmsd`, `compute_rmsf`, `compute_rg`,
    `compute_center_of_mass`, `compute_center_of_geometry`,
    `compute_inertia`, `compute_principal_moments`
  - Analysis: `detect_hbonds`, `compute_contacts`, `compute_rdf`
- C API layer (`src/c_api.zig`) with shared library build target
- Hatchling build hook for automatic Zig compilation during `pip install`
- Bundled CLI binary in PyPI wheel (`pip install pyztraj` installs `ztraj` command)
- GitHub Actions CI (format check, build, Python tests, validation suite)
- GitHub Actions publish workflow (cibuildwheel, PyPI, GitHub Releases)
- Validation suite against mdtraj reference values (9/9 metrics)
- Dihedral angle sign convention fix (IUPAC/Prelog-Klyne)

### Fixed
- Dihedral sign convention: changed cross product order to match IUPAC
- Error handling in validation scripts (exit codes, tracebacks)
