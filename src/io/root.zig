//! ztraj I/O namespace.
//!
//! High-level parsers and trajectory readers/writers live here. Low-level
//! format-native helpers are only exported when they are useful for internal
//! composition or advanced Zig consumers.

const traj = @import("zbiokit_traj");

pub const pdb = @import("pdb.zig");
pub const mmcif = @import("mmcif.zig");
pub const cif_tokenizer = @import("cif_tokenizer.zig");
pub const xtc = traj.xtc;
pub const trr = traj.trr;
pub const dcd = traj.dcd;
pub const gro = traj.gro;
pub const prmtop = traj.prmtop;
pub const nc = traj.nc;
pub const xdr = traj.xdr;
pub const source = traj.source;
