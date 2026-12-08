//! TRR trajectory reader for ztraj.
//!
//! Wraps the integrated low-level XDR/TRR reader to yield Frame values in ztraj's SOA layout.
//! TRR files store coordinates, velocities, and forces (all optional).
//! Only coordinates are converted; velocities and forces are discarded.
//! Coordinates are converted from nanometers (TRR native) to angstroms (*10.0)
//! at read time.

const std = @import("std");
const types = @import("../types.zig");
const xdr = @import("xdr.zig");

const TrrReaderInner = xdr.TrrReader;
const TrrWriterInner = xdr.TrrWriter;
const TrrError = xdr.TrrError;

pub const TrrReadError = error{
    FileNotFound,
    InvalidMagic,
    InvalidHeader,
    EndOfFile,
    ReadError,
    OutOfMemory,
};

/// Streaming TRR reader that yields one Frame at a time.
///
/// Usage:
///
///   var reader = try TrrReader.open(io, allocator, "trajectory.trr");
///   defer reader.deinit();
///
///   while (try reader.next()) |frame| {
///       _ = frame.x[0];
///   }
///
/// The reader reuses a single Frame buffer to avoid per-frame allocations.
/// Coordinates are in angstroms (nm * 10.0 conversion applied at read time).
pub const TrrReader = struct {
    inner: TrrReaderInner,
    frame: types.Frame,
    allocator: std.mem.Allocator,

    const Self = @This();

    /// Open a TRR file for reading.
    pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Self {
        const inner = TrrReaderInner.open(io, allocator, path) catch |err| {
            return switch (err) {
                TrrError.FileNotFound => TrrReadError.FileNotFound,
                TrrError.InvalidMagic => TrrReadError.InvalidMagic,
                TrrError.InvalidHeader => TrrReadError.InvalidHeader,
                TrrError.OutOfMemory => TrrReadError.OutOfMemory,
                else => TrrReadError.ReadError,
            };
        };
        return init(allocator, inner);
    }

    /// Read a TRR file that is already in memory. `bytes` must outlive the
    /// reader; nothing is copied.
    pub fn fromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Self {
        const inner = TrrReaderInner.fromBytes(allocator, bytes) catch |err| {
            return switch (err) {
                TrrError.FileNotFound => TrrReadError.FileNotFound,
                TrrError.InvalidMagic => TrrReadError.InvalidMagic,
                TrrError.InvalidHeader => TrrReadError.InvalidHeader,
                TrrError.OutOfMemory => TrrReadError.OutOfMemory,
                else => TrrReadError.ReadError,
            };
        };
        return init(allocator, inner);
    }

    /// Takes ownership of `inner_arg`, closing it on failure.
    fn init(allocator: std.mem.Allocator, inner_arg: TrrReaderInner) !Self {
        var inner = inner_arg;
        errdefer inner.close();

        const n_atoms: usize = @intCast(inner.natoms);
        const frame = try types.Frame.init(allocator, n_atoms);

        return Self{
            .inner = inner,
            .frame = frame,
            .allocator = allocator,
        };
    }

    /// Read the next frame.
    ///
    /// Returns a pointer to the internal frame buffer on success.
    /// Returns null at end of file.
    /// Skips frames without coordinates (velocity-only or force-only).
    pub fn next(self: *Self) !?*const types.Frame {
        while (true) {
            var trr_frame = self.inner.readFrame() catch |err| {
                if (err == TrrError.EndOfFile) return null;
                return switch (err) {
                    TrrError.InvalidMagic => TrrReadError.InvalidMagic,
                    TrrError.InvalidHeader => TrrReadError.InvalidHeader,
                    TrrError.OutOfMemory => TrrReadError.OutOfMemory,
                    else => TrrReadError.ReadError,
                };
            };
            defer trr_frame.deinit(self.allocator);

            // Skip frames without coordinates
            const coords = trr_frame.coords orelse continue;

            const n_atoms: usize = @intCast(self.inner.natoms);

            // Convert AOS nm to SOA angstroms
            for (0..n_atoms) |i| {
                self.frame.x[i] = coords[i * 3 + 0] * 10.0;
                self.frame.y[i] = coords[i * 3 + 1] * 10.0;
                self.frame.z[i] = coords[i * 3 + 2] * 10.0;
            }

            self.frame.time = trr_frame.time;
            self.frame.step = trr_frame.step;

            // Convert box vectors from nm to angstroms
            var box: [3][3]f32 = undefined;
            for (0..3) |i| {
                for (0..3) |j| {
                    box[i][j] = trr_frame.box[i][j] * 10.0;
                }
            }
            self.frame.box_vectors = box;

            return &self.frame;
        }
    }

    /// Free the Frame buffer and close the underlying file.
    pub fn deinit(self: *Self) void {
        self.frame.deinit();
        self.inner.close();
    }

    /// Number of atoms in the trajectory.
    pub fn nAtoms(self: *const Self) u32 {
        return @intCast(self.inner.natoms);
    }
};

/// Streaming TRR writer that writes one Frame at a time.
///
/// Usage:
///
///   var writer = try TrrWriter.open(io, allocator, "trajectory.trr", n_atoms);
///   defer writer.deinit();
///
///   try writer.writeFrame(frame);
///   try writer.close();
///
/// Coordinates are expected in angstroms and are converted to nanometers
/// (/ 10.0) before writing. Box vectors are also converted from angstroms to nm.
/// Only coordinates are written (has_x = true); velocities and forces are omitted.
pub const TrrWriter = struct {
    inner: TrrWriterInner,
    coords_buf: []f32,
    allocator: std.mem.Allocator,
    closed: bool = false,

    const Self = @This();

    pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8, n_atoms: usize) !Self {
        const natoms_i: i32 = @intCast(n_atoms);
        var inner = try TrrWriterInner.open(io, allocator, path, natoms_i, .write);
        errdefer inner.close() catch {};
        const coords_buf = try allocator.alloc(f32, n_atoms * 3);
        return Self{ .inner = inner, .coords_buf = coords_buf, .allocator = allocator };
    }

    /// Convert a ztraj Frame (Å, SOA) to TRR format (nm, AOS) and write it.
    pub fn writeFrame(self: *Self, frame: types.Frame) !void {
        const n = frame.x.len;
        for (0..n) |i| {
            self.coords_buf[i * 3 + 0] = frame.x[i] / 10.0;
            self.coords_buf[i * 3 + 1] = frame.y[i] / 10.0;
            self.coords_buf[i * 3 + 2] = frame.z[i] / 10.0;
        }
        var box: [3][3]f32 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
        if (frame.box_vectors) |bv| {
            for (0..3) |r| {
                for (0..3) |c| {
                    box[r][c] = bv[r][c] / 10.0;
                }
            }
        }
        try self.inner.writeFrame(.{
            .step = frame.step,
            .time = frame.time,
            .lambda = 0.0,
            .box = box,
            .has_x = true,
            .has_v = false,
            .has_f = false,
            .coords = self.coords_buf,
            .velocities = null,
            .forces = null,
        });
    }

    /// Flush and close the file, then free all resources.
    pub fn close(self: *Self) !void {
        defer {
            self.allocator.free(self.coords_buf);
            self.coords_buf = &.{};
            self.closed = true;
        }
        try self.inner.close();
    }

    /// Best-effort cleanup. Frees buffer and closes inner if not already closed.
    pub fn deinit(self: *Self) void {
        if (self.coords_buf.len > 0) {
            self.allocator.free(self.coords_buf);
            self.coords_buf = &.{};
        }
        if (!self.closed) {
            self.inner.close() catch {};
            self.closed = true;
        }
    }
};

// ============================================================================
// Tests
// ============================================================================

fn testIo() std.Io {
    const t = struct {
        var threaded: std.Io.Threaded = .init_single_threaded;
    };
    return t.threaded.io();
}

test "TrrReader: missing file returns FileNotFound" {
    const allocator = std.testing.allocator;
    const result = TrrReader.open(testIo(), allocator, "nonexistent_file.trr");
    try std.testing.expectError(TrrReadError.FileNotFound, result);
}

test "TrrReader.fromBytes yields the same frames as open" {
    const allocator = std.testing.allocator;
    const io = testIo();
    const path = "test_data/frame0.trr";
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(bytes);

    var from_file = try TrrReader.open(io, allocator, path);
    defer from_file.deinit();
    var from_memory = try TrrReader.fromBytes(allocator, bytes);
    defer from_memory.deinit();
    try std.testing.expectEqual(from_file.nAtoms(), from_memory.nAtoms());

    var frames: usize = 0;
    while (try from_file.next()) |expected| {
        const actual = (try from_memory.next()) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(f32, expected.x, actual.x);
        try std.testing.expectEqualSlices(f32, expected.y, actual.y);
        try std.testing.expectEqualSlices(f32, expected.z, actual.z);
        try std.testing.expectEqual(expected.time, actual.time);
        try std.testing.expectEqual(expected.step, actual.step);
        try std.testing.expectEqual(expected.box_vectors, actual.box_vectors);
        frames += 1;
    }
    try std.testing.expect((try from_memory.next()) == null);
    try std.testing.expect(frames > 0);
}

test "TrrReader.fromBytes refuses damaged input without crashing" {
    const allocator = std.testing.allocator;
    const whole = try std.Io.Dir.cwd().readFileAlloc(testIo(), "test_data/frame0.trr", allocator, .unlimited);
    defer allocator.free(whole);
    const bytes = whole[0..@min(whole.len, 20000)];

    var prng: std.Random.DefaultPrng = .init(7);
    const random = prng.random();
    for (0..600) |round| {
        const copy = try allocator.dupe(u8, bytes);
        defer allocator.free(copy);
        // Garble a few bytes, the header's among them, or cut the file short.
        for (0..1 + round % 4) |_| {
            const limit = if (round % 2 == 0) @min(copy.len, 120) else copy.len;
            copy[random.uintLessThan(usize, limit)] = random.int(u8);
        }
        const cut = if (round % 5 == 0) random.uintLessThan(usize, copy.len) else copy.len;
        var reader = TrrReader.fromBytes(allocator, copy[0..cut]) catch continue;
        defer reader.deinit();
        var frames: usize = 0;
        while (frames < 64) : (frames += 1) {
            const frame = reader.next() catch break;
            if (frame == null) break;
        }
    }
}
