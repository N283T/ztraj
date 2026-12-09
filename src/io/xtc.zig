//! XTC trajectory reader for ztraj.
//!
//! Wraps the integrated low-level XDR/XTC reader to yield Frame values in ztraj's SOA layout.
//! Coordinates are converted from nanometers (XTC native) to angstroms (*10.0)
//! at read time. The conversion happens at the I/O boundary; all internal
//! representations use angstroms.

const std = @import("std");
const types = @import("../types.zig");
const xdr = @import("xdr.zig");

const XtcReaderInner = xdr.XtcReader;
const XtcWriterInner = xdr.XtcWriter;
const XtcError = xdr.XtcError;

pub const XtcReadError = error{
    FileNotFound,
    InvalidMagic,
    EndOfFile,
    ReadError,
    DecompressionError,
    OutOfMemory,
};

/// Streaming XTC reader that yields one Frame at a time.
///
/// Usage:
///
///   var reader = try XtcReader.open(io, allocator, "trajectory.xtc");
///   defer reader.deinit();
///
///   while (try reader.next()) |frame| {
///       // frame is valid until the next call to next() or deinit()
///       _ = frame.x[0];
///   }
///
/// The reader reuses a single Frame buffer to avoid per-frame allocations.
/// Coordinates are in angstroms (nm * 10.0 conversion applied at read time).
pub const XtcReader = struct {
    inner: XtcReaderInner,
    /// Reused frame buffer. Valid until the next call to next() or deinit().
    frame: types.Frame,
    allocator: std.mem.Allocator,

    const Self = @This();

    /// Open an XTC file for reading.
    ///
    /// Allocates a single Frame buffer sized to the number of atoms in the file.
    /// Returns error.FileNotFound if the path does not exist.
    pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Self {
        const inner = XtcReaderInner.open(io, allocator, path) catch |err| {
            return switch (err) {
                XtcError.FileNotFound => XtcReadError.FileNotFound,
                XtcError.InvalidMagic => XtcReadError.InvalidMagic,
                XtcError.OutOfMemory => XtcReadError.OutOfMemory,
                else => XtcReadError.ReadError,
            };
        };
        return init(allocator, inner);
    }

    /// Read an XTC file that is already in memory. `bytes` must outlive the
    /// reader; nothing is copied.
    pub fn fromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Self {
        const inner = XtcReaderInner.fromBytes(allocator, bytes) catch |err| {
            return switch (err) {
                XtcError.FileNotFound => XtcReadError.FileNotFound,
                XtcError.InvalidMagic => XtcReadError.InvalidMagic,
                XtcError.OutOfMemory => XtcReadError.OutOfMemory,
                else => XtcReadError.ReadError,
            };
        };
        return init(allocator, inner);
    }

    /// Takes ownership of `inner_arg`, closing it on failure.
    fn init(allocator: std.mem.Allocator, inner_arg: XtcReaderInner) !Self {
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
    /// Returns null at genuine end of file.
    /// Returns an error for any actual read or decompression failure.
    /// The returned pointer is valid until the next call to next() or deinit().
    pub fn next(self: *Self) !?*const types.Frame {
        var xtc_frame = self.inner.readFrame() catch |err| {
            if (err == XtcError.EndOfFile) return null;
            return switch (err) {
                XtcError.InvalidMagic => XtcReadError.InvalidMagic,
                XtcError.OutOfMemory => XtcReadError.OutOfMemory,
                XtcError.DecompressionError => XtcReadError.DecompressionError,
                else => XtcReadError.ReadError,
            };
        };
        defer xtc_frame.deinit(self.allocator);

        const n_atoms: usize = @intCast(self.inner.natoms);

        // Convert AOS (x0,y0,z0, x1,y1,z1, ...) in nm to SOA in angstroms.
        for (0..n_atoms) |i| {
            self.frame.x[i] = xtc_frame.coords[i * 3 + 0] * 10.0;
            self.frame.y[i] = xtc_frame.coords[i * 3 + 1] * 10.0;
            self.frame.z[i] = xtc_frame.coords[i * 3 + 2] * 10.0;
        }

        self.frame.time = xtc_frame.time;
        self.frame.step = xtc_frame.step;

        // Convert box vectors from nm to angstroms.
        var box: [3][3]f32 = undefined;
        for (0..3) |i| {
            for (0..3) |j| {
                box[i][j] = xtc_frame.box[i][j] * 10.0;
            }
        }
        self.frame.box_vectors = box;

        return &self.frame;
    }

    /// Pass the next frame over without unpacking it; false at the end of
    /// the file. A frame says how many bytes it is, so this costs a seek:
    /// use it for the frames a stride or a start frame leaves out. The frame
    /// `next()` last returned stays as it is.
    pub fn skip(self: *Self) !bool {
        self.inner.skipFrame() catch |err| {
            if (err == XtcError.EndOfFile) return false;
            return switch (err) {
                XtcError.InvalidMagic => XtcReadError.InvalidMagic,
                XtcError.DecompressionError => XtcReadError.DecompressionError,
                else => XtcReadError.ReadError,
            };
        };
        return true;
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

/// Streaming XTC writer that writes one Frame at a time.
///
/// Usage:
///
///   var writer = try XtcWriter.open(io, allocator, "trajectory.xtc", n_atoms);
///   defer writer.deinit();
///
///   try writer.writeFrame(frame);
///   try writer.close();
///
/// Coordinates are expected in angstroms and are converted to nanometers
/// (/ 10.0) before writing. Box vectors are also converted from angstroms to nm.
pub const XtcWriter = struct {
    inner: XtcWriterInner,
    coords_buf: []f32,
    allocator: std.mem.Allocator,
    closed: bool = false,

    const Self = @This();

    pub fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8, n_atoms: usize) !Self {
        const natoms_i: i32 = @intCast(n_atoms);
        var inner = try XtcWriterInner.open(io, allocator, path, natoms_i, .write);
        errdefer inner.close() catch {};
        const coords_buf = try allocator.alloc(f32, n_atoms * 3);
        return Self{ .inner = inner, .coords_buf = coords_buf, .allocator = allocator };
    }

    /// Convert a ztraj Frame (Å, SOA) to XTC format (nm, AOS) and write it.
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
            .box = box,
            .coords = self.coords_buf,
            .precision = 1000.0,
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

test "XtcReader compiles and can be deinitialized with no file" {
    // Verify the struct layout is correct without requiring a real XTC file.
    // Structural integrity only — open() will fail gracefully on missing file.
    const allocator = std.testing.allocator;

    const result = XtcReader.open(testIo(), allocator, "nonexistent_file.xtc");
    try std.testing.expectError(XtcReadError.FileNotFound, result);
}

test "XtcReader open error is FileNotFound for missing path" {
    const allocator = std.testing.allocator;
    const err = XtcReader.open(testIo(), allocator, "/no/such/path/trajectory.xtc");
    try std.testing.expectError(XtcReadError.FileNotFound, err);
}

test "XtcReader.fromBytes yields the same frames as open" {
    const allocator = std.testing.allocator;
    const io = testIo();
    const path = "test_data/1l2y.xtc";
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(bytes);

    var from_file = try XtcReader.open(io, allocator, path);
    defer from_file.deinit();
    var from_memory = try XtcReader.fromBytes(allocator, bytes);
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

test "XtcReader.skip leaves next() at the frame after" {
    const allocator = std.testing.allocator;
    const path = "test_data/1l2y.xtc";

    var plain = try XtcReader.open(testIo(), allocator, path);
    defer plain.deinit();
    var skipping = try XtcReader.open(testIo(), allocator, path);
    defer skipping.deinit();

    // Frames 1, 6, 11, ...: four skipped after each one read.
    var index: usize = 0;
    var read: usize = 0;
    while (try plain.next()) |expected| : (index += 1) {
        if (index % 5 != 0) {
            try std.testing.expect(try skipping.skip());
            continue;
        }
        const actual = (try skipping.next()) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(f32, expected.x, actual.x);
        try std.testing.expectEqualSlices(f32, expected.y, actual.y);
        try std.testing.expectEqualSlices(f32, expected.z, actual.z);
        try std.testing.expectEqual(expected.step, actual.step);
        read += 1;
    }
    try std.testing.expectEqual(@as(usize, 38), index);
    try std.testing.expectEqual(@as(usize, 8), read);
    try std.testing.expect(!try skipping.skip());
    try std.testing.expect((try skipping.next()) == null);
}

test "XtcReader.fromBytes refuses damaged input without crashing" {
    const allocator = std.testing.allocator;
    const whole = try std.Io.Dir.cwd().readFileAlloc(testIo(), "test_data/1l2y.xtc", allocator, .unlimited);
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
        var reader = XtcReader.fromBytes(allocator, copy[0..cut]) catch continue;
        defer reader.deinit();
        var frames: usize = 0;
        while (frames < 64) : (frames += 1) {
            const frame = reader.next() catch break;
            if (frame == null) break;
        }
    }
}
