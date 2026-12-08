//! Where a trajectory reader takes its bytes from: a file on disk, or a
//! slice already in memory.
//!
//! The memory source needs no `std.Io`, so readers built on it also work
//! where there is no file system (WebAssembly in a browser, for example).

const std = @import("std");

pub const Source = union(enum) {
    file: File,
    memory: std.Io.Reader,

    pub const File = struct {
        io: std.Io,
        handle: std.Io.File,
        reader: std.Io.File.Reader,
        buffer: []u8,
    };

    pub const OpenError = std.Io.File.OpenError || error{OutOfMemory};

    /// Open `path` for buffered reading. The read buffer is owned by the
    /// source and freed by `close`.
    pub fn openFile(
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
        flags: std.Io.Dir.OpenFileOptions,
        buffer_size: usize,
    ) OpenError!Source {
        const handle = try std.Io.Dir.cwd().openFile(io, path, flags);
        errdefer handle.close(io);
        const buffer = try allocator.alloc(u8, buffer_size);
        return .{ .file = .{
            .io = io,
            .handle = handle,
            .reader = handle.reader(io, buffer),
            .buffer = buffer,
        } };
    }

    /// Read from `bytes`, which must outlive the source. Nothing is copied.
    pub fn fromBytes(bytes: []const u8) Source {
        return .{ .memory = .fixed(bytes) };
    }

    /// The reader to take bytes from. The pointer is into the source, so the
    /// source must not move while the pointer is in use.
    pub fn interface(self: *Source) *std.Io.Reader {
        return switch (self.*) {
            .file => |*f| &f.reader.interface,
            .memory => |*r| r,
        };
    }

    /// Continue reading at `offset` bytes from the start.
    pub fn seekTo(self: *Source, offset: u64) error{SeekFailed}!void {
        switch (self.*) {
            .file => |*f| f.reader.seekTo(offset) catch return error.SeekFailed,
            .memory => |*r| {
                if (offset > r.end) return error.SeekFailed;
                r.seek = @intCast(offset);
            },
        }
    }

    /// Skip `count` bytes forward. Skipping past the end of a memory source
    /// fails; a file reports the end at the next read instead.
    pub fn skip(self: *Source, count: u64) error{SeekFailed}!void {
        switch (self.*) {
            .file => |*f| {
                const offset = std.math.cast(i64, count) orelse return error.SeekFailed;
                f.reader.seekBy(offset) catch return error.SeekFailed;
            },
            .memory => |*r| {
                if (count > r.end - r.seek) return error.SeekFailed;
                r.seek += @intCast(count);
            },
        }
    }

    /// Total size in bytes, or null when a file's size cannot be told.
    /// Readers use it to refuse a header that announces more atoms than
    /// the data could hold, before allocating for them.
    pub fn size(self: *Source) ?u64 {
        return switch (self.*) {
            .file => |*f| f.handle.length(f.io) catch null,
            .memory => |*r| r.end,
        };
    }

    /// Close the file and free its buffer; a memory source holds nothing.
    pub fn close(self: *Source, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .file => |*f| {
                allocator.free(f.buffer);
                f.handle.close(f.io);
            },
            .memory => {},
        }
    }
};

test "a memory source reads, seeks and skips" {
    var source = Source.fromBytes("abcdefgh");
    defer source.close(std.testing.allocator);

    try std.testing.expectEqual(@as(?u64, 8), source.size());
    try std.testing.expectEqualStrings("abc", try source.interface().take(3));
    try source.skip(2);
    try std.testing.expectEqualStrings("fg", try source.interface().take(2));
    try source.seekTo(1);
    try std.testing.expectEqualStrings("b", try source.interface().take(1));

    try std.testing.expectError(error.SeekFailed, source.skip(8));
    try std.testing.expectError(error.SeekFailed, source.seekTo(9));
    try source.seekTo(8);
    try std.testing.expectError(error.EndOfStream, source.interface().takeByte());
}
