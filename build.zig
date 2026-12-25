const std = @import("std");

const version = "0.11.0";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const zbiokit_commons_dep = b.dependency("zbiokit_commons", .{
        .target = target,
        .optimize = optimize,
    });
    const zbiokit_traj_mod = zbiokit_commons_dep.module("traj");

    // Standalone structure/trajectory I/O module (no zsasa dependency).
    const io_mod = b.addModule("ztraj-io", .{
        .root_source_file = b.path("src/io_root.zig"),
        .target = target,
        .imports = &.{
            .{ .name = "zbiokit_traj", .module = zbiokit_traj_mod },
        },
    });

    // Compile-check the standalone ztraj-io module on its own.
    const test_step = b.step("test", "Run tests");
    const io_tests = b.addTest(.{ .root_module = io_mod });
    test_step.dependOn(&io_tests.step);

    const zsasa_mod = b.dependency("zsasa", .{
        .target = target,
        .optimize = optimize,
    }).module("zsasa");

    const link_libc = target.result.os.tag == .macos or (target.result.os.tag == .linux and target.result.abi.isGnu());

    // Library module (exposed to package consumers via zig fetch)
    const mod = b.addModule("ztraj", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .link_libc = link_libc,
        .imports = &.{
            .{ .name = "zbiokit_traj", .module = zbiokit_traj_mod },
            .{ .name = "zsasa", .module = zsasa_mod },
        },
    });

    // Shared library (C API for Python bindings)
    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "ztraj",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zbiokit_traj", .module = zbiokit_traj_mod },
                .{ .name = "zsasa", .module = zsasa_mod },
            },
        }),
    });
    b.installArtifact(lib);

    // CLI executable
    const options = b.addOptions();
    options.addOption([]const u8, "version", version);

    const exe = b.addExecutable(.{
        .name = "ztraj",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
            .imports = &.{
                .{ .name = "ztraj", .module = mod },
                .{ .name = "build_options", .module = options.createModule() },
            },
        }),
    });
    b.installArtifact(exe);

    // Run step
    const run_step = b.step("run", "Run the app");
    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    // Test step
    const mod_tests = b.addTest(.{ .root_module = mod });
    const exe_tests = b.addTest(.{ .root_module = exe.root_module });
    test_step.dependOn(&b.addRunArtifact(mod_tests).step);
    test_step.dependOn(&b.addRunArtifact(exe_tests).step);

    // C API: tests are verified via Python integration tests.
    // The shared library compiles c_api.zig; Zig-level c_api tests cannot run
    // as a separate module because pdb.zig's @embedFile uses relative paths
    // that go outside the c_api module's package root.

    // Docs step (zig autodoc)
    const docs_lib = b.addLibrary(.{
        .linkage = .static,
        .name = "ztraj",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .imports = &.{
                .{ .name = "zbiokit_traj", .module = zbiokit_traj_mod },
            },
        }),
    });
    const install_docs = b.addInstallDirectory(.{
        .source_dir = docs_lib.getEmittedDocs(),
        .install_dir = .prefix,
        .install_subdir = "docs",
    });
    const docs_step = b.step("docs", "Emit autodoc to zig-out/docs");
    docs_step.dependOn(&install_docs.step);
}
