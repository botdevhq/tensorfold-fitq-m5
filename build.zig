//! Build script for TensorFold `mlx_tf`:
//! Builds the standalone `mlx_tf` CLI/server binary and `libmlxtf.dylib` C ABI shared library.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const shaders_mod = b.createModule(.{
        .root_source_file = b.path("kernels/embed.zig"),
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    exe_mod.linkSystemLibrary("objc", .{});
    exe_mod.linkFramework("Metal", .{});
    exe_mod.linkFramework("Foundation", .{});
    exe_mod.linkFramework("ImageIO", .{});
    exe_mod.linkFramework("CoreGraphics", .{});
    exe_mod.linkFramework("CoreFoundation", .{});

    const exe = b.addExecutable(.{
        .name = "mlx_tf",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    lib_mod.linkSystemLibrary("objc", .{});
    lib_mod.linkFramework("Metal", .{});
    lib_mod.linkFramework("Foundation", .{});
    lib_mod.linkFramework("ImageIO", .{});
    lib_mod.linkFramework("CoreGraphics", .{});
    lib_mod.linkFramework("CoreFoundation", .{});

    const lib = b.addLibrary(.{
        .name = "mlxtf",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    b.installArtifact(lib);

    const test_step = b.step("test", "Run unit tests");

    const test_tfq5_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq5.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_tfq5_mod.linkSystemLibrary("objc", .{});
    test_tfq5_mod.linkFramework("Metal", .{});
    test_tfq5_mod.linkFramework("Foundation", .{});
    const test_tfq5 = b.addTest(.{ .root_module = test_tfq5_mod });
    test_step.dependOn(&b.addRunArtifact(test_tfq5).step);

    const test_ergo_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_ergo_mod.linkSystemLibrary("objc", .{});
    test_ergo_mod.linkFramework("Metal", .{});
    test_ergo_mod.linkFramework("Foundation", .{});
    const test_ergo = b.addTest(.{ .root_module = test_ergo_mod });
    test_step.dependOn(&b.addRunArtifact(test_ergo).step);

    const test_fitq_step = b.step("test-fitq", "Run FITQ 1.0 CPU + Metal 4 conformance tests");
    const test_fitq_mod = b.createModule(.{
        .root_source_file = b.path("src/fitq.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_fitq_mod.linkSystemLibrary("objc", .{});
    test_fitq_mod.linkFramework("Metal", .{});
    test_fitq_mod.linkFramework("Foundation", .{});
    const test_fitq = b.addTest(.{ .root_module = test_fitq_mod });
    const run_fitq = b.addRunArtifact(test_fitq);
    test_fitq_step.dependOn(&run_fitq.step);
    test_step.dependOn(&run_fitq.step);

    const bench_fitq_step = b.step("bench-fitq", "Run FITQ 1.0 Fast Metal 4 + M5 NAX parity & benchmark");
    const bench_fitq_mod = b.createModule(.{
        .root_source_file = b.path("src/fitq_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "shaders", .module = shaders_mod } },
    });
    bench_fitq_mod.linkSystemLibrary("objc", .{});
    bench_fitq_mod.linkFramework("Metal", .{});
    bench_fitq_mod.linkFramework("Foundation", .{});
    const bench_fitq_exe = b.addExecutable(.{ .name = "bench_fitq", .root_module = bench_fitq_mod });
    bench_fitq_step.dependOn(&b.addRunArtifact(bench_fitq_exe).step);

    const probe_fitq_step = b.step("probe-fitq", "Run FITQ decode shootout");
    const probe_fitq_mod = b.createModule(.{
        .root_source_file = b.path("src/fitq_probe.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "shaders", .module = shaders_mod } },
    });
    probe_fitq_mod.linkSystemLibrary("objc", .{});
    probe_fitq_mod.linkFramework("Metal", .{});
    probe_fitq_mod.linkFramework("Foundation", .{});
    const probe_fitq_exe = b.addExecutable(.{ .name = "probe_fitq", .root_module = probe_fitq_mod });
    probe_fitq_step.dependOn(&b.addRunArtifact(probe_fitq_exe).step);
}
