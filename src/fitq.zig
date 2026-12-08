//! FITQ 1.0 container loader, SHA-256 integrity verifier, CPU reference decoder,
//! and Metal 4 direct-to-INT8 trellis unpack / matvec engine for TensorFold `mlx_tf`.
//!
//! Verified against:
//!   - All 19 official specification test vectors in `FORMAT.md` (§6.8) on CPU and Metal 4 GPU.
//!   - All 3 official golden conformance `.fitq` files (`rows.fitq`, `ends.fitq`, `drafter.fitq`)
//!     against `vectors/EXPECTED.json`.
const std = @import("std");
const metal = @import("metal4.zig");
const shaders = @import("shaders");
const sf = @import("safetensors.zig");

pub const magic = "FITQ";

pub const SYA_K = [4]u32{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
pub const FITQ_K0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const FITQ_K1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

pub const CodeType = enum(u32) {
    t2 = 0,
    t2p5 = 1,
    t3 = 2,
    t3p5 = 3,
    t4 = 4,
    t5 = 5,
    t6 = 6,

    pub fn fromName(s: []const u8) !CodeType {
        if (std.mem.eql(u8, s, "t2")) return .t2;
        if (std.mem.eql(u8, s, "t2p5")) return .t2p5;
        if (std.mem.eql(u8, s, "t3")) return .t3;
        if (std.mem.eql(u8, s, "t3p5")) return .t3p5;
        if (std.mem.eql(u8, s, "t4")) return .t4;
        if (std.mem.eql(u8, s, "t5")) return .t5;
        if (std.mem.eql(u8, s, "t6")) return .t6;
        return error.UnknownCodeType;
    }

    pub const Spec = struct {
        L: u32,
        kS: u32,
        W: u32,
        c256: u32,
        kS_c: u32 = 0,
        f_bits: u32 = 0,
        is_q2: bool = false,
        sc: u32 = 0,
        delta: u32 = 0,

        pub fn isSplit(self: Spec) bool {
            return self.f_bits > 0;
        }
        pub fn centre(self: Spec) f32 {
            return @as(f32, @floatFromInt(self.c256)) / 256.0;
        }
        pub fn centreF64(self: Spec) f64 {
            return @as(f64, @floatFromInt(self.c256)) / 256.0;
        }
    };

    pub fn spec(self: CodeType) Spec {
        return switch (self) {
            .t2 => .{ .L = 32, .kS = 8, .W = 16, .c256 = 32347 },
            .t2p5 => .{ .L = 32, .kS = 10, .W = 20, .c256 = 32347 },
            .t3 => .{ .L = 32, .kS = 12, .W = 24, .c256 = 32347 },
            .t3p5 => .{ .L = 24, .kS = 14, .W = 28, .c256 = 5376, .kS_c = 6, .f_bits = 2, .is_q2 = true, .sc = 1, .delta = 4 },
            .t4 => .{ .L = 32, .kS = 16, .W = 32, .c256 = 7296, .kS_c = 8, .f_bits = 2, .is_q2 = false, .sc = 1, .delta = 4 },
            .t5 => .{ .L = 32, .kS = 20, .W = 40, .c256 = 29312, .kS_c = 8, .f_bits = 3, .is_q2 = false, .sc = 4, .delta = 7 },
            .t6 => .{ .L = 32, .kS = 24, .W = 48, .c256 = 28800, .kS_c = 8, .f_bits = 4, .is_q2 = false, .sc = 4, .delta = 3 },
        };
    }

    pub fn ringWords(self: CodeType, nvals: usize) usize {
        const sp = self.spec();
        const ns = nvals / 4;
        const bits = ns * sp.kS;
        return (bits + 31) / 32;
    }

    pub fn rowWords(self: CodeType, d: usize) usize {
        const sp = self.spec();
        const nfull = d / 256;
        const r = d % 256;
        const tail_bits = (r / 4) * sp.kS;
        return nfull * sp.W + (tail_bits + 31) / 32;
    }
};

fn extractWindow(words: []const u32, B: usize, k_step: usize, L: u32, t: usize) u32 {
    const raw_s0: isize = @as(isize, @intCast((t + 1) * k_step)) - @as(isize, @intCast(L));
    const Bi: isize = @intCast(B);
    const s0: usize = @intCast(@mod(raw_s0, Bi));
    if (B == 32 * words.len) {
        const j = s0 / 32;
        const off: u6 = @intCast(s0 % 32);
        const w0: u64 = words[j];
        const w1: u64 = words[if (j + 1 < words.len) j + 1 else 0];
        const comb: u64 = (w0 << 32) | w1;
        const sh: u6 = @intCast(64 - @as(u32, off) - L);
        const mask: u64 = if (L == 32) 0xFFFFFFFF else (@as(u64, 1) << @intCast(L)) - 1;
        return @truncate((comb >> sh) & mask);
    }
    var acc: u32 = 0;
    for (0..L) |k| {
        var p = s0 + k;
        if (p >= B) p -= B;
        const bit: u32 = (words[p >> 5] >> @intCast(31 - (p & 31))) & 1;
        acc = (acc << 1) | bit;
    }
    return acc;
}

fn extractFine(wf: []const u32, f_bits: u32, t: usize) u32 {
    if (f_bits == 2) {
        const sh: u5 = @intCast(2 * (t & 3));
        return (wf[t >> 2] >> sh) & 0x03030303;
    }
    if (f_bits == 4) {
        const sh: u5 = @intCast(4 * (t & 1));
        return (wf[t >> 1] >> sh) & 0x0F0F0F0F;
    }
    // f_bits == 3
    const g = t >> 3;
    return switch (t & 7) {
        0 => wf[3 * g] & 0x07070707,
        1 => (wf[3 * g] >> 3) & 0x07070707,
        2 => wf[3 * g + 1] & 0x07070707,
        3 => (wf[3 * g + 1] >> 3) & 0x07070707,
        4 => wf[3 * g + 2] & 0x07070707,
        5 => (wf[3 * g + 2] >> 3) & 0x07070707,
        6 => ((wf[3 * g] >> 6) & 0x03030303) | ((wf[3 * g + 1] >> 4) & 0x04040404),
        else => ((wf[3 * g + 1] >> 7) & 0x01010101) | ((wf[3 * g + 2] >> 5) & 0x06060606),
    };
}

/// CPU reference decoder for one ring of `nvals` u8 values (nvals must be a positive multiple of 32).
pub fn decodeRingCpu(words: []const u32, nvals: usize, ct: CodeType, out_q: []u8) !void {
    if (nvals == 0 or (nvals & 31) != 0 or out_q.len < nvals) return error.InvalidRingSize;
    const sp = ct.spec();
    const ns = nvals / 4;
    const nw_exp = ct.ringWords(nvals);
    if (words.len != nw_exp) return error.InvalidWordCount;

    if (sp.isSplit()) {
        const B_c = ns * sp.kS_c;
        const W_c = (B_c + 31) / 32;
        const wc = words[0..W_c];
        const wf = words[W_c..];
        for (0..ns) |t| {
            const state = extractWindow(wc, B_c, sp.kS_c, sp.L, t);
            const f = extractFine(wf, sp.f_bits, t);
            const A = state *% FITQ_K0[t & 3];
            var c = (A & 0x0F0F0F0F) +% ((A >> 4) & 0x0F0F0F0F);
            if (!sp.is_q2) {
                const B_ = state *% FITQ_K1[t & 3];
                c = c +% (B_ & 0x0F0F0F0F);
            }
            const r = sp.sc *% c +% sp.delta *% f;
            out_q[4 * t + 0] = @truncate(r);
            out_q[4 * t + 1] = @truncate(r >> 8);
            out_q[4 * t + 2] = @truncate(r >> 16);
            out_q[4 * t + 3] = @truncate(r >> 24);
        }
    } else {
        const B = ns * sp.kS;
        for (0..ns) |t| {
            const state = extractWindow(words, B, sp.kS, sp.L, t);
            const r1 = state *% SYA_K[t & 3];
            const r = (r1 & 0x87878787) *% 0x11 +% r1;
            out_q[4 * t + 0] = @truncate(r);
            out_q[4 * t + 1] = @truncate(r >> 8);
            out_q[4 * t + 2] = @truncate(r >> 16);
            out_q[4 * t + 3] = @truncate(r >> 24);
        }
    }
}

pub fn checkRingPadBits(words: []const u32, nvals: usize, ct: CodeType) bool {
    if (nvals == 0 or (nvals & 31) != 0) return false;
    const sp = ct.spec();
    const ns = nvals / 4;
    if (sp.isSplit()) {
        const B_c = ns * sp.kS_c;
        const W_c = (B_c + 31) / 32;
        const cpad: u5 = @intCast(32 * W_c - B_c);
        if (cpad > 0 and (words[W_c - 1] & ((@as(u32, 1) << cpad) - 1)) != 0) return false;
        return true;
    }
    const B = ns * sp.kS;
    const nw = (B + 31) / 32;
    const pad: u5 = @intCast(32 * nw - B);
    if (pad > 0 and (words[nw - 1] & ((@as(u32, 1) << pad) - 1)) != 0) return false;
    return true;
}

pub fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn qToWeightF32(q: u8, ct: CodeType, unit: f32, srow: f32) f32 {
    const v = (@as(f32, @floatFromInt(q)) - ct.spec().centre()) * unit;
    return v * srow;
}

/// Sylvester FWHT in-place along contiguous blocks of length `block` (fp64), scaled by 1/sqrt(block).
pub fn fwhtInplaceF64(data: []f64, block: usize) void {
    if (block <= 1) return;
    const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(block)));
    var off: usize = 0;
    while (off < data.len) : (off += block) {
        const seg = data[off .. off + block];
        var h: usize = 1;
        while (h < block) : (h *= 2) {
            var i: usize = 0;
            while (i < block) : (i += 2 * h) {
                for (0..h) |j| {
                    const a = seg[i + j];
                    const b = seg[i + j + h];
                    seg[i + j] = a + b;
                    seg[i + j + h] = a - b;
                }
            }
        }
        for (seg) |*v| v.* *= inv_sqrt;
    }
}

/// FORMAT.md §7.2: W = diag(s_out) had_out W~ had_in diag(s_in) in fp64 -> fp32.
pub fn unrotateCpu(
    a: std.mem.Allocator,
    wt_f32: []const f32,
    N: usize,
    K: usize,
    sig_in: ?[]const u8,
    b_in: usize,
    sig_out: ?[]const u8,
    b_out: usize,
) ![]f32 {
    var x = try a.alloc(f64, N * K);
    defer a.free(x);
    for (wt_f32, 0..) |v, i| x[i] = @floatCast(v);

    if (b_in > 1) {
        const si = sig_in orelse return error.MissingSignIn;
        for (0..N) |r| {
            const row = x[r * K .. (r + 1) * K];
            fwhtInplaceF64(row, b_in);
            for (0..K) |c| {
                if (si[c] != 0) row[c] = -row[c];
            }
        }
    }
    if (b_out > 1) {
        const so = sig_out orelse return error.MissingSignOut;
        var col_buf = try a.alloc(f64, N);
        defer a.free(col_buf);
        for (0..K) |c| {
            for (0..N) |r| col_buf[r] = x[r * K + c];
            fwhtInplaceF64(col_buf, b_out);
            for (0..N) |r| {
                x[r * K + c] = if (so[r] != 0) -col_buf[r] else col_buf[r];
            }
        }
    }
    const out = try a.alloc(f32, N * K);
    for (x, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

pub const TensorKind = enum {
    packed_mat,
    plain8,
    int8row,
    packedrow,
    exact,
    signs,
};

pub const PartSpan = struct {
    offset: usize,
    nbytes: usize,
};

pub const TensorRecord = struct {
    name: []const u8,
    kind: TensorKind,
    layer: i64,
    role: []const u8,
    shape: []usize,
    code: ?CodeType = null,
    unit: f32 = 0,
    rot_in: usize = 1,
    rot_out: usize = 1,
    sign_in: ?[]const u8 = null,
    dtype: ?[]const u8 = null,
    n_signs: usize = 0,
    block_signs: usize = 0,
    parts: std.StringHashMap(PartSpan),

    pub fn deinit(self: *TensorRecord, a: std.mem.Allocator) void {
        a.free(self.shape);
        self.parts.deinit();
    }
};

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn align64(x: usize) usize {
    return (x + 63) & ~@as(usize, 63);
}

/// Complete FITQ 1.0 file loader with mmap + SHA-256 verification.
pub const FitqFile = struct {
    allocator: std.mem.Allocator,
    mapped: []const u8,
    header_text: []const u8,
    payload: []const u8,
    parsed_json: std.json.Parsed(std.json.Value),
    tensors: std.StringHashMap(TensorRecord),

    pub fn open(a: std.mem.Allocator, path: []const u8, verify_hashes: bool) !FitqFile {
        const mapped = try sf.mapFile(a, path);
        errdefer sf.unmapFile(mapped);
        const fsize = mapped.len;
        if (fsize < 16) return error.FileTooShort;

        if (!std.mem.eql(u8, mapped[0..4], magic)) return error.BadMagic;
        const cver = std.mem.readInt(u32, mapped[4..8], .little);
        if (cver != 1) return error.UnsupportedContainerVersion;
        const H_u64 = std.mem.readInt(u64, mapped[8..16], .little);
        const H: usize = @intCast(H_u64);
        if ((16 + H) % 64 != 0 or 16 + H > fsize) return error.BadHeaderLength;

        const raw_hdr = mapped[16 .. 16 + H];
        var trimmed_len = raw_hdr.len;
        while (trimmed_len > 0 and raw_hdr[trimmed_len - 1] == ' ') trimmed_len -= 1;
        if (align64(16 + trimmed_len) - 16 != H) return error.BadHeaderPadding;
        const header_text = raw_hdr[0..trimmed_len];
        const payload = mapped[16 + H ..];

        var parsed = try std.json.parseFromSlice(std.json.Value, a, header_text, .{});
        errdefer parsed.deinit();

        if (parsed.value != .object) return error.HeaderNotObject;
        const root = parsed.value.object;
        const fmt_v = root.get("format") orelse return error.MissingFormat;
        if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, magic)) return error.BadFormatField;
        const ver_v = root.get("version") orelse return error.MissingVersion;
        if (ver_v != .integer or ver_v.integer != 1) return error.BadVersionField;
        const meta_v = root.get("meta") orelse return error.MissingMeta;
        if (meta_v != .object) return error.BadMeta;
        const tensors_v = root.get("tensors") orelse return error.MissingTensors;
        if (tensors_v != .object) return error.BadTensors;

        // Verify meta.signature (§4.2.1): replace 64 hex chars inside "signature":"<64>" with 64 zeros
        if (verify_hashes) {
            const sig_v = meta_v.object.get("signature") orelse return error.MissingSignature;
            if (sig_v != .string or sig_v.string.len != 64) return error.BadSignature;
            const needle = try std.fmt.allocPrint(a, "\"signature\":\"{s}\"", .{sig_v.string});
            defer a.free(needle);
            const pos = std.mem.indexOf(u8, header_text, needle) orelse return error.SignatureSpanNotFound;
            const hex_start = pos + "\"signature\":\"".len;
            var hcopy = try a.dupe(u8, header_text);
            defer a.free(hcopy);
            @memset(hcopy[hex_start .. hex_start + 64], '0');
            const got_sig = sha256Hex(hcopy);
            if (!std.mem.eql(u8, &got_sig, sig_v.string)) return error.SignatureMismatch;
        }

        var tensors = std.StringHashMap(TensorRecord).init(a);
        errdefer {
            var it = tensors.valueIterator();
            while (it.next()) |rec| rec.deinit(a);
            tensors.deinit();
        }

        const tsha_obj = if (meta_v.object.get("tensor_sha256")) |v| (if (v == .object) v.object else null) else null;

        var tit = tensors_v.object.iterator();
        while (tit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (entry.value_ptr.* != .object) return error.BadTensorRecord;
            const robj = entry.value_ptr.*.object;

            const kind_s = (robj.get("kind") orelse return error.MissingKind).string;
            const kind: TensorKind = if (std.mem.eql(u8, kind_s, "packed"))
                .packed_mat
            else if (std.mem.eql(u8, kind_s, "plain8"))
                .plain8
            else if (std.mem.eql(u8, kind_s, "int8row"))
                .int8row
            else if (std.mem.eql(u8, kind_s, "packedrow"))
                .packedrow
            else if (std.mem.eql(u8, kind_s, "exact"))
                .exact
            else if (std.mem.eql(u8, kind_s, "signs"))
                .signs
            else
                return error.UnknownTensorKind;

            const shape_arr = (robj.get("shape") orelse return error.MissingShape).array;
            const shape = try a.alloc(usize, shape_arr.items.len);
            for (shape_arr.items, 0..) |sv, i| shape[i] = @intCast(sv.integer);

            var parts = std.StringHashMap(PartSpan).init(a);
            const parts_obj = (robj.get("parts") orelse return error.MissingParts).object;
            var pit = parts_obj.iterator();
            while (pit.next()) |pe| {
                const pa = pe.value_ptr.*.array;
                const off: usize = @intCast(pa.items[0].integer);
                const nb: usize = @intCast(pa.items[1].integer);
                if (off + nb > payload.len) return error.PartOutOfBounds;
                try parts.put(pe.key_ptr.*, .{ .offset = off, .nbytes = nb });
            }

            // Per-tensor SHA-256 verification (parts hashed in sorted part-name order)
            if (verify_hashes) {
                const want_hex = (tsha_obj orelse return error.MissingTensorSha256).get(name) orelse return error.MissingTensorSha256;
                var pnames = std.ArrayList([]const u8).empty;
                defer pnames.deinit(a);
                var pkit = parts.keyIterator();
                while (pkit.next()) |pk| try pnames.append(a, pk.*);
                std.mem.sort([]const u8, pnames.items, {}, struct {
                    fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                        return std.mem.lessThan(u8, lhs, rhs);
                    }
                }.lt);
                var hasher = std.crypto.hash.sha2.Sha256.init(.{});
                for (pnames.items) |pn| {
                    const sp = parts.get(pn).?;
                    hasher.update(payload[sp.offset .. sp.offset + sp.nbytes]);
                }
                var dig: [32]u8 = undefined;
                hasher.final(&dig);
                const got_hex = std.fmt.bytesToHex(dig, .lower);
                if (!std.mem.eql(u8, &got_hex, want_hex.string)) return error.TensorSha256Mismatch;
            }

            var rec = TensorRecord{
                .name = name,
                .kind = kind,
                .layer = (robj.get("layer") orelse return error.MissingLayer).integer,
                .role = (robj.get("role") orelse return error.MissingRole).string,
                .shape = shape,
                .parts = parts,
            };
            if (robj.get("code")) |cv| rec.code = try CodeType.fromName(cv.string);
            if (robj.get("unit")) |uv| rec.unit = switch (uv) {
                .float => @floatCast(uv.float),
                .integer => @floatFromInt(uv.integer),
                else => return error.BadUnit,
            };
            if (robj.get("rot_in")) |v| rec.rot_in = @intCast(v.integer);
            if (robj.get("rot_out")) |v| rec.rot_out = @intCast(v.integer);
            if (robj.get("sign_in")) |v| {
                if (v == .string) rec.sign_in = v.string;
            }
            if (robj.get("dtype")) |v| rec.dtype = v.string;
            if (robj.get("n")) |v| rec.n_signs = @intCast(v.integer);
            if (robj.get("block")) |v| rec.block_signs = @intCast(v.integer);

            try tensors.put(name, rec);
        }

        return .{
            .allocator = a,
            .mapped = mapped,
            .header_text = header_text,
            .payload = payload,
            .parsed_json = parsed,
            .tensors = tensors,
        };
    }

    pub fn deinit(self: *FitqFile) void {
        var it = self.tensors.valueIterator();
        while (it.next()) |rec| rec.deinit(self.allocator);
        self.tensors.deinit();
        self.parsed_json.deinit();
        sf.unmapFile(self.mapped);
    }

    pub fn partBytes(self: *const FitqFile, rec: *const TensorRecord, part_name: []const u8) ![]const u8 {
        const sp = rec.parts.get(part_name) orelse return error.MissingPart;
        return self.payload[sp.offset .. sp.offset + sp.nbytes];
    }

    pub fn decodeSignBits(self: *const FitqFile, rec: *const TensorRecord, part_name: []const u8, n: usize, a: std.mem.Allocator) ![]u8 {
        const raw = try self.partBytes(rec, part_name);
        const out = try a.alloc(u8, n);
        for (0..n) |i| {
            const w_off = (i / 32) * 4;
            const w = std.mem.readInt(u32, raw[w_off .. w_off + 4][0..4], .little);
            out[i] = @intCast((w >> @intCast(i & 31)) & 1);
        }
        return out;
    }

    /// Decode any packed or plain8 matrix in rotated basis (fp32 row-major [N, K]).
    pub fn decodeMatrixRotatedCpu(self: *const FitqFile, rec: *const TensorRecord, a: std.mem.Allocator) ![]f32 {
        const N = rec.shape[0];
        const K = rec.shape[1];
        const srow_bytes = try self.partBytes(rec, "s_row");
        var srow = try a.alloc(f32, N);
        defer a.free(srow);
        for (0..N) |r| {
            const bits = std.mem.readInt(u16, srow_bytes[2 * r .. 2 * r + 2][0..2], .little);
            srow[r] = f16ToF32(bits);
        }

        const out = try a.alloc(f32, N * K);
        if (rec.kind == .plain8) {
            const u8_bytes = try self.partBytes(rec, "u8");
            for (0..N) |r| {
                const sr = srow[r];
                for (0..K) |c| {
                    const q: f32 = @floatFromInt(@as(i32, u8_bytes[r * K + c]) - 128);
                    out[r * K + c] = q * sr;
                }
            }
            return out;
        }
        const ct = rec.code orelse return error.MissingCode;
        const W = ct.spec().W;
        const streams = try self.partBytes(rec, "streams");
        const kt = K / 16;
        const nt = N / 16;
        var tile_words = try a.alloc(u32, W);
        defer a.free(tile_words);
        var tile_q: [256]u8 = undefined;

        for (0..nt) |tr| {
            for (0..kt) |tc| {
                const tidx = tr * kt + tc;
                const boff = tidx * W * 4;
                for (0..W) |wi| {
                    tile_words[wi] = std.mem.readInt(u32, streams[boff + 4 * wi .. boff + 4 * wi + 4][0..4], .little);
                }
                try decodeRingCpu(tile_words, 256, ct, &tile_q);
                for (0..16) |lr| {
                    const row = tr * 16 + lr;
                    const sr = srow[row];
                    for (0..16) |lc| {
                        const col = tc * 16 + lc;
                        out[row * K + col] = qToWeightF32(tile_q[lr * 16 + lc], ct, rec.unit, sr);
                    }
                }
            }
        }
        return out;
    }

    /// Decode int8row or packedrow lookup table -> fp32 [R, d].
    pub fn decodeTableCpu(self: *const FitqFile, rec: *const TensorRecord, a: std.mem.Allocator) ![]f32 {
        const R = rec.shape[0];
        const d = rec.shape[1];
        const scale_bytes = try self.partBytes(rec, "scale");
        const out = try a.alloc(f32, R * d);

        if (rec.kind == .int8row) {
            const u8_bytes = try self.partBytes(rec, "u8");
            for (0..R) |r| {
                const sr = f16ToF32(std.mem.readInt(u16, scale_bytes[2 * r .. 2 * r + 2][0..2], .little));
                for (0..d) |c| {
                    const q: f32 = @floatFromInt(@as(i32, u8_bytes[r * d + c]) - 128);
                    out[r * d + c] = q * sr;
                }
            }
            return out;
        }
        const ct = rec.code orelse return error.MissingCode;
        const W = ct.spec().W;
        const rw = ct.rowWords(d);
        const nfull = d / 256;
        const rem = d % 256;
        const streams = try self.partBytes(rec, "streams");
        var wbuf = try a.alloc(u32, rw);
        defer a.free(wbuf);
        var qbuf = try a.alloc(u8, @max(@as(usize, 256), rem));
        defer a.free(qbuf);

        for (0..R) |r| {
            const sr = f16ToF32(std.mem.readInt(u16, scale_bytes[2 * r .. 2 * r + 2][0..2], .little));
            const roff = r * rw * 4;
            for (0..rw) |wi| {
                wbuf[wi] = std.mem.readInt(u32, streams[roff + 4 * wi .. roff + 4 * wi + 4][0..4], .little);
            }
            for (0..nfull) |fi| {
                try decodeRingCpu(wbuf[fi * W .. (fi + 1) * W], 256, ct, qbuf[0..256]);
                for (0..256) |c| {
                    out[r * d + fi * 256 + c] = qToWeightF32(qbuf[c], ct, rec.unit, sr);
                }
            }
            if (rem > 0) {
                const tail_words = wbuf[nfull * W ..];
                if (!checkRingPadBits(tail_words, rem, ct)) return error.NonZeroPadBits;
                try decodeRingCpu(tail_words, rem, ct, qbuf[0..rem]);
                for (0..rem) |c| {
                    out[r * d + nfull * 256 + c] = qToWeightF32(qbuf[c], ct, rec.unit, sr);
                }
            }
        }
        return out;
    }
};

/// Metal 4 GPU FITQ 1.0 kernel bundle.
pub const FitqMetal = struct {
    lib: metal.Library,
    p_decode_rings: metal.Pipeline,
    p_decode_tiles: metal.Pipeline,
    p_matvec_int8: metal.Pipeline,

    pub const RingParams = extern struct {
        n_rings: u32,
        nvals: u32,
        nw: u32,
        code_id: u32,
    };

    pub const TileMatParams = extern struct {
        N: u32,
        K: u32,
        W: u32,
        code_id: u32,
        unit: f32,
    };

    pub fn init(ctx: *const metal.Context) !FitqMetal {
        // Prefer Metal 4.1 compiler on M5 Ultra, gracefully falling back to 3.1 on M1-M4
        const lib = ctx.compileSourceM4(shaders.fitq, .precise) catch try ctx.compileSource(shaders.fitq, .precise);
        errdefer lib.deinit();
        const p_rings = try ctx.makePipeline(lib, "fitq_decode_rings_u8");
        errdefer p_rings.deinit();
        const p_tiles = try ctx.makePipeline(lib, "fitq_decode_tiles_f32");
        errdefer p_tiles.deinit();
        const p_mv = try ctx.makePipeline(lib, "fitq_matvec_int8_f32");
        return .{
            .lib = lib,
            .p_decode_rings = p_rings,
            .p_decode_tiles = p_tiles,
            .p_matvec_int8 = p_mv,
        };
    }

    pub fn deinit(self: FitqMetal) void {
        self.p_matvec_int8.deinit();
        self.p_decode_tiles.deinit();
        self.p_decode_rings.deinit();
        self.lib.deinit();
    }

    pub fn decodeRingGpu(
        self: *const FitqMetal,
        ctx: *metal.Context,
        words: []const u32,
        nvals: usize,
        ct: CodeType,
        out_q: []u8,
        out_i8: []i8,
    ) !void {
        const b_w = try ctx.allocBuffer(words.len * 4);
        defer ctx.freeBuffer(b_w);
        @memcpy(b_w.slice(u32, words.len), words);

        const b_q = try ctx.allocBuffer(nvals);
        defer ctx.freeBuffer(b_q);
        const b_i8 = try ctx.allocBuffer(nvals);
        defer ctx.freeBuffer(b_i8);
        ctx.commitResidency();

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(self.p_decode_rings);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_q, 0, 1);
        enc.setBuffer(b_i8, 0, 2);
        enc.setValue(RingParams{
            .n_rings = 1,
            .nvals = @intCast(nvals),
            .nw = @intCast(words.len),
            .code_id = @intFromEnum(ct),
        }, 3);
        const ns = nvals / 4;
        enc.dispatchGroups(.{ .width = (ns + 31) / 32, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        @memcpy(out_q[0..nvals], b_q.slice(u8, nvals));
        @memcpy(out_i8[0..nvals], b_i8.slice(i8, nvals));
    }

    pub fn decodeTilesGpu(
        self: *const FitqMetal,
        ctx: *metal.Context,
        streams_bytes: []const u8,
        srow_bytes: []const u8,
        N: usize,
        K: usize,
        ct: CodeType,
        unit: f32,
        out_w: []f32,
    ) !void {
        const b_st = try ctx.allocBuffer(streams_bytes.len);
        defer ctx.freeBuffer(b_st);
        @memcpy(b_st.ptr[0..streams_bytes.len], streams_bytes);

        const b_sr = try ctx.allocBuffer(srow_bytes.len);
        defer ctx.freeBuffer(b_sr);
        @memcpy(b_sr.ptr[0..srow_bytes.len], srow_bytes);

        const b_out = try ctx.allocBuffer(N * K * 4);
        defer ctx.freeBuffer(b_out);
        ctx.commitResidency();

        const total_tiles = (N / 16) * (K / 16);
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(self.p_decode_tiles);
        enc.setBuffer(b_st, 0, 0);
        enc.setBuffer(b_sr, 0, 1);
        enc.setBuffer(b_out, 0, 2);
        enc.setValue(TileMatParams{
            .N = @intCast(N),
            .K = @intCast(K),
            .W = ct.spec().W,
            .code_id = @intFromEnum(ct),
            .unit = unit,
        }, 3);
        enc.dispatchGroups(.{ .width = 2, .height = total_tiles, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        @memcpy(out_w[0 .. N * K], b_out.slice(f32, N * K));
    }

    pub fn matvecInt8Gpu(
        self: *const FitqMetal,
        ctx: *metal.Context,
        streams_bytes: []const u8,
        srow_bytes: []const u8,
        x: []const f32,
        N: usize,
        K: usize,
        ct: CodeType,
        unit: f32,
        out_y: []f32,
    ) !void {
        const b_st = try ctx.allocBuffer(streams_bytes.len);
        defer ctx.freeBuffer(b_st);
        @memcpy(b_st.ptr[0..streams_bytes.len], streams_bytes);

        const b_sr = try ctx.allocBuffer(srow_bytes.len);
        defer ctx.freeBuffer(b_sr);
        @memcpy(b_sr.ptr[0..srow_bytes.len], srow_bytes);

        const b_x = try ctx.allocBuffer(K * 4);
        defer ctx.freeBuffer(b_x);
        @memcpy(b_x.slice(f32, K), x[0..K]);

        const b_y = try ctx.allocBuffer(N * 4);
        defer ctx.freeBuffer(b_y);
        ctx.commitResidency();

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(self.p_matvec_int8);
        enc.setBuffer(b_st, 0, 0);
        enc.setBuffer(b_sr, 0, 1);
        enc.setBuffer(b_x, 0, 2);
        enc.setBuffer(b_y, 0, 3);
        enc.setValue(TileMatParams{
            .N = @intCast(N),
            .K = @intCast(K),
            .W = ct.spec().W,
            .code_id = @intFromEnum(ct),
            .unit = unit,
        }, 4);
        enc.dispatchGroups(.{ .width = N / 16, .height = 1, .depth = 1 }, .{ .width = 16, .height = 4, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        @memcpy(out_y[0..N], b_y.slice(f32, N));
    }
};


// =============================================================================
// Zero-Copy FITQ 1.0 Runtime Store (Ergo Dense + Indirect MoE Metal 4)
// =============================================================================

pub const FitqMatrix = struct {
    weights: metal.BufferRef,
    s_row: metal.BufferRef,
    sign_in: ?metal.BufferRef = null,
    out_signs: ?metal.BufferRef = null,
    n: u32,
    k: u32,
    w_words: u32 = 0,
    code_id: u32 = 0,
    unit: f32 = 0.0,
    rot_in: u32 = 1,
    rot_out: u32 = 1,
    is_plain8: bool = false,
};

pub const FitqExpertDesc = extern struct {
    streams_off: u64,
    s_row_off: u64,
    sign_in_off: u64,
    out_signs_off: u64,
    n: u32,
    k: u32,
    w: u32,
    code_id: u32,
    unit: f32,
    rot_in: u32,
    rot_out: u32,
    pad: u32 = 0,
};

pub const FitqMoeLayer = struct {
    layer_buf: metal.BufferRef,
    signs_buf: metal.BufferRef,
    up_descs: metal.Buffer,
    down_descs: metal.Buffer,
    up_sign_in: ?metal.BufferRef = null,
    up_rot_in: u32 = 1024,
    up_rot_out: u32 = 128,
    down_rot_in: u32 = 1024,
    down_rot_out: u32 = 128,
    num_experts: u32 = 256,
    hidden_size: u32 = 8192,
    moe_inter: u32 = 4096,
    up_code_mask: u8 = 0x0F,
    down_code_mask: u8 = 0x0F,

    pub fn deinit(self: *FitqMoeLayer) void {
        self.up_descs.deinit();
        self.down_descs.deinit();
    }
};

pub const FitqSlab = struct {
    file_start: usize, // byte offset from start of mapped file (16 KiB aligned)
    file_end: usize,   // exclusive byte offset in mapped file (clamped to aligned file len)
    buf: metal.Buffer,
};

pub const FitqStore = struct {
    a: std.mem.Allocator,
    file: FitqFile,
    payload_base: usize,
    slabs: std.ArrayList(FitqSlab) = .empty,
    moe_layers: std.AutoHashMap(usize, *FitqMoeLayer),
    dummy_buf: metal.Buffer,
    total_bytes: usize = 0,

    const page_sz: usize = 16384;

    fn alignDown16K(x: usize) usize {
        return x & ~@as(usize, page_sz - 1);
    }

    fn alignUp16K(x: usize) usize {
        return (x + page_sz - 1) & ~@as(usize, page_sz - 1);
    }

    extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;

    pub fn existsInDir(a: std.mem.Allocator, model_dir: []const u8) !bool {
        const path = try std.fs.path.join(a, &.{ model_dir, "model.fitq" });
        defer a.free(path);
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        return access(zpath.ptr, 0) == 0;
    }

    pub fn open(a: std.mem.Allocator, ctx: *metal.Context, model_dir: []const u8) !?FitqStore {
        const path = try std.fs.path.join(a, &.{ model_dir, "model.fitq" });
        defer a.free(path);
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        if (access(zpath.ptr, 0) != 0) return null;

        var ff = try FitqFile.open(a, path, false);
        errdefer ff.deinit();
        const payload_base = @intFromPtr(ff.payload.ptr) - @intFromPtr(ff.mapped.ptr);
        const dummy = try ctx.allocBuffer(256);
        @memset(dummy.slice(u8, 256), 0);

        return .{
            .a = a,
            .file = ff,
            .payload_base = payload_base,
            .moe_layers = std.AutoHashMap(usize, *FitqMoeLayer).init(a),
            .dummy_buf = dummy,
            .total_bytes = ff.mapped.len,
        };
    }

    pub fn deinit(self: *FitqStore) void {
        var it = self.moe_layers.valueIterator();
        while (it.next()) |mlp| {
            mlp.*.deinit();
            self.a.destroy(mlp.*);
        }
        self.moe_layers.deinit();
        for (self.slabs.items) |*s| s.buf.deinit();
        self.slabs.deinit(self.a);
        self.dummy_buf.deinit();
        self.file.deinit();
    }

    pub fn dummyRef(self: *const FitqStore) metal.BufferRef {
        return self.dummy_buf.view(0);
    }

    /// Map a contiguous payload byte range [pay_min, pay_max) as a zero-copy 16 KiB-aligned Metal buffer.
    pub fn mapPayloadRange(self: *FitqStore, ctx: *metal.Context, pay_min: usize, pay_max: usize) !FitqSlab {
        const f_min = self.payload_base + pay_min;
        const f_max = self.payload_base + pay_max;
        const p_start = alignDown16K(f_min);
        const p_end = @max(p_start + page_sz, alignUp16K(f_max));
        // Reuse an existing slab if it fully contains [f_min, f_max)
        for (self.slabs.items) |sl| {
            if (sl.file_start <= f_min and f_max <= sl.file_end) return sl;
        }
        const ptr: [*]u8 = @ptrCast(@constCast(self.file.mapped.ptr + p_start));
        const buf = try ctx.allocBufferNoCopy(ptr, p_end - p_start);
        const slab = FitqSlab{ .file_start = p_start, .file_end = p_end, .buf = buf };
        try self.slabs.append(self.a, slab);
        return slab;
    }

    pub fn partRef(self: *FitqStore, ctx: *metal.Context, rec: *const TensorRecord, part_name: []const u8) !metal.BufferRef {
        const sp = rec.parts.get(part_name) orelse return error.MissingPart;
        const slab = try self.mapPayloadRange(ctx, sp.offset, sp.offset + sp.nbytes);
        const rel = (self.payload_base + sp.offset) - slab.file_start;
        return slab.buf.view(rel);
    }

    pub fn getRecord(self: *const FitqStore, name: []const u8) !*const TensorRecord {
        return self.file.tensors.getPtr(name) orelse return error.TensorNotFound;
    }

    pub fn getRecordOpt(self: *const FitqStore, name: []const u8) ?*const TensorRecord {
        return self.file.tensors.getPtr(name);
    }

    pub fn exactAsStTensor(self: *const FitqStore, name: []const u8) !sf.Tensor {
        const rec = try self.getRecord(name);
        if (rec.kind != .exact) return error.ExpectedExactTensor;
        const raw = try self.file.partBytes(rec, "data");
        const dt_s = rec.dtype orelse "f32";
        const dt: sf.DType = if (std.ascii.eqlIgnoreCase(dt_s, "bf16") or std.ascii.eqlIgnoreCase(dt_s, "bfloat16"))
            .bf16
        else if (std.ascii.eqlIgnoreCase(dt_s, "f16") or std.ascii.eqlIgnoreCase(dt_s, "float16"))
            .f16
        else if (std.ascii.eqlIgnoreCase(dt_s, "f32") or std.ascii.eqlIgnoreCase(dt_s, "float32"))
            .f32
        else
            .other;
        var shp: [6]usize = @splat(0);
        for (rec.shape, 0..) |d, i| {
            if (i < 6) shp[i] = d;
        }
        return .{ .bytes = raw, .dtype = dt, .shape = shp, .rank = rec.shape.len };
    }

    pub fn bindLinear(self: *FitqStore, ctx: *metal.Context, name: []const u8) !FitqMatrix {
        const rec = try self.getRecord(name);
        if (rec.shape.len != 2) return error.InvalidShape;
        const n: u32 = @intCast(rec.shape[0]);
        const k: u32 = @intCast(rec.shape[1]);

        var sign_in_ref: ?metal.BufferRef = null;
        if (rec.rot_in > 1) {
            if (rec.sign_in) |sname| {
                const srec = try self.getRecord(sname);
                sign_in_ref = try self.partRef(ctx, srec, "bits");
            }
        }
        var out_signs_ref: ?metal.BufferRef = null;
        if (rec.rot_out > 1) {
            if (rec.parts.contains("out_signs")) {
                out_signs_ref = try self.partRef(ctx, rec, "out_signs");
            }
        }

        if (rec.kind == .plain8) {
            return .{
                .weights = try self.partRef(ctx, rec, "u8"),
                .s_row = try self.partRef(ctx, rec, "s_row"),
                .sign_in = sign_in_ref,
                .out_signs = out_signs_ref,
                .n = n,
                .k = k,
                .rot_in = @intCast(rec.rot_in),
                .rot_out = @intCast(rec.rot_out),
                .is_plain8 = true,
            };
        } else if (rec.kind == .packed_mat) {
            const ct = rec.code orelse return error.MissingCode;
            return .{
                .weights = try self.partRef(ctx, rec, "streams"),
                .s_row = try self.partRef(ctx, rec, "s_row"),
                .sign_in = sign_in_ref,
                .out_signs = out_signs_ref,
                .n = n,
                .k = k,
                .w_words = ct.spec().W,
                .code_id = @intFromEnum(ct),
                .unit = rec.unit,
                .rot_in = @intCast(rec.rot_in),
                .rot_out = @intCast(rec.rot_out),
                .is_plain8 = false,
            };
        }
        return error.UnsupportedLinearKind;
    }

    pub fn bindErgoMoeLayer(self: *FitqStore, ctx: *metal.Context, li: usize, num_experts: usize, hidden_size: usize, moe_inter: usize) !*const FitqMoeLayer {
        var min_pay: usize = std.math.maxInt(usize);
        var max_pay: usize = 0;
        var min_sign: usize = std.math.maxInt(usize);
        var max_sign: usize = 0;

        // First pass: find contiguous payload spans for layer `li` matrices (~7 GiB) and signs (~128 KiB) separately
        var it = self.file.tensors.valueIterator();
        while (it.next()) |rec| {
            if (rec.layer != @as(i64, @intCast(li)) or rec.kind == .exact) continue;
            var pit = rec.parts.valueIterator();
            while (pit.next()) |sp| {
                if (rec.kind == .signs) {
                    min_sign = @min(min_sign, sp.offset);
                    max_sign = @max(max_sign, sp.offset + sp.nbytes);
                } else {
                    min_pay = @min(min_pay, sp.offset);
                    max_pay = @max(max_pay, sp.offset + sp.nbytes);
                }
            }
        }
        if (min_pay >= max_pay) return error.EmptyMoeLayer;
        const slab = try self.mapPayloadRange(ctx, min_pay, max_pay);
        const sign_slab = if (min_sign < max_sign) try self.mapPayloadRange(ctx, min_sign, max_sign) else slab;

        const up_buf = try ctx.allocBuffer(num_experts * @sizeOf(FitqExpertDesc));
        errdefer up_buf.deinit();
        const dn_buf = try ctx.allocBuffer(num_experts * @sizeOf(FitqExpertDesc));
        errdefer dn_buf.deinit();

        const up_descs = up_buf.slice(FitqExpertDesc, num_experts);
        const dn_descs = dn_buf.slice(FitqExpertDesc, num_experts);

        var kbuf: [160]u8 = undefined;
        var shared_up_sign_name: ?[]const u8 = null;
        var all_same_up_sign = true;
        var up_rot_in: u32 = 1024;
        var up_rot_out: u32 = 128;
        var dn_rot_in: u32 = 1024;
        var dn_rot_out: u32 = 128;

        for (0..num_experts) |e| {
            // Up projection: layers.{li}.feed_forward.experts.{e}.gate_up
            const unm = std.fmt.bufPrint(&kbuf, "layers.{d}.feed_forward.experts.{d}.gate_up", .{ li, e }) catch return error.NameTooLong;
            const urec = try self.getRecord(unm);
            const uct = urec.code orelse return error.MissingCode;
            const u_st = urec.parts.get("streams") orelse return error.MissingPart;
            const u_sr = urec.parts.get("s_row") orelse return error.MissingPart;
            const u_os = urec.parts.get("out_signs") orelse return error.MissingPart;
            const u_sname = urec.sign_in orelse return error.MissingSignIn;
            const u_srec = try self.getRecord(u_sname);
            const u_si = u_srec.parts.get("bits") orelse return error.MissingPart;

            if (e == 0) {
                shared_up_sign_name = u_sname;
                up_rot_in = @intCast(urec.rot_in);
                up_rot_out = @intCast(urec.rot_out);
            } else if (shared_up_sign_name == null or !std.mem.eql(u8, shared_up_sign_name.?, u_sname)) {
                all_same_up_sign = false;
            }
            up_descs[e] = .{
                .streams_off = (self.payload_base + u_st.offset) - slab.file_start,
                .s_row_off = (self.payload_base + u_sr.offset) - slab.file_start,
                .sign_in_off = (self.payload_base + u_si.offset) - sign_slab.file_start,
                .out_signs_off = (self.payload_base + u_os.offset) - slab.file_start,
                .n = @intCast(urec.shape[0]),
                .k = @intCast(urec.shape[1]),
                .w = uct.spec().W,
                .code_id = @intFromEnum(uct),
                .unit = urec.unit,
                .rot_in = @intCast(urec.rot_in),
                .rot_out = @intCast(urec.rot_out),
            };

            // Down projection: layers.{li}.feed_forward.experts.{e}.down
            const dnm = std.fmt.bufPrint(&kbuf, "layers.{d}.feed_forward.experts.{d}.down", .{ li, e }) catch return error.NameTooLong;
            const drec = try self.getRecord(dnm);
            const dct = drec.code orelse return error.MissingCode;
            const d_st = drec.parts.get("streams") orelse return error.MissingPart;
            const d_sr = drec.parts.get("s_row") orelse return error.MissingPart;
            const d_os = drec.parts.get("out_signs") orelse return error.MissingPart;
            const d_sname = drec.sign_in orelse return error.MissingSignIn;
            const d_srec = try self.getRecord(d_sname);
            const d_si = d_srec.parts.get("bits") orelse return error.MissingPart;
            if (e == 0) {
                dn_rot_in = @intCast(drec.rot_in);
                dn_rot_out = @intCast(drec.rot_out);
            }
            dn_descs[e] = .{
                .streams_off = (self.payload_base + d_st.offset) - slab.file_start,
                .s_row_off = (self.payload_base + d_sr.offset) - slab.file_start,
                .sign_in_off = (self.payload_base + d_si.offset) - sign_slab.file_start,
                .out_signs_off = (self.payload_base + d_os.offset) - slab.file_start,
                .n = @intCast(drec.shape[0]),
                .k = @intCast(drec.shape[1]),
                .w = dct.spec().W,
                .code_id = @intFromEnum(dct),
                .unit = drec.unit,
                .rot_in = @intCast(drec.rot_in),
                .rot_out = @intCast(drec.rot_out),
            };
        }

        var up_sign_ref: ?metal.BufferRef = null;
        if (all_same_up_sign and shared_up_sign_name != null) {
            const srec = try self.getRecord(shared_up_sign_name.?);
            up_sign_ref = try self.partRef(ctx, srec, "bits");
        }

        var up_mask: u8 = 0;
        var dn_mask: u8 = 0;
        for (0..num_experts) |ei| {
            const uc = up_descs[ei].code_id;
            if (uc >= 2 and uc <= 5) up_mask |= (@as(u8, 1) << @intCast(uc - 2));
            const dc = dn_descs[ei].code_id;
            if (dc >= 2 and dc <= 5) dn_mask |= (@as(u8, 1) << @intCast(dc - 2));
        }
        const ml = try self.a.create(FitqMoeLayer);
        ml.* = .{
            .up_code_mask = up_mask,
            .down_code_mask = dn_mask,
            .layer_buf = slab.buf.view(0),
            .signs_buf = sign_slab.buf.view(0),
            .up_descs = up_buf,
            .down_descs = dn_buf,
            .up_sign_in = up_sign_ref,
            .up_rot_in = up_rot_in,
            .up_rot_out = up_rot_out,
            .down_rot_in = dn_rot_in,
            .down_rot_out = dn_rot_out,
            .num_experts = @intCast(num_experts),
            .hidden_size = @intCast(hidden_size),
            .moe_inter = @intCast(moe_inter),
        };
        errdefer {
            ml.deinit();
            self.a.destroy(ml);
        }
        if (try self.moe_layers.fetchPut(li, ml)) |old| {
            old.value.deinit();
            self.a.destroy(old.value);
        }
        return ml;
    }
};

// =============================================================================
// Comprehensive Verification Tests:
//   1. All 19 official FORMAT.md §6.8 vectors on CPU + Metal 4 GPU (bit-exact)
//   2. All 3 official conformance .fitq files (rows, ends, drafter) against
//      vectors/EXPECTED.json on CPU + Metal 4 GPU + fused INT8 matvec parity
// =============================================================================

const SpecVector = struct {
    name: []const u8,
    code: CodeType,
    nvals: usize,
    words: std.ArrayList(u32),
    q: std.ArrayList(u8),
    sum: u64 = 0,
    check: u32 = 0,
    has_w: bool = false,
    unit_bits: u32 = 0,
    srow_bits: u16 = 0,
    w_bits: [8]u32 = @splat(0),

    fn deinit(self: *SpecVector, a: std.mem.Allocator) void {
        self.words.deinit(a);
        self.q.deinit(a);
    }
};

fn parseSpecVectors(a: std.mem.Allocator, text: []const u8) !std.ArrayList(SpecVector) {
    const start_tag = "<!-- vectors:begin -->";
    const end_tag = "<!-- vectors:end -->";
    const idx0 = std.mem.indexOf(u8, text, start_tag) orelse return error.MissingVectorsBegin;
    const idx1 = std.mem.indexOfPos(u8, text, idx0, end_tag) orelse return error.MissingVectorsEnd;
    const block = text[idx0..idx1];

    var items = std.ArrayList(SpecVector).empty;
    errdefer {
        for (items.items) |*it| it.deinit(a);
        items.deinit(a);
    }

    var lines = std.mem.splitScalar(u8, block, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \r\t");
        if (line.len == 0 or std.mem.startsWith(u8, line, "```") or std.mem.startsWith(u8, line, "<!--")) continue;
        var toks = std.mem.tokenizeScalar(u8, line, ' ');
        const key = toks.next() orelse continue;
        if (std.mem.eql(u8, key, "code")) {
            const cname = toks.next() orelse return error.BadVectorLine;
            const ct = try CodeType.fromName(cname);
            var nvals: usize = 256;
            if (toks.next()) |kw| {
                if (std.mem.eql(u8, kw, "ring")) {
                    const nv_s = toks.next() orelse return error.BadVectorLine;
                    nvals = try std.fmt.parseInt(usize, nv_s, 10);
                }
            }
            try items.append(a, .{
                .name = line,
                .code = ct,
                .nvals = nvals,
                .words = std.ArrayList(u32).empty,
                .q = std.ArrayList(u8).empty,
            });
        } else if (items.items.len > 0) {
            const cur = &items.items[items.items.len - 1];
            if (std.mem.eql(u8, key, "words")) {
                while (toks.next()) |hx| try cur.words.append(a, try std.fmt.parseInt(u32, hx, 16));
            } else if (std.mem.eql(u8, key, "q[0:64]") or std.mem.eql(u8, key, "q[0:32]")) {
                while (toks.next()) |ds| try cur.q.append(a, try std.fmt.parseInt(u8, ds, 10));
            } else if (std.mem.eql(u8, key, "sum")) {
                cur.sum = try std.fmt.parseInt(u64, toks.next().?, 10);
            } else if (std.mem.eql(u8, key, "check")) {
                cur.check = try std.fmt.parseInt(u32, toks.next().?, 16);
            } else if (std.mem.eql(u8, key, "unit")) {
                const ustr = toks.next().?;
                const colon = std.mem.indexOfScalar(u8, ustr, ':') orelse return error.BadUnit;
                cur.unit_bits = try std.fmt.parseInt(u32, ustr[colon + 1 ..], 16);
            } else if (std.mem.eql(u8, key, "srow")) {
                cur.srow_bits = try std.fmt.parseInt(u16, toks.next().?, 16);
            } else if (std.mem.eql(u8, key, "w[0:8]")) {
                cur.has_w = true;
                var idx: usize = 0;
                while (toks.next()) |hx| : (idx += 1) {
                    cur.w_bits[idx] = try std.fmt.parseInt(u32, hx, 16);
                }
            }
        }
    }
    return items;
}

test "FITQ 1.0 all 19 FORMAT.md spec vectors on CPU and Metal 4 GPU" {
    const a = std.testing.allocator;
    const spec_dir = if (std.c.getenv("FITQ_SPEC_DIR")) |v| std.mem.span(v) else {
        std.debug.print("\n[FITQ] Skipping FORMAT.md spec vector test (set FITQ_SPEC_DIR to your FITQ spec checkout)\n", .{});
        return error.SkipZigTest;
    };
    const spec_path = try std.fmt.allocPrint(a, "{s}/FORMAT.md", .{spec_dir});
    defer a.free(spec_path);
    const spec_bytes = try sf.mapFile(a, spec_path);
    defer sf.unmapFile(spec_bytes);

    var vectors = try parseSpecVectors(a, spec_bytes);
    defer {
        for (vectors.items) |*v| v.deinit(a);
        vectors.deinit(a);
    }
    try std.testing.expectEqual(@as(usize, 19), vectors.items.len);

    var ctx = try metal.Context.init(64);
    defer ctx.deinit();
    if (ctx.has_metal4) ctx.api = .metal4_device;
    const fm = try FitqMetal.init(&ctx);
    defer fm.deinit();

    var q_cpu: [256]u8 = undefined;
    var q_gpu: [256]u8 = undefined;
    var i8_gpu: [256]i8 = undefined;

    for (vectors.items) |v| {
        try std.testing.expect(checkRingPadBits(v.words.items, v.nvals, v.code));
        try decodeRingCpu(v.words.items, v.nvals, v.code, q_cpu[0..v.nvals]);
        try fm.decodeRingGpu(&ctx, v.words.items, v.nvals, v.code, q_gpu[0..v.nvals], i8_gpu[0..v.nvals]);

        // CPU and Metal 4 GPU must match bit-for-bit on every element, plus signed int8 check
        try std.testing.expectEqualSlices(u8, q_cpu[0..v.nvals], q_gpu[0..v.nvals]);
        for (0..v.nvals) |i| {
            const want_i8: i8 = @intCast(@as(i32, q_cpu[i]) - 128);
            try std.testing.expectEqual(want_i8, i8_gpu[i]);
        }

        // Verify spec q prefix, sum, weighted check, and bit-exact IEEE-754 w[0:8]
        try std.testing.expectEqualSlices(u8, v.q.items, q_gpu[0..v.q.items.len]);
        var qsum: u64 = 0;
        var chk: u64 = 0;
        for (0..v.nvals) |i| {
            qsum += q_gpu[i];
            chk +%= @as(u64, i + 1) * @as(u64, q_gpu[i]);
        }
        try std.testing.expectEqual(v.sum, qsum);
        try std.testing.expectEqual(v.check, @as(u32, @truncate(chk)));

        if (v.has_w) {
            const unit: f32 = @bitCast(v.unit_bits);
            const srow: f32 = f16ToF32(v.srow_bits);
            for (0..8) |i| {
                const w = qToWeightF32(q_gpu[i], v.code, unit, srow);
                try std.testing.expectEqual(v.w_bits[i], @as(u32, @bitCast(w)));
            }
        }
    }
    std.debug.print("\n[FITQ] PASS: 19/19 official FORMAT.md §6.8 vectors bit-exact on CPU + Metal 4 ({s}, m4={})\n", .{ ctx.deviceName(), ctx.isMetal4() });
}

test "FITQ 1.0 golden conformance files (rows, ends, drafter) + Metal 4 INT8 matvec" {
    const a = std.testing.allocator;
    const spec_dir = if (std.c.getenv("FITQ_SPEC_DIR")) |v| std.mem.span(v) else {
        std.debug.print("\n[FITQ] Skipping FORMAT.md spec vector test (set FITQ_SPEC_DIR to your FITQ spec checkout)\n", .{});
        return error.SkipZigTest;
    };
    const vec_dir = try std.fmt.allocPrint(a, "{s}/vectors", .{spec_dir});
    defer a.free(vec_dir);
    const exp_path = try std.fmt.allocPrint(a, "{s}/EXPECTED.json", .{vec_dir});
    defer a.free(exp_path);
    const exp_bytes = try sf.mapFile(a, exp_path);
    defer sf.unmapFile(exp_bytes);

    var exp_parsed = try std.json.parseFromSlice(std.json.Value, a, exp_bytes, .{});
    defer exp_parsed.deinit();
    const files_obj = exp_parsed.value.object.get("files").?.object;

    var ctx = try metal.Context.init(128);
    defer ctx.deinit();
    if (ctx.has_metal4) ctx.api = .metal4_device;
    const fm = try FitqMetal.init(&ctx);
    defer fm.deinit();

    var total_tensors: usize = 0;
    var matvec_checked: usize = 0;

    var fit = files_obj.iterator();
    while (fit.next()) |fentry| {
        const fname = fentry.key_ptr.*;
        const fpath = try std.fmt.allocPrint(a, "{s}/{s}", .{ vec_dir, fname });
        defer a.free(fpath);

        var ff = try FitqFile.open(a, fpath, true);
        defer ff.deinit();

        const exp_tensors = fentry.value_ptr.*.object.get("tensors").?.object;
        var tit = exp_tensors.iterator();
        while (tit.next()) |tentry| {
            const tname = tentry.key_ptr.*;
            const tobj = tentry.value_ptr.*.object;
            const rec = ff.tensors.getPtr(tname) orelse return error.MissingExpectedTensor;
            total_tensors += 1;

            switch (rec.kind) {
                .packed_mat, .plain8 => {
                    const N = rec.shape[0];
                    const K = rec.shape[1];
                    const w_cpu = try ff.decodeMatrixRotatedCpu(rec, a);
                    defer a.free(w_cpu);

                    // Bit-exact SHA-256 of rotated fp32 weights
                    const got_rot = sha256Hex(std.mem.sliceAsBytes(w_cpu));
                    try std.testing.expectEqualStrings(tobj.get("rotated_f32_sha256").?.string, &got_rot);

                    if (rec.kind == .packed_mat) {
                        // Also decode on Metal 4 GPU and verify bit-exact match with CPU!
                        const w_gpu = try a.alloc(f32, N * K);
                        defer a.free(w_gpu);
                        try fm.decodeTilesGpu(
                            &ctx,
                            try ff.partBytes(rec, "streams"),
                            try ff.partBytes(rec, "s_row"),
                            N,
                            K,
                            rec.code.?,
                            rec.unit,
                            w_gpu,
                        );
                        try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(w_cpu)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(w_gpu)));

                        // Test fused direct-to-INT8 Metal 4 matvec kernel y = W_rot @ x
                        const x_vec = try a.alloc(f32, K);
                        defer a.free(x_vec);
                        for (0..K) |c| {
                            x_vec[c] = @as(f32, @floatFromInt(@as(i32, @intCast((c * 17 + 5) % 23)) - 11)) * 0.125;
                        }
                        const y_gpu = try a.alloc(f32, N);
                        defer a.free(y_gpu);
                        try fm.matvecInt8Gpu(
                            &ctx,
                            try ff.partBytes(rec, "streams"),
                            try ff.partBytes(rec, "s_row"),
                            x_vec,
                            N,
                            K,
                            rec.code.?,
                            rec.unit,
                            y_gpu,
                        );
                        for (0..N) |r| {
                            var ref_acc: f64 = 0.0;
                            for (0..K) |c| ref_acc += @as(f64, w_cpu[r * K + c]) * @as(f64, x_vec[c]);
                            const ref_f32: f32 = @floatCast(ref_acc);
                            const tol = @max(@as(f32, 1e-4), @abs(ref_f32) * 1e-4);
                            try std.testing.expectApproxEqAbs(ref_f32, y_gpu[r], tol);
                        }
                        matvec_checked += 1;
                    }

                    // Also verify unrotate first16_orig parity
                    const sig_in = if (rec.sign_in) |sn| blk: {
                        const srec = ff.tensors.getPtr(sn).?;
                        break :blk try ff.decodeSignBits(srec, "bits", K, a);
                    } else null;
                    defer if (sig_in) |s| a.free(s);
                    const sig_out = if (rec.rot_out > 1) try ff.decodeSignBits(rec, "out_signs", N, a) else null;
                    defer if (sig_out) |s| a.free(s);

                    const w_orig = try unrotateCpu(a, w_cpu, N, K, sig_in, rec.rot_in, sig_out, rec.rot_out);
                    defer a.free(w_orig);
                    const first16 = tobj.get("first16_orig").?.array;
                    for (first16.items, 0..) |ev, i| {
                        const want: f32 = switch (ev) {
                            .float => @floatCast(ev.float),
                            .integer => @floatFromInt(ev.integer),
                            else => return error.BadExpectedNum,
                        };
                        try std.testing.expectApproxEqAbs(want, w_orig[i], @max(@as(f32, 1e-5), @abs(want) * 1e-5));
                    }
                },
                .int8row, .packedrow => {
                    const vals = try ff.decodeTableCpu(rec, a);
                    defer a.free(vals);
                    const got_sha = sha256Hex(std.mem.sliceAsBytes(vals));
                    try std.testing.expectEqualStrings(tobj.get("values_f32_sha256").?.string, &got_sha);
                },
                .exact => {
                    const raw = try ff.partBytes(rec, "data");
                    const got_sha = sha256Hex(raw);
                    try std.testing.expectEqualStrings(tobj.get("raw_sha256").?.string, &got_sha);
                },
                .signs => {
                    const neg = try ff.decodeSignBits(rec, "bits", rec.n_signs, a);
                    defer a.free(neg);
                    const got_sha = sha256Hex(neg);
                    try std.testing.expectEqualStrings(tobj.get("neg_sha256").?.string, &got_sha);
                },
            }
        }
    }
    std.debug.print("[FITQ] PASS: 3/3 golden files ({d} tensors verified bit-exact, {d} fused Metal 4 INT8 matvecs verified)\n", .{ total_tensors, matvec_checked });
}
