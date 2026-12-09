//! Native zero-dependency Zig OpenAI HTTP/SSE & `/v1/stream-parallel` server for TensorFold mlx_tf.
//!
//! Endpoints:
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/chat/completions  (streaming SSE + non-streaming JSON, stop sequences, penalties, stream_options)
//!   POST /v1/completions       (streaming SSE + non-streaming JSON, stop sequences, penalties, stream_options)
//!   POST /v1/stream-parallel   (zero-copy prefix-forked lockstep multi-stream wave, SSE + JSON)
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const spec_mod = @import("speculate.zig");
const draft_mod = @import("drafter.zig");
const ergo_dspark_mod = @import("ergo_dspark.zig");
const cross_mod = @import("cross_draft.zig");
const samp_mod = @import("sampler.zig");
const batch_mod = @import("batch.zig");
const pcache_mod = @import("prefix_cache.zig");
const vision_mod = @import("vision.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;
const nowMs = model_mod.nowMs;

// Minimal POSIX socket declarations (macOS arm64 ABI)
const SockAddrIn = extern struct {
    sin_len: u8 = @sizeOf(SockAddrIn),
    sin_family: u8 = 2, // AF_INET
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [8]u8 = @splat(0),
};

extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
extern "c" fn bind(fd: c_int, addr: *const SockAddrIn, len: u32) c_int;
extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
extern "c" fn accept(fd: c_int, addr: ?*anyopaque, len: ?*u32) c_int;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn signal(sig: c_int, handler: usize) usize;
const PollFd = extern struct {
    fd: c_int,
    events: i16,
    revents: i16,
};
extern "c" fn poll(fds: [*]PollFd, nfds: u32, timeout: c_int) c_int;
const POLLIN: i16 = 0x0001;

const AF_INET: c_int = 2;
const SOCK_STREAM: c_int = 1;
const SOL_SOCKET: c_int = 0xffff;
const SO_REUSEADDR: c_int = 0x0004;
const SO_RCVTIMEO: c_int = 0x1006;
const SO_NOSIGPIPE: c_int = 0x1022;
const IPPROTO_TCP: c_int = 6;
const TCP_NODELAY: c_int = 1;
const SIGPIPE: c_int = 13;
const SIG_IGN: usize = 1;
const F_GETFL: c_int = 3;
const F_SETFL: c_int = 4;
const O_NONBLOCK: c_int = 0x0004;

const TimeVal = extern struct {
    tv_sec: i64,
    tv_usec: i32,
    _pad: i32 = 0,
};

fn fatalIfGpuTimeout(err: anyerror) void {
    if (err == error.GpuTimeout) {
        std.debug.print("FATAL: Metal GPU waitIdle timed out; exiting cleanly so supervisor can restart.\n", .{});
        std.process.exit(1);
    }
}

pub const DraftKind = enum { none, dflash2, cross_model, ergo_dspark };

const StopMatcher = struct {
    stops: [8][]const u8 = undefined,
    count: usize = 0,
    max_len: usize = 0,

    fn parse(obj: std.json.ObjectMap) StopMatcher {
        var sm = StopMatcher{};
        const sv = obj.get("stop") orelse return sm;
        switch (sv) {
            .string => |s| {
                if (s.len > 0) {
                    sm.stops[0] = s;
                    sm.count = 1;
                    sm.max_len = s.len;
                }
            },
            .array => |arr| {
                for (arr.items) |item| {
                    if (sm.count >= 8) break;
                    if (item == .string and item.string.len > 0) {
                        sm.stops[sm.count] = item.string;
                        sm.count += 1;
                        if (item.string.len > sm.max_len) sm.max_len = item.string.len;
                    }
                }
            },
            else => {},
        }
        return sm;
    }

    /// Return earliest index where any stop sequence occurs in `text`, or null.
    fn findEarliest(self: StopMatcher, text: []const u8) ?usize {
        var best: ?usize = null;
        for (self.stops[0..self.count]) |st| {
            if (std.mem.indexOf(u8, text, st)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }
};

pub const ServerEngine = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    model: *Model,
    tok: *Tokenizer,
    model_name: []const u8,
    draft_kind: DraftKind = .none,
    dflash_dec: ?*draft_mod.HybridDFlashDecoder = null,
    ergo_dspark: ?*ergo_dspark_mod.ErgoDSpark = null,
    cross_dec: ?*cross_mod.CrossModelDecoder = null,
    copy_dec: spec_mod.AdaptiveSpecDecoder,
    prefix_cache: ?pcache_mod.HybridPrefixCache = null,
    fork_engine: ?batch_mod.ForkBatchEngine = null,
    vision: ?*vision_mod.VisionEncoder = null,
    max_streams: usize = 16,
    max_suffix: u32 = 2048,
    ergo_kv_tokens: std.ArrayList(u32) = .empty,
    ergo_kv_has_dspark: bool = false,
    ergo_snaps: std.ArrayList(ErgoSnapEntry) = .empty,
    ergo_snap_bytes: usize = 0,
    ergo_snap_max_bytes: usize = 8192 * 1024 * 1024,
    ergo_snap_clock: u64 = 0,

    pub fn init(
        a: std.mem.Allocator,
        ctx: *mtl.Context,
        model: *Model,
        tok: *Tokenizer,
        model_name: []const u8,
        dflash_dec: ?*draft_mod.HybridDFlashDecoder,
        cross_dec: ?*cross_mod.CrossModelDecoder,
        vision: ?*vision_mod.VisionEncoder,
        max_streams: usize,
    ) !ServerEngine {
        var im_end_id: u32 = 0;
        if (tok.encode(a, tok.turnEndToken())) |ids| {
            defer a.free(ids);
            if (ids.len == 1) im_end_id = ids[0];
        } else |_| {}

        const cache_slots: usize = if (model.w.total_bytes > 8 * 1024 * 1024 * 1024) 4 else 8;
        const pcache: ?pcache_mod.HybridPrefixCache = if (model.c.arch == .nemotron_h or model.c.arch == .ergo)
            null
        else
            (pcache_mod.HybridPrefixCache.init(a, model, cache_slots, im_end_id) catch null);

        return .{
            .a = a,
            .ctx = ctx,
            .model = model,
            .tok = tok,
            .model_name = model_name,
            .draft_kind = if (dflash_dec != null) .dflash2 else if (cross_dec != null) .cross_model else .none,
            .dflash_dec = dflash_dec,
            .cross_dec = cross_dec,
            .copy_dec = try spec_mod.AdaptiveSpecDecoder.init(a, 127),
            .prefix_cache = pcache,
            .vision = vision,
            .max_streams = @max(1, @min(max_streams, batch_mod.max_streams)),
            .ergo_snap_max_bytes = blk: {
                if (std.c.getenv("ERGO_SNAP_MB")) |v| {
                    const mb = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 8192;
                    break :blk mb * 1024 * 1024;
                }
                break :blk 8192 * 1024 * 1024;
            },
        };
    }

    pub fn setErgoDspark(self: *ServerEngine, dsp: *ergo_dspark_mod.ErgoDSpark) void {
        self.ergo_dspark = dsp;
        self.draft_kind = .ergo_dspark;
    }

    pub fn deinit(self: *ServerEngine) void {
        self.ergo_kv_tokens.deinit(self.a);
        for (self.ergo_snaps.items) |*sn| sn.deinit();
        self.ergo_snaps.deinit(self.a);
        if (self.prefix_cache) |*pc| pc.deinit();
        if (self.fork_engine) |*fe| fe.deinit();
        self.copy_dec.deinit();
    }

    fn ensureForkEngine(self: *ServerEngine) !*batch_mod.ForkBatchEngine {
        if (self.fork_engine == null) {
            self.fork_engine = try batch_mod.ForkBatchEngine.init(self.a, self.model, self.max_streams, self.max_suffix);
        }
        return &self.fork_engine.?;
    }

    const ErgoSnapEntry = struct {
        tokens: []u32,
        model_snap: Model.ErgoModelSnapshot,
        dspark_snap: ?ergo_dspark_mod.ErgoDSpark.ErgoDsparkSnapshot = null,
        last_used: u64 = 0,
        is_anchor: bool = false,

        fn byteSize(self: *const ErgoSnapEntry) usize {
            return self.tokens.len * 4 + self.model_snap.data.len + (if (self.dspark_snap) |ds| ds.data.len else 0);
        }

        fn deinit(self: *ErgoSnapEntry) void {
            const pa = std.heap.page_allocator;
            if (self.tokens.len > 0) pa.free(self.tokens);
            self.model_snap.deinit(pa);
            if (self.dspark_snap) |*ds| ds.deinit(pa);
            self.tokens = &.{};
            self.dspark_snap = null;
        }
    };

    fn saveLiveErgoSnapshot(self: *ServerEngine, is_anchor: bool) void {
        if (self.model.c.arch != .ergo or self.ergo_snap_max_bytes == 0) return;
        const pos: usize = self.model.pos;
        if (pos < 64 or self.ergo_kv_tokens.items.len != pos) return;

        // Avoid duplicate identical snapshot
        for (self.ergo_snaps.items) |*sn| {
            if (sn.tokens.len == pos and std.mem.eql(u32, sn.tokens, self.ergo_kv_tokens.items)) {
                self.ergo_snap_clock += 1;
                sn.last_used = self.ergo_snap_clock;
                if (is_anchor) sn.is_anchor = true;
                return;
            }
        }

        // Pre-check snapshot footprint before allocating gigabytes or flushing drafter backlog
        if (self.model.estimateErgoKvSnapshotBytes() + pos * 4 > self.ergo_snap_max_bytes) return;

        const pa = std.heap.page_allocator;
        var m_snap = self.model.exportErgoKvSnapshot(pa) catch return;
        errdefer m_snap.deinit(pa);

        var d_snap: ?ergo_dspark_mod.ErgoDSpark.ErgoDsparkSnapshot = null;
        if (self.ergo_kv_has_dspark) {
            if (self.ergo_dspark) |dsp| {
                d_snap = dsp.exportKvSnapshot(pa) catch null;
            }
        }
        errdefer if (d_snap) |*ds| ds.deinit(pa);

        const toks_copy = pa.dupe(u32, self.ergo_kv_tokens.items) catch return;
        self.ergo_snap_clock += 1;
        const entry = ErgoSnapEntry{
            .tokens = toks_copy,
            .model_snap = m_snap,
            .dspark_snap = d_snap,
            .last_used = self.ergo_snap_clock,
            .is_anchor = is_anchor,
        };
        const new_bytes = entry.byteSize();
        if (new_bytes > self.ergo_snap_max_bytes) {
            var e_drop = entry;
            e_drop.deinit();
            return;
        }

        // If a non-anchor tip slot is a strict prefix of this conversation, update it in place!
        if (!is_anchor) {
            for (self.ergo_snaps.items) |*sn| {
                if (!sn.is_anchor and sn.tokens.len < pos and std.mem.eql(u32, sn.tokens, self.ergo_kv_tokens.items[0..sn.tokens.len])) {
                    self.ergo_snap_bytes -|= sn.byteSize();
                    sn.deinit();
                    sn.* = entry;
                    self.ergo_snap_bytes += new_bytes;
                    while (self.ergo_snap_bytes > self.ergo_snap_max_bytes and self.ergo_snaps.items.len > 1) {
                        self.evictOldestErgoSnap(sn);
                    }
                    return;
                }
            }
        }

        while ((self.ergo_snap_bytes + new_bytes > self.ergo_snap_max_bytes or self.ergo_snaps.items.len >= 8) and self.ergo_snaps.items.len > 0) {
            self.evictOldestErgoSnap(null);
        }
        self.ergo_snaps.append(self.a, entry) catch {
            var e_drop = entry;
            e_drop.deinit();
            return;
        };
        self.ergo_snap_bytes += new_bytes;
    }

    fn evictOldestErgoSnap(self: *ServerEngine, protect: ?*const ErgoSnapEntry) void {
        var best_i: ?usize = null;
        var best_ts: u64 = std.math.maxInt(u64);
        var best_anchor = true;
        for (self.ergo_snaps.items, 0..) |*sn, i| {
            if (protect != null and sn == protect.?) continue;
            // Evict non-anchors before anchors, oldest LRU first
            if (best_i == null or (!sn.is_anchor and best_anchor) or (sn.is_anchor == best_anchor and sn.last_used < best_ts)) {
                best_i = i;
                best_ts = sn.last_used;
                best_anchor = sn.is_anchor;
            }
        }
        if (best_i) |bi| {
            var old = self.ergo_snaps.swapRemove(bi);
            self.ergo_snap_bytes -|= old.byteSize();
            old.deinit();
        }
    }

    fn findBestErgoSnapshot(self: *const ServerEngine, prompt_ids: []const u32, want_dspark: bool) struct { idx: ?usize, lcp: usize } {
        var best_idx: ?usize = null;
        var best_lcp: usize = 0;
        if (prompt_ids.len <= 1) return .{ .idx = null, .lcp = 0 };
        for (self.ergo_snaps.items, 0..) |*sn, i| {
            if (want_dspark and sn.dspark_snap == null) continue;
            const max_lcp = @min(sn.tokens.len, prompt_ids.len - 1);
            if (max_lcp <= best_lcp) continue;
            var lcp: usize = 0;
            while (lcp < max_lcp and sn.tokens[lcp] == prompt_ids[lcp]) : (lcp += 1) {}
            if (lcp <= best_lcp or lcp < 32) continue;
            if (!self.model.canRestoreErgoSnapshot(&sn.model_snap, @intCast(lcp))) continue;
            if (want_dspark) {
                if (!ergo_dspark_mod.ErgoDSpark.canRestoreKvSnapshot(&sn.dspark_snap.?, lcp)) continue;
            }
            best_idx = i;
            best_lcp = lcp;
        }
        return .{ .idx = best_idx, .lcp = best_lcp };
    }

    pub fn serve(self: *ServerEngine, port: u16) !void {
        return self.serveHost("127.0.0.1", port);
    }

    pub fn serveHost(self: *ServerEngine, host: []const u8, port: u16) !void {
        _ = signal(SIGPIPE, SIG_IGN);

        const srv_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (srv_fd < 0) return error.SocketFailed;
        defer _ = close(srv_fd);

        const one: c_int = 1;
        _ = setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &one, @sizeOf(c_int));

        const ipv4 = parseIpv4(host) orelse 0x7F000001;
        const addr = SockAddrIn{
            .sin_port = std.mem.nativeToBig(u16, port),
            .sin_addr = std.mem.nativeToBig(u32, ipv4),
        };
        if (bind(srv_fd, &addr, @sizeOf(SockAddrIn)) < 0) return error.BindFailed;
        if (listen(srv_fd, 64) < 0) return error.ListenFailed;

        std.debug.print("TensorFold mlx_tf HTTP server listening on http://{s}:{d} (model={s}, arch={s}, chat={s}, vision={}, draft={s}, m5_tensor_ops={}, max_context={d}, max_streams={d})\n", .{
            host, port, self.model_name, @tagName(self.model.c.arch), @tagName(self.tok.chat_style), self.vision != null, @tagName(self.draft_kind), self.ctx.has_tensor_ops, self.model.max_context, self.max_streams,
        });

        if (self.model.c.arch == .ergo and self.max_streams > 1) {
            try self.serveHostErgoConcurrent(srv_fd);
            return;
        }

        var accept_q = try self.initAcceptQueue(srv_fd, false);
        defer accept_q.deinit();
        const accept_thr = try std.Thread.spawn(.{}, acceptThreadMain, .{&accept_q});
        accept_thr.detach();

        var pending: std.ArrayList(PendingHttpReq) = .empty;
        defer {
            for (pending.items) |r| {
                _ = close(r.fd);
                r.freeBody();
            }
            pending.deinit(self.a);
        }

        while (true) {
            accept_q.drain(&pending, self.a, -1);
            while (pending.items.len > 0) {
                const req = pending.orderedRemove(0);
                defer {
                    _ = close(req.fd);
                    req.freeBody();
                }
                if (req.kind == .stream_parallel) {
                    if (self.model.c.arch == .nemotron_h) {
                        sendError(req.fd, 400, "invalid_request_error", "stream-parallel is not supported on nemotron_h");
                        continue;
                    }
                    self.ergo_kv_tokens.clearRetainingCapacity();
                    self.ergo_kv_has_dspark = false;
                    self.handleStreamParallel(req.fd, req.body) catch |err| {
                        fatalIfGpuTimeout(err);
                        std.debug.print("HTTP stream-parallel error: {}\n", .{err});
                        sendError(req.fd, 500, "internal_error", "stream-parallel failed");
                    };
                } else {
                    self.handleCompletion(req.fd, req.body, req.kind == .chat) catch |err| {
                        fatalIfGpuTimeout(err);
                        std.debug.print("HTTP request error: {}\n", .{err});
                        sendError(req.fd, 500, "internal_error", "internal server error");
                    };
                }
            }
        }
    }

    const PendingReqKind = enum { chat, completions, stream_parallel };

    const PendingHttpReq = struct {
        fd: c_int,
        body: []u8,
        kind: PendingReqKind,

        fn isChat(self: PendingHttpReq) bool {
            return self.kind == .chat;
        }

        fn freeBody(self: PendingHttpReq) void {
            std.heap.smp_allocator.free(self.body);
        }
    };

    const HttpAcceptQueue = struct {
        srv_fd: c_int,
        wake_r: c_int,
        wake_w: c_int,
        health_json: []u8,
        models_json: []u8,
        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        items: std.ArrayList(PendingHttpReq) = .empty,

        fn deinit(self: *HttpAcceptQueue) void {
            _ = std.c.pthread_mutex_lock(&self.mu);
            for (self.items.items) |r| {
                _ = close(r.fd);
                r.freeBody();
            }
            self.items.deinit(std.heap.smp_allocator);
            _ = std.c.pthread_mutex_unlock(&self.mu);
            _ = close(self.wake_r);
            _ = close(self.wake_w);
            std.heap.smp_allocator.free(self.health_json);
            std.heap.smp_allocator.free(self.models_json);
        }

        fn push(self: *HttpAcceptQueue, req: PendingHttpReq) void {
            _ = std.c.pthread_mutex_lock(&self.mu);
            const ok = blk: {
                self.items.append(std.heap.smp_allocator, req) catch break :blk false;
                break :blk true;
            };
            _ = std.c.pthread_mutex_unlock(&self.mu);
            if (!ok) {
                _ = close(req.fd);
                req.freeBody();
                return;
            }
            var b: [1]u8 = .{1};
            _ = write(self.wake_w, &b, 1);
        }

        fn drain(self: *HttpAcceptQueue, out: *std.ArrayList(PendingHttpReq), out_a: std.mem.Allocator, timeout_ms: c_int) void {
            // Fast check if items are already queued
            _ = std.c.pthread_mutex_lock(&self.mu);
            const already = self.items.items.len > 0;
            _ = std.c.pthread_mutex_unlock(&self.mu);

            if (!already and timeout_ms != 0) {
                var pfd = [1]PollFd{.{ .fd = self.wake_r, .events = POLLIN, .revents = 0 }};
                _ = poll(&pfd, 1, timeout_ms);
            }

            // Drain wakeup pipe (non-blocking)
            var scratch: [64]u8 = undefined;
            while (read(self.wake_r, &scratch, scratch.len) > 0) {}

            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.items.items.len == 0) return;
            for (self.items.items) |req| {
                out.append(out_a, req) catch {
                    _ = close(req.fd);
                    req.freeBody();
                };
            }
            self.items.clearRetainingCapacity();
        }
    };

    fn setNonBlocking(fd: c_int) void {
        const flags = std.c.fcntl(fd, F_GETFL, @as(c_int, 0));
        if (flags >= 0) {
            _ = std.c.fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        }
    }

    fn initAcceptQueue(self: *ServerEngine, srv_fd: c_int, concurrent_batch: bool) !HttpAcceptQueue {
        var fds: [2]std.c.fd_t = undefined;
        if (std.c.pipe(&fds) != 0) return error.SocketFailed;
        setNonBlocking(fds[0]);
        setNonBlocking(fds[1]);

        const qa = std.heap.smp_allocator;
        const health_json = if (concurrent_batch)
            try std.fmt.allocPrint(qa, "{{\"status\":\"ok\",\"engine\":\"tensorfold-mlx_tf\",\"version\":\"0.4.0\",\"device\":\"{s}\",\"arch\":\"{s}\",\"chat_style\":\"{s}\",\"vision\":{},\"m5_tensor_ops\":{},\"model\":\"{s}\",\"drafter\":\"{s}\",\"max_context\":{d},\"max_streams\":{d},\"concurrent_batch\":true}}", .{
                self.ctx.deviceName(), @tagName(self.model.c.arch), @tagName(self.tok.chat_style), self.vision != null, self.ctx.has_tensor_ops, self.model_name, @tagName(self.draft_kind), self.model.max_context, self.max_streams,
            })
        else
            try std.fmt.allocPrint(qa, "{{\"status\":\"ok\",\"engine\":\"tensorfold-mlx_tf\",\"version\":\"0.4.0\",\"device\":\"{s}\",\"arch\":\"{s}\",\"chat_style\":\"{s}\",\"vision\":{},\"m5_tensor_ops\":{},\"model\":\"{s}\",\"drafter\":\"{s}\",\"max_context\":{d},\"max_streams\":{d}}}", .{
                self.ctx.deviceName(), @tagName(self.model.c.arch), @tagName(self.tok.chat_style), self.vision != null, self.ctx.has_tensor_ops, self.model_name, @tagName(self.draft_kind), self.model.max_context, self.max_streams,
            });
        errdefer qa.free(health_json);

        const models_json = try std.fmt.allocPrint(qa, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"{s}\",\"vision\":{},\"context_length\":{d}}}]}}", .{
            self.model_name, @tagName(self.model.c.arch), self.vision != null, self.model.max_context,
        });

        return .{
            .srv_fd = srv_fd,
            .wake_r = fds[0],
            .wake_w = fds[1],
            .health_json = health_json,
            .models_json = models_json,
        };
    }

    fn acceptThreadMain(q: *HttpAcceptQueue) void {
        const qa = std.heap.smp_allocator;
        const one: c_int = 1;
        const rcv_to = TimeVal{ .tv_sec = 10, .tv_usec = 0 };
        while (true) {
            const client_fd = accept(q.srv_fd, null, null);
            if (client_fd < 0) continue;
            _ = setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, @sizeOf(c_int));
            _ = setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
            _ = setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, @sizeOf(TimeVal));

            var req_buf: std.ArrayList(u8) = .empty;
            defer req_buf.deinit(qa);
            var chunk: [8192]u8 = undefined;
            var header_end: ?usize = null;
            var content_len: usize = 0;
            var too_large = false;

            while (true) {
                const n = read(client_fd, &chunk, chunk.len);
                if (n <= 0) break;
                req_buf.appendSlice(qa, chunk[0..@intCast(n)]) catch {
                    header_end = null;
                    break;
                };
                if (header_end == null) {
                    if (std.mem.indexOf(u8, req_buf.items, "\r\n\r\n")) |pos| {
                        header_end = pos + 4;
                        content_len = parseContentLength(req_buf.items[0..pos]);
                    }
                }
                if (header_end) |he| {
                    if (req_buf.items.len >= he + content_len) break;
                }
                if (req_buf.items.len > 16 * 1024 * 1024) {
                    too_large = true;
                    break;
                }
            }

            if (too_large) {
                sendError(client_fd, 413, "invalid_request_error", "request too large");
                _ = close(client_fd);
                continue;
            }
            const he = header_end orelse {
                _ = close(client_fd);
                continue;
            };
            const header_text = req_buf.items[0..he];
            const body = req_buf.items[he..@min(req_buf.items.len, he + content_len)];
            const line_end = std.mem.indexOf(u8, header_text, "\r\n") orelse {
                _ = close(client_fd);
                continue;
            };
            var parts = std.mem.splitScalar(u8, header_text[0..line_end], ' ');
            const method = parts.next() orelse {
                _ = close(client_fd);
                continue;
            };
            const raw_path = parts.next() orelse {
                _ = close(client_fd);
                continue;
            };
            const path = if (std.mem.indexOfScalar(u8, raw_path, '?')) |qi| raw_path[0..qi] else raw_path;

            if (std.mem.eql(u8, method, "OPTIONS")) {
                _ = writeAll(client_fd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
                _ = close(client_fd);
                continue;
            }
            if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
                sendJson(client_fd, 200, q.health_json);
                _ = close(client_fd);
                continue;
            }
            if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
                sendJson(client_fd, 200, q.models_json);
                _ = close(client_fd);
                continue;
            }
            if (std.mem.eql(u8, method, "POST")) {
                const kind: ?PendingReqKind = if (std.mem.eql(u8, path, "/v1/chat/completions"))
                    .chat
                else if (std.mem.eql(u8, path, "/v1/completions"))
                    .completions
                else if (std.mem.eql(u8, path, "/v1/stream-parallel"))
                    .stream_parallel
                else
                    null;
                if (kind) |k| {
                    const owned_body = qa.dupe(u8, body) catch {
                        sendError(client_fd, 500, "internal_error", "out of memory");
                        _ = close(client_fd);
                        continue;
                    };
                    q.push(.{ .fd = client_fd, .body = owned_body, .kind = k });
                    continue;
                }
            }
            sendError(client_fd, 404, "not_found_error", "endpoint not found");
            _ = close(client_fd);
        }
    }

    const ErgoBatchSlot = struct {
        active: bool = false,
        fd: c_int = -1,
        is_chat: bool = true,
        stream: bool = false,
        include_usage: bool = true,
        enable_thinking: bool = false,
        max_tokens: usize = 32768,
        prompt_len: usize = 0,
        pos: u32 = 0,
        pending_tok: u32 = 0,
        tokens_generated: usize = 0,
        t_start: f64 = 0,
        t_decode_start: f64 = 0,
        sampling: samp_mod.SamplingParams = .{},
        has_penalties: bool = false,
        rng: samp_mod.Rng = undefined,
        counts: std.AutoHashMap(u32, u32) = undefined,
        out_ids: std.ArrayList(u32) = .empty,
        stops: StopMatcher = .{},
        stop_storage: [8][]u8 = undefined,
        stop_storage_n: usize = 0,
        ergo_ctrl_enabled: bool = false,
        c1: u32 = 8,
        c2: u32 = 9,
        c3: u32 = 10,
        c4: u32 = 11,
        c100: u32 = 248,
        ergo_state: enum { content, reasoning, tool_call } = .content,
        tc_buf: std.ArrayList(u8) = .empty,
        tool_call_count: usize = 0,
        sse_pending: std.ArrayList(u8) = .empty,
        running_text: std.ArrayList(u8) = .empty,
        hit_stop: bool = false,

        fn freeSlot(s: *ErgoBatchSlot, a: std.mem.Allocator) void {
            if (s.fd >= 0) {
                _ = close(s.fd);
                s.fd = -1;
            }
            if (s.active) {
                s.counts.deinit();
                s.out_ids.deinit(a);
                s.tc_buf.deinit(a);
                s.sse_pending.deinit(a);
                s.running_text.deinit(a);
                for (0..s.stop_storage_n) |i| a.free(s.stop_storage[i]);
                s.stop_storage_n = 0;
                s.active = false;
            }
        }

        fn writeSseField(s: *ErgoBatchSlot, a: std.mem.Allocator, model_name: []const u8, field_name: []const u8, text: []const u8) void {
            if (text.len == 0 or s.hit_stop) return;
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(a);
            if (s.is_chat) {
                buf.appendSlice(a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
                appendJsonEscaped(a, &buf, model_name) catch return;
                buf.appendSlice(a, "\",\"choices\":[{\"index\":0,\"delta\":{\"") catch return;
                buf.appendSlice(a, field_name) catch return;
                buf.appendSlice(a, "\":\"") catch return;
                appendJsonEscaped(a, &buf, text) catch return;
                buf.appendSlice(a, "\"},\"finish_reason\":null}]}\n\n") catch return;
            } else {
                buf.appendSlice(a, "data: {\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"") catch return;
                appendJsonEscaped(a, &buf, model_name) catch return;
                buf.appendSlice(a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
                appendJsonEscaped(a, &buf, text) catch return;
                buf.appendSlice(a, "\",\"finish_reason\":null}]}\n\n") catch return;
            }
            if (!writeAll(s.fd, buf.items)) s.hit_stop = true;
        }

        fn flushSseRemainder(s: *ErgoBatchSlot, a: std.mem.Allocator, model_name: []const u8) void {
            if (s.sse_pending.items.len > 0) {
                s.writeSseField(a, model_name, "content", s.sse_pending.items);
                s.sse_pending.clearRetainingCapacity();
            }
        }

        fn emitSseToken(s: *ErgoBatchSlot, a: std.mem.Allocator, tok: *Tokenizer, model_name: []const u8, tok_id: u32) void {
            if (s.hit_stop) return;
            if (s.ergo_ctrl_enabled) {
                if (tok_id == s.c100) { s.flushSseRemainder(a, model_name); return; }
                if (tok_id == s.c1) { s.flushSseRemainder(a, model_name); s.ergo_state = .reasoning; return; }
                if (tok_id == s.c2) { s.ergo_state = .content; return; }
                if (tok_id == s.c3) { s.flushSseRemainder(a, model_name); s.tc_buf.clearRetainingCapacity(); s.ergo_state = .tool_call; return; }
                if (tok_id == s.c4) {
                    if (s.ergo_state == .tool_call) {
                        if (parseErgoToolCallJson(a, s.tc_buf.items)) |ptc| {
                            defer a.free(ptc.name);
                            defer a.free(ptc.args);
                            const idx = s.tool_call_count;
                            s.tool_call_count += 1;
                            var buf: std.ArrayList(u8) = .empty;
                            defer buf.deinit(a);
                            var idb: [32]u8 = undefined;
                            const id_s = std.fmt.bufPrint(&idb, "call_{d}", .{idx}) catch "call_0";
                            var ixb: [32]u8 = undefined;
                            const ix_s = std.fmt.bufPrint(&ixb, "{d}", .{idx}) catch "0";
                            buf.appendSlice(a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
                            appendJsonEscaped(a, &buf, model_name) catch return;
                            buf.appendSlice(a, "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":") catch return;
                            buf.appendSlice(a, ix_s) catch return;
                            buf.appendSlice(a, ",\"id\":\"") catch return;
                            buf.appendSlice(a, id_s) catch return;
                            buf.appendSlice(a, "\",\"type\":\"function\",\"function\":{\"name\":\"") catch return;
                            appendJsonEscaped(a, &buf, ptc.name) catch return;
                            buf.appendSlice(a, "\",\"arguments\":\"") catch return;
                            appendJsonEscaped(a, &buf, ptc.args) catch return;
                            buf.appendSlice(a, "\"}}]},\"finish_reason\":null}]}\n\n") catch return;
                            if (!writeAll(s.fd, buf.items)) s.hit_stop = true;
                        }
                        s.tc_buf.clearRetainingCapacity();
                        s.ergo_state = .content;
                    }
                    return;
                }
                if (s.ergo_state == .tool_call) {
                    s.tc_buf.appendSlice(a, tok.decodeToken(tok_id)) catch return;
                    return;
                }
                if (s.ergo_state == .reasoning) {
                    s.writeSseField(a, model_name, "reasoning_content", tok.decodeToken(tok_id));
                    return;
                }
            }
            const piece = tok.decodeToken(tok_id);
            if (s.stops.count == 0) {
                s.writeSseField(a, model_name, "content", piece);
                return;
            }
            s.sse_pending.appendSlice(a, piece) catch return;
            if (s.stops.findEarliest(s.sse_pending.items)) |pos| {
                s.writeSseField(a, model_name, "content", s.sse_pending.items[0..pos]);
                s.sse_pending.clearRetainingCapacity();
                s.hit_stop = true;
                return;
            }
            const hold = s.stops.max_len - 1;
            if (s.sse_pending.items.len > hold) {
                const flush_n = s.sse_pending.items.len - hold;
                s.writeSseField(a, model_name, "content", s.sse_pending.items[0..flush_n]);
                std.mem.copyForwards(u8, s.sse_pending.items[0..hold], s.sse_pending.items[flush_n..]);
                s.sse_pending.items.len = hold;
            }
        }
    };

    fn tokenizeErgoHttpBody(self: *ServerEngine, obj: std.json.ObjectMap, is_chat: bool, enable_thinking: bool) ![]u32 {
        if (is_chat) {
            const msgs_val = obj.get("messages") orelse return error.MissingMessages;
            var msgs = try self.a.alloc(Tokenizer.ChatMessage, msgs_val.array.items.len);
            defer self.a.free(msgs);
            var tmp_strs: std.ArrayList([]u8) = .empty;
            defer {
                for (tmp_strs.items) |s| self.a.free(s);
                tmp_strs.deinit(self.a);
            }
            var tmp_tcs: std.ArrayList([]Tokenizer.ToolCall) = .empty;
            defer {
                for (tmp_tcs.items) |sl| self.a.free(sl);
                tmp_tcs.deinit(self.a);
            }
            for (msgs_val.array.items, 0..) |item, i| {
                const mo = item.object;
                const role = mo.get("role").?.string;
                var content: []const u8 = "";
                if (mo.get("content")) |cv| {
                    if (cv == .string) {
                        content = cv.string;
                    } else if (cv == .array) {
                        var txt_acc: std.ArrayList(u8) = .empty;
                        errdefer txt_acc.deinit(self.a);
                        for (cv.array.items) |part| {
                            if (part == .object) {
                                if (part.object.get("text")) |tv| {
                                    if (tv == .string) try txt_acc.appendSlice(self.a, tv.string);
                                }
                            }
                        }
                        const owned = try txt_acc.toOwnedSlice(self.a);
                        try tmp_strs.append(self.a, owned);
                        content = owned;
                    }
                }
                const r_content = if (mo.get("reasoning_content")) |rc| (if (rc == .string) rc.string else "") else "";
                const tc_id = if (mo.get("tool_call_id")) |tid| (if (tid == .string) tid.string else "") else "";
                var parsed_tcs: []const Tokenizer.ToolCall = &.{};
                if (mo.get("tool_calls")) |tcv| {
                    if (tcv == .array and tcv.array.items.len > 0) {
                        var tc_list = try self.a.alloc(Tokenizer.ToolCall, tcv.array.items.len);
                        var tc_n: usize = 0;
                        for (tcv.array.items) |tc_item| {
                            if (tc_item != .object) continue;
                            const to = tc_item.object;
                            const cid = if (to.get("id")) |iv| (if (iv == .string) iv.string else "") else "";
                            const fobj = if (to.get("function")) |fv| (if (fv == .object) fv.object else null) else null;
                            if (fobj) |fo| {
                                const fname = if (fo.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                                var fargs: []const u8 = "{}";
                                if (fo.get("arguments")) |av| {
                                    if (av == .string) {
                                        fargs = if (av.string.len > 0) av.string else "{}";
                                    } else if (av == .object) {
                                        var ab: std.ArrayList(u8) = .empty;
                                        errdefer ab.deinit(self.a);
                                        try appendJsonValue(self.a, &ab, av);
                                        const owned_a = try ab.toOwnedSlice(self.a);
                                        try tmp_strs.append(self.a, owned_a);
                                        fargs = owned_a;
                                    }
                                }
                                tc_list[tc_n] = .{ .id = cid, .name = fname, .arguments_json = fargs };
                                tc_n += 1;
                            }
                        }
                        try tmp_tcs.append(self.a, tc_list);
                        parsed_tcs = tc_list[0..tc_n];
                    }
                }
                msgs[i] = .{ .role = role, .content = content, .reasoning_content = r_content, .tool_calls = parsed_tcs, .tool_call_id = tc_id };
            }
            const tools_suffix: ?[]u8 = if (self.tok.chat_style == .ergo) try formatErgoToolsSuffix(self.a, obj) else null;
            defer if (tools_suffix) |tsuf| self.a.free(tsuf);
            const rendered = try self.tok.formatChatStyleMessagesWithTools(self.a, msgs, tools_suffix, true, enable_thinking);
            defer self.a.free(rendered);
            return try self.tok.encode(self.a, rendered);
        } else {
            const pv = obj.get("prompt") orelse return error.MissingPrompt;
            return try self.tok.encode(self.a, pv.string);
        }
    }

    fn finishErgoBatchSlot(self: *ServerEngine, s: *ErgoBatchSlot) void {
        defer s.freeSlot(self.a);
        const dec_ms = nowMs() - s.t_decode_start;
        const tps = if (dec_ms > 0.0) @as(f64, @floatFromInt(s.tokens_generated)) / (dec_ms / 1e3) else 0.0;
        if (s.stream) {
            s.flushSseRemainder(self.a, self.model_name);
            const fr: []const u8 = if (s.tool_call_count > 0) "tool_calls" else if (s.hit_stop or s.tokens_generated < s.max_tokens) "stop" else "length";
            const obj_kind = if (s.is_chat) "chat.completion.chunk" else "text_completion";
            if (s.include_usage) {
                const done_c = std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, fr, s.prompt_len, s.tokens_generated, s.prompt_len + s.tokens_generated, tps,
                }) catch return;
                defer self.a.free(done_c);
                _ = writeAll(s.fd, done_c);
            } else {
                const done_c = std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, fr,
                }) catch return;
                defer self.a.free(done_c);
                _ = writeAll(s.fd, done_c);
            }
            return;
        }

        // Non-streaming JSON response (identical schema to handleCompletion!)
        var text_buf: std.ArrayList(u8) = .empty;
        defer text_buf.deinit(self.a);
        var reason_buf: std.ArrayList(u8) = .empty;
        defer reason_buf.deinit(self.a);
        var tc_cur: std.ArrayList(u8) = .empty;
        defer tc_cur.deinit(self.a);
        var parsed_tcs: std.ArrayList(ParsedToolCall) = .empty;
        defer {
            for (parsed_tcs.items) |ptc| { self.a.free(ptc.name); self.a.free(ptc.args); }
            parsed_tcs.deinit(self.a);
        }
        if (s.ergo_ctrl_enabled) {
            var st_m: enum { content, reasoning, tool_call } = if (s.enable_thinking) .reasoning else .content;
            for (s.out_ids.items) |tid| {
                if (tid == s.c100) continue;
                if (tid == s.c1) { st_m = .reasoning; continue; }
                if (tid == s.c2) { st_m = .content; continue; }
                if (tid == s.c3) { tc_cur.clearRetainingCapacity(); st_m = .tool_call; continue; }
                if (tid == s.c4) {
                    if (st_m == .tool_call) {
                        if (parseErgoToolCallJson(self.a, tc_cur.items)) |ptc| parsed_tcs.append(self.a, ptc) catch {};
                        tc_cur.clearRetainingCapacity();
                        st_m = .content;
                    }
                    continue;
                }
                const piece = self.tok.decodeToken(tid);
                switch (st_m) {
                    .reasoning => reason_buf.appendSlice(self.a, piece) catch {},
                    .content => text_buf.appendSlice(self.a, piece) catch {},
                    .tool_call => tc_cur.appendSlice(self.a, piece) catch {},
                }
            }
        } else {
            for (s.out_ids.items) |tid| text_buf.appendSlice(self.a, self.tok.decodeToken(tid)) catch {};
        }

        var final_text = text_buf.items;
        if (s.stops.count > 0) {
            if (s.stops.findEarliest(final_text)) |pos| final_text = final_text[0..pos];
        }
        const fr: []const u8 = if (parsed_tcs.items.len > 0) "tool_calls" else if (s.hit_stop or s.tokens_generated < s.max_tokens) "stop" else "length";

        var jbuf: std.ArrayList(u8) = .empty;
        defer jbuf.deinit(self.a);
        if (s.is_chat) {
            jbuf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"chat.completion\",\"model\":\"") catch return;
            appendJsonEscaped(self.a, &jbuf, self.model_name) catch return;
            jbuf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":") catch return;
            if (final_text.len == 0 and parsed_tcs.items.len > 0) {
                jbuf.appendSlice(self.a, "null") catch return;
            } else {
                jbuf.append(self.a, '"') catch return;
                appendJsonEscaped(self.a, &jbuf, final_text) catch return;
                jbuf.append(self.a, '"') catch return;
            }
            if (reason_buf.items.len > 0) {
                jbuf.appendSlice(self.a, ",\"reasoning_content\":\"") catch return;
                appendJsonEscaped(self.a, &jbuf, reason_buf.items) catch return;
                jbuf.append(self.a, '"') catch return;
            }
            if (parsed_tcs.items.len > 0) {
                jbuf.appendSlice(self.a, ",\"tool_calls\":[") catch return;
                for (parsed_tcs.items, 0..) |ptc, ti| {
                    if (ti > 0) jbuf.append(self.a, ',') catch return;
                    var idb: [32]u8 = undefined;
                    const id_s = std.fmt.bufPrint(&idb, "call_{d}", .{ti}) catch "call_0";
                    jbuf.appendSlice(self.a, "{\"id\":\"") catch return;
                    jbuf.appendSlice(self.a, id_s) catch return;
                    jbuf.appendSlice(self.a, "\",\"type\":\"function\",\"function\":{\"name\":\"") catch return;
                    appendJsonEscaped(self.a, &jbuf, ptc.name) catch return;
                    jbuf.appendSlice(self.a, "\",\"arguments\":\"") catch return;
                    appendJsonEscaped(self.a, &jbuf, ptc.args) catch return;
                    jbuf.appendSlice(self.a, "\"}}") catch return;
                }
                jbuf.append(self.a, ']') catch return;
            }
            jbuf.appendSlice(self.a, "},\"finish_reason\":\"") catch return;
            jbuf.appendSlice(self.a, fr) catch return;
            jbuf.appendSlice(self.a, "\"}]") catch return;
        } else {
            jbuf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"") catch return;
            appendJsonEscaped(self.a, &jbuf, self.model_name) catch return;
            jbuf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
            appendJsonEscaped(self.a, &jbuf, final_text) catch return;
            jbuf.appendSlice(self.a, "\",\"finish_reason\":\"") catch return;
            jbuf.appendSlice(self.a, fr) catch return;
            jbuf.appendSlice(self.a, "\"}]") catch return;
        }
        const usage = std.fmt.allocPrint(self.a, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"tok_per_sec\":{d:.1}}}}}", .{
            s.prompt_len, s.tokens_generated, s.prompt_len + s.tokens_generated, tps,
        }) catch return;
        defer self.a.free(usage);
        jbuf.appendSlice(self.a, usage) catch return;
        sendJson(s.fd, 200, jbuf.items);
    }

    fn admitIntoErgoSlot(self: *ServerEngine, sid: usize, slot_ctx: u32, req: PendingHttpReq, s: *ErgoBatchSlot) bool {
        var consumed = true;
        defer if (consumed) req.freeBody();
        if (req.kind == .stream_parallel) {
            sendError(req.fd, 503, "server_busy", "stream-parallel cannot run while continuous batching wave is active");
            _ = close(req.fd);
            return true;
        }
        const parsed = std.json.parseFromSlice(std.json.Value, self.a, req.body, .{}) catch {
            sendError(req.fd, 400, "invalid_request_error", "invalid JSON");
            _ = close(req.fd);
            return true;
        };
        defer parsed.deinit();
        const obj = parsed.value.object;

        const max_toks: usize = getJsonUsize(obj, "max_tokens", getJsonUsize(obj, "max_completion_tokens", 32768));
        const stream = getJsonBool(obj, "stream", false);
        var include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) include_usage = getJsonBool(so.object, "include_usage", true);
        }
        var enable_thinking = getJsonBool(obj, "enable_thinking", false);
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) enable_thinking = getJsonBool(ctk.object, "enable_thinking", enable_thinking);
        }
        if (obj.get("reasoning_effort")) |re| {
            if (re == .string and re.string.len > 0) {
                if (std.mem.eql(u8, re.string, "none") or std.mem.eql(u8, re.string, "off") or std.mem.eql(u8, re.string, "disabled") or std.mem.eql(u8, re.string, "false")) {
                    enable_thinking = false;
                } else {
                    enable_thinking = true;
                }
            }
        }
        const rep_pen = getJsonF32(obj, "repetition_penalty", 1.0);
        const freq_pen = getJsonF32(obj, "frequency_penalty", 0.0);
        const pres_pen = getJsonF32(obj, "presence_penalty", 0.0);
        const sampling = samp_mod.SamplingParams{
            .temperature = getJsonF32(obj, "temperature", 0.0),
            .top_p = getJsonF32(obj, "top_p", 1.0),
            .top_k = @intCast(getJsonUsize(obj, "top_k", 0)),
            .min_p = getJsonF32(obj, "min_p", 0.0),
            .seed = @intCast(getJsonUsize(obj, "seed", 42 + sid)),
            .repetition_penalty = if (rep_pen > 0.0) rep_pen else 1.0,
            .frequency_penalty = freq_pen,
            .presence_penalty = pres_pen,
        };
        const prompt_ids = self.tokenizeErgoHttpBody(obj, req.isChat(), enable_thinking) catch {
            sendError(req.fd, 400, "invalid_request_error", "failed to parse messages/prompt");
            _ = close(req.fd);
            return true;
        };
        defer self.a.free(prompt_ids);

        if (prompt_ids.len == 0 or prompt_ids.len >= self.model.max_context) {
            const msg = std.fmt.allocPrint(self.a, "prompt length ({d}) out of context range (1..{d})", .{ prompt_ids.len, self.model.max_context - 1 }) catch "prompt length invalid";
            defer if (prompt_ids.len > 0) self.a.free(msg);
            sendError(req.fd, 400, "invalid_request_error", msg);
            _ = close(req.fd);
            return true;
        }
        // Defer prompts that need more context than one batched slot slice to the
        // solo full-context path (full max_context + Ergo-dspark) instead of 400ing.
        const min_room: usize = @min(max_toks, @min(@as(usize, 8192), @as(usize, slot_ctx) / 2));
        if (prompt_ids.len >= slot_ctx or prompt_ids.len + min_room > slot_ctx) {
            consumed = false;
            return false;
        }

        s.* = .{
            .active = true,
            .fd = req.fd,
            .is_chat = req.isChat(),
            .stream = stream,
            .include_usage = include_usage,
            .enable_thinking = enable_thinking,
            .max_tokens = @min(max_toks, @as(usize, slot_ctx) - prompt_ids.len),
            .prompt_len = prompt_ids.len,
            .pos = @intCast(prompt_ids.len),
            .t_start = nowMs(),
            .sampling = sampling,
            .has_penalties = (rep_pen != 1.0 and rep_pen > 0.0) or freq_pen != 0.0 or pres_pen != 0.0,
            .rng = samp_mod.Rng.init(sampling.seed),
            .counts = std.AutoHashMap(u32, u32).init(self.a),
            .ergo_ctrl_enabled = req.isChat() and (self.tok.chat_style == .ergo),
            .c1 = self.tok.specialTokenId("<ctrl1>") orelse 8,
            .c2 = self.tok.specialTokenId("<ctrl2>") orelse 9,
            .c3 = self.tok.specialTokenId("<ctrl3>") orelse 10,
            .c4 = self.tok.specialTokenId("<ctrl4>") orelse 11,
            .c100 = self.tok.specialTokenId("<ctrl100>") orelse 248,
            .ergo_state = if (req.isChat() and self.tok.chat_style == .ergo and enable_thinking) .reasoning else .content,
        };
        const raw_stops = StopMatcher.parse(obj);
        s.stops.count = raw_stops.count;
        s.stops.max_len = raw_stops.max_len;
        for (0..raw_stops.count) |i| {
            const dup = self.a.dupe(u8, raw_stops.stops[i]) catch break;
            s.stop_storage[i] = dup;
            s.stops.stops[i] = dup;
            s.stop_storage_n = i + 1;
        }

        if (s.stream) {
            if (!writeAll(s.fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n")) {
                s.freeSlot(self.a);
                return true;
            }
        }

        // Prefill this client's prompt at full M5 NAX speed into its dedicated slot [sid * slot_ctx ..)!
        const gbase: u32 = @as(u32, @intCast(sid)) * slot_ctx;
        self.model.prefillErgoStream(@intCast(sid), prompt_ids, 0, gbase, 0, true) catch |err| {
            fatalIfGpuTimeout(err);
            std.debug.print("Ergo batch prefill error (slot {d}): {}\n", .{ sid, err });
            if (!s.stream) sendError(s.fd, 500, "internal_error", "prefill failed");
            s.freeSlot(self.a);
            return true;
        };

        s.t_decode_start = nowMs();
        if (s.max_tokens == 0) {
            self.finishErgoBatchSlot(s);
            return true;
        }

        const first_tok = if (s.sampling.temperature <= 0.0 and !s.has_penalties)
            self.model.argmaxRowToken(0)
        else
            (self.model.sampleRowWithPenalties(0, s.sampling, &s.rng, if (s.has_penalties) &s.counts else null) catch self.model.argmaxRowToken(0));

        if (self.model.c.isEos(first_tok)) {
            self.finishErgoBatchSlot(s);
            return true;
        }
        if (s.has_penalties) {
            if (s.counts.getOrPut(first_tok)) |gop| { gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1; } else |_| {}
        }
        s.out_ids.append(self.a, first_tok) catch {};
        if (s.stream) {
            s.emitSseToken(self.a, self.tok, self.model_name, first_tok);
        } else if (s.stops.count > 0) {
            s.running_text.appendSlice(self.a, self.tok.decodeToken(first_tok)) catch {};
            if (s.stops.findEarliest(s.running_text.items) != null) s.hit_stop = true;
        }
        s.tokens_generated = 1;
        s.pending_tok = first_tok;
        if (s.hit_stop or s.tokens_generated >= s.max_tokens or s.pos + 1 >= slot_ctx) {
            self.finishErgoBatchSlot(s);
        }
        return true;
    }

    fn serveHostErgoConcurrent(self: *ServerEngine, srv_fd: c_int) !void {
        const cap = @min(self.max_streams, batch_mod.max_streams);
        const slot_ctx: u32 = self.model.max_context / @as(u32, @intCast(cap));
        var accept_q = try self.initAcceptQueue(srv_fd, true);
        defer accept_q.deinit();
        const accept_thr = try std.Thread.spawn(.{}, acceptThreadMain, .{&accept_q});
        accept_thr.detach();

        var pending: std.ArrayList(PendingHttpReq) = .empty;
        defer {
            for (pending.items) |r| { _ = close(r.fd); r.freeBody(); }
            pending.deinit(self.a);
        }
        var solo_pending: std.ArrayList(PendingHttpReq) = .empty;
        defer {
            for (solo_pending.items) |r| { _ = close(r.fd); r.freeBody(); }
            solo_pending.deinit(self.a);
        }
        var slots: [batch_mod.max_streams]ErgoBatchSlot = @splat(.{});
        defer for (&slots) |*s| s.freeSlot(self.a);

        const force_batch = (std.c.getenv("ERGO_CONT_BATCH") != null);

        while (true) {
            // Drain any long-context requests deferred from a batch wave on the full-context solo path.
            if (solo_pending.items.len > 0) {
                const req = solo_pending.orderedRemove(0);
                defer { _ = close(req.fd); req.freeBody(); }
                self.handleCompletion(req.fd, req.body, req.isChat()) catch |err| {
                    fatalIfGpuTimeout(err);
                    std.debug.print("HTTP request error: {}\n", .{err});
                    sendError(req.fd, 500, "internal_error", "internal server error");
                };
                continue;
            }

            // Wait for first incoming request at 0% CPU while accept thread answers /health and /v1/models
            if (pending.items.len == 0) {
                accept_q.drain(&pending, self.a, -1);
                if (pending.items.len == 0) continue;
            } else {
                accept_q.drain(&pending, self.a, 0);
            }

            // Brief 5 ms coalesce window to catch concurrent bursts (asyncio/ThreadPool/multi-agent fan-out)
            if (pending.items.len == 1 and !force_batch) {
                accept_q.drain(&pending, self.a, 5);
            }

            // Handle any synchronous stream-parallel requests first when idle
            if (pending.items[0].kind == .stream_parallel) {
                const req = pending.orderedRemove(0);
                defer { _ = close(req.fd); req.freeBody(); }
                self.ergo_kv_tokens.clearRetainingCapacity();
                self.ergo_kv_has_dspark = false;
                self.handleStreamParallel(req.fd, req.body) catch |err| {
                    fatalIfGpuTimeout(err);
                    std.debug.print("HTTP stream-parallel error: {}\n", .{err});
                    sendError(req.fd, 500, "internal_error", "stream-parallel failed");
                };
                continue;
            }

            // Solo client fast-path -> full Ergo-dspark speculative decoding + prefix snapshots (ZERO overhead!)
            if (pending.items.len == 1 and !force_batch) {
                const req = pending.orderedRemove(0);
                defer { _ = close(req.fd); req.freeBody(); }
                self.handleCompletion(req.fd, req.body, req.isChat()) catch |err| {
                    fatalIfGpuTimeout(err);
                    std.debug.print("HTTP request error: {}\n", .{err});
                    sendError(req.fd, 500, "internal_error", "internal server error");
                };
                continue;
            }

            // Concurrent Multi-Client Continuous Batching Wave (B = 1..cap simultaneous clients!)
            self.ergo_kv_tokens.clearRetainingCapacity();
            self.ergo_kv_has_dspark = false;
            try self.model.ensureErgoMultiStream(@intCast(cap));

            var active_toks: [batch_mod.max_streams]u32 = undefined;
            var active_sids: [batch_mod.max_streams]u32 = undefined;
            var active_poss: [batch_mod.max_streams]u32 = undefined;
            var active_gbase: [batch_mod.max_streams]u32 = undefined;
            var active_suflen: [batch_mod.max_streams]u32 = undefined;

            while (true) {
                // Non-blocking drain for any newly arrived requests between decode steps!
                accept_q.drain(&pending, self.a, 0);

                // Admit pending requests into any free stream slots unless a long-context
                // request is already waiting for the full-context solo path (prevents starvation).
                if (solo_pending.items.len == 0) {
                    for (0..cap) |sid| {
                        while (pending.items.len > 0 and !slots[sid].active and solo_pending.items.len == 0) {
                            const req = pending.orderedRemove(0);
                            if (!self.admitIntoErgoSlot(sid, slot_ctx, req, &slots[sid])) {
                                solo_pending.append(self.a, req) catch {
                                    sendError(req.fd, 500, "internal_error", "failed to queue long-context request");
                                    _ = close(req.fd);
                                    req.freeBody();
                                };
                            }
                        }
                    }
                }

                // Collect active slots for ONE batched GPU decode step!
                var b: usize = 0;
                for (0..cap) |sid| {
                    if (slots[sid].active) {
                        active_sids[b] = @intCast(sid);
                        active_toks[b] = slots[sid].pending_tok;
                        active_poss[b] = slots[sid].pos;
                        active_gbase[b] = @as(u32, @intCast(sid)) * slot_ctx;
                        active_suflen[b] = slots[sid].pos + 1;
                        b += 1;
                    }
                }
                if (b == 0) {
                    if (pending.items.len == 0 or solo_pending.items.len > 0) break;
                    continue;
                }

                self.model.stepErgoBatched(
                    active_toks[0..b],
                    active_sids[0..b],
                    active_poss[0..b],
                    active_gbase[0..b],
                    active_suflen[0..b],
                    0,
                ) catch |err| {
                    fatalIfGpuTimeout(err);
                    std.debug.print("Ergo batched decode error (B={d}): {}\n", .{ b, err });
                    for (0..b) |r| {
                        const sid = active_sids[r];
                        if (!slots[sid].stream) sendError(slots[sid].fd, 500, "internal_error", "batched decode failed");
                        slots[sid].freeSlot(self.a);
                    }
                    break;
                };

                for (0..b) |r| {
                    const sid = active_sids[r];
                    var s = &slots[sid];
                    s.pos += 1;
                    const next_tok = if (s.sampling.temperature <= 0.0 and !s.has_penalties)
                        self.model.argmaxRowToken(r)
                    else
                        (self.model.sampleRowWithPenalties(r, s.sampling, &s.rng, if (s.has_penalties) &s.counts else null) catch self.model.argmaxRowToken(r));

                    if (self.model.c.isEos(next_tok)) {
                        self.finishErgoBatchSlot(s);
                        continue;
                    }
                    if (s.has_penalties) {
                        if (s.counts.getOrPut(next_tok)) |gop| { gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1; } else |_| {}
                    }
                    s.out_ids.append(self.a, next_tok) catch {};
                    if (s.stream) {
                        s.emitSseToken(self.a, self.tok, self.model_name, next_tok);
                    } else if (s.stops.count > 0) {
                        s.running_text.appendSlice(self.a, self.tok.decodeToken(next_tok)) catch {};
                        if (s.stops.findEarliest(s.running_text.items) != null) s.hit_stop = true;
                    }
                    s.tokens_generated += 1;
                    s.pending_tok = next_tok;
                    if (s.hit_stop or s.tokens_generated >= s.max_tokens or s.pos + 1 >= slot_ctx) {
                        self.finishErgoBatchSlot(s);
                    }
                }
            }
        }
    }

    fn handleCompletion(self: *ServerEngine, fd: c_int, body: []const u8, is_chat: bool) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, self.a, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;

        const max_tokens: usize = getJsonUsize(obj, "max_tokens", getJsonUsize(obj, "max_completion_tokens", 32768));
        const stream = getJsonBool(obj, "stream", false);
        var include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) include_usage = getJsonBool(so.object, "include_usage", true);
        }
        var enable_thinking = getJsonBool(obj, "enable_thinking", false);
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) enable_thinking = getJsonBool(ctk.object, "enable_thinking", enable_thinking);
        }
        if (obj.get("reasoning_effort")) |re| {
            if (re == .string and re.string.len > 0) {
                if (std.mem.eql(u8, re.string, "none") or std.mem.eql(u8, re.string, "off") or std.mem.eql(u8, re.string, "disabled") or std.mem.eql(u8, re.string, "false")) {
                    enable_thinking = false;
                } else {
                    enable_thinking = true;
                }
            }
        }
        const rep_pen = getJsonF32(obj, "repetition_penalty", 1.0);
        const freq_pen = getJsonF32(obj, "frequency_penalty", 0.0);
        const pres_pen = getJsonF32(obj, "presence_penalty", 0.0);
        const has_penalties = (rep_pen != 1.0 and rep_pen > 0.0) or freq_pen != 0.0 or pres_pen != 0.0;

        const sampling = samp_mod.SamplingParams{
            .temperature = getJsonF32(obj, "temperature", 0.0),
            .top_p = getJsonF32(obj, "top_p", 1.0),
            .top_k = @intCast(getJsonUsize(obj, "top_k", 0)),
            .min_p = getJsonF32(obj, "min_p", 0.0),
            .seed = @intCast(getJsonUsize(obj, "seed", 42)),
            .repetition_penalty = if (rep_pen > 0.0) rep_pen else 1.0,
            .frequency_penalty = freq_pen,
            .presence_penalty = pres_pen,
        };
        const stop_matcher = StopMatcher.parse(obj);

        var all_vis_embs: std.ArrayList(u16) = .empty;
        defer all_vis_embs.deinit(self.a);
        var has_images = false;

        const prompt_ids: []u32 = if (is_chat) blk: {
            const msgs_val = obj.get("messages") orelse return sendJson(fd, 400, "{\"error\":\"missing messages\"}");
            // Check if any message contains multimodal content arrays with image_url/image parts
            for (msgs_val.array.items) |item| {
                if (item.object.get("content")) |cv| {
                    if (cv == .array) {
                        for (cv.array.items) |part| {
                            if (part == .object) {
                                const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                                if (std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                    has_images = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!has_images) {
                var msgs = try self.a.alloc(Tokenizer.ChatMessage, msgs_val.array.items.len);
                defer self.a.free(msgs);
                var tmp_strs: std.ArrayList([]u8) = .empty;
                defer {
                    for (tmp_strs.items) |s| self.a.free(s);
                    tmp_strs.deinit(self.a);
                }
                var tmp_tcs: std.ArrayList([]Tokenizer.ToolCall) = .empty;
                defer {
                    for (tmp_tcs.items) |sl| self.a.free(sl);
                    tmp_tcs.deinit(self.a);
                }
                for (msgs_val.array.items, 0..) |item, i| {
                    const mo = item.object;
                    const role = mo.get("role").?.string;
                    var content: []const u8 = "";
                    if (mo.get("content")) |cv| {
                        if (cv == .string) {
                            content = cv.string;
                        } else if (cv == .array) {
                            var txt_acc: std.ArrayList(u8) = .empty;
                            errdefer txt_acc.deinit(self.a);
                            for (cv.array.items) |part| {
                                if (part == .object) {
                                    if (part.object.get("text")) |tv| {
                                        if (tv == .string) try txt_acc.appendSlice(self.a, tv.string);
                                    }
                                }
                            }
                            const owned = try txt_acc.toOwnedSlice(self.a);
                            try tmp_strs.append(self.a, owned);
                            content = owned;
                        }
                    }
                    var r_content: []const u8 = "";
                    if (mo.get("reasoning_content")) |rc| {
                        if (rc == .string) r_content = rc.string;
                    }
                    var tc_id: []const u8 = "";
                    if (mo.get("tool_call_id")) |tid| {
                        if (tid == .string) tc_id = tid.string;
                    }
                    var parsed_tcs: []const Tokenizer.ToolCall = &.{};
                    if (mo.get("tool_calls")) |tcv| {
                        if (tcv == .array and tcv.array.items.len > 0) {
                            var tc_list = try self.a.alloc(Tokenizer.ToolCall, tcv.array.items.len);
                            var tc_n: usize = 0;
                            for (tcv.array.items) |tc_item| {
                                if (tc_item != .object) continue;
                                const to = tc_item.object;
                                const cid = if (to.get("id")) |iv| (if (iv == .string) iv.string else "") else "";
                                const fobj = if (to.get("function")) |fv| (if (fv == .object) fv.object else null) else null;
                                if (fobj) |fo| {
                                    const fname = if (fo.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                                    var fargs: []const u8 = "{}";
                                    if (fo.get("arguments")) |av| {
                                        if (av == .string) {
                                            fargs = if (av.string.len > 0) av.string else "{}";
                                        } else if (av == .object) {
                                            var ab: std.ArrayList(u8) = .empty;
                                            errdefer ab.deinit(self.a);
                                            try appendJsonValue(self.a, &ab, av);
                                            const owned_a = try ab.toOwnedSlice(self.a);
                                            try tmp_strs.append(self.a, owned_a);
                                            fargs = owned_a;
                                        }
                                    }
                                    tc_list[tc_n] = .{ .id = cid, .name = fname, .arguments_json = fargs };
                                    tc_n += 1;
                                }
                            }
                            try tmp_tcs.append(self.a, tc_list);
                            parsed_tcs = tc_list[0..tc_n];
                        }
                    }
                    msgs[i] = .{
                        .role = role,
                        .content = content,
                        .reasoning_content = r_content,
                        .tool_calls = parsed_tcs,
                        .tool_call_id = tc_id,
                    };
                }
                const tools_suffix: ?[]u8 = if (self.tok.chat_style == .ergo)
                    try formatErgoToolsSuffix(self.a, obj)
                else
                    null;
                defer if (tools_suffix) |tsuf| self.a.free(tsuf);

                const rendered = try self.tok.formatChatStyleMessagesWithTools(self.a, msgs, tools_suffix, true, enable_thinking);
                defer self.a.free(rendered);
                break :blk try self.tok.encode(self.a, rendered);
            }

            // Multimodal chat prompt construction (Qwen3.5-VL & Gemma 3-VL)
            const ve = self.vision orelse return sendError(fd, 400, "invalid_request_error", "model does not include a vision encoder");
            var ids_acc: std.ArrayList(u32) = .empty;
            errdefer ids_acc.deinit(self.a);
            const is_gemma = (ve.c.kind == .gemma3_siglip);
            if (is_gemma) {
                const bos = try self.tok.encode(self.a, "<bos>");
                defer self.a.free(bos);
                try ids_acc.appendSlice(self.a, bos);
            }
            for (msgs_val.array.items) |item| {
                const mo = item.object;
                const role = mo.get("role").?.string;
                const hdr = if (is_gemma)
                    try std.fmt.allocPrint(self.a, "<start_of_turn>{s}\n", .{if (std.mem.eql(u8, role, "assistant")) "model" else role})
                else
                    try std.fmt.allocPrint(self.a, "<|im_start|>{s}\n", .{role});
                defer self.a.free(hdr);
                const h_ids = try self.tok.encode(self.a, hdr);
                defer self.a.free(h_ids);
                try ids_acc.appendSlice(self.a, h_ids);

                if (mo.get("content")) |cv| {
                    if (cv == .string) {
                        const t_ids = try self.tok.encode(self.a, cv.string);
                        defer self.a.free(t_ids);
                        try ids_acc.appendSlice(self.a, t_ids);
                    } else if (cv == .array) {
                        for (cv.array.items) |part| {
                            if (part != .object) continue;
                            const po = part.object;
                            const pt = if (po.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                            if (std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                var url_opt: ?[]const u8 = null;
                                if (po.get("image_url")) |iu| {
                                    if (iu == .object) {
                                        if (iu.object.get("url")) |uv| if (uv == .string) {
                                            url_opt = uv.string;
                                        };
                                    } else if (iu == .string) {
                                        url_opt = iu.string;
                                    }
                                } else if (po.get("image")) |iv| {
                                    if (iv == .string) url_opt = iv.string;
                                }
                                if (url_opt) |url| {
                                    const enc_img = try ve.encodeImage(self.a, url);
                                    defer enc_img.deinit(self.a);
                                    try all_vis_embs.appendSlice(self.a, enc_img.embs);
                                    try ids_acc.append(self.a, ve.c.vision_start_token_id);
                                    for (0..enc_img.num_tokens) |_| try ids_acc.append(self.a, ve.c.image_token_id);
                                    try ids_acc.append(self.a, ve.c.vision_end_token_id);
                                }
                            } else if (po.get("text")) |tv| {
                                if (tv == .string and tv.string.len > 0) {
                                    const t_ids = try self.tok.encode(self.a, tv.string);
                                    defer self.a.free(t_ids);
                                    try ids_acc.appendSlice(self.a, t_ids);
                                }
                            }
                        }
                    }
                }
                const ftr = if (is_gemma) "<end_of_turn>\n" else "<|im_end|>\n";
                const f_ids = try self.tok.encode(self.a, ftr);
                defer self.a.free(f_ids);
                try ids_acc.appendSlice(self.a, f_ids);
            }
            const gen_hdr = if (is_gemma)
                "<start_of_turn>model\n"
            else if (enable_thinking)
                "<|im_start|>assistant\n<think>\n"
            else
                "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            const g_ids = try self.tok.encode(self.a, gen_hdr);
            defer self.a.free(g_ids);
            try ids_acc.appendSlice(self.a, g_ids);
            break :blk try ids_acc.toOwnedSlice(self.a);
        } else blk: {
            const p = obj.get("prompt") orelse return sendError(fd, 400, "invalid_request_error", "missing prompt");
            break :blk try self.tok.encode(self.a, p.string);
        };
        defer self.a.free(prompt_ids);

        if (prompt_ids.len == 0) {
            sendError(fd, 400, "invalid_request_error", "empty prompt");
            return;
        }
        if (prompt_ids.len >= self.model.max_context) {
            const msg = try std.fmt.allocPrint(self.a, "prompt length ({d} tokens) exceeds max_context ({d})", .{ prompt_ids.len, self.model.max_context });
            defer self.a.free(msg);
            sendError(fd, 400, "invalid_request_error", msg);
            return;
        }
        const avail_tokens: usize = @as(usize, self.model.max_context) - prompt_ids.len;
        const max_tokens_clamped: usize = @min(max_tokens, avail_tokens);

        const ErgoCtrlIds = struct {
            enabled: bool = false,
            c1: u32 = 8,
            c2: u32 = 9,
            c3: u32 = 10,
            c4: u32 = 11,
            c100: u32 = 248,
        };
        const ergo_ctrl = ErgoCtrlIds{
            .enabled = is_chat and (self.tok.chat_style == .ergo),
            .c1 = self.tok.specialTokenId("<ctrl1>") orelse 8,
            .c2 = self.tok.specialTokenId("<ctrl2>") orelse 9,
            .c3 = self.tok.specialTokenId("<ctrl3>") orelse 10,
            .c4 = self.tok.specialTokenId("<ctrl4>") orelse 11,
            .c100 = self.tok.specialTokenId("<ctrl100>") orelse 248,
        };

        const SseCtx = struct {
            a: std.mem.Allocator,
            fd: c_int,
            tok: *Tokenizer,
            model_name: []const u8,
            is_chat: bool,
            stops: StopMatcher,
            ergo_ctrl: ErgoCtrlIds,
            ergo_state: enum { content, reasoning, tool_call } = .content,
            tc_buf: std.ArrayList(u8) = .empty,
            tool_call_count: usize = 0,
            pending: std.ArrayList(u8) = .empty,
            hit_stop: bool = false,

            fn deinit(s: *@This()) void {
                s.pending.deinit(s.a);
                s.tc_buf.deinit(s.a);
            }

            fn writeDeltaField(s: *@This(), field_name: []const u8, text: []const u8) void {
                if (text.len == 0) return;
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                if (s.is_chat) {
                    buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                    buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"") catch return;
                    buf.appendSlice(s.a, field_name) catch return;
                    buf.appendSlice(s.a, "\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, text) catch return;
                    buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n") catch return;
                } else {
                    buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                    buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, text) catch return;
                    buf.appendSlice(s.a, "\",\"finish_reason\":null}]}\n\n") catch return;
                }
                if (!writeAll(s.fd, buf.items)) s.hit_stop = true;
            }

            fn writeDelta(s: *@This(), text: []const u8) void {
                s.writeDeltaField("content", text);
            }

            fn writeToolCallDelta(s: *@This(), raw_json: []const u8) void {
                const parsed_tc = parseErgoToolCallJson(s.a, raw_json) orelse return;
                defer s.a.free(parsed_tc.name);
                defer s.a.free(parsed_tc.args);
                const idx = s.tool_call_count;
                s.tool_call_count += 1;

                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                var hdr: [128]u8 = undefined;
                const id_s = std.fmt.bufPrint(&hdr, "call_{d}", .{idx}) catch "call_0";
                buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
                appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                var idx_b: [32]u8 = undefined;
                const idx_s = std.fmt.bufPrint(&idx_b, "{d}", .{idx}) catch "0";
                buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":") catch return;
                buf.appendSlice(s.a, idx_s) catch return;
                buf.appendSlice(s.a, ",\"id\":\"") catch return;
                buf.appendSlice(s.a, id_s) catch return;
                buf.appendSlice(s.a, "\",\"type\":\"function\",\"function\":{\"name\":\"") catch return;
                appendJsonEscaped(s.a, &buf, parsed_tc.name) catch return;
                buf.appendSlice(s.a, "\",\"arguments\":\"") catch return;
                appendJsonEscaped(s.a, &buf, parsed_tc.args) catch return;
                buf.appendSlice(s.a, "\"}}]},\"finish_reason\":null}]}\n\n") catch return;
                if (!writeAll(s.fd, buf.items)) s.hit_stop = true;
            }

            fn emit(raw: ?*anyopaque, tok_id: u32) void {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                if (s.hit_stop) return;
                if (s.ergo_ctrl.enabled) {
                    if (tok_id == s.ergo_ctrl.c100) { s.flushRemainder(); return; }
                    if (tok_id == s.ergo_ctrl.c1) {
                        s.flushRemainder();
                        s.ergo_state = .reasoning;
                        return;
                    }
                    if (tok_id == s.ergo_ctrl.c2) {
                        s.ergo_state = .content;
                        return;
                    }
                    if (tok_id == s.ergo_ctrl.c3) {
                        s.flushRemainder();
                        s.tc_buf.clearRetainingCapacity();
                        s.ergo_state = .tool_call;
                        return;
                    }
                    if (tok_id == s.ergo_ctrl.c4) {
                        if (s.ergo_state == .tool_call) {
                            s.writeToolCallDelta(s.tc_buf.items);
                            s.tc_buf.clearRetainingCapacity();
                            s.ergo_state = .content;
                        }
                        return;
                    }
                    if (s.ergo_state == .tool_call) {
                        s.tc_buf.appendSlice(s.a, s.tok.decodeToken(tok_id)) catch return;
                        return;
                    }
                    if (s.ergo_state == .reasoning) {
                        s.writeDeltaField("reasoning_content", s.tok.decodeToken(tok_id));
                        return;
                    }
                }
                const piece = s.tok.decodeToken(tok_id);
                if (s.stops.count == 0) {
                    s.writeDelta(piece);
                    return;
                }
                s.pending.appendSlice(s.a, piece) catch return;
                if (s.stops.findEarliest(s.pending.items)) |pos| {
                    s.writeDelta(s.pending.items[0..pos]);
                    s.pending.clearRetainingCapacity();
                    s.hit_stop = true;
                    return;
                }
                const hold = s.stops.max_len - 1;
                if (s.pending.items.len > hold) {
                    const flush_n = s.pending.items.len - hold;
                    s.writeDelta(s.pending.items[0..flush_n]);
                    std.mem.copyForwards(u8, s.pending.items[0..hold], s.pending.items[flush_n..]);
                    s.pending.items.len = hold;
                }
            }

            fn emitChecked(raw: ?*anyopaque, tok_id: u32) bool {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                emit(raw, tok_id);
                return !s.hit_stop;
            }

            fn flushRemainder(s: *@This()) void {
                if (!s.hit_stop and s.pending.items.len > 0) {
                    s.writeDelta(s.pending.items);
                    s.pending.clearRetainingCapacity();
                }
            }
        };

        const NonStreamStopCtx = struct {
            a: std.mem.Allocator,
            tok: *Tokenizer,
            stops: StopMatcher,
            text: std.ArrayList(u8) = .empty,
            hit_stop: bool = false,
            fn deinit(s: *@This()) void {
                s.text.deinit(s.a);
            }
            fn onTok(raw: ?*anyopaque, tok_id: u32) bool {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                if (s.hit_stop) return false;
                s.text.appendSlice(s.a, s.tok.decodeToken(tok_id)) catch return true;
                if (s.stops.findEarliest(s.text.items) != null) {
                    s.hit_stop = true;
                    return false;
                }
                return true;
            }
        };

        var sse_ctx = SseCtx{ .a = self.a, .fd = fd, .tok = self.tok, .model_name = self.model_name, .is_chat = is_chat, .stops = stop_matcher, .ergo_ctrl = ergo_ctrl, .ergo_state = if (ergo_ctrl.enabled and enable_thinking) .reasoning else .content };
        defer sse_ctx.deinit();
        if (stream) {
            _ = writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        var out_ids: std.ArrayList(u32) = .empty;
        defer out_ids.deinit(self.a);
        const cb: ?*const fn (?*anyopaque, u32) void = if (stream) SseCtx.emit else null;

        var stats = spec_mod.SpecStats{};
        var cached_tokens: usize = 0;
        var hit_stop_seq = false;

        // Ergo + ErgoDSpark now supports greedy, exact lossless temperature > 0 rejection sampling, PLD copy hybrid, stop_matcher, and exact KV rewind!
        const use_ergo_dspark = (self.model.c.arch == .ergo) and (self.ergo_dspark != null) and !has_images and !has_penalties;
        const use_direct_loop = !use_ergo_dspark and (has_images or (self.model.c.arch == .nemotron_h) or (self.model.c.arch == .ergo) or has_penalties or (stop_matcher.count > 0) or
            (sampling.temperature > 1e-6 and self.cross_dec == null));

        if (use_ergo_dspark) {
            const dsp = self.ergo_dspark.?;
            errdefer {
                self.ergo_kv_tokens.clearRetainingCapacity();
                self.ergo_kv_has_dspark = false;
            }
            var ns_stop = NonStreamStopCtx{ .a = self.a, .tok = self.tok, .stops = stop_matcher };
            defer ns_stop.deinit();

            var live_lcp: usize = 0;
            if (self.ergo_kv_has_dspark and self.ergo_kv_tokens.items.len == self.model.pos and prompt_ids.len > 1) {
                const max_lcp = @min(self.ergo_kv_tokens.items.len, prompt_ids.len - 1);
                while (live_lcp < max_lcp and self.ergo_kv_tokens.items[live_lcp] == prompt_ids[live_lcp]) : (live_lcp += 1) {}
            }
            const live_ok = (live_lcp > 0 and self.model.canRewindErgo(@intCast(live_lcp)) and dsp.canRewind(live_lcp, prompt_ids.len - live_lcp));
            const best_snap = self.findBestErgoSnapshot(prompt_ids, true);

            var lcp: usize = 0;
            if (best_snap.idx != null and best_snap.lcp > (if (live_ok) live_lcp else 0)) {
                // Save current live conversation before switching sessions!
                self.saveLiveErgoSnapshot(false);
                // Re-lookup in case save shifted indices
                const cur_snap = self.findBestErgoSnapshot(prompt_ids, true);
                if (cur_snap.idx) |si| {
                    var sn = &self.ergo_snaps.items[si];
                    if (self.model.restoreErgoKvSnapshot(&sn.model_snap, @intCast(cur_snap.lcp)) and
                        try dsp.restoreKvSnapshot(&sn.dspark_snap.?, cur_snap.lcp, prompt_ids))
                    {
                        self.ergo_snap_clock += 1;
                        sn.last_used = self.ergo_snap_clock;
                        self.ergo_kv_tokens.clearRetainingCapacity();
                        try self.ergo_kv_tokens.appendSlice(self.a, prompt_ids[0..cur_snap.lcp]);
                        lcp = cur_snap.lcp;
                        cached_tokens = lcp;
                    }
                }
            } else if (live_ok) {
                try self.model.rewindErgo(@intCast(live_lcp));
                try dsp.rewind(live_lcp, prompt_ids.len - live_lcp);
                self.ergo_kv_tokens.items.len = live_lcp;
                lcp = live_lcp;
                cached_tokens = lcp;
            } else {
                // Cold miss: save outgoing session before resetting KV!
                self.saveLiveErgoSnapshot(false);
                lcp = 0;
                self.ergo_kv_tokens.clearRetainingCapacity();
                cached_tokens = 0;
            }

            var rng_dsp = samp_mod.Rng.init(sampling.seed);
            const ftok_greedy = try dsp.prefillFrom(prompt_ids, lcp, self.model.max_rows);
            try self.ergo_kv_tokens.appendSlice(self.a, prompt_ids[lcp..]);
            self.ergo_kv_has_dspark = true;

            const ftok = if (sampling.temperature > 1e-6)
                try self.model.sampleRow(0, sampling, &rng_dsp)
            else
                ftok_greedy;

            // Pin a Turn-0 anchor snapshot on large cold prefills so branching/subagents get 100% cache hit!
            if (lcp == 0 and prompt_ids.len >= 512) {
                self.saveLiveErgoSnapshot(true);
            }

            const dsp_cb: ?*const fn (?*anyopaque, u32) bool = if (stream)
                SseCtx.emitChecked
            else if (stop_matcher.count > 0)
                NonStreamStopCtx.onTok
            else
                null;
            const dsp_cb_ctx: ?*anyopaque = if (stream)
                @ptrCast(&sse_ctx)
            else if (stop_matcher.count > 0)
                @ptrCast(&ns_stop)
            else
                null;

            const gs = try dsp.generateStream(
                ftok,
                max_tokens_clamped,
                9,
                -1.0,
                true,
                sampling,
                if (sampling.temperature > 1e-6) &rng_dsp else null,
                &out_ids,
                &self.ergo_kv_tokens,
                self.a,
                dsp_cb,
                dsp_cb_ctx,
            );
            if (sse_ctx.hit_stop or ns_stop.hit_stop) hit_stop_seq = true;
            stats.tokens_generated = gs.tokens_generated;
            stats.rounds = gs.rounds;
            stats.drafts_proposed = gs.draft_tokens_proposed;
            stats.drafts_accepted = gs.draft_tokens_accepted;
            stats.decode_ms = gs.total_ms;
            self.saveLiveErgoSnapshot(false);
        } else if (!use_direct_loop and sampling.temperature <= 1e-6) {
            if (self.dflash_dec) |dd| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                stats = try dd.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            } else if (self.cross_dec) |cd| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                stats = try cd.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            } else if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, 128, false);
                cached_tokens = pr.cached_tokens;
                stats = try self.copy_dec.generateFromPrefilled(self.model, prompt_ids, pr.next_tok, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
                try pc.commitGenerated(out_ids.items, 0);
            } else {
                self.model.reset();
                stats = try self.copy_dec.generate(self.model, prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            }
        } else if (!use_direct_loop and self.cross_dec != null) {
            if (self.prefix_cache) |*pc| pc.invalidate();
            stats = try self.cross_dec.?.generateSampled(prompt_ids, max_tokens_clamped, true, sampling, &out_ids, self.a, cb, &sse_ctx);
        } else {
            // Direct prefill + token loop supporting penalties, stop sequences, sampling, Nemotron-H, and prefix cache!
            var rng = samp_mod.Rng.init(sampling.seed);
            const need_logits = (sampling.temperature > 1e-6) or has_penalties;
            var counts = std.AutoHashMap(u32, u32).init(self.a);
            defer counts.deinit();
            if (has_penalties) {
                for (prompt_ids) |pid| {
                    const gop = try counts.getOrPut(pid);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
            }

            var next_tok: u32 = 0;
            if (has_images) {
                if (self.prefix_cache) |*pc| pc.invalidate();
                self.model.reset();
                next_tok = try self.model.prefillWithEmbeddings(prompt_ids, all_vis_embs.items, self.vision.?.c.image_token_id, 128);
            } else if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, 128, need_logits);
                cached_tokens = pr.cached_tokens;
                next_tok = pr.next_tok;
            } else if (self.model.c.arch == .ergo) {
                var live_lcp: usize = 0;
                if (self.ergo_kv_tokens.items.len == self.model.pos and prompt_ids.len > 1) {
                    const max_lcp = @min(self.ergo_kv_tokens.items.len, prompt_ids.len - 1);
                    while (live_lcp < max_lcp and self.ergo_kv_tokens.items[live_lcp] == prompt_ids[live_lcp]) : (live_lcp += 1) {}
                }
                const live_ok = (live_lcp > 0 and self.model.canRewindErgo(@intCast(live_lcp)));
                const best_snap = self.findBestErgoSnapshot(prompt_ids, false);

                var lcp: usize = 0;
                if (best_snap.idx != null and best_snap.lcp > (if (live_ok) live_lcp else 0)) {
                    self.saveLiveErgoSnapshot(false);
                    const cur_snap = self.findBestErgoSnapshot(prompt_ids, false);
                    if (cur_snap.idx) |si| {
                        var sn = &self.ergo_snaps.items[si];
                        if (self.model.restoreErgoKvSnapshot(&sn.model_snap, @intCast(cur_snap.lcp))) {
                            self.ergo_snap_clock += 1;
                            sn.last_used = self.ergo_snap_clock;
                            self.ergo_kv_tokens.clearRetainingCapacity();
                            try self.ergo_kv_tokens.appendSlice(self.a, prompt_ids[0..cur_snap.lcp]);
                            lcp = cur_snap.lcp;
                            cached_tokens = lcp;
                        }
                    }
                } else if (live_ok) {
                    try self.model.rewindErgo(@intCast(live_lcp));
                    self.ergo_kv_tokens.items.len = live_lcp;
                    lcp = live_lcp;
                    cached_tokens = lcp;
                } else {
                    self.saveLiveErgoSnapshot(false);
                    lcp = 0;
                    self.ergo_kv_tokens.clearRetainingCapacity();
                    self.model.reset();
                    cached_tokens = 0;
                }
                self.ergo_kv_has_dspark = false;
                const tail = prompt_ids[lcp..];
                const cap = self.model.max_rows;
                var off: usize = 0;
                while (off < tail.len) {
                    const n: u32 = @intCast(@min(tail.len - off, cap));
                    const is_last = (off + n == tail.len);
                    next_tok = try self.model.forwardCommitChain(tail[off..][0..n], is_last, is_last);
                    off += n;
                }
                try self.ergo_kv_tokens.appendSlice(self.a, tail);
            } else {
                self.model.reset();
                next_tok = try self.model.prefill(prompt_ids, if (self.model.c.arch == .nemotron_h) 64 else 128);
            }
            if (need_logits) {
                next_tok = try self.model.sampleRowWithPenalties(0, sampling, &rng, if (has_penalties) &counts else null);
            }

            var running_text: std.ArrayList(u8) = .empty;
            defer running_text.deinit(self.a);
            const td0 = nowMs();
            while (stats.tokens_generated < max_tokens_clamped) {
                if (self.model.c.isEos(next_tok)) break;
                if (has_penalties) {
                    const gop = try counts.getOrPut(next_tok);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
                try out_ids.append(self.a, next_tok);
                if (cb) |f| f(&sse_ctx, next_tok);
                stats.tokens_generated += 1;
                stats.rounds += 1;
                if (sse_ctx.hit_stop) {
                    hit_stop_seq = true;
                    break;
                }
                if (!stream and stop_matcher.count > 0) {
                    try running_text.appendSlice(self.a, self.tok.decodeToken(next_tok));
                    if (stop_matcher.findEarliest(running_text.items) != null) {
                        hit_stop_seq = true;
                        break;
                    }
                }
                if (stats.tokens_generated >= max_tokens_clamped) break;
                const committed_tok = next_tok;
                if (need_logits) {
                    _ = try self.model.stepWithLogits(committed_tok);
                    if (self.model.c.arch == .ergo) try self.ergo_kv_tokens.append(self.a, committed_tok);
                    next_tok = try self.model.sampleRowWithPenalties(0, sampling, &rng, if (has_penalties) &counts else null);
                } else {
                    next_tok = try self.model.step(committed_tok);
                    if (self.model.c.arch == .ergo) try self.ergo_kv_tokens.append(self.a, committed_tok);
                }
            }
            stats.decode_ms = nowMs() - td0;
            if (!has_images) {
                if (self.prefix_cache) |*pc| try pc.commitGenerated(out_ids.items, 0);
            }
        }

        if (stream) {
            sse_ctx.flushRemainder();
            const s_finish_reason: []const u8 = if (sse_ctx.tool_call_count > 0)
                "tool_calls"
            else if (hit_stop_seq or stats.tokens_generated < max_tokens_clamped)
                "stop"
            else
                "length";
            const obj_kind = if (is_chat) "chat.completion.chunk" else "text_completion";
            if (include_usage) {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind,
                    s_finish_reason,
                    prompt_ids.len,
                    stats.tokens_generated,
                    prompt_ids.len + stats.tokens_generated,
                    cached_tokens,
                    stats.tokPerSec(),
                });
                defer self.a.free(done_chunk);
                _ = writeAll(fd, done_chunk);
            } else {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, s_finish_reason,
                });
                defer self.a.free(done_chunk);
                _ = writeAll(fd, done_chunk);
            }
            return;
        }

        // Assemble full response text (and parse Ergo <ctrl1>/<ctrl2>/<ctrl3>/<ctrl4> reasoning & tool_calls)
        var text_buf: std.ArrayList(u8) = .empty;
        defer text_buf.deinit(self.a);
        var reason_buf: std.ArrayList(u8) = .empty;
        defer reason_buf.deinit(self.a);
        var tc_cur: std.ArrayList(u8) = .empty;
        defer tc_cur.deinit(self.a);
        var parsed_tcs_out: std.ArrayList(ParsedToolCall) = .empty;
        defer {
            for (parsed_tcs_out.items) |ptc| {
                self.a.free(ptc.name);
                self.a.free(ptc.args);
            }
            parsed_tcs_out.deinit(self.a);
        }

        if (ergo_ctrl.enabled) {
            var st_m: enum { content, reasoning, tool_call } = if (enable_thinking) .reasoning else .content;
            for (out_ids.items) |tid| {
                if (tid == ergo_ctrl.c100) continue;
                if (tid == ergo_ctrl.c1) { st_m = .reasoning; continue; }
                if (tid == ergo_ctrl.c2) { st_m = .content; continue; }
                if (tid == ergo_ctrl.c3) { tc_cur.clearRetainingCapacity(); st_m = .tool_call; continue; }
                if (tid == ergo_ctrl.c4) {
                    if (st_m == .tool_call) {
                        if (parseErgoToolCallJson(self.a, tc_cur.items)) |ptc| {
                            try parsed_tcs_out.append(self.a, ptc);
                        }
                        tc_cur.clearRetainingCapacity();
                        st_m = .content;
                    }
                    continue;
                }
                const piece = self.tok.decodeToken(tid);
                switch (st_m) {
                    .reasoning => try reason_buf.appendSlice(self.a, piece),
                    .content => try text_buf.appendSlice(self.a, piece),
                    .tool_call => try tc_cur.appendSlice(self.a, piece),
                }
            }
        } else {
            for (out_ids.items) |tid| try text_buf.appendSlice(self.a, self.tok.decodeToken(tid));
        }

        var final_text = text_buf.items;
        if (stop_matcher.count > 0) {
            if (stop_matcher.findEarliest(final_text)) |pos| final_text = final_text[0..pos];
        }
        const finish_reason: []const u8 = if (parsed_tcs_out.items.len > 0)
            "tool_calls"
        else if (hit_stop_seq or stats.tokens_generated < max_tokens_clamped)
            "stop"
        else
            "length";

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        if (is_chat) {
            try json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"chat.completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (final_text.len == 0 and parsed_tcs_out.items.len > 0) {
                try json_buf.appendSlice(self.a, "null");
            } else {
                try json_buf.append(self.a, '"');
                try appendJsonEscaped(self.a, &json_buf, final_text);
                try json_buf.append(self.a, '"');
            }
            if (reason_buf.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"reasoning_content\":\"");
                try appendJsonEscaped(self.a, &json_buf, reason_buf.items);
                try json_buf.append(self.a, '"');
            }
            if (parsed_tcs_out.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"tool_calls\":[");
                for (parsed_tcs_out.items, 0..) |ptc, ti| {
                    if (ti > 0) try json_buf.append(self.a, ',');
                    var idb: [32]u8 = undefined;
                    const ids = std.fmt.bufPrint(&idb, "call_{d}", .{ti}) catch "call_0";
                    try json_buf.appendSlice(self.a, "{\"id\":\"");
                    try json_buf.appendSlice(self.a, ids);
                    try json_buf.appendSlice(self.a, "\",\"type\":\"function\",\"function\":{\"name\":\"");
                    try appendJsonEscaped(self.a, &json_buf, ptc.name);
                    try json_buf.appendSlice(self.a, "\",\"arguments\":\"");
                    try appendJsonEscaped(self.a, &json_buf, ptc.args);
                    try json_buf.appendSlice(self.a, "\"}}");
                }
                try json_buf.append(self.a, ']');
            }
            try json_buf.appendSlice(self.a, "},\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        } else {
            try json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, final_text);
            try json_buf.appendSlice(self.a, "\",\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        }
        const usage = try std.fmt.allocPrint(self.a, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1},\"tok_per_round\":{d:.2}}}}}", .{
            prompt_ids.len, stats.tokens_generated, prompt_ids.len + stats.tokens_generated, cached_tokens, stats.tokPerSec(), stats.avgTokensPerRound(),
        });
        defer self.a.free(usage);
        try json_buf.appendSlice(self.a, usage);
        sendJson(fd, 200, json_buf.items);
    }

    fn handleStreamParallel(self: *ServerEngine, fd: c_int, body: []const u8) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, self.a, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;

        const stream_sse = getJsonBool(obj, "stream", false);
        const enable_thinking = getJsonBool(obj, "enable_thinking", false);
        const default_max = getJsonUsize(obj, "max_tokens", 32768);
        const default_temp = getJsonF32(obj, "temperature", 0.0);

        const streams_val = obj.get("streams") orelse return sendError(fd, 400, "invalid_request_error", "missing streams array");
        const n = streams_val.array.items.len;
        if (n == 0 or n > self.max_streams) {
            return sendError(fd, 400, "invalid_request_error", "streams count must be between 1 and max_streams");
        }

        const shared_text = if (obj.get("shared_messages")) |sm| blk: {
            var msgs = try self.a.alloc(Tokenizer.ChatMessage, sm.array.items.len);
            defer self.a.free(msgs);
            for (sm.array.items, 0..) |item, i| {
                const mo = item.object;
                msgs[i] = .{
                    .role = mo.get("role").?.string,
                    .content = if (mo.get("content")) |cv| (if (cv == .string) cv.string else "") else "",
                };
            }
            break :blk try self.tok.formatChatStyleMessages(self.a, msgs, false, enable_thinking);
        } else if (obj.get("shared_prompt")) |sp|
            try self.a.dupe(u8, sp.string)
        else
            try self.a.dupe(u8, "");
        defer self.a.free(shared_text);

        const shared_ids = try self.tok.encode(self.a, shared_text);
        defer self.a.free(shared_ids);

        var specs = try self.a.alloc(batch_mod.StreamSpec, n);
        defer self.a.free(specs);
        var stream_labels = try self.a.alloc([]const u8, n);
        defer self.a.free(stream_labels);
        var delta_allocs = try self.a.alloc([]u32, n);
        defer {
            for (delta_allocs) |d| self.a.free(d);
            self.a.free(delta_allocs);
        }

        for (streams_val.array.items, 0..) |item, i| {
            const so = item.object;
            stream_labels[i] = if (so.get("id")) |idv| idv.string else "stream";
            const d_text = if (so.get("delta_messages")) |dm| blk: {
                var msgs = try self.a.alloc(Tokenizer.ChatMessage, dm.array.items.len);
                defer self.a.free(msgs);
                for (dm.array.items, 0..) |mi, k| {
                    const mo = mi.object;
                    msgs[k] = .{
                        .role = mo.get("role").?.string,
                        .content = if (mo.get("content")) |cv| (if (cv == .string) cv.string else "") else "",
                    };
                }
                break :blk try self.tok.formatChatStyleMessages(self.a, msgs, true, enable_thinking);
            } else if (so.get("delta_prompt")) |dp|
                try self.a.dupe(u8, dp.string)
            else
                try self.a.dupe(u8, "");
            defer self.a.free(d_text);

            delta_allocs[i] = try self.tok.encode(self.a, d_text);
            specs[i] = .{
                .delta_tokens = delta_allocs[i],
                .max_tokens = getJsonUsize(so, "max_tokens", default_max),
                .sampling = .{
                    .temperature = getJsonF32(so, "temperature", default_temp),
                    .top_p = getJsonF32(so, "top_p", 1.0),
                    .top_k = @intCast(getJsonUsize(so, "top_k", 0)),
                    .min_p = getJsonF32(so, "min_p", 0.0),
                    .seed = @intCast(getJsonUsize(so, "seed", 42 + i)),
                },
            };
        }

        if (self.prefix_cache) |*pc| pc.invalidate();
        const fe = try self.ensureForkEngine();

        const WaveSseCtx = struct {
            a: std.mem.Allocator,
            fd: c_int,
            tok: *Tokenizer,
            labels: []const []const u8,
            fn emit(raw: ?*anyopaque, sidx: usize, tok_id: u32) void {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                const piece = s.tok.decodeToken(tok_id);
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                const hdr = std.fmt.allocPrint(s.a, "data: {{\"stream_index\":{d},\"id\":\"", .{sidx}) catch return;
                defer s.a.free(hdr);
                buf.appendSlice(s.a, hdr) catch return;
                appendJsonEscaped(s.a, &buf, s.labels[sidx]) catch return;
                buf.appendSlice(s.a, "\",\"delta\":\"") catch return;
                appendJsonEscaped(s.a, &buf, piece) catch return;
                buf.appendSlice(s.a, "\"}\n\n") catch return;
                _ = writeAll(s.fd, buf.items);
            }
        };

        var ws_ctx = WaveSseCtx{ .a = self.a, .fd = fd, .tok = self.tok, .labels = stream_labels };
        if (stream_sse) {
            _ = writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        const out_lists = try self.a.alloc(std.ArrayList(u32), n);
        for (out_lists) |*l| l.* = .empty;
        defer {
            for (out_lists) |*l| l.deinit(self.a);
            self.a.free(out_lists);
        }

        const cb: ?batch_mod.StreamTokenCallback = if (stream_sse) WaveSseCtx.emit else null;
        const stats = try fe.runWave(shared_ids, specs, out_lists, self.a, cb, &ws_ctx);

        if (stream_sse) {
            const summary = try std.fmt.allocPrint(self.a, "data: {{\"done\":true,\"num_streams\":{d},\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"decode_tok_per_sec\":{d:.1},\"e2e_tok_per_sec\":{d:.1}}}\n\ndata: [DONE]\n\n", .{
                stats.num_streams, stats.prefix_tokens, stats.cached_tokens, stats.total_generated, stats.decodeTokPerSec(), stats.e2eTokPerSec(),
            });
            defer self.a.free(summary);
            _ = writeAll(fd, summary);
            return;
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        try json_buf.appendSlice(self.a, "{\"object\":\"stream_parallel.wave\",\"streams\":[");
        for (0..n) |i| {
            if (i > 0) try json_buf.append(self.a, ',');
            var tb: std.ArrayList(u8) = .empty;
            defer tb.deinit(self.a);
            for (out_lists[i].items) |tid| try tb.appendSlice(self.a, self.tok.decodeToken(tid));

            const pre = try std.fmt.allocPrint(self.a, "{{\"index\":{d},\"id\":\"", .{i});
            defer self.a.free(pre);
            try json_buf.appendSlice(self.a, pre);
            try appendJsonEscaped(self.a, &json_buf, stream_labels[i]);
            try json_buf.appendSlice(self.a, "\",\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, tb.items);
            const post = try std.fmt.allocPrint(self.a, "\",\"completion_tokens\":{d}}}", .{stats.per_stream_tokens[i]});
            defer self.a.free(post);
            try json_buf.appendSlice(self.a, post);
        }
        const foot = try std.fmt.allocPrint(self.a, "],\"usage\":{{\"num_streams\":{d},\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"prefill_ms\":{d:.2},\"fork_ms\":{d:.2},\"delta_prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"decode_tok_per_sec\":{d:.1},\"e2e_tok_per_sec\":{d:.1}}}}}", .{
            stats.num_streams,
            stats.prefix_tokens,
            stats.cached_tokens,
            stats.total_generated,
            stats.prefill_ms,
            stats.fork_ms,
            stats.delta_prefill_ms,
            stats.decode_ms,
            stats.decodeTokPerSec(),
            stats.e2eTokPerSec(),
        });
        defer self.a.free(foot);
        try json_buf.appendSlice(self.a, foot);
        sendJson(fd, 200, json_buf.items);
    }
};

fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn parseIpv4(host: []const u8) ?u32 {
    if (std.mem.eql(u8, host, "localhost")) return 0x7F000001;
    var parts = std.mem.splitScalar(u8, host, '.');
    var out: u32 = 0;
    var count: usize = 0;
    while (parts.next()) |p| {
        if (count >= 4) return null;
        const v = std.fmt.parseInt(u8, p, 10) catch return null;
        out = (out << 8) | @as(u32, v);
        count += 1;
    }
    return if (count == 4) out else null;
}

fn writeAll(fd: c_int, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const n = write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn sendError(fd: c_int, status: u16, err_type: []const u8, msg: []const u8) void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"{s}\"}}}}", .{ msg, err_type }) catch
        "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}";
    sendJson(fd, status, body);
}

fn sendJson(fd: c_int, status: u16, body: []const u8) void {
    var hdr_buf: [256]u8 = undefined;
    const status_txt = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", .{
        status, status_txt, body.len,
    }) catch return;
    _ = writeAll(fd, hdr);
    _ = writeAll(fd, body);
}

fn appendJsonEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                var esc: [6]u8 = undefined;
                const e = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{ch}) catch unreachable;
                try out.appendSlice(a, e);
            },
            else => try out.append(a, ch),
        }
    }
}

fn getJsonUsize(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else fallback,
        else => fallback,
    };
}

fn getJsonF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

fn getJsonBool(obj: std.json.ObjectMap, key: []const u8, fallback: bool) bool {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .bool => |b| b,
        else => fallback,
    };
}

const ParsedToolCall = struct {
    name: []u8,
    args: []u8,
};

fn appendJsonValue(a: std.mem.Allocator, out: *std.ArrayList(u8), val: std.json.Value) !void {
    switch (val) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |i| {
            var nb: [32]u8 = undefined;
            const ns = std.fmt.bufPrint(&nb, "{d}", .{i}) catch unreachable;
            try out.appendSlice(a, ns);
        },
        .float => |f| {
            var nb: [64]u8 = undefined;
            const ns = std.fmt.bufPrint(&nb, "{d}", .{f}) catch unreachable;
            try out.appendSlice(a, ns);
        },
        .number_string => |ns| try out.appendSlice(a, ns),
        .string => |s| {
            try out.append(a, '"');
            try appendJsonEscaped(a, out, s);
            try out.append(a, '"');
        },
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(a, ',');
                try appendJsonValue(a, out, item);
            }
            try out.append(a, ']');
        },
        .object => |omap| {
            try out.append(a, '{');
            var it = omap.iterator();
            var first = true;
            while (it.next()) |entry| {
                if (!first) try out.append(a, ',');
                first = false;
                try out.append(a, '"');
                try appendJsonEscaped(a, out, entry.key_ptr.*);
                try out.appendSlice(a, "\":");
                try appendJsonValue(a, out, entry.value_ptr.*);
            }
            try out.append(a, '}');
        },
    }
}

/// Exact match to Amazon-FMR/Ergo chat_template.jinja `tool_definitions(tools)` macro.
fn formatErgoToolsSuffix(a: std.mem.Allocator, req_obj: std.json.ObjectMap) !?[]u8 {
    const tv = req_obj.get("tools") orelse return null;
    if (tv != .array or tv.array.items.len == 0) return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\nThe tool definition is:\n\n```json\n[");

    var written: usize = 0;
    for (tv.array.items) |tool| {
        if (tool != .object) continue;
        const func_val = tool.object.get("function") orelse continue;
        if (func_val != .object) continue;
        const fobj = func_val.object;
        const name_val = fobj.get("name") orelse continue;
        if (name_val != .string) continue;
        const desc = if (fobj.get("description")) |dv| (if (dv == .string) dv.string else "") else "";

        if (written > 0) try out.append(a, ',');
        written += 1;
        try out.appendSlice(a, "{\"type\":\"function\",\"function\":{\"name\":\"");
        try appendJsonEscaped(a, &out, name_val.string);
        try out.appendSlice(a, "\",\"description\":\"");
        try appendJsonEscaped(a, &out, desc);
        try out.appendSlice(a, "\",\"parameters\":{");

        var first_k = true;
        if (fobj.get("parameters")) |pv| {
            if (pv == .object) {
                const pmap = pv.object;
                const has_type = pmap.get("type") != null;
                const has_props = pmap.get("properties") != null;
                if (!has_type) {
                    try out.appendSlice(a, "\"type\":\"object\"");
                    first_k = false;
                    if (!has_props) try out.appendSlice(a, ",\"properties\":{}");
                }
                var it = pmap.iterator();
                while (it.next()) |e| {
                    if (!first_k) try out.append(a, ',');
                    first_k = false;
                    try out.append(a, '"');
                    try appendJsonEscaped(a, &out, e.key_ptr.*);
                    try out.appendSlice(a, "\":");
                    try appendJsonValue(a, &out, e.value_ptr.*);
                    if (std.mem.eql(u8, e.key_ptr.*, "type") and !has_props) {
                        try out.appendSlice(a, ",\"properties\":{}");
                    }
                }
            } else {
                try out.appendSlice(a, "\"type\":\"object\",\"properties\":{}");
            }
        } else {
            try out.appendSlice(a, "\"type\":\"object\",\"properties\":{}");
        }
        try out.appendSlice(a, "}}}");
    }
    if (written == 0) {
        out.deinit(a);
        return null;
    }
    try out.appendSlice(a, "]\n```");
    return try out.toOwnedSlice(a);
}

fn parseErgoToolCallJson(a: std.mem.Allocator, raw: []const u8) ?ParsedToolCall {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    const p = std.json.parseFromSlice(std.json.Value, a, trimmed, .{}) catch return null;
    defer p.deinit();
    if (p.value != .object) return null;
    const name_v = p.value.object.get("name") orelse return null;
    if (name_v != .string) return null;
    const name_copy = a.dupe(u8, name_v.string) catch return null;
    errdefer a.free(name_copy);

    var args_buf: std.ArrayList(u8) = .empty;
    errdefer args_buf.deinit(a);
    if (p.value.object.get("arguments")) |av| {
        if (av == .string) {
            args_buf.appendSlice(a, if (av.string.len > 0) av.string else "{}") catch return null;
        } else {
            appendJsonValue(a, &args_buf, av) catch return null;
        }
    } else {
        args_buf.appendSlice(a, "{}") catch return null;
    }
    const args_copy = args_buf.toOwnedSlice(a) catch return null;
    return .{ .name = name_copy, .args = args_copy };
}
