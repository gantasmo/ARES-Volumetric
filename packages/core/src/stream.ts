/**
 * Progressive HTTP byte-range streaming & bounded LRU chunk cache for .ares containers
 * (spec §9.1–§9.4, §10.6, N3, N4).
 *
 * - Fetches the container skeleton (header + superblock + GOP index + track directory + optional
 *   static atlas) in 1–2 small Range requests, then fetches Chunk 0 to achieve fast TTFF before
 *   the rest of the asset downloads.
 * - Falls back seamlessly to whole-buffer mode when given a `Uint8Array`, when the file fits inside
 *   the initial range window, or when the HTTP origin responds with `200 OK` instead of `206`.
 * - Maintains an LRU chunk cache bounded by `maxCacheBytes` (default 64 MB) and estimates rolling
 *   network throughput (`bandwidthBps`) to feed ABR tier selection (§9.3).
 */
import { Demuxer, type AresFile } from "./demuxer.js";
import type { ChunkHeader, GopEntry } from "./container.js";
import { HEADER_SIZE } from "./format.js";

export interface StreamOptions {
  /** Enable HTTP Range streaming: "auto" (default for URLs), true (force range probes), false (single full fetch). */
  streaming?: boolean | "auto";
  /** Initial prefix range size in bytes (default 64 KiB). */
  initialRangeBytes?: number;
  /** Maximum resident chunk bytes in the LRU cache (default 64 MiB; spec N3). */
  maxCacheBytes?: number;
  /** Custom fetch implementation (useful for tests or authenticated transports). */
  fetchFn?: typeof fetch;
}

export interface CachedChunk {
  gopIdx: number;
  header: ChunkHeader;
  /** Raw bytes of this chunk (starts at offset 0 for range-fetched chunks, or file slice in whole-buffer mode). */
  bytes: Uint8Array;
  byteLength: number;
  lastUsed: number;
}

function parseTotalFromContentRange(header: string | null): number | null {
  if (!header) return null;
  const m = /bytes\s+\d+-\d+\/(\d+)/i.exec(header);
  return m ? Number(m[1]) : null;
}

export class AresStreamSource {
  readonly file: AresFile;
  readonly totalBytes: number;
  readonly isStreaming: boolean;
  private readonly url: string | null;
  private readonly fullBuf: Uint8Array | null;
  private readonly fetchFn: typeof fetch;
  private readonly maxCacheBytes: number;
  private readonly cache = new Map<number, CachedChunk>();
  private readonly inFlight = new Map<number, Promise<CachedChunk>>();
  private readonly controllers = new Map<number, AbortController>();
  private cachedBytes = 0;
  private tickSeq = 0;
  private pinnedGop = -1;
  private disposed = false;
  private _requestCount = 0;
  private _bandwidthBps = 0;

  private constructor(
    file: AresFile,
    totalBytes: number,
    isStreaming: boolean,
    url: string | null,
    fullBuf: Uint8Array | null,
    fetchFn: typeof fetch,
    maxCacheBytes: number,
    initialRequests: number,
    initialBps: number,
  ) {
    this.file = file;
    this.totalBytes = totalBytes;
    this.isStreaming = isStreaming;
    this.url = url;
    this.fullBuf = fullBuf;
    this.fetchFn = fetchFn;
    this.maxCacheBytes = Math.max(1024 * 1024, maxCacheBytes);
    this._requestCount = initialRequests;
    this._bandwidthBps = initialBps;
  }

  get requestCount(): number { return this._requestCount; }
  get bandwidthBps(): number { return this._bandwidthBps; }
  get residentBytes(): number { return this.fullBuf ? this.fullBuf.byteLength : this.cachedBytes; }
  get loadedChunkCount(): number { return this.fullBuf ? this.file.gopIndex.length : this.cache.size; }
  get totalChunkCount(): number { return this.file.gopIndex.length; }

  /** Pin the currently playing GOP so LRU eviction never drops it while active. */
  pinGop(gopIdx: number): void { this.pinnedGop = gopIdx; }

  /** Open either an in-memory buffer or an HTTP URL (using Range requests when supported). */
  static async open(src: string | Uint8Array, opts: StreamOptions = {}): Promise<AresStreamSource> {
    const rawFetch = opts.fetchFn;
    const fetchFn: typeof fetch = rawFetch
      ? (input, init) => rawFetch.call(globalThis, input, init)
      : (input, init) => globalThis.fetch(input, init);
    const maxCacheBytes = opts.maxCacheBytes ?? 64 * 1024 * 1024;
    if (src instanceof Uint8Array) {
      const file = Demuxer.parse(src);
      return new AresStreamSource(file, src.byteLength, false, null, src, fetchFn, maxCacheBytes, 0, 0);
    }
    const mode = opts.streaming ?? "auto";
    if (mode === false) {
      const t0 = performance.now();
      const res = await fetchFn(src);
      if (!res.ok) throw new Error(`fetch ${src}: HTTP ${res.status}`);
      const buf = new Uint8Array(await res.arrayBuffer());
      const dt = Math.max(1e-3, (performance.now() - t0) / 1000);
      const file = Demuxer.parse(buf);
      return new AresStreamSource(file, buf.byteLength, false, src, buf, fetchFn, maxCacheBytes, 1, (buf.byteLength * 8) / dt);
    }

    const initialSize = Math.max(HEADER_SIZE, opts.initialRangeBytes ?? 65536);
    const t0 = performance.now();
    const res = await fetchFn(src, { headers: { Range: `bytes=0-${initialSize - 1}` } });
    if (!res.ok && res.status !== 206) throw new Error(`fetch ${src}: HTTP ${res.status}`);
    const prefix = new Uint8Array(await res.arrayBuffer());
    const dt0 = Math.max(1e-3, (performance.now() - t0) / 1000);
    let bps = (prefix.byteLength * 8) / dt0;
    let requests = 1;

    // Server ignored Range and sent 200 OK (whole file), or the whole file fit inside the initial prefix.
    const totalFromHeader = res.status === 206 ? parseTotalFromContentRange(res.headers.get("content-range")) : prefix.byteLength;
    const totalBytes = totalFromHeader ?? prefix.byteLength;
    if (res.status !== 206 || prefix.byteLength >= totalBytes) {
      const file = Demuxer.parse(prefix);
      return new AresStreamSource(file, prefix.byteLength, false, src, prefix, fetchFn, maxCacheBytes, requests, bps);
    }

    // Streaming 206 path: inspect the 64-byte header to find exact end of skeleton + static texture blob.
    const header = Demuxer.parseHeader(prefix);
    const skeletonEnd = Number(header.firstChunkOffset);
    if (!Number.isFinite(skeletonEnd) || skeletonEnd <= HEADER_SIZE || skeletonEnd > totalBytes) {
      throw new Error(`invalid firstChunkOffset ${header.firstChunkOffset} for total size ${totalBytes}`);
    }

    let skeletonBuf = prefix;
    if (prefix.byteLength < skeletonEnd) {
      const t1 = performance.now();
      const res2 = await fetchFn(src, { headers: { Range: `bytes=${prefix.byteLength}-${skeletonEnd - 1}` } });
      if (res2.status !== 206 && !res2.ok) throw new Error(`range fetch skeleton ${src}: HTTP ${res2.status}`);
      const rest = new Uint8Array(await res2.arrayBuffer());
      const dt1 = Math.max(1e-3, (performance.now() - t1) / 1000);
      bps = bps * 0.5 + ((rest.byteLength * 8) / dt1) * 0.5;
      requests++;
      skeletonBuf = new Uint8Array(skeletonEnd);
      skeletonBuf.set(prefix, 0);
      skeletonBuf.set(rest.subarray(0, skeletonEnd - prefix.byteLength), prefix.byteLength);
    }

    const file = Demuxer.parseSkeleton(skeletonBuf);
    const source = new AresStreamSource(file, totalBytes, true, src, null, fetchFn, maxCacheBytes, requests, bps);

    // If the initial prefix already overlapped Chunk 0 (or more), seed the cache with zero extra requests!
    if (prefix.byteLength > skeletonEnd) {
      for (let gi = 0; gi < file.gopIndex.length; gi++) {
        const g = file.gopIndex[gi]!;
        const start = Number(g.byteOffset);
        const end = start + g.byteLength;
        if (end <= prefix.byteLength) {
          const bytes = prefix.subarray(start, end);
          source.putCache(gi, Demuxer.chunkFromBytes(bytes), bytes);
        } else {
          break;
        }
      }
    }
    return source;
  }

  private putCache(gopIdx: number, header: ChunkHeader, bytes: Uint8Array): CachedChunk {
    const existing = this.cache.get(gopIdx);
    if (existing) {
      existing.lastUsed = ++this.tickSeq;
      return existing;
    }
    const entry: CachedChunk = { gopIdx, header, bytes, byteLength: bytes.byteLength, lastUsed: ++this.tickSeq };
    this.cache.set(gopIdx, entry);
    this.cachedBytes += entry.byteLength;
    this.evictIfNeeded();
    return entry;
  }

  private evictIfNeeded(): void {
    while (this.cachedBytes > this.maxCacheBytes && this.cache.size > 1) {
      let oldestKey = -1;
      let oldestTick = Infinity;
      for (const [k, v] of this.cache) {
        if (k === this.pinnedGop) continue;
        if (v.lastUsed < oldestTick) { oldestTick = v.lastUsed; oldestKey = k; }
      }
      if (oldestKey < 0) break;
      const victim = this.cache.get(oldestKey)!;
      this.cache.delete(oldestKey);
      this.cachedBytes -= victim.byteLength;
    }
  }

  /** Find which GOP index contains global frame `frameIdx` (O(log n)). */
  gopIndexForFrame(frameIdx: number): number {
    const idx = this.file.gopIndex;
    if (!idx.length) return -1;
    let lo = 0, hi = idx.length - 1, ans = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (idx[mid]!.frameStart <= frameIdx) { ans = mid; lo = mid + 1; }
      else hi = mid - 1;
    }
    return ans;
  }

  /** Return a chunk synchronously if resident (or in whole-buffer mode), else null. */
  getChunkSync(gopIdx: number): CachedChunk | null {
    if (gopIdx < 0 || gopIdx >= this.file.gopIndex.length) return null;
    if (this.fullBuf) {
      let entry = this.cache.get(gopIdx);
      if (!entry) {
        const gop = this.file.gopIndex[gopIdx]!;
        const off = Number(gop.byteOffset);
        const bytes = this.fullBuf.subarray(off, off + gop.byteLength);
        entry = { gopIdx, header: Demuxer.chunkFromBytes(bytes), bytes, byteLength: bytes.byteLength, lastUsed: ++this.tickSeq };
        this.cache.set(gopIdx, entry);
      } else {
        entry.lastUsed = ++this.tickSeq;
      }
      return entry;
    }
    const cached = this.cache.get(gopIdx);
    if (cached) cached.lastUsed = ++this.tickSeq;
    return cached ?? null;
  }

  /** Ensure chunk `gopIdx` is loaded (HTTP Range fetch when streaming). Deduplicates concurrent calls. */
  async loadChunk(gopIdx: number): Promise<CachedChunk> {
    const sync = this.getChunkSync(gopIdx);
    if (sync) return sync;
    if (this.disposed) throw new Error("stream source disposed");
    const existing = this.inFlight.get(gopIdx);
    if (existing) return existing;
    const gop: GopEntry | undefined = this.file.gopIndex[gopIdx];
    if (!gop || !this.url) throw new Error(`invalid gop index ${gopIdx}`);

    const ac = new AbortController();
    this.controllers.set(gopIdx, ac);
    const start = gop.byteOffset;
    const end = start + BigInt(gop.byteLength) - 1n;

    const job = (async () => {
      const t0 = performance.now();
      this._requestCount++;
      const doFetch = this.fetchFn;
      const res = await doFetch(this.url!, { headers: { Range: `bytes=${start}-${end}` }, signal: ac.signal });
      if (res.status !== 206 && !res.ok) throw new Error(`chunk ${gopIdx} range fetch failed: HTTP ${res.status}`);
      const raw = new Uint8Array(await res.arrayBuffer());
      const bytes = res.status === 206 ? raw : raw.subarray(Number(start), Number(start) + gop.byteLength);
      if (bytes.byteLength < gop.byteLength) throw new Error(`chunk ${gopIdx} truncated: got ${bytes.byteLength}/${gop.byteLength}`);
      const dt = Math.max(1e-3, (performance.now() - t0) / 1000);
      const sampleBps = (bytes.byteLength * 8) / dt;
      this._bandwidthBps = this._bandwidthBps ? this._bandwidthBps * 0.7 + sampleBps * 0.3 : sampleBps;
      const chunkBytes = bytes.byteLength === gop.byteLength ? bytes : bytes.subarray(0, gop.byteLength);
      const header = Demuxer.chunkFromBytes(chunkBytes);
      return this.putCache(gopIdx, header, chunkBytes);
    })().finally(() => {
      this.inFlight.delete(gopIdx);
      this.controllers.delete(gopIdx);
    });
    this.inFlight.set(gopIdx, job);
    return job;
  }

  /** Asynchronously prefetch up to `ahead` upcoming GOPs without throwing on background failures. */
  prefetchAhead(currentGop: number, ahead = 2, wrap = true): void {
    if (!this.isStreaming || this.disposed) return;
    const n = this.file.gopIndex.length;
    if (n <= 1) return;
    for (let d = 1; d <= ahead; d++) {
      const gi = wrap ? (currentGop + d) % n : currentGop + d;
      if (gi >= n || gi === currentGop) break;
      if (!this.cache.has(gi) && !this.inFlight.has(gi)) {
        void this.loadChunk(gi).catch(() => { /* best-effort background prefetch */ });
      }
    }
  }

  /** Abort in-flight prefetches for chunks far from a newly sought GOP. */
  cancelExcept(keepGop: number): void {
    for (const [gi, ac] of this.controllers) {
      if (gi !== keepGop) {
        ac.abort();
        this.controllers.delete(gi);
        this.inFlight.delete(gi);
      }
    }
  }

  dispose(): void {
    this.disposed = true;
    for (const ac of this.controllers.values()) ac.abort();
    this.controllers.clear();
    this.inFlight.clear();
    this.cache.clear();
    this.cachedBytes = 0;
  }
}
