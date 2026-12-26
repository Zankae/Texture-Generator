/**
 * Low-memory streaming 24-bit RGB PNG encoder designed for true 8K (8192×8192) exports
 * on iPadOS / iOS / mobile Safari and desktop browsers without allocating giant
 * 256MB–1.28GB 2D <canvas> backing stores.
 *
 * Reads pixels in small horizontal strips (e.g. 128 rows = ~4–7 MB scratch),
 * applies PNG Sub filtering, and streams through native browser zlib
 * (`CompressionStream('deflate')`) directly into valid PNG IDAT chunks.
 */

const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
const IEND_CHUNK = new Uint8Array([
  0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
]);

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32Update(crc: number, bytes: Uint8Array, offset = 0, length = bytes.length - offset): number {
  let c = crc >>> 0;
  const end = offset + length;
  for (let i = offset; i < end; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return c >>> 0;
}

function makePngChunk(typeStr: string, payload: Uint8Array): Uint8Array<ArrayBuffer> {
  const len = payload.byteLength;
  const chunk = new Uint8Array(12 + len);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, len, false);
  chunk[4] = typeStr.charCodeAt(0);
  chunk[5] = typeStr.charCodeAt(1);
  chunk[6] = typeStr.charCodeAt(2);
  chunk[7] = typeStr.charCodeAt(3);
  chunk.set(payload, 8);
  const crc = (crc32Update(0xffffffff, chunk, 4, 4 + len) ^ 0xffffffff) >>> 0;
  view.setUint32(8 + len, crc, false);
  return chunk;
}

function makeIhdrChunk(width: number, height: number): Uint8Array<ArrayBuffer> {
  const data = new Uint8Array(13);
  const view = new DataView(data.buffer);
  view.setUint32(0, width, false);
  view.setUint32(4, height, false);
  data[8] = 8; // bit depth: 8-bit
  data[9] = 2; // color type: 2 = Truecolor RGB (lossless opaque, 25% smaller than RGBA)
  data[10] = 0; // compression: zlib/deflate
  data[11] = 0; // filter method: standard adaptive
  data[12] = 0; // interlace: none
  return makePngChunk('IHDR', data);
}

/**
 * Convert a top-to-bottom strip of RGBA rows (with optional row reversal if source
 * came from bottom-up WebGL `readPixels`) into PNG Sub-filtered RGB scanlines.
 */
export function packRgbaStripToSubFilteredRgb(
  rgba: Uint8Array,
  width: number,
  stripHeight: number,
  flipY: boolean,
  outBuf: Uint8Array
): Uint8Array {
  const rowStrideRgb = 1 + width * 3;
  const rowStrideRgba = width * 4;
  const totalBytes = stripHeight * rowStrideRgb;
  const dst = outBuf.byteLength >= totalBytes ? outBuf.subarray(0, totalBytes) : new Uint8Array(totalBytes);

  for (let y = 0; y < stripHeight; y++) {
    const srcRow = flipY ? stripHeight - 1 - y : y;
    let srcIdx = srcRow * rowStrideRgba;
    let dstIdx = y * rowStrideRgb;

    // Filter type 1 = Sub (each channel stores delta from left neighbor pixel)
    dst[dstIdx++] = 1;

    let prevR = 0;
    let prevG = 0;
    let prevB = 0;
    for (let x = 0; x < width; x++) {
      const r = rgba[srcIdx];
      const g = rgba[srcIdx + 1];
      const b = rgba[srcIdx + 2];
      srcIdx += 4;

      dst[dstIdx++] = (r - prevR) & 0xff;
      dst[dstIdx++] = (g - prevG) & 0xff;
      dst[dstIdx++] = (b - prevB) & 0xff;

      prevR = r;
      prevG = g;
      prevB = b;
    }
  }
  return dst;
}

/**
 * Pack two horizontal RGBA halves (left & right quadrants, each `halfW × stripHeight`,
 * bottom-up from WebGL `readPixels`) directly into full-width Sub-filtered RGB PNG scanlines.
 */
export function packSplitRgbaStripToSubFilteredRgb(
  leftRgba: Uint8Array,
  rightRgba: Uint8Array,
  halfWidth: number,
  stripHeight: number,
  outBuf: Uint8Array
): Uint8Array {
  const width = halfWidth * 2;
  const rowStrideRgb = 1 + width * 3;
  const halfStrideRgba = halfWidth * 4;
  const totalBytes = stripHeight * rowStrideRgb;
  const dst = outBuf.byteLength >= totalBytes ? outBuf.subarray(0, totalBytes) : new Uint8Array(totalBytes);

  for (let y = 0; y < stripHeight; y++) {
    const srcRow = stripHeight - 1 - y; // WebGL readPixels is bottom-up
    const rowBase = srcRow * halfStrideRgba;
    let dstIdx = y * rowStrideRgb;

    dst[dstIdx++] = 1; // PNG Sub filter

    let prevR = 0;
    let prevG = 0;
    let prevB = 0;

    let srcIdx = rowBase;
    for (let x = 0; x < halfWidth; x++) {
      const r = leftRgba[srcIdx];
      const g = leftRgba[srcIdx + 1];
      const b = leftRgba[srcIdx + 2];
      srcIdx += 4;

      dst[dstIdx++] = (r - prevR) & 0xff;
      dst[dstIdx++] = (g - prevG) & 0xff;
      dst[dstIdx++] = (b - prevB) & 0xff;

      prevR = r;
      prevG = g;
      prevB = b;
    }

    srcIdx = rowBase;
    for (let x = 0; x < halfWidth; x++) {
      const r = rightRgba[srcIdx];
      const g = rightRgba[srcIdx + 1];
      const b = rightRgba[srcIdx + 2];
      srcIdx += 4;

      dst[dstIdx++] = (r - prevR) & 0xff;
      dst[dstIdx++] = (g - prevG) & 0xff;
      dst[dstIdx++] = (b - prevB) & 0xff;

      prevR = r;
      prevG = g;
      prevB = b;
    }
  }
  return dst;
}

export interface StreamingPngOptions {
  width: number;
  height: number;
  stripHeight?: number;
  /**
   * Produces PNG-filtered RGB scanline bytes for rows `[topRowY, topRowY + rows)`.
   * May reuse a caller-owned buffer only if `encodeStreamingPng` copies or consumes it before the next call.
   */
  produceScanlineStrip: (topRowY: number, rows: number) => Uint8Array | null;
  onProgress?: (fraction: number) => void;
  isCancelled?: () => boolean;
}

/**
 * Stream-encode a full-resolution lossless 24-bit RGB PNG Blob using native
 * `CompressionStream('deflate')` with minimal peak memory (~8–16 MB scratch).
 */
export async function encodeStreamingRgbPng(options: StreamingPngOptions): Promise<Blob | null> {
  const { width, height, produceScanlineStrip, onProgress, isCancelled } = options;
  const stripHeight = Math.max(16, Math.min(height, options.stripHeight ?? 128));

  const parts: BlobPart[] = [PNG_SIGNATURE, makeIhdrChunk(width, height)];

  if (typeof CompressionStream !== 'undefined') {
    let cs: CompressionStream;
    try {
      cs = new CompressionStream('deflate');
    } catch {
      return encodeUncompressedZlibPng(options);
    }

    const writer = cs.writable.getWriter();
    const reader = cs.readable.getReader();

    // Drain compressed zlib stream concurrently to avoid backpressure stalls
    const drainPromise = (async () => {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          parts.push(makePngChunk('IDAT', value) as Uint8Array<ArrayBuffer>);
        }
      }
    })();

    try {
      let stripIndex = 0;
      for (let topY = 0; topY < height; topY += stripHeight) {
        if (isCancelled?.()) {
          await writer.abort().catch(() => {});
          await drainPromise.catch(() => {});
          return null;
        }
        const rows = Math.min(stripHeight, height - topY);
        const stripBytes = produceScanlineStrip(topY, rows);
        if (!stripBytes) {
          await writer.abort().catch(() => {});
          await drainPromise.catch(() => {});
          return null;
        }
        // Pass an owned copy of this small (~3 MB) strip to the stream writer
        const chunkCopy = new Uint8Array(stripBytes.byteLength);
        chunkCopy.set(stripBytes);
        await writer.write(chunkCopy);

        stripIndex++;
        onProgress?.(Math.min(0.98, (topY + rows) / height));
        if (stripIndex % 4 === 0) {
          await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
        }
      }

      await writer.close();
      await drainPromise;
    } catch {
      await writer.abort().catch(() => {});
      await drainPromise.catch(() => {});
      return null;
    }

    parts.push(IEND_CHUNK);
    onProgress?.(1);
    return new Blob(parts, { type: 'image/png' });
  }

  return encodeUncompressedZlibPng(options);
}

/**
 * Standards-compliant RFC 1950 zlib stored-block fallback for very old browsers
 * lacking `CompressionStream`. Still avoids allocating an 8K 2D canvas.
 */
async function encodeUncompressedZlibPng(options: StreamingPngOptions): Promise<Blob | null> {
  const { width, height, produceScanlineStrip, onProgress, isCancelled } = options;
  const stripHeight = Math.max(16, Math.min(height, options.stripHeight ?? 64));
  const parts: BlobPart[] = [PNG_SIGNATURE, makeIhdrChunk(width, height)];

  // Zlib header (CMF=0x78, FLG=0x01)
  parts.push(makePngChunk('IDAT', new Uint8Array([0x78, 0x01])) as Uint8Array<ArrayBuffer>);

  let adlerA = 1;
  let adlerB = 0;
  const MOD_ADLER = 65521;

  for (let topY = 0; topY < height; topY += stripHeight) {
    if (isCancelled?.()) return null;
    const rows = Math.min(stripHeight, height - topY);
    const isLastStrip = topY + rows >= height;
    const stripBytes = produceScanlineStrip(topY, rows);
    if (!stripBytes) return null;

    // Update Adler-32 checksum
    for (let i = 0; i < stripBytes.byteLength; i++) {
      adlerA = (adlerA + stripBytes[i]) % MOD_ADLER;
      adlerB = (adlerB + adlerA) % MOD_ADLER;
    }

    // Emit 65535-byte stored DEFLATE blocks
    const MAX_BLOCK = 65535;
    for (let off = 0; off < stripBytes.byteLength; off += MAX_BLOCK) {
      const len = Math.min(MAX_BLOCK, stripBytes.byteLength - off);
      const isFinal = isLastStrip && off + len >= stripBytes.byteLength;
      const block = new Uint8Array(5 + len);
      block[0] = isFinal ? 0x01 : 0x00;
      block[1] = len & 0xff;
      block[2] = (len >>> 8) & 0xff;
      const nlen = ~len & 0xffff;
      block[3] = nlen & 0xff;
      block[4] = (nlen >>> 8) & 0xff;
      block.set(stripBytes.subarray(off, off + len), 5);
      parts.push(makePngChunk('IDAT', block) as Uint8Array<ArrayBuffer>);
    }

    onProgress?.(Math.min(0.98, (topY + rows) / height));
    await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
  }

  const adlerBuf = new Uint8Array(4);
  new DataView(adlerBuf.buffer).setUint32(0, ((adlerB << 16) | adlerA) >>> 0, false);
  parts.push(makePngChunk('IDAT', adlerBuf) as Uint8Array<ArrayBuffer>);
  parts.push(IEND_CHUNK);
  onProgress?.(1);
  return new Blob(parts, { type: 'image/png' });
}
