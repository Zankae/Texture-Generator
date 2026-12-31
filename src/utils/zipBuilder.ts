/**
 * Lightweight, zero-dependency PKZIP (STORE method 0) archive builder.
 * PNG/WebP/JPEG files are already compressed, so STORE avoids redundant CPU overhead.
 * Entries stay as Blobs (which browsers can page to disk) instead of living in the JS heap,
 * so large multi-resolution 4K/8K packs no longer need every texture in RAM at once.
 */

export interface ZipEntry {
  name: string;
  data: Blob;
  size: number;
  crc: number;
}

/** Classic (non-ZIP64) archive limits. Beyond these the 32-bit header fields silently wrap. */
const MAX_ZIP32_BYTES = 0xffffffff;
const MAX_ZIP32_ENTRIES = 0xffff;

const CRC_READ_CHUNK_BYTES = 8 * 1024 * 1024;

/** Slice-by-4 CRC tables (~3x faster than the byte-at-a-time loop on 100 MB+ textures) */
const CRC32_TABLES = (() => {
  const tables = [0, 1, 2, 3].map(() => new Uint32Array(256));
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tables[0][i] = c >>> 0;
  }
  for (let i = 0; i < 256; i++) {
    for (let t = 1; t < 4; t++) {
      const prev = tables[t - 1][i];
      tables[t][i] = (tables[0][prev & 0xff] ^ (prev >>> 8)) >>> 0;
    }
  }
  return tables;
})();

function crc32Update(crc: number, data: Uint8Array): number {
  const [t0, t1, t2, t3] = CRC32_TABLES;
  let c = crc;
  let i = 0;
  const wordEnd = data.length - (data.length % 4);
  for (; i < wordEnd; i += 4) {
    c ^= data[i] | (data[i + 1] << 8) | (data[i + 2] << 16) | (data[i + 3] << 24);
    c = t3[c & 0xff] ^ t2[(c >>> 8) & 0xff] ^ t1[(c >>> 16) & 0xff] ^ t0[c >>> 24];
  }
  for (; i < data.length; i++) {
    c = t0[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  }
  return c;
}

/** Checksum a Blob in small slices and wrap it as an archive entry without retaining its bytes. */
export async function createZipEntry(name: string, data: Blob): Promise<ZipEntry> {
  let crc = 0xffffffff;
  for (let offset = 0; offset < data.size; offset += CRC_READ_CHUNK_BYTES) {
    const slice = data.slice(offset, offset + CRC_READ_CHUNK_BYTES);
    crc = crc32Update(crc, new Uint8Array(await slice.arrayBuffer()));
  }
  return { name, data, size: data.size, crc: (crc ^ 0xffffffff) >>> 0 };
}

export function createZipTextEntry(name: string, text: string): Promise<ZipEntry> {
  return createZipEntry(name, new Blob([text], { type: 'application/json' }));
}

function getDosDateTime(now: Date): { dosTime: number; dosDate: number } {
  const year = Math.max(1980, now.getFullYear());
  const dosTime =
    ((now.getHours() & 0x1f) << 11) |
    ((now.getMinutes() & 0x3f) << 5) |
    ((now.getSeconds() >> 1) & 0x1f);
  const dosDate =
    (((year - 1980) & 0x7f) << 9) |
    (((now.getMonth() + 1) & 0x0f) << 5) |
    (now.getDate() & 0x1f);
  return { dosTime, dosDate };
}

export function createZipBlob(entries: ZipEntry[]): Blob {
  const encoder = new TextEncoder();
  const { dosTime, dosDate } = getDosDateTime(new Date());

  const parts: BlobPart[] = [];
  const centralDirHeaders: Uint8Array<ArrayBuffer>[] = [];
  let offset = 0;

  if (entries.length > MAX_ZIP32_ENTRIES) {
    throw new Error('Too many files for one ZIP. Export fewer resolutions, maps or frames at once.');
  }

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name);
    const { size, crc: checksum } = entry;

    // Local File Header (30 bytes + filename)
    const localHeader = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(localHeader.buffer);
    lv.setUint32(0, 0x04034b50, true); // Local file header signature
    lv.setUint16(4, 20, true); // Version needed (2.0)
    lv.setUint16(6, 0x0800, true); // UTF-8 filename flag
    lv.setUint16(8, 0, true); // Compression method: 0 (STORE)
    lv.setUint16(10, dosTime, true);
    lv.setUint16(12, dosDate, true);
    lv.setUint32(14, checksum, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true); // Extra field length
    localHeader.set(nameBytes, 30);

    parts.push(localHeader, entry.data);

    // Central Directory Header (46 bytes + filename)
    const cdHeader = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(cdHeader.buffer);
    cv.setUint32(0, 0x02014b50, true); // Central directory signature
    cv.setUint16(4, 20, true); // Version made by
    cv.setUint16(6, 20, true); // Version needed
    cv.setUint16(8, 0x0800, true); // UTF-8 filename flag
    cv.setUint16(10, 0, true); // Compression method: 0 (STORE)
    cv.setUint16(12, dosTime, true);
    cv.setUint16(14, dosDate, true);
    cv.setUint32(16, checksum, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true); // Extra length
    cv.setUint16(32, 0, true); // Comment length
    cv.setUint16(34, 0, true); // Disk number start
    cv.setUint16(36, 0, true); // Internal attributes
    cv.setUint32(38, 0, true); // External attributes
    cv.setUint32(42, offset, true); // Relative offset of local header
    cdHeader.set(nameBytes, 46);

    centralDirHeaders.push(cdHeader);
    offset += localHeader.byteLength + size;
  }

  let cdSize = 0;
  for (const h of centralDirHeaders) {
    parts.push(h);
    cdSize += h.byteLength;
  }

  if (offset + cdSize > MAX_ZIP32_BYTES) {
    throw new Error('ZIP would exceed 4 GB. Export fewer resolutions, maps or frames at once.');
  }

  // End of Central Directory Record (22 bytes)
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true); // EOCD signature
  ev.setUint16(4, 0, true); // Disk number
  ev.setUint16(6, 0, true); // Disk with CD
  ev.setUint16(8, entries.length, true); // Entries on disk
  ev.setUint16(10, entries.length, true); // Total entries
  ev.setUint32(12, cdSize, true); // Size of CD
  ev.setUint32(16, offset, true); // Offset of CD
  ev.setUint16(20, 0, true); // Comment length
  parts.push(eocd);

  return new Blob(parts, { type: 'application/zip' });
}
