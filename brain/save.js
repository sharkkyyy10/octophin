// Writing weights to disk. A billion weights is 4 GB, more than one write call accepts
// (about 2 GB), so the bytes go out in pieces.
import fs from 'node:fs';

const PIECE = 1 << 28; // 256 MB

export function writeFloats(file, floats, piece = PIECE) {
  const bytes = new Uint8Array(floats.buffer, floats.byteOffset, floats.byteLength);
  const fd = fs.openSync(file, 'w');
  try {
    for (let at = 0; at < bytes.length; at += piece) fs.writeSync(fd, bytes, at, Math.min(piece, bytes.length - at));
  } finally {
    fs.closeSync(fd);
  }
}
