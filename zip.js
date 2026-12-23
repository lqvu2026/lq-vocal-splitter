// Minimal ZIP writer (no compression: MP3s do not shrink) for "Download Both".
const table = Uint32Array.from({length: 256}, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = table[(c ^ bytes[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
const record = (size, fields) => {
  const view = new DataView(new ArrayBuffer(size));
  let at = 0;
  for (const [bytes, value] of fields) {
    bytes === 2 ? view.setUint16(at, value, true) : view.setUint32(at, value, true);
    at += bytes;
  }
  return view.buffer;
};

export async function makeZip(files) { // [{name, blob}]
  const body = [], index = [];
  let offset = 0, indexSize = 0;
  const UTF8 = 0x0800, DATE = 0x21; // 1980-01-01
  for (const {name, blob} of files) {
    const data = new Uint8Array(await blob.arrayBuffer());
    const id = new TextEncoder().encode(name);
    const common = [[2, 20], [2, UTF8], [2, 0], [2, 0], [2, DATE], [4, crc32(data)],
      [4, data.length], [4, data.length], [2, id.length], [2, 0]];
    body.push(record(30, [[4, 0x04034b50], ...common]), id, blob);
    index.push(record(46, [[4, 0x02014b50], [2, 20], ...common, [2, 0], [2, 0], [2, 0], [4, 0], [4, offset]]), id);
    offset += 30 + id.length + data.length;
    indexSize += 46 + id.length;
  }
  const end = record(22, [[4, 0x06054b50], [2, 0], [2, 0], [2, files.length], [2, files.length],
    [4, indexSize], [4, offset], [2, 0]]);
  return new Blob([...body, ...index, end], {type: "application/zip"});
}
