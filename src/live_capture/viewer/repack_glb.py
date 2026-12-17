"""Repack a GLB whose buffer is a base64 data URI (Open3D output) into a standard binary BIN chunk. Geometry unchanged."""
import base64, json, struct, sys
src, dst = sys.argv[1], sys.argv[2]
b = open(src, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n])
uri = j["buffers"][0].pop("uri"); data = base64.b64decode(uri.split(",", 1)[1]); assert len(data) == j["buffers"][0]["byteLength"]
data += b"\0" * (-len(data) % 4); js = json.dumps(j, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
with open(dst, "wb") as w:
    w.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(data)))
    w.write(struct.pack("<I4s", len(js), b"JSON")); w.write(js); w.write(struct.pack("<I4s", len(data), b"BIN\0")); w.write(data)
print("repacked", src, "->", dst, len(data), "bytes of geometry")
