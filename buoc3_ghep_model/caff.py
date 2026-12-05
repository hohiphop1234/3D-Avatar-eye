"""Đọc kho .cmo3 (định dạng CAFF) -> liệt kê / giải nén. Dò ngược từ file mẫu, chưa đảm bảo đúng cho mọi file.
  python caff.py list FILE.cmo3          python caff.py get FILE.cmo3 TÊN RA
"""
import struct, sys, zlib
KEY = None
KB = 0x30

def parse(d):
    global KB
    key = struct.unpack(">I", d[14:18])[0]; KB = key & 0xFF  # byte che = byte thấp của key
    p = 54
    n = struct.unpack(">I", d[p:p + 4])[0] ^ key; p += 4
    out = []
    for _ in range(n):
        L = d[p] ^ KB; p += 1
        name = bytes(b ^ KB for b in d[p:p + L]).decode("utf8", "replace"); p += L
        T = d[p] ^ KB; p += 1 + T + 4
        start, size = (struct.unpack(">I", d[p + i:p + i + 4])[0] ^ key for i in (0, 4)); p += 8
        f1, f2 = d[p] ^ KB, d[p + 1] ^ KB; p += 2 + 8
        out.append((name, start, size, f1, f2, p - 10 - 4))
    return key, out

if __name__ == "__main__":
    d = open(sys.argv[2], "rb").read()
    key, ents = parse(d)
    if sys.argv[1] == "list":
        for e in ents[:80] if len(sys.argv) < 4 else ents: print(e)
        print(len(ents), "muc; key", hex(key))
    else:  # get: dữ liệu XOR KB -> thường là zip
        import io, zipfile
        e = next(e for e in ents if e[0] == sys.argv[3])
        raw = bytes(b ^ KB for b in d[e[1]:e[1] + e[2]])
        z = zipfile.ZipFile(io.BytesIO(raw))
        open(sys.argv[4], "wb").write(z.read(z.namelist()[0]))
        print(z.namelist())


def repack_main(src, dst, xml):
    """Thay main.xml (mục cuối, dữ liệu nằm cuối file) bằng xml mới; sửa trường size trong bảng. Mục khác giữ nguyên."""
    import io, zipfile
    d = bytearray(open(src, "rb").read())
    key, ents = parse(bytes(d))
    name, start, size, f1, f2, pos = ents[-1]
    assert name == "main.xml" and len(d) - (start + size) < 16, "main.xml không phải mục cuối: không dùng được cách này"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("contents", xml)
    blob = bytes(b ^ KB for b in buf.getvalue())
    d[pos:pos + 4] = struct.pack(">I", len(blob) ^ key)
    open(dst, "wb").write(bytes(d[:start]) + blob + bytes(d[start + size:]))  # giữ đuôi 2 byte


def read_main(src):
    import zlib
    d = open(src, "rb").read()
    key, ents = parse(d)
    name, start, size = ents[-1][:3]
    raw = bytes(b ^ KB for b in d[start:start + size])
    n, m = struct.unpack("<HH", raw[26:30])
    return zlib.decompressobj(-15).decompress(raw[30 + n + m:])
