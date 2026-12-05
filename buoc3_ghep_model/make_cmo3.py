"""Xuất .cmo3 (mở được bằng Cubism Editor) từ kết quả swap_hair.py.

  py -3.11 swap_hair.py 0035 --face     # tạo out/0035/ (texture runtime, cấu trúc y hệt custom1)
  py -3.11 make_cmo3.py 0035            # -> out/0035.cmo3, out_toc/0035.cmo3, out_mat/..., out_long_may/... (cạnh thư mục người)
  py -3.11 make_cmo3.py 0035 --variant out_toc   # chỉ một bộ

Trong cmo3, mỗi ArtMesh lấy ảnh từ một lớp (CImageResource = PNG trong kho CAFF). Atlas runtime chỉ là các ảnh lớp đó
được co/xoay/dịch rồi xếp lại, nên với mỗi mảnh đã thay: tìm phép biến đổi ảnh lớp -> atlas (khớp hai bộ UV: cmo3 và moc3),
chép ngược phần atlas mới về ảnh lớp (chỉ trong vùng mesh), thay PNG trong kho, sửa imageFileBuf_size trong main.xml.
Cubism dựng lại atlas khi export (lockCachedAtlasImage=false).
"""
import io, json, os, re, struct, sys, zipfile
import cv2, numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "live2d", "tham_khao"))
import caff, cmo3_map, swap_hair as sh, split_parts as sp  # noqa: E402

SRC_CMO3 = sh.CMO3
ROTS = [np.array(r, float) for r in ([[1, 0], [0, 1]], [[0, 1], [-1, 0]], [[-1, 0], [0, -1]], [[0, -1], [1, 0]],
                                     [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]])]


def layer_to_atlas(P, Q):
    """Phép affine đưa điểm ảnh lớp P -> điểm atlas Q. Thứ tự đỉnh cmo3/moc3 có thể khác nhau: thử 8 hướng xoay/lật,
    ghép điểm gần nhất, rồi ước lượng affine trên các cặp đã ghép."""
    best = None
    for R in ROTS:
        Pc = (P - P.mean(0)) @ R.T
        s = np.sqrt(((Q - Q.mean(0)) ** 2).sum(1).mean() / (Pc ** 2).sum(1).mean())
        dd = np.linalg.norm((Pc * s + Q.mean(0))[:, None] - Q[None], axis=2)
        if best is None or dd.min(1).mean() < best[0]:
            best = (dd.min(1).mean(), dd.argmin(1))
    assert best[0] < 1.0, f"không khớp được UV cmo3 với moc3 (lệch {best[0]:.2f} px)"
    M, _ = cv2.estimateAffine2D(P.astype(np.float32), Q[best[1]].astype(np.float32))
    return M


def repack(src_bytes, repl):
    """Đóng gói lại kho CAFF: repl = {tên mục: dữ liệu thô mới (chưa XOR)}. Sửa start/size trong bảng cho mọi mục,
    giữ nguyên khoảng trống giữa các mục và đuôi file."""
    d = bytearray(src_bytes); key, ents = caff.parse(bytes(d)); kb = caff.KB
    order = sorted(ents, key=lambda e: e[1])
    first = order[0][1]; out = bytearray(); prev_end = first
    for name, start, size, f1, f2, pos in order:
        out += src_bytes[prev_end:start]
        blob = bytes(b ^ kb for b in repl[name]) if name in repl else src_bytes[start:start + size]
        new_start = first + len(out); out += blob
        d[pos - 4:pos] = struct.pack(">I", new_start ^ key); d[pos:pos + 4] = struct.pack(">I", len(blob) ^ key)
        prev_end = start + size
    return bytes(d[:first]) + bytes(out) + src_bytes[prev_end:]


def main_zip(xml):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("contents", xml)
    return buf.getvalue()


def make(pid, variant="out"):
    """Chỉ thay ảnh lớp của các bộ phận thuộc bộ kết quả `variant` (split_parts.VARIANTS); ảnh lớp khác giữ nguyên."""
    parts_map = sp.get_parts()
    recolor_map = sp.get_recolor()
    names = [n for part in sp.VARIANTS[variant] for n in (parts_map[part] if part in parts_map else recolor_map.get(part, ()))]
    src_cmo3 = sh.CMO3
    src = open(src_cmo3, "rb").read()
    key, ents = caff.parse(src); E = {e[0]: e for e in ents}; kb = caff.KB
    get = lambda n: bytes(b ^ kb for b in src[E[n][1]:E[n][1] + E[n][2]])
    xml = caff.read_main(src_cmo3).decode("utf-8")
    A = cmo3_map.artmeshes(xml)
    D, _ = sh.load_mesh()
    outdir = os.path.join(sh.RESULT, variant, pid)
    files = json.load(open(os.path.join(outdir, sh.MODEL_JSON), encoding="utf-8"))["FileReferences"]["Textures"]
    atlas = [np.array(Image.open(os.path.join(outdir, f)).convert("RGBA"), np.float32) for f in files]
    for t in atlas:
        t[..., :3] *= t[..., 3:] / 255
    img_cache = {}
    seen_fn = set()
    shared_tex = False
    fn_counts = {}
    for a_item in A.values():
        fn_item = a_item["res"][2]
        fn_counts[fn_item] = fn_counts.get(fn_item, 0) + 1
    for n in names:
        if n not in A or n not in D:
            continue
        a = A[n]; W, H, fn = a["res"]
        is_atlas = a.get("texname") == "TextureAtlas1" or fn_counts.get(fn, 0) > 1
        if is_atlas:
            shared_tex = True
        if not is_atlas and fn in seen_fn:  # _R dùng chung ảnh lớp với _L (MODEL_IMAGE): đã ghi rồi
            continue
        seen_fn.add(fn)
        uv = np.array(a["uv"]).reshape(-1, 2)
        P = np.stack([uv[:, 0] / a["affine"][0] * W, uv[:, 1] / a["affine"][4] * H], 1)
        t = atlas[D[n]["tex"]]; Q = sh.uvpx(D[n], t.shape[0])
        M = layer_to_atlas(P, Q)
        new = cv2.warpAffine(t, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        Minv = cv2.invertAffineTransform(M)
        mask = np.zeros((H, W), np.uint8)
        for tri in D[n]["idx"]:
            q = np.hstack([Q[tri], np.ones((3, 1))]) @ Minv.T
            cv2.fillConvexPoly(mask, np.round(q).astype(np.int32), 1)
        if fn not in img_cache:
            old = np.array(Image.open(io.BytesIO(get(fn))).convert("RGBA"), np.float32)
            old[..., :3] *= old[..., 3:] / 255
            img_cache[fn] = old
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))  # nới 3 px: mép tam giác không lọt pixel ảnh cũ
        img_cache[fn] = np.where(mask[..., None] > 0, new, img_cache[fn])  # ngoài mesh: giữ ảnh cũ (không hiện ra)
    repl = {}
    for fn, img in img_cache.items():
        al = img[..., 3:]
        img[..., :3] = np.where(al > 0, img[..., :3] * 255 / np.maximum(al, 1e-6), 0)  # PNG lớp lưu alpha thường
        buf = io.BytesIO(); Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8)).save(buf, "PNG")
        repl[fn] = buf.getvalue()
        xml, k = re.subn(rf'(imageFileBuf_size=")\d+("[^>]*>\s*<file xs\.n="imageFileBuf" path="{re.escape(fn)}")',
                         rf"\g<1>{len(repl[fn])}\2", xml)
        assert k == 1, f"không tìm thấy CImageResource của {fn}"
    if shared_tex:
        xml = xml.replace('<b xs.n="lockCachedAtlasImage">false</b>', '<b xs.n="lockCachedAtlasImage">true</b>')
    repl["main.xml"] = main_zip(xml.encode("utf-8"))
    dst = os.path.join(sh.RESULT, variant, f"{pid}.cmo3")
    open(dst, "wb").write(repack(src, repl))
    check(dst, repl)
    print(f"{pid}: -> {dst}  ({len(repl) - 1} ảnh lớp)")


def check(path, repl):
    """Đọc lại file vừa ghi: mọi mục thay thế phải ra đúng dữ liệu, main.xml giải nén được."""
    d = open(path, "rb").read(); key, ents = caff.parse(d); kb = caff.KB
    for name, start, size, *_ in ents:
        if name in repl and name != "main.xml":
            assert bytes(b ^ kb for b in d[start:start + size]) == repl[name], name
    assert b"CTextureAtlas" in caff.read_main(path)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    variants = [a.pop(a.index("--variant") + 1)] if "--variant" in a else list(sp.VARIANTS)
    a = [x for x in a if x != "--variant"]
    for v in variants:
        for p in a or ["0035"]:
            make(p, v)
