"""Chụp ảnh chính diện (tư thế mặc định) các model trong từng bộ kết quả out*/ -> anh_chup/<bộ>/<id>.png + _tong_hop.png.

  py -3.11 chup_anh.py                 # mọi bộ out*/, mọi người trong đó
  py -3.11 chup_anh.py out_toc out_mat # chỉ vài bộ

Vẽ bằng mesh đọc từ moc3 (mesh_custom2.json) + texture của model, nền trắng, cắt cùng một khung cho mọi ảnh. Không cần Cubism.
"""
import glob, json, os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swap_hair as sh  # noqa: E402


def render(model_dir, size):
    files = json.load(open(os.path.join(model_dir, sh.MODEL_JSON), encoding="utf-8"))["FileReferences"]["Textures"]
    texs = [np.array(Image.open(os.path.join(model_dir, f)).convert("RGBA"), np.float32) / 255 for f in files]
    for t in texs:  # premultiplied như Cubism/PIXI: nội suy ở mép không kéo màu đen của texel trong suốt vào (viền tối/sáng giả)
        t[..., :3] *= t[..., 3:]
    mesh = json.load(open(sh.MESH, encoding="utf-8")); c = mesh["canvas"]
    W, H = size; img = np.ones((H, W, 3), np.float32)
    for d in sorted(mesh["drawables"], key=lambda d: d["order"]):
        t = texs[d["tex"]]; S = t.shape[0]
        p = np.array(d["pos"], np.float32).reshape(-1, 2); uv = np.array(d["uv"], np.float32).reshape(-1, 2)
        dst = np.stack([p[:, 0] * c["PixelsPerUnit"] + c["CanvasOriginX"], c["CanvasOriginY"] - p[:, 1] * c["PixelsPerUnit"]], 1)
        src = np.stack([uv[:, 0] * S, (1 - uv[:, 1]) * S], 1)
        # mỗi drawable vẽ vào lớp riêng (tam giác ghi đè, phủ cả cạnh để không hở khe) rồi mới trộn một lần: mép tam giác không bị trộn
        # hai lần (chấm sẫm li ti dọc viền tóc)
        bx0, by0 = np.maximum(np.floor(dst.min(0)).astype(int) - 1, 0); bx1, by1 = np.minimum(np.ceil(dst.max(0)).astype(int) + 2, (W, H))
        if bx1 <= bx0 or by1 <= by0:
            continue
        lay = np.zeros((by1 - by0, bx1 - bx0, 4), np.float32)
        for tri in np.array(d["idx"]).reshape(-1, 3):
            q = dst[tri] - [bx0, by0]; x0, y0, x1, y1 = sh.tri_box(q, (bx1 - bx0, by1 - by0))
            if x1 <= x0 or y1 <= y0:
                continue
            A = cv2.getAffineTransform(src[tri].astype(np.float32), (q - [x0, y0]).astype(np.float32))
            patch = cv2.warpAffine(t, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
            m = np.zeros((y1 - y0, x1 - x0), np.uint8); pts = np.round(q - [x0, y0]).astype(np.int32)
            cv2.fillConvexPoly(m, pts, 1); cv2.polylines(m, [pts], True, 1, 1)
            m = m.astype(bool); lay[y0:y1, x0:x1][m] = patch[m]
        a = lay[..., 3:] * d["op"]
        img[by0:by1, bx0:bx1] = img[by0:by1, bx0:bx1] * (1 - a) + lay[..., :3] * d["op"]
    return (img * 255).astype(np.uint8)


def crop_box(img, pad=20):
    ys, xs = np.nonzero((img < 250).any(2))
    return max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, img.shape[1]), min(ys.max() + pad, img.shape[0])


def main(variants):
    _, size = sh.load_mesh()
    base = render(sh.SRC, size)
    x0, y0, x1, y1 = crop_box(base)
    y0 = max(y0 - 80, 0)  # chừa chỗ cho tóc cao hơn tóc gốc
    for v in variants:
        ids = sorted(os.path.basename(p) for p in glob.glob(os.path.join(sh.RESULT,v, "*")) if os.path.isdir(p))
        if not ids:
            continue
        d = os.path.join(sh.RESULT,"anh_chup", v); os.makedirs(d, exist_ok=True)
        shots = []
        for pid in ids:
            im = Image.fromarray(render(os.path.join(sh.RESULT,v, pid), size)[y0:y1, x0:x1])
            im.save(os.path.join(d, f"{pid}.png")); shots.append((pid, im))
        tw = 260; th = int(tw * (y1 - y0) / (x1 - x0)); cols = 6  # ảnh tổng hợp: gốc + từng người
        allp = [("goc", Image.fromarray(base[y0:y1, x0:x1]))] + shots
        sheet = Image.new("RGB", (tw * cols, th * ((len(allp) + cols - 1) // cols)), "white"); dr = ImageDraw.Draw(sheet)
        for i, (pid, im) in enumerate(allp):
            x, y = (i % cols) * tw, (i // cols) * th
            sheet.paste(im.resize((tw, th)), (x, y)); dr.text((x + 6, y + 4), pid, fill="red")
        sheet.save(os.path.join(d, "_tong_hop.png"))
        print(f"{v}: {len(ids)} ảnh -> {d}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(sh.RESULT,"out*"))
                                if os.path.isdir(p) and os.path.basename(p) != "out_parts"))
