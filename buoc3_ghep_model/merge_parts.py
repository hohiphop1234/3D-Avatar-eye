"""Ghép các bộ phận đã tách (out_parts/<bộ phận>/<id>.png) vào texture gốc của custom2 -> result/<bộ kết quả>/<id>/
(cấu trúc y hệt custom2). Các bộ kết quả: xem split_parts.VARIANTS (out, out_toc, out_mat, out_long_may, out_mi, out_mui,
out_mieng, out_tuyen_chon).

  py -3.11 merge_parts.py 0035 0004 ...                   # ghép mọi bộ
  py -3.11 merge_parts.py 0035 --variant out_tuyen_chon   # chỉ một bộ

Với mỗi bộ phận: texel nằm trong mesh của bộ phận đó lấy từ ảnh bộ phận, còn lại giữ texture gốc. Sửa tay một ảnh trong
out_parts/ rồi chạy lại lệnh này (và make_cmo3.py) là model nhận ngay. Bộ phận nào thiếu file thì giữ nguyên gốc.
Luồng đủ: swap_hair.py --face -> split_parts.py -> merge_parts.py -> make_cmo3.py -> chup_anh.py
"""
import json, os, shutil, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swap_hair as sh, split_parts as sp  # noqa: E402


def merge(pid, D, variant="out", M=None):
    files = json.load(open(os.path.join(sh.SRC, sh.MODEL_JSON), encoding="utf-8"))["FileReferences"]["Textures"]
    tex = [np.array(Image.open(os.path.join(sh.SRC, f)).convert("RGBA")) for f in files]
    for i, t in enumerate(tex):  # trang chứa tóc nâng lên cỡ như swap_hair.load_textures (ảnh bộ phận ở cỡ đó)
        g = sh.hair_page_scale(t.shape[0], i, D)
        if g > 1:
            p = t.astype(np.float32); p[..., :3] *= p[..., 3:] / 255
            p = sh.upscale_page(p, g); a = p[..., 3:]
            p[..., :3] = np.where(a > 0, p[..., :3] * 255 / np.maximum(a, 1e-6), 0)
            tex[i] = np.clip(p + 0.5, 0, 255).astype(np.uint8)
    M = M or sp.masks(D, [t.shape[0] for t in tex])
    want = sp.VARIANTS[variant]; used = []
    for part in want:
        if part in sp.RECOLOR or part not in M:
            continue
        entries = M[part]
        applied = False
        for t, m in entries:
            fname = f"{pid}.png" if len(entries) == 1 else f"{pid}_t{t}.png"
            p = os.path.join(HERE, "out_parts", part, fname)
            if not os.path.exists(p):
                continue
            img = np.array(Image.open(p).convert("RGBA"))
            assert img.shape == tex[t].shape, f"{p}: cỡ {img.shape[:2]} khác texture gốc {tex[t].shape[:2]}"
            tex[t][m] = img[m]; applied = True
        if applied:
            used.append(part)
    p = os.path.join(HERE, "out_parts", "mau_da", f"{pid}.json")
    if "mau_da" in want and os.path.exists(p):  # sau cùng: da lót dưới tóc, da vá trán, khung mặt mới đều đổi màu theo
        sh.recolor_skin(tex, D, json.load(open(p))["rgb"]); used.append("mau_da")
    out =os.path.join(sh.RESULT, variant, pid)
    shutil.rmtree(out, ignore_errors=True); shutil.copytree(sh.SRC, out)
    for f, t in zip(files, tex):
        Image.fromarray(t).save(os.path.join(out, f))
    print(f"{pid}: -> {out}  (ghép {len(used)}/{len(want)} bộ phận: {', '.join(used)})")
    return M


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    variants = [a.pop(a.index("--variant") + 1)] if "--variant" in a else list(sp.VARIANTS)
    a = [x for x in a if x != "--variant"]
    D, _ = sh.load_mesh(); M = None
    for v in variants:
        for p in a:
            M = merge(p, D, v, M)
