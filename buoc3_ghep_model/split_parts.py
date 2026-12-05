"""Tách từng bộ phận đã thay ra texture riêng (cỡ và vị trí UV y như texture gốc trong custom1), mỗi bộ phận một thư mục.

  py -3.11 split_parts.py 0035 0004 ...   -> Remove Crop/out_parts/<bộ phận>/<id>.png

Đọc work/<id>/ (bản nháp của swap_hair.py). Bước sau: merge_parts.py ghép các bộ phận vào custom1 -> out/<id>/. Mỗi ảnh chỉ giữ texel nằm trong tam giác mesh của các drawable thuộc bộ phận đó,
phần còn lại trong suốt.
"""
import json, os, shutil, sys
import cv2, numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swap_hair as sh  # noqa: E402

def get_parts():
    return {  # thư mục: các drawable
        "toc": [sh.HAIR_MAIN],
        "toc_mai": list(sh.HAIR_BANGS),
        "toc_sau": list(sh.HAIR_BACK),
        "da_mat": [sh.FACE],  # da mặt (đã vá trán), trừ vùng da quanh miệng (thuộc mieng_da)
        "long_trang": ["Sclera_L", "Sclera_R"],
        "trong_mat": ["Pupil_L", "Pupil_R"],
        "long_may": ["Eyebrow_L", "Eyebrow_R"],
        "long_mi": ["Eyelid_L", "Eyelid_R", "MN_L", "MN_R"],  # viền mắt trên + rèm mi khi nhắm mắt
        "mi_da": ["DA_L", "DA_R"],                    # mí da phủ xuống khi nhắm mắt (dataset_cut đổi về tông da quanh mắt)
        "mui": ["nose"],
        "mieng": ["Upper_lip", "Lower_lip"],          # đường môi
        "mieng_da": ["kep", "kep2"],                  # mảng da quanh miệng, nơi vẽ môi pixar (chung texel với da mặt)
        "khung_mat": [sh.FACE],                       # da mặt đã gọt khung hàm theo từng người (lấy từ work/<id>/khung_mat.png)
        "hoc_mat": [sh.FACE],                         # da mặt GỐC của rig, chỉ lấp mảng bóng hốc mắt to cũ (work/<id>/hoc_mat.png, EYE_STYLE dataset_cut)
    }


def get_recolor():
    return {"mau_da": sh.SKIN + sh.HAIR}


PARTS = get_parts()
EXCLUDE = {"da_mat": ["mieng_da"], "khung_mat": ["mieng_da"], "hoc_mat": ["mieng_da"]}  # texel dùng chung: trừ ra để bộ khác không dính miệng mới
PART_SRC = {"khung_mat": "khung_mat.png", "hoc_mat": "hoc_mat.png"}  # bộ phận lấy từ ảnh riêng trong work/<id>/ thay vì texture chung

RECOLOR = get_recolor()  # bộ phận không có ảnh riêng: merge_parts đổi màu da trên các drawable này theo out_parts/mau_da/<id>.json

VARIANTS = {  # thư mục kết quả: bộ phận được ghép (bộ phận khác giữ nguyên gốc custom2)
    "out": list(PARTS) + ["mau_da"],             # tất cả
    "out_toc": ["toc", "toc_mai", "toc_sau", "da_mat"],     # tóc + vá trán (tóc mới để lộ trán)
    "out_mat": ["long_trang", "trong_mat"],      # mắt
    "out_long_may": ["long_may"],                # lông mày
    "out_mi": ["long_mi"],                       # lông mi
    "out_mui": ["mui"],                          # mũi
    "out_mieng": ["mieng", "mieng_da"],          # miệng
    "out_khung_mat": ["khung_mat"],              # khung mặt (dáng hàm từng người)
    "out_mau_da": ["mau_da"],                    # màu da
    "out_giu_mat": ["toc", "toc_mai", "toc_sau", "long_may", "long_trang", "trong_mat", "long_mi", "mi_da", "hoc_mat"],  # tóc + lông mày + lòng trắng + tròng + viền mắt: da mặt, tay, mũi, miệng giữ rig gốc
    "out_giu_mat_va_tran": ["toc", "toc_mai", "toc_sau", "da_mat", "long_may", "long_trang", "trong_mat"],  # như out_giu_mat + vá trán (da_mat, không đổi màu da)
    "out_tuyen_chon": ["toc", "toc_mai", "toc_sau", "da_mat", "long_may", "long_trang", "trong_mat", "khung_mat", "mau_da"],  # + khung mặt, màu da (mi, mũi, miệng gốc)
}


def masks(D, size_of):
    """{bộ phận: [(chỉ số texture, mask texel), ...]}."""
    out = {}
    for part, names in get_parts().items():
        by_tex = {}
        for n in names:
            if n not in D:
                continue
            t = D[n]["tex"]
            if t not in by_tex:
                S = size_of[t]
                by_tex[t] = np.zeros((S, S), np.uint8)
            S = size_of[t]
            uv = sh.uvpx(D[n], S)
            for tri in D[n]["idx"]:
                pts = np.round(uv[tri] * 16).astype(np.int32)
                cv2.fillConvexPoly(by_tex[t], pts, 1, cv2.LINE_8, 4)
                cv2.polylines(by_tex[t], [pts], True, 1, 1, cv2.LINE_8, 4)  # như bake
        if by_tex:
            out[part] = [(t, m > 0) for t, m in sorted(by_tex.items())]
    for part, others in EXCLUDE.items():
        if part not in out:
            continue
        entries = {t: m.copy() for t, m in out[part]}
        for o in others:
            for t, om in out.get(o, []):
                if t in entries:
                    entries[t] = entries[t] & ~om
        out[part] = sorted(entries.items())
    return out


def split(pid, D, M=None):
    src = os.path.join(HERE, "work", pid)
    files = json.load(open(os.path.join(src, sh.MODEL_JSON), encoding="utf-8"))["FileReferences"]["Textures"]
    tex = [np.array(Image.open(os.path.join(src, f)).convert("RGBA")) for f in files]
    M = M or masks(D, [t.shape[0] for t in tex])
    for part, entries in M.items():
        sp_ = os.path.join(src, PART_SRC[part]) if part in PART_SRC else None
        if sp_ and not os.path.exists(sp_):
            continue
        d = os.path.join(HERE, "out_parts", part); os.makedirs(d, exist_ok=True)
        for t, m in entries:
            srcimg = np.array(Image.open(sp_).convert("RGBA")) if sp_ else tex[t]
            img = np.zeros_like(tex[t]); img[m] = srcimg[m]
            fname = f"{pid}.png" if len(entries) == 1 else f"{pid}_t{t}.png"
            Image.fromarray(img).save(os.path.join(d, fname))
    if os.path.exists(os.path.join(src, "mau_da.json")):  # màu da: sửa tay số rgb trong file này rồi chạy lại merge_parts
        d = os.path.join(HERE, "out_parts", "mau_da"); os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(src, "mau_da.json"), os.path.join(d, f"{pid}.json"))
    return M


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    D, _ = sh.load_mesh(); M = None
    for p in sys.argv[1:]:
        M = split(p, D, M)
        print(f"{p}: -> out_parts/{{{','.join(PARTS)}}}/{p}.png")
