"""Thay tóc của model Live2D có sẵn (custom1) bằng tóc pixar của một người.

  py -3.11 swap_hair.py 0035            -> Remove Crop/work/0035/ (bản nháp; luồng đủ: swap -> split_parts -> merge_parts -> make_cmo3)
  py -3.11 swap_hair.py 0035 --k 0.92   # k: độ to tóc so với tóc gốc (mặc định 0.82), chỉnh nếu hở trán/lệch
  py -3.11 swap_hair.py --rank          # xếp hạng tóc theo độ che vùng tóc gốc
  py -3.11 swap_hair.py 0035 --face     # thay thêm mắt (lòng trắng, tròng) và lông mày; mi/môi bật bằng SWAP_LASHES/SWAP_MOUTH

Cách làm:
1. Vá mặt: phần trán trước bị tóc gốc che (texture mặt ở đó bị hở góc và có vệt bóng tóc) được tô bằng màu da lấy
   ngay bên dưới, mép làm mềm. Chỉ trong mesh mặt và trong bề ngang của mặt.
2. Căn ảnh tóc pixar (khung 512) vào canvas model: bề ngang = k * tóc gốc, khớp đỉnh tóc, căn giữa.
3. Với từng tam giác mesh của các mảnh tóc, vẽ phần tóc pixar dưới tam giác đó vào đúng chỗ UV trên texture.
Phần texture khác giữ nguyên. mesh_custom1.json: đọc từ moc3 bằng Cubism Core (drawables: id, tex, pos, uv, idx).
"""
import json, os, shutil, sys
import cv2, numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
import rig_config  # noqa: E402

RIG = rig_config.get_rig()
RIG_NAME = RIG["name"]
SRC = RIG["src_path"]
MODEL_JSON = RIG["model_json"]
MESH = RIG["mesh_path"]
CMO3 = RIG["cmo3_path"]
PARTS = os.environ.get("PIXAR_PARTS") or os.path.join(HERE, "..", "ket_qua", "parts")  # khung 512 đầy đủ
RESULT = os.path.join(HERE, os.environ.get("RESULT_DIR", "result"))  # nơi ghi các bộ kết quả out*/ và anh_chup/
HAIR_MAIN = RIG["hair_main"]
HAIR_BANGS = list(RIG["hair_bangs"])
HAIR = list(RIG["hair"])  # các mảnh tóc của model (xem render có nhãn)
HAIR_BACK = list(RIG.get("hair_back", []))


def set_rig(name=None):
    """Đổi model rig đang dùng (finalrig | baseboy | basegirl) và đồng bộ lại biến toàn cục."""
    global RIG, RIG_NAME, SRC, MODEL_JSON, MESH, CMO3, HAIR_MAIN, HAIR_BANGS, HAIR, HAIR_BACK, _SKIN_REF
    RIG = rig_config.get_rig(name)
    RIG_NAME = RIG["name"]
    SRC = RIG["src_path"]
    MODEL_JSON = RIG["model_json"]
    MESH = RIG["mesh_path"]
    CMO3 = RIG["cmo3_path"]
    HAIR_MAIN = RIG["hair_main"]
    HAIR_BANGS = list(RIG["hair_bangs"])
    HAIR = list(RIG["hair"])
    HAIR_BACK = list(RIG.get("hair_back", []))
    _SKIN_REF = None
    return RIG
FACE = "face"
MOUTH_W = 1.1  # bề ngang miệng pixar = MOUTH_W * bề ngang đường môi chibi
HAIR_DY = 0.2        # kéo tóc xuống, tính theo chiều cao tóc (0.15 = 15%); --dy ghi đè
TOP_PAD = 120        # số hàng thêm phía trên ảnh tóc pixar để dựng lại đỉnh bị cắt
DOME = 0.18          # độ cao vòm đỉnh = DOME * bề ngang đoạn bị cắt phẳng
HAIR_SMOOTH = 2    # số lần làm mịn tóc pixar (0 = giữ nguyên ảnh)
SWAP_LASHES = True   # --face: thay mi trên bằng mi pixar (bộ out_mi); chọn bộ phận nào vào model là việc của merge_parts
SWAP_MOUTH = True    # --face: thay môi bằng môi pixar (bộ out_mieng)
SWAP_NOSE = True     # --face: thay mũi bằng mũi pixar (bộ out_mui)
SKIN = ["face", "Neck", "body", "nose", "ear_L", "ear_R", "kep", "kep2", "DA_L", "DA_R"] + [
    f"{n}_{s}" for s in "LR" for n in ("Upper_arm", "Forearm", "Thumb", "finger_1", "finger_2", "finger_3", "finger_4", "Thigh", "Calf", "Foot")
] + ["Hand_L2", "Hand_R"]  # drawable da (đổi màu da); DA = mí khi nhắm mắt
SKIN_MIX = 1.0       # mức đổi màu da về màu da pixar (0 = giữ da model, 1 = đủ)
KEEP_FACE = True     # True: giữ nguyên khung mặt model gốc (không gọt theo ảnh), tóc phải co lại cho vừa; --doi-mat: gọt khung mặt như cũ
FACE_SHAPE = "auto"  # khung mặt: auto (theo dáng hàm từng người) hoặc một kiểu trong SHAPES; --shape ghi đè
SHAPES = {  # bề ngang hàm nhân (1 + a*t + b*t^2), t = 0 ngang tai -> 1 ở cằm; c = độ dài cằm. Nới rộng bị giới hạn bởi lưới mặt (~18 px)
    "thon": (-0.12, 0.0, 1.0), "nhon": (0.0, -0.30, 1.10), "tron": (0.10, -0.06, 0.92),
    "bau": (0.18, -0.12, 0.95), "vuong": (0.10, 0.08, 0.97),
}
EYE_STYLE = os.environ.get("EYE_STYLE", "goc")    # goc: giữ lòng trắng + tròng nét vẽ của model, chỉ đổi màu tròng theo mắt pixar; pixar: dán lòng trắng + tròng pixar
HAIR_STYLE = os.environ.get("HAIR_STYLE", "tuan")  # tuan: xử lý tóc của Tuấn (tuan_hair.py, atlas_baker._bake_hair_sheet), gỡ tóc mẫu. Biến môi trường HAIR_STYLE=pixar|mau để đổi. mau: giữ dáng tóc vẽ tay của model, chỉ đổi màu theo tóc pixar (như bản của Tuấn); pixar: dán tóc pixar (dáng tóc từng người)
BROW_STYLE = "pixar"  # mau: giữ hình lông mày của model, chỉ đổi màu; pixar: dán lông mày pixar
CATCH = (0.2, -0.52, 0.33)  # chấm sáng tròng mắt (dx, dy, bán kính) theo bán kính tròng, đo trên model gốc; dx>0 lệch về phía mũi (2 mắt đối xứng), dy<0 lệch lên; --catch dx,dy,r


def load_mesh():
    m = json.load(open(MESH, encoding="utf-8")); c = m["canvas"]
    D = {}
    for d in m["drawables"]:
        p = np.array(d["pos"], np.float32).reshape(-1, 2)
        D[d["id"]] = dict(tex=d["tex"], order=d["order"], idx=np.array(d["idx"]).reshape(-1, 3), uv=np.array(d["uv"], np.float32).reshape(-1, 2),
                          xy=np.stack([p[:, 0] * c["PixelsPerUnit"] + c["CanvasOriginX"], c["CanvasOriginY"] - p[:, 1] * c["PixelsPerUnit"]], 1))
    return D, (int(c["CanvasWidth"]), int(c["CanvasHeight"]))


def load_textures():
    mj = json.load(open(os.path.join(SRC, MODEL_JSON), encoding="utf-8"))
    files = mj["FileReferences"]["Textures"]
    texs = [np.array(Image.open(os.path.join(SRC, f)).convert("RGBA"), np.float32) for f in files]
    for t in texs:
        t[..., :3] *= t[..., 3:] / 255  # premultiply: mép không viền đen
    D, _ = load_mesh()
    return files, [upscale_page(t, hair_page_scale(t.shape[0], i, D)) for i, t in enumerate(texs)]


TEX_TARGET = 2048  # trang texture chứa tóc được nâng lên cỡ này (UV là toạ độ 0-1 nên mesh/UV không đổi); 0 = tắt. Thử 2048: chỉ nét hơn chút, file nặng, tóc vẫn lệch Pixar vì mesh


def hair_page_scale(S, ti, D):
    """Hệ số phóng của trang texture ti (cỡ S): chỉ các trang có drawable tóc."""
    return max(1, TEX_TARGET // S) if ti in {D[n]["tex"] for n in (HAIR + HAIR_BACK) if n in D} else 1


def upscale_page(t, g):
    """Phóng trang texture (premultiplied float RGBA) g lần, nội suy bicubic."""
    return t if g == 1 else np.clip(cv2.resize(t, (t.shape[1] * g, t.shape[0] * g), interpolation=cv2.INTER_CUBIC), 0, 255)


def uvpx(d, S):
    return np.stack([d["uv"][:, 0] * S, (1 - d["uv"][:, 1]) * S], 1)


def bbox_alpha(im):
    ys, xs = np.nonzero(im[..., 3] > 128); return xs.min(), ys.min(), xs.max(), ys.max()


def tri_box(q, lim):
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, lim)
    return x0, y0, x1, y1


def render(D, texs, names, size):
    """Vẽ các drawable lên canvas (texture -> canvas theo tam giác), RGBA premultiplied. Trả thêm mask vùng mesh.
    Nhiều drawable: mỗi cái vẽ riêng rồi trộn (over) theo thứ tự vẽ của model, như Live2D (ghi đè thì mảng trong suốt của
    drawable trên xoá mất drawable dưới)."""
    W, H = size; out = np.zeros((H, W, 4), np.float32); mesh = np.zeros((H, W), np.uint8)
    for name in sorted(names, key=lambda n: D[n].get("order", 0)):
        d = D[name]; t = texs[d["tex"]]; src = uvpx(d, t.shape[0])
        lay = out if len(names) == 1 else np.zeros((H, W, 4), np.float32)
        for tri in d["idx"]:
            q = d["xy"][tri]; x0, y0, x1, y1 = tri_box(q, (W, H))
            if x1 <= x0 or y1 <= y0:
                continue
            A = cv2.getAffineTransform(src[tri].astype(np.float32), (q - [x0, y0]).astype(np.float32))
            patch = cv2.warpAffine(t, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
            m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(m, np.round(q - [x0, y0]).astype(np.int32), 1)
            m = m.astype(bool); lay[y0:y1, x0:x1][m] = patch[m]; mesh[y0:y1, x0:x1][m] = 1
        if lay is not out:
            out = lay + out * (1 - lay[..., 3:] / 255)
    return out, mesh


def bake(canvas, D, texs, names, only=None):
    """Canvas -> texture theo tam giác của các drawable. only: mask canvas, chỉ ghi texel nào rơi vào mask đó."""
    for name in names:
        d = D[name]; tex = texs[d["tex"]]; S = tex.shape[0]; dst = uvpx(d, S)
        for tri in d["idx"]:
            s, q = d["xy"][tri], dst[tri]; x0, y0, x1, y1 = tri_box(q, S)
            if x1 <= x0 or y1 <= y0:
                continue
            A = cv2.getAffineTransform(s.astype(np.float32), (q - [x0, y0]).astype(np.float32))
            patch = cv2.warpAffine(canvas, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            pts = np.round((q - [x0, y0]) * 16).astype(np.int32)
            cv2.fillConvexPoly(m, pts, 1, cv2.LINE_8, 4); cv2.polylines(m, [pts], True, 1, 1, cv2.LINE_8, 4)  # phủ cả cạnh, không hở khe
            m = m.astype(bool)
            if only is not None:
                m &= cv2.warpAffine(only, A, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            tex[y0:y1, x0:x1][m] = patch[m]


def patch_face(D, texs, old_a, size):
    """Tô da phần trán trước bị tóc gốc che: P = (mỗi cột, từ trên xuống tới mép dưới tóc gốc) ∩ mesh mặt ∩ bề ngang mặt.
    Lấy theo cột để lấp cả khe giữa các sợi mái (ở đó texture mặt còn vệt bóng tóc)."""
    face, mesh = render(D, texs, [FACE], size)
    fa = face[..., 3] > 128
    xs = np.nonzero(fa.any(0))[0]
    H = old_a.shape[0]; hair = old_a > 128
    bottom = np.where(hair.any(0), H - 1 - np.argmax(hair[::-1], 0), -1)  # hàng thấp nhất có tóc gốc, theo cột
    bottom = cv2.dilate(bottom.astype(np.float32)[None], np.ones((1, 41), np.uint8))[0]  # lấp răng cưa của mái cũ
    bottom = cv2.GaussianBlur(bottom[None], (0, 0), 15)[0].astype(int) + 4  # mép vá thành đường cong trơn
    head = (np.arange(H)[:, None] <= bottom[None, :]); head[:, :xs.min()] = False; head[:, xs.max() + 1:] = False
    P = head & (mesh > 0)
    # màu da: dải 15-45 px dưới mép vá, 40% giữa mặt (chỗ da sáng phía trên lông mày)
    cx = np.arange(int(xs.min() + 0.3 * (xs.max() - xs.min())), int(xs.min() + 0.7 * (xs.max() - xs.min())))
    ref = np.zeros_like(fa)
    for x in cx:
        ref[bottom[x] + 15:bottom[x] + 90, x] = True
    ref &= fa
    if not ref.any():  # fallback nếu tóc gốc che quá sâu: lấy vùng giữa mặt
        ys_fa = np.nonzero(fa.any(1))[0]
        y_mid = int(ys_fa.min() + 0.55 * (ys_fa.max() - ys_fa.min()))
        ref[y_mid - 30:y_mid + 30, cx.min():cx.max() + 1] = True
        ref &= fa
    skin = np.median(face[ref][:, :3] / np.maximum(face[ref][:, 3:], 1e-6), 0)  # màu da trung vị (fallback)
    # Tính màu da theo từng cột từ dải ref ngay dưới mép vá để giữ chuyển sắc sáng-tối tự nhiên từ giữa trán ra thái dương
    col_rgb = np.tile(skin, (size[0], 1)).astype(np.float32)
    col_ok = np.zeros(size[0], dtype=bool)
    for x in np.nonzero(ref.any(0))[0]:
        ys_r = ref[:, x]
        col_rgb[x] = np.median(face[ys_r, x, :3] / np.maximum(face[ys_r, x, 3:], 1e-6), 0)
        col_ok[x] = True
    if col_ok.any():
        xs_ok = np.nonzero(col_ok)[0]
        all_x = np.arange(size[0])
        for c in range(3):
            col_rgb[:, c] = np.interp(all_x, xs_ok, col_rgb[xs_ok, c])
        col_rgb = cv2.GaussianBlur(col_rgb[None, :, :], (51, 1), 18.0)[0]
    w = np.clip(cv2.GaussianBlur(P.astype(np.float32), (0, 0), 20) * 2, 0, 1)[..., None]  # trong P = 1, mờ dần ~40 px ra da bên dưới
    w = w * (mesh > 0)[..., None]
    fill = np.concatenate([skin * 255, [255]]).astype(np.float32)  # alpha 255 nên premultiplied = như cũ
    fill_grad = np.empty_like(face)
    fill_grad[..., :3] = (col_rgb[None, :, :] * 255.0)
    fill_grad[..., 3] = 255.0
    patched = face * (1 - w) + fill_grad * w
    bake(patched, D, texs, [FACE], only=(w[..., 0] > 0.004).astype(np.uint8))
    return fill, patched[..., 3] > 128  # màu da, mặt sau khi vá (để lấp khe giữa mặt và tóc mới)


def skin_under(fill, face_a, hair_a):
    """Lớp da lót dưới tóc: lấp các khe bị tóc mới + mặt bao kín (khe trắng ở chân tóc, góc trán ngoài mesh mặt).
    Khoảng trống thông ra ngoài (trên đỉnh đầu, hai bên) không lấp. Lấn vào mặt 3 px cho khỏi lộ đường nối."""
    solid = ((hair_a > 128) | face_a).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # nối các chỗ tóc chạm mặt gần sát
    flood = solid.copy(); cv2.floodFill(flood, np.zeros((solid.shape[0] + 2, solid.shape[1] + 2), np.uint8), (0, 0), 1)
    holes = (flood == 0) | (solid & ~face_a.astype(bool) & (hair_a <= 128)).astype(bool)  # khe kín + chỗ phép nối vừa lấp
    holes = cv2.dilate(holes.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return fill * cv2.GaussianBlur(holes.astype(np.float32), (0, 0), 2)[..., None]


def place(hair, old_a, k, dy=None):
    """Ma trận 2x3 đưa khung pixar 512 -> canvas: bề ngang tóc pixar = k * bề ngang tóc gốc, khớp đỉnh tóc, căn giữa.
    k < 1 thu tóc lại cho lỗ mặt của tóc pixar ôm sát trán chibi (trán model hẹp hơn lỗ mặt của tóc pixar)."""
    dy = HAIR_DY if dy is None else dy
    tp = int(round(TOP_PAD * hair.shape[1] / 512))  # ảnh tóc phóng to (SR) thì TOP_PAD tăng theo
    x0, y0, x1, y1 = bbox_alpha(hair[tp:]); y0 += tp; y1 += tp  # căn theo khung gốc, không tính vòm dựng thêm
    ys, xs = np.nonzero(old_a > 128); X0, Y0, X1 = xs.min(), ys.min(), xs.max()
    s = k * (X1 - X0) / (x1 - x0)
    tx, ty = (X0 + X1) / 2 - s * (x0 + x1) / 2, Y0 - s * y0 + dy * s * (y1 - y0)  # dy: kéo tóc xuống
    return np.float32([[s, 0, tx], [0, s, ty]])


FEAT_PLACE = True  # căn tóc theo mắt/mặt (place_features), giữ nguyên dáng tóc pixar. False: căn theo bề ngang tóc gốc rồi nắn (fit_hair + fit_sides + trim_low_hair)


def place_features(hair, pid, old_a, D, face_mesh):
    """Căn tóc pixar vào model theo mắt và mặt, giữ nguyên dáng tóc: đường mắt pixar -> đường mắt model, đỉnh tóc pixar -> đỉnh tóc gốc
    của model (nên mái tóc chạm cùng chỗ so với mắt/lông mày như ảnh pixar), bề ngang theo bề ngang mặt ngang mắt. Co giãn khác nhau theo x, y."""
    f = hair.shape[1] / 512; tp = int(round(TOP_PAD * f))            # ảnh tóc: x = x_pixar * f, y = y_pixar * f + tp
    lm = landmarks(pid)
    eyes = lm[[33, 133, 362, 263]]; eye_y_p = (eyes[:, 1].mean() * f + tp); cx_p = eyes[:, 0].mean() * f
    w_p = (lm[454, 0] - lm[234, 0]) * f                               # bề ngang mặt pixar ngang mắt (thái dương hai bên)
    crown_p = np.nonzero((hair[..., 3] > 128).any(1))[0].min()
    scl = np.concatenate([D["Sclera_L"]["xy"], D["Sclera_R"]["xy"]])
    eye_y_m, cx_m = scl[:, 1].mean(), scl[:, 0].mean()
    xs = np.nonzero(face_mesh[int(eye_y_m)] > 0)[0]; w_m = xs.max() - xs.min()
    crown_m = np.nonzero((old_a > 128).any(1))[0].min()
    sx = w_m / w_p; sy = (eye_y_m - crown_m) / (eye_y_p - crown_p)
    print(f"  căn theo mặt: sx={sx:.2f} sy={sy:.2f} (mặt model {w_m:.0f}px / pixar {w_p:.0f}px)", flush=True)
    return np.float32([[sx, 0, cx_m - sx * cx_p], [0, sy, eye_y_m - sy * eye_y_p]])


FIT_K = np.arange(0.78, 1.01, 0.04)        # các cỡ tóc thử khi tự căn
FIT_DY = (0.1, 0.15, 0.2, 0.25, 0.3)       # các mức kéo xuống thử khi tự căn
QC_COVER, QC_CUT = 0.5, 0.03               # cảnh báo khi tóc phủ < 50% vùng tóc gốc hoặc > 3% tóc rơi ra ngoài lưới


def fit_hair(hair, old_a, hair_mesh, face_mesh, size):
    """Tự chọn (k, dy) cho từng người: tóc phủ nhiều vùng tóc gốc nhất, ít rơi ra ngoài lưới tóc, không che xuống mặt
    (phần mặt mà tóc gốc không che: mắt, lông mày). Trả (k, dy, phủ, cắt)."""
    old = old_a > 128; out = hair_mesh == 0; face = (face_mesh > 0) & ~old; best = None
    for k in FIT_K:
        for dy in FIT_DY:
            a = cv2.warpAffine(hair[..., 3], place(hair, old_a, k, dy), size) > 128; n = max(a.sum(), 1)
            cov, cut, over = (a & old).sum() / old.sum(), (a & out).sum() / n, (a & face).sum() / n
            score = cov - 3 * cut - 2 * over
            if best is None or score > best[0]:
                best = (score, float(k), dy, cov, cut)
    return best[1:]


SQUEEZE_MESH = False  # True: nén đuôi tóc thòng ra dưới mép lưới (squeeze_into_mesh). Tắt vì nén theo từng cột để lại ô vuông/bậc thang ở mái (model 9004)


def squeeze_into_mesh(canvas, hair_mesh, band=80):
    """Tóc thòng ra dưới mép lưới tóc (mép gấp khúc theo mái cũ) thì bị cắt thẳng: thay vào đó nén dải tóc cuối cột
    (band px) lên cho đầu tóc vừa chạm mép lưới. Cột không thòng ra giữ nguyên."""
    H, W = canvas.shape[:2]; a = canvas[..., 3] > 128; me = hair_mesh > 0
    mapx = np.tile(np.arange(W, dtype=np.float32), (H, 1)); mapy = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    rows = np.arange(H)
    for x in np.nonzero(a.any(0) & me.any(0))[0]:
        mb = rows[me[:, x]].max(); hb = rows[a[:, x]].max() + 4  # đáy lưới, đáy tóc (+ viền mờ)
        if hb <= mb:
            continue
        y0 = max(rows[a[:, x]].min(), mb - band)
        ys = np.arange(y0, mb + 1); mapy[y0:mb + 1, x] = y0 + (ys - y0) * (hb - y0) / max(mb - y0, 1); mapy[mb + 1:, x] = -1
    return cv2.remap(canvas, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


FIT_SIDES = True  # nắn tóc cho phủ kín vùng tóc gốc (fit_sides); False = như cũ, chỉ phóng đều
FIT_C0, FIT_C1 = 0.0, 0.25  # vùng kéo tóc xuống theo nửa bề ngang mặt: 0 trong c0, đủ ngoài c1 (0, 0 = kéo đều cả mái)


FIT_MAXS = 1.8  # dải tóc được giãn tối đa FIT_MAXS lần (giãn hơn nữa thì vân tóc bị nhòe)
HAIR_FALLBACK_COV = 0.50  # tóc pixar (đã nắn) phủ dưới mức này vùng tóc mẫu -> lót tóc mẫu đổi màu bên dưới
HAIR_MIN_PX = 500  # hair.png ít hơn số pixel này coi như không có tóc (hói / tách hỏng)
HAIR_DEFAULT_RGB = (45, 35, 30)  # màu tóc khi không có cả tóc lẫn lông mày
UNDER_BLUR, UNDER_SHADE = 10, 1.0  # tóc lót: làm mờ (px) cho mất vân sợi, nhân độ sáng (tóc phía sau trong bóng)
FACE_GAP = 35  # khe giữa tóc và mép mặt hẹp hơn số px này (ngoài mặt) -> tô màu tóc
EDGE_BAND = 10  # kiểu tóc tuan: bề rộng (px) dải viền mép mặt ở thái dương được phủ da mịn, che nếp viền tối của mặt model
GAP_HAIR_DIST = 12  # kiểu tóc tuan: chỉ lấp khe hẹp sát tóc (<= 12 px) bằng vân tóc; không vẽ mảng da giả lên mesh tóc


def _hair_mask(alpha, largest=True):
    """Mặt nạ tóc để đo mép: bỏ chấm vụn (mở 5 px); largest: chỉ giữ mảng lớn nhất (tóc pixar; tóc model gồm nhiều mảnh thì không)."""
    m = cv2.morphologyEx((alpha > 128).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if not largest:
        return m > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else m > 0


def _smooth_field(D, M, sx, sy):
    """Làm trơn trường dịch chuyển D (chỉ tin ở M) bằng tích chập chuẩn hoá: trơn mà không bị kéo về 0 ở mép."""
    num = cv2.GaussianBlur(D * M, (0, 0), sx, sigmaY=sy); den = cv2.GaussianBlur(M, (0, 0), sx, sigmaY=sy)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0).astype(np.float32)


def fit_sides(canvas, old_a, face_mesh, edge=0.3, sigma=15):
    """Tóc pixar phóng đều vẫn hẹp và ngắn hơn đầu chibi -> hở thái dương/trán. Uốn mềm (không bao giờ thu):
    1) ngang: dải ngoài cùng (edge * bề ngang tóc) mỗi bên giãn ra tới mép tóc gốc;
    2) dọc: dải đuôi tóc (35% chiều cao cột) giãn xuống tới mép dưới tóc gốc; mức kéo theo khoảng cách tới giữa mặt
       (0 trong FIT_C0, đủ ngoài FIT_C1 nửa bề ngang mặt).
    Độ dịch tính theo từng hàng/cột rồi làm trơn cả trường dịch chuyển (2D), nên tóc được uốn liền, không thành sọc."""
    H, W = canvas.shape[:2]; o = _hair_mask(old_a, largest=False)
    fx = np.nonzero((face_mesh > 0).any(0))[0]; cx, hw = (fx.min() + fx.max()) / 2, (fx.max() - fx.min()) / 2
    gx = np.tile(np.arange(W, dtype=np.float32), (H, 1)); gy = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    sm1 = lambda v: cv2.GaussianBlur(np.asarray(v, np.float32)[None], (0, 0), sigma)[0]
    # 1) ngang
    a = _hair_mask(canvas[..., 3]); rows = np.nonzero(a.any(1) & o.any(1))[0]
    if len(rows):
        L = sm1([np.argmax(a[y]) for y in rows]); R = sm1([W - 1 - np.argmax(a[y, ::-1]) for y in rows])
        Lo = sm1([np.argmax(o[y]) for y in rows]); Ro = sm1([W - 1 - np.argmax(o[y, ::-1]) for y in rows])
        D = np.zeros((H, W), np.float32); M = np.zeros((H, W), np.float32); xs = np.arange(W, dtype=np.float32)
        for y, l, r, lo, ro in zip(rows, L, R, Lo, Ro):
            b = edge * (r - l)
            tl = max(min(l, lo), l - b * (FIT_MAXS - 1)); tr = min(max(r, ro), r + b * (FIT_MAXS - 1))
            src = xs.copy()
            m = (xs >= tl) & (xs <= l + b); src[m] = l + (xs[m] - tl) * b / max(l + b - tl, 1e-3)
            m = (xs >= r - b) & (xs <= tr); src[m] = (r - b) + (xs[m] - (r - b)) * b / max(tr - (r - b), 1e-3)
            src[xs < tl] = xs[xs < tl] + (l - tl); src[xs > tr] = xs[xs > tr] - (tr - r)  # ngoài tóc: dịch theo mép
            D[y] = src - xs; M[y] = 1
        canvas = cv2.remap(canvas, gx + _smooth_field(D, M, 4, sigma), gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # 2) dọc
    a = _hair_mask(canvas[..., 3]); cols = np.nonzero(a.any(0) & o.any(0))[0]
    if len(cols):
        hb = np.array([H - 1 - np.argmax(a[::-1, x]) for x in cols], np.float32); ht = np.array([np.argmax(a[:, x]) for x in cols], np.float32)
        ob = np.array([H - 1 - np.argmax(o[::-1, x]) for x in cols], np.float32)
        w = np.clip((np.abs(cols - cx) / hw - FIT_C0) / max(FIT_C1 - FIT_C0, 1e-3), 0, 1)
        hb, ht = sm1(hb), sm1(ht); tb = sm1(hb + w * np.maximum(ob - hb, 0))
        D = np.zeros((H, W), np.float32); M = np.zeros((H, W), np.float32); ys = np.arange(H, dtype=np.float32)
        for x, b, t, top in zip(cols, hb, tb, ht):
            y0 = max(top, b - 0.35 * (b - top)); t = min(max(t, b), b + (b - y0) * (FIT_MAXS - 1))
            src = ys.copy()
            m = (ys >= y0) & (ys <= t); src[m] = y0 + (ys[m] - y0) * (b - y0) / max(t - y0, 1e-3)
            src[ys > t] = ys[ys > t] - (t - b)
            D[:, x] = src - ys; M[:, x] = 1
        canvas = cv2.remap(canvas, gx, gy + _smooth_field(D, M, sigma, 4), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return canvas


LOW_MARGIN = 100     # vùng thấp = từ (đỉnh lòng trắng mắt - LOW_MARGIN) trở xuống (~ ngang lông mày)
LOW_MIN_AREA = 1500  # mảnh tóc lẻ nhỏ hơn số pixel này trong vùng thấp thì bỏ


def trim_low_hair(canvas, old_a, D, texs, size):
    """Tóc dài rủ cạnh má bị mép răng cưa của mesh tóc cắt thành mảnh vụn sát mắt. Từ ngang mắt trở xuống chỉ giữ tóc
    trong dáng tóc vẽ tay của model (mép mượt, viền mềm), rồi bỏ các mảnh lẻ nhỏ còn sót ở vùng đó."""
    _, eyes = render(D, texs, ["Sclera_L", "Sclera_R"], size)
    y0 = max(int(np.nonzero(eyes.any(1))[0].min()) - LOW_MARGIN, 0)
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    m = cv2.morphologyEx((old_a > 128).astype(np.uint8), cv2.MORPH_CLOSE, ell(61))  # lấp khuyết chữ nhật của dáng tóc mẫu (không thì tóc mới bị cắt thành ô vuông)
    keep = cv2.GaussianBlur(cv2.dilate(m, ell(21)).astype(np.float32), (0, 0), 6)
    ramp = np.clip((np.arange(canvas.shape[0], dtype=np.float32) - y0) / 20, 0, 1)[:, None]  # chuyển dần trong 20 px
    canvas = canvas * (1 - ramp * (1 - keep))[..., None]
    a = (canvas[..., 3] > 128).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(a)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < LOW_MIN_AREA and st[i, cv2.CC_STAT_TOP] >= y0 - 10:
            canvas[lab == i] = 0
    return canvas


GAP_K, GAP_HOLE = 15, 3000  # khe hẹp hơn GAP_K px và lỗ kín nhỏ hơn GAP_HOLE px trong tóc -> lấp màu tóc


def fill_hair_gaps(canvas):
    """Khe hẹp giữa các lọn (vd giữa lọn mái và tóc chính) và lỗ thủng nhỏ trong tóc lộ da/viền texture bên dưới thành vệt.
    Lấp bằng màu tóc xung quanh (canvas premultiplied). Khe rộng (trán giữa các lọn mái) không bị đụng."""
    a = canvas[..., 3] > 128
    closed = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GAP_K, GAP_K))) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((~closed).astype(np.uint8))
    H, W = a.shape
    for i in range(1, n):  # lỗ kín: không chạm mép ảnh, nhỏ
        x, y, w, h, area = st[i]
        if area < GAP_HOLE and x > 0 and y > 0 and x + w < W and y + h < H:
            closed |= lab == i
    return paint_hair_color(canvas, closed & ~a)


def inpaint_hair(canvas, mask, radius=9):
    """Lấp vùng mask bằng vân tóc kề bên (inpaint Telea chỉ từ các pixel tóc đặc), alpha đủ. canvas premultiplied.
    Khác paint_hair_color (một màu trung bình, nhìn như miếng bìa): vân sợi tóc chạy tiếp vào chỗ lấp."""
    if not mask.any():
        return canvas
    H, W = mask.shape; ys, xs = np.nonzero(mask); p = 4 * radius
    y0, y1, x0, x1 = max(ys.min() - p, 0), min(ys.max() + p + 1, H), max(xs.min() - p, 0), min(xs.max() + p + 1, W)
    sub = canvas[y0:y1, x0:x1]; a = sub[..., 3:] / 255
    rgb = np.clip(np.where(a > 0.5, sub[..., :3] / np.maximum(a, 1e-6), 0), 0, 255).astype(np.uint8)
    known = sub[..., 3] > 200  # chỉ lấy màu từ tóc đặc: chỗ trống/nền không được kéo vào
    fillc = cv2.inpaint(rgb, (~known).astype(np.uint8), radius, cv2.INPAINT_TELEA).astype(np.float32)
    m = mask[y0:y1, x0:x1]
    soft = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5) * 2 - 0.5, 0, 1)  # mép vùng lấp mềm, không răng cưa theo mép mesh
    soft = np.maximum(soft, sub[..., 3] / 255) * m
    sub[m] = np.concatenate([fillc[m] * soft[m][:, None], soft[m][:, None] * 255], 1)
    return canvas


def paint_hair_color(canvas, mask):
    """Tô vùng mask bằng màu tóc quanh đó (trung bình mờ của các pixel tóc đặc), alpha đủ. canvas premultiplied."""
    if not mask.any():
        return canvas
    a = canvas[..., 3] > 128
    den = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 6)[..., None]
    near = cv2.GaussianBlur(canvas * a[..., None], (0, 0), 6) / np.maximum(den, 1e-6)
    canvas[mask] = near[mask] * 255 / np.maximum(near[mask][:, 3:], 1e-6)
    return canvas


def rebuild_top(hair):
    """Ảnh tóc pixar hay bị cắt phẳng ở mép trên khung 512 (đỉnh đầu nằm ngoài ảnh). Thêm TOP_PAD hàng phía trên rồi vẽ
    đỉnh thành vòm (nửa elip cao DOME * bề ngang đoạn cắt, tựa vào đường viền tóc cũ hai bên đoạn cắt). Cột nào nằm dưới
    vòm thì kéo giãn dải tóc sát đỉnh của cột đó lên chạm vòm, để vân tóc liền. Ảnh không bị cắt chỉ được thêm hàng trống."""
    H, W = hair.shape[:2]
    TOP_PAD = int(round(globals()["TOP_PAD"] * W / 512))  # ảnh tóc phóng to (SR) thì TOP_PAD tăng theo
    out = np.zeros((H + TOP_PAD, W, 4), np.uint8); out[TOP_PAD:] = hair
    a = hair[..., 3] > 128
    cut = np.nonzero(a[:2].any(0))[0]
    if len(cut) < 4:
        return out
    c0, c1 = cut.min(), cut.max()
    top = np.where(a.any(0), np.argmax(a, 0), H)  # đỉnh hiện tại theo cột
    band = int(0.25 * (np.nonzero(a.any(1))[0].max()))  # dải sát đỉnh được kéo giãn (1/4 chiều cao tóc)
    # vòm: tựa vào đường viền cũ ở 2 điểm cách đoạn cắt m cột, đỉnh vòm cao h trên mép khung
    m = int(0.2 * (c1 - c0)) + 2
    xl, xr = max(c0 - m, 0), min(c1 + m, W - 1)
    while xl < c0 and top[xl] >= H: xl += 1
    while xr > c1 and top[xr] >= H: xr -= 1
    yl, yr = float(top[xl]), float(top[xr])
    h = min(DOME * (c1 - c0), TOP_PAD - 2)
    cx, R = (xl + xr) / 2, (xr - xl) / 2 + 1e-6
    for x in range(xl, xr + 1):
        base = yl + (yr - yl) * (x - xl) / max(xr - xl, 1)  # đường thẳng nối 2 điểm tựa
        dome = base - (base + h) * np.sqrt(max(0.0, 1 - ((x - cx) / R) ** 2))  # toạ độ ảnh gốc, âm = trên khung
        t0 = float(top[x])
        if t0 >= H or dome >= t0 - 0.5:
            continue
        col = hair[:, x].astype(np.float32)
        new_top = TOP_PAD + dome; end = int(TOP_PAD + t0 + band)
        y_start = int(np.ceil(new_top)); ys = np.arange(y_start, end)
        src_y = t0 + (ys - new_top) * band / (end - new_top)  # dải đích [new_top, end) <- dải gốc [t0, t0 + band)
        band_ = np.arange(H)
        for c in range(4):
            out[y_start:end, x, c] = np.clip(np.interp(src_y, band_, col[:, c]), 0, 255)
        frac = y_start - new_top  # mép trên chống răng cưa: pixel ngay trên vòm lấy alpha theo phần lẻ
        if y_start - 1 >= 0 and frac > 0:
            out[y_start - 1, x] = out[y_start, x]; out[y_start - 1, x, 3] = int(out[y_start, x, 3] * frac)
    return out


def load_hair(pid):
    hair = rebuild_top(np.array(Image.open(os.path.join(PARTS, pid, "hair.png")).convert("RGBA"))); f = 1
    # mép tóc (nửa trong suốt) còn dính màu nền ảnh gốc -> viền sáng: lấy màu tóc đặc gần nhất cho các pixel mép
    solid = (hair[..., 3] > 230).astype(np.float32)
    den = cv2.GaussianBlur(solid, (0, 0), 3 * f)[..., None]
    near = cv2.GaussianBlur(hair[..., :3].astype(np.float32) * solid[..., None], (0, 0), 3 * f) / np.maximum(den, 1e-6)
    edge = (hair[..., 3] <= 230) & (den[..., 0] > 1e-3)
    hair[..., :3][edge] = np.clip(near[edge], 0, 255).astype(np.uint8)
    for _ in range(HAIR_SMOOTH):  # làm mịn giữ mép: bớt sợi li ti cho giống nét vẽ tay của model
        hair[..., :3] = cv2.bilateralFilter(hair[..., :3], 9, 40, 7 * f)
    hair = hair.astype(np.float32); hair[..., :3] *= hair[..., 3:] / 255
    return hair


def part(pid, name):
    p = os.path.join(PARTS, pid, name + ".png")
    if not os.path.exists(p):
        return None
    a = np.array(Image.open(p).convert("RGBA"), np.float32); a[..., :3] *= a[..., 3:] / 255
    return a


def drop_specks(im, frac=0.05):
    """Bỏ các đốm lạc: giữ thành phần liên thông có diện tích >= frac * thành phần lớn nhất."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((im[..., 3] > 40).astype(np.uint8))
    if n <= 2:
        return im
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = np.isin(lab, [j for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= frac * big])
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # giữ cả viền mờ quanh nét
    out = im.copy(); out[~keep] = 0
    return out


def split_lr(im):
    """Ảnh có 2 nửa (eyes/brows) -> (nửa trái ảnh, nửa phải ảnh), cắt ở cột trống giữa hai bên."""
    cols = im[..., 3].sum(0); x0, _, x1, _ = bbox_alpha(im)
    mid = x0 + (x1 - x0) // 4 + int(np.argmin(cols[x0 + (x1 - x0) // 4: x1 - (x1 - x0) // 4]))
    L, R = im.copy(), im.copy(); L[:, mid:] = 0; R[:, :mid] = 0
    return L, R


def split_mouth(im):
    """Miệng -> (môi trên, môi dưới), cắt ở hàng tối nhất (khe môi) quanh giữa miệng."""
    x0, y0, x1, y1 = bbox_alpha(im)
    a = im[y0:y1 + 1, x0:x1 + 1]; lum = a[..., :3].sum(2) / np.maximum(a[..., 3], 1)
    rows = np.where(a[..., 3].sum(1) > 0, lum.mean(1), 1e9)
    q = (y1 - y0) // 4; seam = y0 + q + int(np.argmin(rows[q: len(rows) - q]))
    U, Lo = im.copy(), im.copy(); U[seam:] = 0; Lo[:seam] = 0
    return U, Lo


BROW_THICK = (0.85, 1.15)  # độ dày lông mày so với nét vẽ của model: theo độ rậm lông mày pixar, trong khoảng này (dải mesh hẹp)


def make_brow(pid, D, texs, size):
    """Lông mày đối xứng, đúng dáng chibi, màu/vân của người đó -> canvas premultiplied cho Eyebrow_L.
    Hai mesh lông mày dùng chung texel nên chỉ làm một: trung bình lông mày trái và phải (lật gương) của ảnh pixar, bỏ viền
    sáng ở mép (màu nền dính khi tách), rồi uốn theo đường cong nét lông mày vẽ của model (cột theo cột, ngang theo dày nét).
    Dáng = nét vẽ của model (dày thêm/bớt theo độ rậm lông mày pixar); màu và vân = lông mày pixar."""
    def crop(b):
        x0, y0, x1, y1 = bbox_alpha(b); return b[y0:y1 + 1, x0:x1 + 1]
    brows = part(pid, "brows")
    if brows is None or (brows[..., 3] > 128).sum() < 10:
        return None
    bL, bR = split_lr(brows)
    hasL, hasR = (bL[..., 3] > 128).sum() >= 5, (bR[..., 3] > 128).sum() >= 5
    if not hasL and not hasR:
        return None
    L = crop(bL) if hasL else crop(bR)[:, ::-1]
    R = crop(bR)[:, ::-1] if hasR else L
    h, w = max(L.shape[0], R.shape[0]), max(L.shape[1], R.shape[1])
    B = (cv2.resize(L, (w, h), interpolation=cv2.INTER_LINEAR) + cv2.resize(R, (w, h), interpolation=cv2.INTER_LINEAR)) / 2
    solid = (B[..., 3] > 200).astype(np.float32)
    den = cv2.GaussianBlur(solid, (0, 0), 3)[..., None]
    col = cv2.GaussianBlur(B[..., :3] / np.maximum(B[..., 3:], 1e-6) * 255 * solid[..., None], (0, 0), 3) / np.maximum(den, 1e-6)
    col = np.where(den > 1e-3, col, np.median(col[solid > 0], 0) if solid.any() else 60).astype(np.float32)  # màu không viền sáng
    ba = B[..., 3] > 128
    cs = np.nonzero(ba.any(0))[0]
    stop = np.interp(np.arange(w), cs, [np.argmax(ba[:, x]) for x in cs]).astype(np.float32)
    sbot = np.interp(np.arange(w), cs, [h - 1 - np.argmax(ba[::-1, x]) for x in cs]).astype(np.float32)
    # nét lông mày vẽ của model trên canvas
    old, _ = render(D, texs, ["Eyebrow_L"], size); ta = old[..., 3]; tm = ta > 60
    tcols = np.nonzero(tm.any(0))[0]; bx0, bx1 = tcols.min(), tcols.max()
    ttop = np.array([np.argmax(tm[:, x]) for x in tcols], np.float32)
    tbot = np.array([tm.shape[0] - 1 - np.argmax(tm[::-1, x]) for x in tcols], np.float32)
    rel_p = np.median(sbot - stop) / w; rel_t = np.median(tbot - ttop) / (bx1 - bx0)
    f = float(np.clip(rel_p / max(rel_t, 1e-6), *BROW_THICK))
    H, W = ta.shape
    mapx = np.full((H, W), -1, np.float32); mapy = np.full((H, W), -1, np.float32); amap_y = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    for x, t0, t1 in zip(tcols, ttop, tbot):
        c, half = (t0 + t1) / 2, max((t1 - t0) / 2, 0.5)
        amap_y[:, x] = c + (np.arange(H) - c) / f  # dày thêm/bớt quanh đường giữa nét
        ys = np.arange(max(int(c - half * f) - 2, 0), min(int(c + half * f) + 3, H))
        u = (x - bx0) / max(bx1 - bx0, 1) * (w - 1); ui = int(round(u))
        v = np.clip((ys - (c - half * f)) / max(2 * half * f, 1e-3), 0, 1)
        mapx[ys, x] = u; mapy[ys, x] = stop[ui] + v * (sbot[ui] - stop[ui])
    gx = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    alpha = cv2.remap(ta.astype(np.float32), gx, amap_y, cv2.INTER_LINEAR, borderValue=0)
    rgb = cv2.remap(col, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.dstack([rgb * alpha[..., None] / 255, alpha]).astype(np.float32)


def fit_group(srcs, D, names, size, pad=0.95):
    """Một phép co giãn chung cho cả nhóm: khung bao các ảnh pixar -> vừa khít khung bao mesh các drawable (giữ tỉ lệ, căn giữa)."""
    al = np.max([s[..., 3] for s in srcs], 0)
    ys, xs = np.nonzero(al > 128); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    pts = np.concatenate([D[n]["xy"] for n in names]); X0, Y0 = pts.min(0); X1, Y1 = pts.max(0)
    s = pad * min((X1 - X0) / (x1 - x0), (Y1 - Y0) / (y1 - y0))
    tx, ty = (X0 + X1) / 2 - s * (x0 + x1) / 2, (Y0 + Y1) / 2 - s * (y0 + y1) / 2
    M = np.float32([[s, 0, tx], [0, s, ty]])
    return [cv2.warpAffine(im, M, size, flags=cv2.INTER_LINEAR, borderValue=0) for im in srcs]


def fit_box(im, box, size, keep_aspect):
    """Đặt ảnh pixar vào khung (x0,y0,x1,y1) trên canvas: kéo giãn cho khít, hoặc giữ tỉ lệ + căn giữa."""
    x0, y0, x1, y1 = bbox_alpha(im); X0, Y0, X1, Y1 = box
    sx, sy = (X1 - X0) / (x1 - x0), (Y1 - Y0) / (y1 - y0)
    if keep_aspect:
        sx = sy = min(sx, sy)
    M = np.float32([[sx, 0, (X0 + X1) / 2 - sx * (x0 + x1) / 2], [0, sy, (Y0 + Y1) / 2 - sy * (y0 + y1) / 2]])
    return cv2.warpAffine(im, M, size, flags=cv2.INTER_LINEAR, borderValue=0)


def fix_catchlight(i, side="L"):
    """Chấm sáng vẽ sẵn trên tròng pixar mỗi người một chỗ, một cỡ (nhìn như lệch hướng nhìn): xoá đi rồi vẽ chấm mới theo CATCH."""
    a = i[..., 3:]; rgb = np.where(a > 0, i[..., :3] * 255 / np.maximum(a, 1e-6), 0)
    hl = cv2.dilate(((rgb.min(2) > 160) & (a[..., 0] > 128)).astype(np.uint8), np.ones((7, 7), np.uint8))
    rgb = cv2.inpaint(np.clip(rgb, 0, 255).astype(np.uint8), hl, 7, cv2.INPAINT_TELEA).astype(np.float32)
    x0, y0, x1, y1 = bbox_alpha(i); r = (x1 - x0) / 2; cx, cy = (x0 + x1) / 2, y1 - r  # mép trên tròng có thể bị mí che: tính từ đáy
    dx, dy, rr = CATCH
    dx = dx if side == "L" else -dx  # _L là mắt bên trái ảnh: phía mũi là bên phải
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]  # chấm tròn mịn ở mức dưới pixel (tròng chỉ ~40 px)
    m = np.clip(rr * r - np.hypot(xx - cx - dx * r, yy - cy - dy * r) + 0.5, 0, 1).astype(np.float32)[..., None]
    out = i.copy(); out[..., :3] = (rgb * (1 - m) + 255 * m) * a / 255
    return out


def iris_rgb(pid):
    """Màu mắt pixar: trung vị phần có màu của 2 tròng (bỏ con ngươi tối và chấm sáng)."""
    px = []
    for s in ("iris_left", "iris_right"):
        a = np.array(Image.open(os.path.join(PARTS, pid, s + ".png")).convert("RGBA"))
        lab = cv2.cvtColor(np.ascontiguousarray(a[..., :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
        m = (a[..., 3] > 200) & (a[..., :3].min(2) < 190)  # bỏ chấm sáng
        m &= lab[..., 0] > np.percentile(lab[..., 0][m], 30)  # bỏ con ngươi (30% tối nhất); mắt đen vẫn ra tối
        px.append(a[m][:, :3])
    return np.median(np.concatenate(px), 0)


def recolor_iris(texs, D, rgb):
    """Đổi màu tròng của model (texture premultiplied, sửa tại chỗ) sang màu rgb: cùng cách như màu da (Lab: sáng nhân tỉ lệ,
    a/b cộng lệch), trọng số theo độ đậm màu của texel gốc nên con ngươi đen, chấm sáng trắng, viền xám giữ nguyên."""
    names = ["Pupil_L", "Pupil_R"]; ti = D[names[0]]["tex"]; t = texs[ti]
    m = uv_mask(D, names, t.shape[0]) & (t[..., 3] > 0)
    a = t[..., 3:][m]; rgb0 = np.clip(t[..., :3][m] * 255 / np.maximum(a, 1e-6), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb0[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    chroma = np.hypot(lab[:, 1] - 128, lab[:, 2] - 128); w = np.clip((chroma - 8) / 20, 0, 1)
    ref = np.median(lab[chroma > 25], 0); tgt = _LAB(rgb)
    # một sắc màu (hue) cho cả tròng, độ đậm theo từng texel gốc: vùng sáng hổ phách của tròng gốc không ngả vàng khi đổi sang xanh
    tc = tgt[1:] - 128; ref_c = np.hypot(*(ref[1:] - 128))
    c = float(np.hypot(*tc))
    if c < 15:  # mắt nhạt sắc: tông lạnh (xanh xám, b < 0) giữ sắc và đậm lên; tông ấm/trung tính (đen, nâu sẫm) dùng sắc nâu tròng gốc
        tc = tc / c * 15 if tc[1] < 0 and c > 3 else (ref[1:] - 128) / max(ref_c, 1) * 15
    new = lab.copy(); new[:, 0] *= tgt[0] / max(ref[0], 1); new[:, 1:] = 128 + tc[None] * (chroma / max(ref_c, 1))[:, None]
    lab += (new - lab) * w[:, None]
    out = cv2.cvtColor(np.clip(lab + 0.5, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0].astype(np.float32)
    t[..., :3][m] = out * a / 255


def part_rgb(pid, name):
    """Màu của một bộ phận pixar (hair, brows): trung vị phần đặc."""
    a = np.array(Image.open(os.path.join(PARTS, pid, name + ".png")).convert("RGBA"))
    return np.median(a[a[..., 3] > 200][:, :3], 0)


def recolor_part(texs, D, names, rgb, flat=False):
    """Đổi màu các drawable (texture premultiplied, sửa tại chỗ) sang màu rgb mà giữ nét vẽ, sợi tóc, bóng của model:
    trong Lab, độ sáng nhân theo tỉ lệ; a/b: màu đích + độ lệch gốc co theo độ đậm màu đích (tóc đen ra đen, không ngả nâu/xanh).
    Một màu tham chiếu chung cho mọi texture (mái và tóc sau nằm ở 2 texture khác nhau mà phải cùng màu)."""
    tgt = _LAB(rgb); tgt[0] = max(tgt[0], 25); sel = []  # tóc đen tuyền (L ~15) mất hết sợi và bóng: giữ tối thiểu L 25
    for ti in {D[n]["tex"] for n in names}:
        t = texs[ti]; m = uv_mask(D, [n for n in names if D[n]["tex"] == ti], t.shape[0]) & (t[..., 3] > 0)
        a = t[..., 3:][m]; rgb0 = np.clip(t[..., :3][m] * 255 / np.maximum(a, 1e-6), 0, 255).astype(np.uint8)
        sel.append((t, m, a, cv2.cvtColor(rgb0[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)))
    ref = np.median(np.concatenate([lab[a[:, 0] > 200] for _, _, a, lab in sel]), 0)
    f = min(1.0, (np.hypot(*(tgt[1:] - 128)) + 3) / (np.hypot(*(ref[1:] - 128)) + 3))
    for t, m, a, lab in sel:
        if flat:  # lót tóc: sắc màu đúng màu đích (nét sáng của tóc mẫu không còn ngả hồng), sáng tối giữ một nửa
            lab[:, 0] = tgt[0] + (lab[:, 0] - ref[0]) * 0.5; lab[:, 1:] = tgt[1:]
        else:
            lab[:, 0] *= tgt[0] / max(ref[0], 1); lab[:, 1:] = tgt[1:] + (lab[:, 1:] - ref[1:]) * f
        out = cv2.cvtColor(np.clip(lab + 0.5, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0].astype(np.float32)
        t[..., :3][m] = out * a / 255


def make_iris_hd(pid, old_pupil, size):
    """Tái tạo tròng mắt tròn độ phân giải cao từ màu mống mắt, viền ngoài và tỷ lệ con ngươi thật của bé."""
    iris_col = iris_rgb(pid).astype(np.float32)  # RGB
    # Tỷ lệ con ngươi đen & màu viền ngoài từ iris_left / iris_right
    ratios, limbal_cols = [], []
    for s in ("iris_left", "iris_right"):
        im = part(pid, s)
        if im is None or (im[..., 3] > 128).sum() < 20:
            continue
        a = im[..., 3] > 128
        rgb = np.clip(im[..., :3] * 255.0 / np.maximum(im[..., 3:], 1e-6), 0, 255)
        lum = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        ys, xs = np.nonzero(a)
        cx, cy = xs.mean(), ys.mean()
        r_tot = max(4.0, np.sqrt(a.sum() / np.pi))
        dist = np.hypot(xs - cx, ys - cy) / r_tot
        core_dark = a & (lum < np.percentile(lum[a], 32)) & (np.hypot(np.arange(im.shape[1])[None, :] - cx, np.arange(im.shape[0])[:, None] - cy) < 0.65 * r_tot)
        if core_dark.any():
            ratios.append(np.sqrt(core_dark.sum() / max(1, a.sum())))
        rim = a & (np.hypot(np.arange(im.shape[1])[None, :] - cx, np.arange(im.shape[0])[:, None] - cy) > 0.72 * r_tot) & (lum < 150)
        if rim.any():
            limbal_cols.append(np.median(rgb[rim], axis=0))

    pupil_r = float(np.clip(np.median(ratios) if ratios else 0.43, 0.36, 0.50))
    limbal_col = np.median(limbal_cols, axis=0) if limbal_cols else iris_col * 0.45
    limbal_col = np.minimum(limbal_col, iris_col * 0.65)
    bright_col = np.clip(iris_col * 1.32 + 12.0, 0, 255)

    S = 192
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    c = (S - 1) * 0.5
    R = S * 0.46
    rn = np.hypot(xx - c, yy - c) / R
    # Màu mống mắt chuyển sắc tự nhiên từ viền ngoài tối -> giữa sáng -> con ngươi đen
    t_rim = np.clip((rn - 0.72) / 0.28, 0.0, 1.0)[..., None]
    t_bot = np.clip((yy - c) / R, 0.0, 1.0)[..., None] * 0.55
    base_rgb = iris_col * (1.0 - t_bot) + bright_col * t_bot
    col = base_rgb * (1.0 - t_rim) + limbal_col * t_rim
    # Phủ con ngươi đen mịn ở tâm
    p_alpha = np.clip((pupil_r - rn) * R + 0.8, 0.0, 1.0)[..., None]
    col = col * (1.0 - p_alpha) + np.float32([10.0, 8.0, 8.0]) * p_alpha
    # Chấm sáng chính & phụ nhẹ
    dx, dy, rr = CATCH
    m1 = np.clip(rr * R - np.hypot(xx - (c + dx * R), yy - (c + dy * R)) + 0.8, 0.0, 1.0)[..., None]
    m2 = np.clip(0.11 * R - np.hypot(xx - (c - dx * 0.85 * R), yy - (c + 0.42 * R)) + 0.8, 0.0, 1.0)[..., None] * 0.65
    hl = np.clip(m1 + m2, 0.0, 1.0)
    col = col * (1.0 - hl) + 255.0 * hl
    # Alpha hình tròn ngoài
    alpha = np.clip((1.0 - rn) * R + 0.8, 0.0, 1.0) * 255.0
    hd = np.dstack([col * (alpha[..., None] / 255.0), alpha]).astype(np.float32)
    return fit_box(hd, bbox_alpha(old_pupil), (old_pupil.shape[1], old_pupil.shape[0]), True)


def make_clean_eyelid(pid, old_eyelid, old_mn, size):
    """Tạo viền mắt trên gọn mượt đúng nét dataset (bỏ gai lông mi xoè của rig gốc), giữ nguyên cung vòm để chớp mắt khít."""
    # Lấy màu + độ dày tương đối từ viền mắt dataset
    lash_im = part(pid, "eye_lash")
    if lash_im is not None and (lash_im[..., 3] > 128).sum() >= 15:
        m = lash_im[..., 3] > 128
        rgb = np.clip(lash_im[..., :3] * 255.0 / np.maximum(lash_im[..., 3:], 1e-6), 0, 255)
        lash_col = np.median(rgb[m], axis=0).astype(np.float32)
    else:
        lL, lR = part(pid, "lashes_left"), part(pid, "lashes_right")
        pts = [im for im in (lL, lR) if im is not None and (im[..., 3] > 128).sum() >= 10]
        if pts:
            im0 = pts[0]
            m = im0[..., 3] > 128
            rgb = np.clip(im0[..., :3] * 255.0 / np.maximum(im0[..., 3:], 1e-6), 0, 255)
            lash_col = np.median(rgb[m], axis=0).astype(np.float32)
        else:
            lash_col = np.float32([42.0, 28.0, 22.0])

    def _smooth_arch(alpha_img, max_thick=8.5, x_pad=4):
        arch_bin = alpha_img > 85
        cols = np.nonzero(arch_bin.any(0))[0]
        if len(cols) < 10:
            return alpha_img
        H_i, W_i = alpha_img.shape
        # Bỏ phần đuôi gai mi ngoài cùng hai bên bằng cách giới hạn theo 90% lõi giữa
        x_lo, x_hi = cols.min() + x_pad, cols.max() - x_pad
        y_bot = np.full(W_i, np.nan, np.float32)
        for x in range(max(0, x_lo), min(W_i, x_hi + 1)):
            ys = np.nonzero(arch_bin[:, x])[0]
            if len(ys):
                y_bot[x] = float(ys.max())
        ok = ~np.isnan(y_bot)
        if not ok.any():
            return alpha_img
        xs_ok = np.nonzero(ok)[0]
        y_bot_f = np.interp(np.arange(W_i), xs_ok, y_bot[xs_ok]).astype(np.float32)
        y_bot_s = cv2.GaussianBlur(y_bot_f.reshape(1, -1), (21, 1), 6.0)[0]
        yy = np.arange(H_i, dtype=np.float32)[:, None]
        # Độ dày thuôn dần về 2 đầu cung vòm
        u = np.clip((np.arange(W_i, dtype=np.float32) - xs_ok[0]) / max(1.0, xs_ok[-1] - xs_ok[0]), 0.0, 1.0)
        thick = max_thick * (0.45 + 0.55 * np.sin(np.pi * u))
        in_x = (np.arange(W_i) >= xs_ok[0]) & (np.arange(W_i) <= xs_ok[-1])
        band = in_x[None, :] & (yy <= y_bot_s[None, :] + 1.5) & (yy >= y_bot_s[None, :] - thick[None, :])
        return cv2.GaussianBlur(np.where(band, 255.0, 0.0).astype(np.float32), (0, 0), 1.1)

    a_clean = _smooth_arch(old_eyelid[..., 3], max_thick=8.5, x_pad=6)
    new_eyelid = np.dstack([lash_col[None, None, :] * (a_clean[..., None] / 255.0), a_clean]).astype(np.float32)

    a_mn_clean = _smooth_arch(old_mn[..., 3], max_thick=7.5, x_pad=6)
    new_mn = np.dstack([lash_col[None, None, :] * (a_mn_clean[..., None] / 255.0), a_mn_clean]).astype(np.float32)
    return new_eyelid, new_mn


def apply_dataset_eye_shape(D, texs, pid, size):
    """Giữ đúng hình dáng (shape) và phong cách mắt thật của từng bé trong dataset (keep_aspect=True):
    - Sclera_L: khe mắt mở theo đúng tỷ lệ thật (dài/tròn/hạnh nhân), phần thừa trên mesh để trong suốt.
    - Pupil_L: tròng mắt HD đúng đường kính tỷ lệ thật của bé.
    - Eyelid_L & MN_L: viền mí trên sắc nét HD bám đúng đường cong mắt của bé, đồng màu eye_lash dataset.
    """
    old_scl, _ = render(D, texs, ["Sclera_L"], size)
    old_pup, _ = render(D, texs, ["Pupil_L"], size)
    sx0, sy0, sx1, sy1 = bbox_alpha(old_scl)
    scx, scy = (sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5

    eyes_im = part(pid, "eyes")
    if eyes_im is None or (eyes_im[..., 3] > 128).sum() < 20:
        return
    eL, _ = split_lr(eyes_im)
    eL_a = eL[..., 3] > 80
    ys, xs = np.nonzero(eL_a)
    if len(xs) == 0:
        return
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    ew, eh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)

    lash_im = part(pid, "eye_lash")
    la_a = np.zeros(eL_a.shape, bool)
    lash_col = np.float32([42.0, 28.0, 22.0])
    if lash_im is not None and (lash_im[..., 3] > 128).sum() >= 15:
        la_a = lash_im[..., 3] > 110
        m_l = lash_im[..., 3] > 128
        rgb_l = np.clip(lash_im[..., :3] * 255.0 / np.maximum(lash_im[..., 3:], 1e-6), 0, 255)
        lash_col = np.median(rgb_l[m_l], axis=0).astype(np.float32)

    scl_im = part(pid, "eye_sclera")
    tgt_scl = np.float32([248.0, 246.0, 246.0])
    if scl_im is not None and (scl_im[..., 3] > 180).sum() >= 20:
        m_s = scl_im[..., 3] > 180
        rgb_s = np.clip(scl_im[..., :3] * 255.0 / np.maximum(scl_im[..., 3:], 1e-6), 0, 255)
        tgt_scl = np.clip(np.median(rgb_s[m_s], axis=0), 225.0, 255.0).astype(np.float32)

    # Giữ 100% tỷ lệ dáng mắt thật của bé (bề rộng ~98px hài hoà với đầu chibi)
    s = min(98.0 / ew, 80.0 / eh)
    M = np.float32([[s, 0.0, scx - s * (x0 + x1) * 0.5], [0.0, s, scy - s * (y0 + y1) * 0.5]])

    # 1. Sclera_L theo đúng dáng khe mắt mở của dataset
    open_mask = (eL_a & ~la_a).astype(np.float32) * 255.0
    open_mask = cv2.GaussianBlur(open_mask, (0, 0), 0.7)
    scl_c = np.clip(cv2.warpAffine(open_mask, M, size, flags=cv2.INTER_CUBIC, borderValue=0), 0.0, 255.0)
    yy = np.arange(size[1], dtype=np.float32)[:, None]
    y_top_eye = scy - s * eh * 0.5
    sh_g = 0.85 + 0.15 * np.clip((yy - y_top_eye) / max(10.0, s * eh * 0.35), 0.0, 1.0)
    new_scl = np.dstack([tgt_scl[None, None, :] * sh_g[..., None] * (scl_c[..., None] / 255.0), scl_c]).astype(np.float32)

    # 2. Pupil_L HD đúng đường kính tỷ lệ thật của tròng mắt bé
    ir_L = part(pid, "iris_left")
    r_iris_c = 32.0
    if ir_L is not None and (ir_L[..., 3] > 128).sum() >= 15:
        iys, ixs = np.nonzero(ir_L[..., 3] > 128)
        iw_ds = max(8.0, float(ixs.max() - ixs.min() + 1))
        r_iris_c = float(np.clip(s * iw_ds * 0.5, 22.0, 38.0))
    px0, py0, px1, py1 = bbox_alpha(old_pup)
    pcx, pcy = (px0 + px1) * 0.5, (py0 + py1) * 0.5
    pup_box = (int(round(pcx - r_iris_c)), int(round(pcy - r_iris_c)), int(round(pcx + r_iris_c)), int(round(pcy + r_iris_c)))
    new_pup_full = make_iris_hd(pid, old_pup, size)
    # Co tròng HD vừa khít pup_box (đúng đường kính tỷ lệ thật)
    p_a_nz = new_pup_full[..., 3] > 128
    if p_a_nz.any():
        new_pup = fit_box(new_pup_full, pup_box, size, True)
    else:
        new_pup = new_pup_full

    # 3. Eyelid_L & MN_L: vẽ viền mí trên sắc nét HD bám đúng đường cong biên trên của scl_c
    scl_bin = scl_c > 110
    cols = np.nonzero(scl_bin.any(0))[0]
    new_lid = np.zeros_like(old_scl)
    if len(cols) >= 10:
        W_c, H_c = size
        c0, c1 = int(cols.min()), int(cols.max())
        y_top_arr = np.array([float(np.nonzero(scl_bin[:, x])[0].min()) for x in range(c0, c1 + 1)], np.float32)
        y_top_s = cv2.GaussianBlur(y_top_arr.reshape(1, -1), (15, 1), 4.0)[0]
        # Kéo dài nhẹ 4px mỗi bên khoé mắt cho đường kẻ mắt tự nhiên
        pad_c = 4
        x_start, x_end = max(0, c0 - pad_c), min(W_c - 1, c1 + pad_c)
        xs_full = np.arange(x_start, x_end + 1, dtype=np.float32)
        y_curve = np.interp(xs_full, np.arange(c0, c1 + 1, dtype=np.float32), y_top_s)
        u = (xs_full - x_start) / max(1.0, x_end - x_start)
        thick = 6.8 * (0.35 + 0.65 * np.sin(np.pi * u))
        lid_mask = np.zeros((H_c, W_c), np.float32)
        for xi, yc, th in zip(xs_full.astype(int), y_curve, thick):
            y_a = max(0, int(np.floor(yc - th)))
            y_b = min(H_c, int(np.ceil(yc + 2.0)))
            lid_mask[y_a:y_b, xi] = 255.0
        lid_a = cv2.GaussianBlur(lid_mask, (0, 0), 1.0)
        new_lid = np.dstack([lash_col[None, None, :] * (lid_a[..., None] / 255.0), lid_a]).astype(np.float32)

    # Xoá sạch đảo UV cũ rồi nướng 4 mảnh mắt mới
    for part_n in ("Sclera_L", "Pupil_L", "Eyelid_L", "MN_L"):
        ti = D[part_n]["tex"]
        texs[ti][uv_mask(D, [part_n], texs[ti].shape[0])] = 0
    bake(new_scl, D, texs, ["Sclera_L"])
    bake(new_pup, D, texs, ["Pupil_L"])
    bake(new_lid, D, texs, ["Eyelid_L"])
    bake(new_lid, D, texs, ["MN_L"])


def swap_features(D, texs, pid, size):
    """Mắt (lòng trắng, tròng, viền mắt), lông mày, môi.
    EYE_STYLE:
      - 'dataset_shape': giữ đúng hình dáng & phong cách mắt thật của từng bé trong dataset (keep_aspect=True)
      - 'tach_manh': tách & thay tương ứng vào khung mắt tròn của rig
      - 'goc': chỉ đổi màu tròng Pupil_L/R
      - 'pixar': dán trực tiếp ảnh mắt pixar
    Lưu ý: các mảnh mắt trái/phải dùng chung 1 đảo UV trên texture_00 nên chỉ nướng vào bản _L.
    """
    if EYE_STYLE == "dataset_cut":  # cắt lớp mắt thật từ dataset (eye_cut.py)
        import eye_cut
        if eye_cut.apply(sys.modules[__name__], D, texs, pid, size) is None:
            apply_dataset_eye_shape(D, texs, pid, size)
    elif EYE_STYLE == "dataset_shape":
        apply_dataset_eye_shape(D, texs, pid, size)
    elif EYE_STYLE == "tach_manh":
        old_scl, _ = render(D, texs, ["Sclera_L"], size)
        old_pup, _ = render(D, texs, ["Pupil_L"], size)
        old_lid, _ = render(D, texs, ["Eyelid_L"], size)
        old_mn, _ = render(D, texs, ["MN_L"], size)

        # 1. Lòng trắng (Sclera): dùng mẫu eye_sclera sạch, giữ bóng đổ vòm trên nhẹ của rig
        scl_im = part(pid, "eye_sclera")
        if scl_im is not None and (scl_im[..., 3] > 128).sum() >= 20:
            sL, sR = split_lr(scl_im)
            s_med = []
            for s_part in (sL, sR):
                m_s = s_part[..., 3] > 180
                if m_s.any():
                    s_med.append(np.median(s_part[m_s, :3] / (s_part[m_s, 3:] / 255.0), axis=0))
            if s_med:
                tgt_scl = np.clip(np.median(s_med, axis=0), 215.0, 255.0)
                a_o = old_scl[..., 3:]
                rgb_o = np.where(a_o > 0, old_scl[..., :3] * 255.0 / np.maximum(a_o, 1e-6), 0.0)
                m_o = a_o[..., 0] > 200
                if m_o.any():
                    ref_scl = np.median(rgb_o[m_o], axis=0)
                    new_scl = old_scl.copy()
                    new_scl[..., :3] = np.clip(rgb_o * (tgt_scl / np.maximum(ref_scl, 1.0)), 0.0, 255.0) * (a_o / 255.0)
                    bake(new_scl, D, texs, ["Sclera_L"])

        # 2. Tròng mắt HD (Pupil)
        new_pup = make_iris_hd(pid, old_pup, size)
        bake(new_pup, D, texs, ["Pupil_L"])

        # 3. Viền mắt trên gọn mượt (Eyelid + MN)
        new_lid, new_mn = make_clean_eyelid(pid, old_lid, old_mn, size)
        bake(new_lid, D, texs, ["Eyelid_L"])
        bake(new_mn, D, texs, ["MN_L"])
    else:
        eL, eR = split_lr(part(pid, "eyes"))
        iris = sorted([part(pid, "iris_left"), part(pid, "iris_right")], key=lambda a: bbox_alpha(a)[0])
        lL_raw, lR_raw = part(pid, "lashes_left"), part(pid, "lashes_right")
        lash = sorted([drop_specks(lL_raw), drop_specks(lR_raw)], key=lambda a: bbox_alpha(a)[0]) if (lL_raw is not None and lR_raw is not None) else [None, None]
        for side, e, i, l in (("L", eL, iris[0], lash[0]), ("R", eR, iris[1], lash[1])):
            hole = cv2.dilate((i[..., 3] > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            white = (e[..., 3] > 200) & ~hole
            c = np.median(e[white][:, :3] / e[white][:, 3:] * 255, 0) if white.any() else np.float32([235, 235, 235])
            e = e.copy(); e[hole & (e[..., 3] > 0), :3] = c * e[hole & (e[..., 3] > 0), 3:] / 255
            for n, im, keep in ((f"Sclera_{side}", e, False), (f"Eyelid_{side}", l, False), (f"Pupil_{side}", fix_catchlight(i, side), True)):
                if (n.startswith("Eyelid") and (not SWAP_LASHES or im is None)) or (EYE_STYLE == "goc" and not n.startswith("Eyelid")):
                    continue
                old, _ = render(D, texs, [n], size)
                new = fit_box(im, bbox_alpha(old), size, keep)
                if n.startswith("Sclera"):
                    med = lambda a: np.median(a[a[..., 3] > 200][:, :3] / a[a[..., 3] > 200][:, 3:], 0)
                    new[..., :3] = np.minimum(new[..., :3] * (med(old) / np.maximum(med(new), 1e-3)), new[..., 3:])
                bake(new, D, texs, [n])
        if EYE_STYLE == "goc":
            recolor_iris(texs, D, iris_rgb(pid))
    if SWAP_NOSE and part(pid, "nose") is not None:  # mũi pixar vừa khít khung mũi gốc, giữ tỉ lệ
        old, _ = render(D, texs, ["nose"], size)
        bake(fit_box(part(pid, "nose"), bbox_alpha(old), size, True), D, texs, ["nose"])
    if BROW_STYLE == "mau":
        recolor_part(texs, D, ["Eyebrow_L", "Eyebrow_R"], part_rgb(pid, "brows"))
    else:  # Eyebrow_L/_R dùng chung texel (R là bản lật gương của L): làm một lông mày, in vào L
        brow_c = make_brow(pid, D, texs, size)
        if brow_c is not None:
            bake(brow_c, D, texs, ["Eyebrow_L"])
        else:  # mái che hết lông mày trong ảnh pixar -> giữ dáng lông mày gốc, đổi sang màu tóc
            recolor_part(texs, D, ["Eyebrow_L", "Eyebrow_R"], part_rgb(pid, "hair"))
    # Môi: mesh Upper_lip/Lower_lip chỉ là đường viền mảnh (cao ~17 px), không chứa nổi môi pixar. Vẽ cả miệng lên mảng da
    # quanh miệng: kep2 (nửa trên, đi lên khi mở miệng) và kep (nửa dưới, đi xuống). Hai mảnh này lấy chung texel da với mặt,
    # nên dựng một ảnh canvas = da hiện tại + miệng pixar rồi in vào cả hai. Đường môi chibi cũ xoá trống.
    if not SWAP_MOUTH or part(pid, "mouth") is None:
        return
    W, H = size
    mouth = part(pid, "mouth")
    lips = np.concatenate([D["Upper_lip"]["xy"], D["Lower_lip"]["xy"]]); X0, Y0 = lips.min(0); X1, Y1 = lips.max(0)
    x0, y0, x1, y1 = bbox_alpha(mouth); s = MOUTH_W * (X1 - X0) / (x1 - x0)
    M = np.float32([[s, 0, (X0 + X1) / 2 - s * (x0 + x1) / 2], [0, s, (Y0 + Y1) / 2 - s * (y0 + y1) / 2]])
    m = cv2.warpAffine(mouth, M, size, flags=cv2.INTER_LINEAR, borderValue=0)
    skin, _ = render(D, texs, ["kep", "kep2"], size)
    only = cv2.dilate((m[..., 3] > 0).astype(np.uint8), np.ones((5, 5), np.uint8))  # chỉ ghi quanh miệng, mép mảng da giữ nguyên
    bake(m + skin * (1 - m[..., 3:] / 255), D, texs, ["kep", "kep2"], only=only)
    # đường môi cũ: xoá, rồi in lại đúng phần miệng (lấp khe giữa kep2 và kep lúc ngậm)
    bake(np.zeros((H, W, 4), np.float32), D, texs, ["Upper_lip", "Lower_lip"])
    bake(m, D, texs, ["Upper_lip", "Lower_lip"])


JAW_U0 = 0.55        # khung mặt: chỉ gọt từ hàng này (0 = ngang mắt, 1 = cằm) xuống, tức dưới tai
JAW_STRENGTH = 1.0   # mức áp nét riêng của từng người (0 = giữ hàm chibi, 1 = đủ độ lệch so với trung bình)
_U = np.linspace(JAW_U0, 1.0, 46)
_JAW_MEAN = None


def face_mask(a):
    """Mặt pixar sạch: bỏ khuyên tai, dây chuyền, mẩu dính (mở hình thái + giữ khối lớn nhất)."""
    m = cv2.morphologyEx((a > 128).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return lab == (1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else m > 0


def halfwidths(mask, cx, ys):
    """Nửa bề ngang mặt (trung bình 2 bên, tính từ tâm cx) ở các hàng ys; 0 nếu hàng trống."""
    out = []
    for y in np.round(ys).astype(int):
        xs = np.nonzero(mask[min(max(y, 0), mask.shape[0] - 1)])[0]
        out.append(((cx - xs.min()) + (xs.max() - cx)) / 2 if len(xs) else 0.0)
    return np.array(out, np.float32)


PIXAR_FULL = os.environ.get("PIXAR_FULL") or os.path.join(HERE, "..", "ket_qua", "pixar")  # ảnh pixar đầy đủ
LM_MODEL = os.path.join(HERE, "..", "models", "face_landmarker.task")  # MediaPipe Face Landmarker
LM_CACHE = os.path.join(HERE, "landmarks_pixar.json")
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]  # điểm mốc viền mặt
_LM = None


def landmarks(pid):
    """Điểm mốc khuôn mặt (MediaPipe, 478 điểm, toạ độ pixel) trên ảnh pixar đầy đủ; lưu đệm ra LM_CACHE.
    Viền hàm lấy từ đây thay vì face.png: face.png bị cắt phẳng ở cổ, dính râu/khuyên tai, mép răng cưa."""
    global _LM
    if _LM is None:
        _LM = json.load(open(LM_CACHE, encoding="utf-8")) if os.path.exists(LM_CACHE) else {}
    if pid not in _LM:
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=LM_MODEL), num_faces=1))
        im = np.array(Image.open(os.path.join(PIXAR_FULL, f"{pid}.png")).convert("RGB"))
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im))
        _LM[pid] = [[p.x * im.shape[1], p.y * im.shape[0]] for p in r.face_landmarks[0]] if r.face_landmarks else None
        json.dump(_LM, open(LM_CACHE, "w", encoding="utf-8"))
    if _LM[pid] is None:
        raise ValueError(f"{pid}: không tìm thấy mặt trên ảnh pixar")
    return np.array(_LM[pid], np.float32)


def jaw_shape(pid):
    """Dáng hàm pixar: r(u) = nửa bề ngang / nửa bề ngang ở u=JAW_U0, và tỉ lệ cằm L = (cằm - miệng) / (cằm - mắt).
    Mặt = đa giác viền mặt từ điểm mốc; mắt = 4 khoé mắt; miệng = giữa 2 môi; cằm = điểm 152."""
    lm = landmarks(pid)
    m = np.zeros((1024, 1024), np.uint8); cv2.fillPoly(m, [np.round(lm[OVAL]).astype(np.int32)], 1)
    eyes = lm[[33, 133, 362, 263]]; eye_y, cx = eyes[:, 1].mean(), eyes[:, 0].mean()
    mouth_y = lm[[13, 14], 1].mean(); chin = lm[152, 1]
    hw = halfwidths(m > 0, cx, eye_y + _U * (chin - eye_y))
    return hw / max(hw[0], 1e-6), (chin - mouth_y) / (chin - eye_y)


def jaw_mean():
    """Dáng hàm trung bình của mọi người trong pixar_parts (để lấy độ lệch riêng của từng người)."""
    global _JAW_MEAN
    if _JAW_MEAN is None:
        rs, ls = [], []
        ids = json.load(open(LM_CACHE, encoding="utf-8")) if os.path.exists(LM_CACHE) else os.listdir(PARTS)
        for p in sorted(ids):  # mọi người đã có điểm mốc (người lớn + trẻ em), không theo thư mục đang chạy: cùng người ra cùng mặt
            try:
                r, l = jaw_shape(p); rs.append(r); ls.append(l)
            except (FileNotFoundError, ValueError, IndexError):
                continue
        _JAW_MEAN = (np.median(rs, 0), float(np.median(ls)))
    return _JAW_MEAN


def reshape_face(D, texs, pid, size):
    """Gọt khung mặt chibi theo dáng hàm của người pid (phần hàm, dưới tai), trong phạm vi lưới mặt.
    Trả về texture mặt mới (premultiplied), không sửa texs. Kéo giãn chính ảnh da theo hàng nên bóng viền mặt đi theo."""
    W, H = size
    if FACE_SHAPE == "auto":
        r_p, l_p = jaw_shape(pid); r_m, l_m = jaw_mean()
        dev = np.clip(r_p / np.maximum(r_m, 1e-6), 0.75, 1.25) ** JAW_STRENGTH
        dev = np.convolve(np.pad(dev, 3, mode="edge"), np.ones(7) / 7, "valid")  # làm trơn, tránh viền gợn
        dev = dev / dev[0]  # liền mạch với phần mặt trên (u = JAW_U0 giữ nguyên)
        ratio = np.clip((l_p / l_m) ** JAW_STRENGTH, 0.8, 1.2)
    else:
        a, b, ratio = SHAPES[FACE_SHAPE]; t = (_U - JAW_U0) / (1 - JAW_U0); dev = 1 + a * t + b * t * t
    face, mesh = render(D, texs, [FACE], size)
    fa = face[..., 3] > 128
    eye_y = np.mean([D[n]["xy"][:, 1].mean() for n in ("Sclera_L", "Sclera_R")])
    cx = np.mean([D[n]["xy"][:, 0].mean() for n in ("Sclera_L", "Sclera_R")])
    lips = np.concatenate([D["Upper_lip"]["xy"], D["Lower_lip"]["xy"]]); mouth_y = lips[:, 1].mean()
    chin = np.nonzero(fa.any(1))[0].max()
    y0 = eye_y + JAW_U0 * (chin - eye_y)
    me = mesh > 0
    mesh_bottom = np.nonzero(me[:, int(cx)])[0].max()
    chin_new = float(np.clip(mouth_y + (chin - mouth_y) * ratio, chin - 40, mesh_bottom - 3))
    hw_m = halfwidths(fa, cx, eye_y + _U * (chin - eye_y))  # nửa bề ngang hàm chibi theo u
    mapx = np.tile(np.arange(W, dtype=np.float32), (H, 1)); mapy = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    for y in range(int(np.ceil(y0)), min(int(chin_new) + 4, H)):
        u_new = (y - eye_y) / (chin_new - eye_y)
        y_src = y0 + (y - y0) * (chin - y0) / (chin_new - y0)
        hw_src = float(np.interp(u_new, _U, hw_m))
        hw_new = hw_src * float(np.interp(u_new, _U, dev))
        xs = np.nonzero(me[y])[0]
        if len(xs):
            hw_new = min(hw_new, min(cx - xs.min(), xs.max() - cx) - 3)  # không vượt lưới mặt
        if hw_new <= 1:
            mapy[y] = -1; continue  # dưới cằm mới: trống
        mapx[y] = cx + (np.arange(W) - cx) * (hw_src / hw_new)
        mapy[y] = y_src
    new = cv2.remap(face, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    t = D[FACE]["tex"]
    tmp = list(texs); tmp[t] = texs[t].copy()
    only = (me & (np.arange(H)[:, None] >= y0 - 2)).astype(np.uint8)
    bake(new, D, tmp, [FACE], only=only)
    return tmp[t]


def skin_rgb(pid):
    """Màu da pixar của người pid: trung vị phần đặc của face.png (da mặt đã tô kín chỗ mắt, miệng)."""
    a = np.array(Image.open(os.path.join(PARTS, pid, "face.png")).convert("RGBA"))
    return np.median(a[a[..., 3] > 200][:, :3], 0).tolist()


def uv_mask(D, names, S):
    """Mask texel (S x S) phủ tam giác UV của các drawable, vẽ như bake (cả cạnh)."""
    m = np.zeros((S, S), np.uint8)
    for n in names:
        if n not in D:
            continue
        uv = uvpx(D[n], S)
        for tri in D[n]["idx"]:
            pts = np.round(uv[tri] * 16).astype(np.int32)
            cv2.fillConvexPoly(m, pts, 1, cv2.LINE_8, 4); cv2.polylines(m, [pts], True, 1, 1, cv2.LINE_8, 4)
    return m > 0


_LAB = lambda rgb: cv2.cvtColor(np.uint8([[np.clip(rgb, 0, 255)]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
_SKIN_REF = None


def to_target_skin(rgb, D, pid):
    """Đổi ảnh màu da gốc của model (uint8 RGB) sang da của người pid bằng đúng phép của recolor_skin (Lab: L nhân tỉ lệ, a/b cộng lệch).
    Dùng cho da lấp trong texture tóc: recolor_skin chỉ đổi texel tóc rất gần màu da gốc, da có bóng thì lọt và lệch tông (mảng sáng)."""
    global _SKIN_REF
    if _SKIN_REF is None:
        _, t0 = load_textures(); _, size = load_mesh()
        med = lambda n: (lambda r: np.median(r[r[..., 3] > 200][:, :3] / r[r[..., 3] > 200][:, 3:] * 255, 0))(render(D, t0, [n], size)[0])
        shoe_name = next((n for n in ("Shoes_L", "Shoes_L2", "Shoes_R", "Shoes_R2") if n in D), "body")
        _SKIN_REF = _LAB(med("face")), _LAB(med(shoe_name))
    ref, tgt = _SKIN_REF[0], _LAB(skin_rgb(pid))
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= tgt[0] / max(ref[0], 1); lab[..., 1:] += (tgt[1:] - ref[1:]) * SKIN_MIX
    return cv2.cvtColor(np.clip(lab + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


def recolor_skin(tex, D, rgb):
    """Đổi màu da model -> màu da rgb trên các texture (uint8 RGBA, alpha thường, sửa tại chỗ). Trong Lab: độ sáng nhân theo tỉ lệ
    (giữ bóng đổ), a/b cộng thêm độ lệch. Chỉ đổi texel giống da: drawable da (trừ texel giống màu giày: tất, đế) và da lót
    dưới tóc trên texture tóc (màu vá trán, rất gần màu da)."""
    global _SKIN_REF
    if _SKIN_REF is None:  # màu da và màu giày của model gốc
        _, t0 = load_textures(); _, size = load_mesh()
        med = lambda n: (lambda r: np.median(r[r[..., 3] > 200][:, :3] / r[r[..., 3] > 200][:, 3:] * 255, 0))(render(D, t0, [n], size)[0])
        shoe_name = next((n for n in ("Shoes_L", "Shoes_L2", "Shoes_R", "Shoes_R2") if n in D), "body")
        _SKIN_REF = _LAB(med("face")), _LAB(med(shoe_name))
    ref, shoe = _SKIN_REF; tgt = _LAB(rgb)
    # pixar/tuan: texture tóc có da lót/da lấp khe thái dương (màu da gốc) -> đổi theo; mau: tóc giữ dáng model, không có da, đừng đụng
    for names, tight in ((SKIN, False),) + (((HAIR + HAIR_BACK, True),) if HAIR_STYLE in ("pixar", "tuan") else ()):
        for ti in {D[n]["tex"] for n in names if n in D}:
            t = tex[ti]; m = uv_mask(D, [n for n in names if n in D and D[n]["tex"] == ti], t.shape[0]) & (t[..., 3] > 0)
            lab = cv2.cvtColor(np.ascontiguousarray(t[..., :3]), cv2.COLOR_RGB2LAB)[m].astype(np.float32)
            d = np.linalg.norm(lab - ref, axis=1)
            if tight:
                w = np.clip((12 - d) / 4, 0, 1)
            else:
                w = np.clip((np.linalg.norm(lab - shoe, axis=1) - d) / 6 + 0.5, 0, 1) * np.clip((65 - d) / 12, 0, 1)  # rộng: vành tai, khuỷu tay sẫm hơn da mặt nhiều
            new = lab.copy(); new[:, 0] *= tgt[0] / max(ref[0], 1); new[:, 1:] += tgt[1:] - ref[1:]
            lab += (new - lab) * (w * SKIN_MIX)[:, None]
            rgbn = cv2.cvtColor(np.clip(lab + 0.5, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
            t[..., :3][m] = rgbn


def fill_hair_cracks(texs, D):
    """Vạch trong suốt mảnh (1-3 px) chạy ngang thân tóc sau khi bake (khe giữa các tam giác mesh): tìm bằng black-hat trên alpha,
    chỉ trong thân tóc (không đụng khe giữa các đuôi tóc ở mép), rồi lấp bằng màu + alpha trung bình của texel đặc xung quanh."""
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    for ti in {D[n]["tex"] for n in (HAIR + HAIR_BACK) if n in D}:
        t = texs[ti]; S = t.shape[0]
        m = uv_mask(D, [n for n in (HAIR + HAIR_BACK) if n in D and D[n]["tex"] == ti], S)
        a = np.clip(t[..., 3], 0, 255).astype(np.uint8)
        body = cv2.erode(cv2.morphologyEx((a > 128).astype(np.uint8), cv2.MORPH_CLOSE, ell(41)), ell(3)) > 0
        crack = (cv2.morphologyEx(a, cv2.MORPH_BLACKHAT, ell(5)) > 20) & body & m
        crack = cv2.dilate(crack.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        solid = ((a > 200) & m & ~crack).astype(np.float32)
        den = cv2.GaussianBlur(solid, (0, 0), 2)[..., None]
        near = cv2.GaussianBlur(t * solid[..., None], (0, 0), 2) / np.maximum(den, 1e-6)
        fix = crack & m & (den[..., 0] > 1e-3)
        t[fix] = near[fix]
        # đường chấm sáng 1 px dọc cạnh tam giác (alpha đủ nhưng màu lệch, như da lót lộ ra): top-hat 3x3 trên độ sáng, thay bằng trung vị 5x5
        rgb = np.clip(t[..., :3], 0, 255).astype(np.uint8)
        thin = (cv2.morphologyEx(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.MORPH_TOPHAT, ell(3)) > 30) & body & m & (t[..., 3] > 200)
        thin = cv2.dilate(thin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        t[..., :3][thin & m] = cv2.medianBlur(rgb, 5)[thin & m]
        # đệm texture: texel trống giữa các đảo UV (và quanh mép) còn màu tóc gốc của model -> lấy mẫu mượt ở mép tam giác kéo màu cam/nâu vào
        # thành đường chấm dọc cạnh. Tô các texel đó bằng màu tóc mới kề bên (chỉ texel không thuộc drawable nào, khỏi đè bộ phận khác)
        every = uv_mask(D, [n for n in D if D[n]["tex"] == ti], S)
        ring = (cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~every
        solid = (m & (t[..., 3] > 200)).astype(np.float32)
        den = cv2.GaussianBlur(solid, (0, 0), 3)[..., None]
        near = cv2.GaussianBlur(t * solid[..., None], (0, 0), 3) / np.maximum(den, 1e-6)
        pad = ring & (den[..., 0] > 1e-3)
        t[pad] = near[pad]


def paste_hair(D, texs, pid, k, size):
    """HAIR_STYLE = pixar: vá trán, căn tóc pixar vào khung tóc model rồi in vào texture. Trả (k, dy, phủ, bị cắt)."""
    old, hair_mesh = render(D, texs, HAIR, size); old_a = old[..., 3]
    _, face_mesh = render(D, texs, [FACE], size)
    hp = os.path.join(PARTS, pid, "hair.png")
    has_hair = os.path.exists(hp) and (np.array(Image.open(hp).convert("RGBA"))[..., 3] > 128).sum() >= HAIR_MIN_PX
    tmpl = [t.copy() for t in texs]  # tóc mẫu của model (trước khi vá trán), để lót khi tóc pixar quá ít
    fill, face_a = patch_face(D, texs, old_a, size)
    if has_hair:
        hair = load_hair(pid)
        if FEAT_PLACE:
            M = place_features(hair, pid, old_a, D, face_mesh); k, dy = float(M[0, 0]), 0.0
            canvas = cv2.warpAffine(hair, M, size, flags=cv2.INTER_LINEAR, borderValue=0)
        else:
            if k is None:
                k, dy, _, _ = fit_hair(hair, old_a, hair_mesh, face_mesh, size)
            else:
                dy = HAIR_DY
            canvas = cv2.warpAffine(hair, place(hair, old_a, k, dy), size, flags=cv2.INTER_LINEAR, borderValue=0)
            if FIT_SIDES:
                canvas = fit_sides(canvas, old_a, face_mesh)
    else:  # hói / không tách được tóc
        k, dy = 0.0, 0.0; canvas = np.zeros_like(old)
    a = canvas[..., 3] > 128; cov = (a & (old_a > 128)).sum() / (old_a > 128).sum()
    if cov < HAIR_FALLBACK_COV:
        # tóc pixar quá ngắn/mỏng (vd tóc cạo sát): lót tóc vẽ tay của model, đổi sang màu tóc người đó, dưới tóc pixar
        rgb = part_rgb(pid, "hair") if has_hair else (part_rgb(pid, "brows") if os.path.exists(os.path.join(PARTS, pid, "brows.png")) else HAIR_DEFAULT_RGB)
        recolor_part(tmpl, D, HAIR, rgb, flat=True)
        under_hair, _ = render(D, tmpl, HAIR, size)
        # khe hẹp giữa các lọn tóc mẫu (ở model gốc có tóc phía sau, ở đây chỉ còn da vá) -> lấp bằng màu tóc quanh đó
        ua = under_hair[..., 3] > 128
        gap = (cv2.morphologyEx(ua.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0) & ~ua
        den = cv2.GaussianBlur(ua.astype(np.float32), (0, 0), 6)[..., None]
        near = cv2.GaussianBlur(under_hair * ua[..., None], (0, 0), 6) / np.maximum(den, 1e-6)
        under_hair[gap] = near[gap] * 255 / np.maximum(near[gap][:, 3:], 1e-6)
        # tóc pixar ở trên (dáng tóc + chân tóc của người đó); tóc mẫu chỉ lót phía sau cho đầy đỉnh/hai bên. Giữa trán cắt
        # tóc lót tại chân tóc pixar (không thì mái mẫu thòi ra dưới thành 2 lớp); ra hai bên thì cho xuống che thái dương.
        pa = canvas[..., 3] > 128
        if pa.any():
            H, W = pa.shape; xs = np.arange(W)
            fx = np.nonzero((face_mesh > 0).any(0))[0]; cx, hw = (fx.min() + fx.max()) / 2, (fx.max() - fx.min()) / 2
            has = pa.any(0); hb = np.where(has, H - 1 - np.argmax(pa[::-1], 0), 0).astype(np.float32)
            hb = np.interp(xs, xs[has], hb[has])  # cột không có tóc pixar: nội suy từ hai bên
            ua = under_hair[..., 3] > 128; uhas = ua.any(0)
            ub = np.where(uhas, H - 1 - np.argmax(ua[::-1], 0), 0).astype(np.float32)  # chân tóc mẫu theo cột
            t = np.clip((np.abs(xs - cx) / hw - 0.35) / 0.65, 0, 1); w = t * t * (3 - 2 * t)  # 0 giữa trán -> 1 ở thái dương, mượt
            lim = hb + w * np.maximum(ub - hb, 0)  # chân tóc lót cong dần từ chân tóc pixar xuống chân tóc mẫu
            lim = cv2.GaussianBlur(lim.astype(np.float32)[None], (0, 0), 12)[0]
            keep = np.clip((lim[None, :] - np.arange(H)[:, None]) / 8 + 1, 0, 1).astype(np.float32)
            under_hair = under_hair * keep[..., None]
        # bỏ vân sợi của tóc mẫu (mờ mạnh, tối hơn chút): đọc như phần tóc phía sau trong bóng, không thành kiểu tóc thứ 2
        ua = under_hair[..., 3:] / 255
        rgb_u = under_hair[..., :3] / np.maximum(ua, 1e-6)
        den = cv2.GaussianBlur(ua[..., 0], (0, 0), UNDER_BLUR)[..., None]
        rgb_u = cv2.GaussianBlur(rgb_u * ua, (0, 0), UNDER_BLUR) / np.maximum(den, 1e-6) * UNDER_SHADE
        under_hair[..., :3] = np.clip(rgb_u, 0, 255) * ua
        canvas = canvas + under_hair * (1 - canvas[..., 3:] / 255)
        print(f"{pid}: tóc pixar chỉ phủ {cov:.0%} -> lót tóc mẫu màu {np.round(rgb).astype(int).tolist()} phía sau", flush=True)
        a = canvas[..., 3] > 128; cov = (a & (old_a > 128)).sum() / (old_a > 128).sum()
    canvas = squeeze_into_mesh(canvas, hair_mesh) if SQUEEZE_MESH else canvas
    canvas = canvas if FEAT_PLACE else trim_low_hair(canvas, old_a, D, texs, size)  # căn theo mặt: giữ nguyên tóc rủ, không cắt theo dáng tóc mẫu
    canvas = fill_hair_gaps(canvas)
    under = skin_under(fill, face_a, canvas[..., 3])  # lớp da lót dưới tóc (premultiplied)
    # da lót chỉ hợp ở khe sát mặt; khe kín nằm ngoài mặt (giữa tóc, mép mặt, tai) lộ thành vệt da bên đầu -> tô màu tóc
    near_face = cv2.dilate(face_a.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    canvas = paint_hair_color(canvas, (under[..., 3] > 20) & ~near_face & (canvas[..., 3] <= 128))
    # khe hẹp (< 21 px) giữa tóc và mép mặt, kể cả khe hở ra ngoài (vệt trắng ở thái dương) -> màu tóc
    hm = canvas[..., 3] > 128
    both = cv2.morphologyEx((hm | face_a).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FACE_GAP, FACE_GAP))) > 0
    face_solid = cv2.erode(face_a.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # mép mặt mờ dần: tóc được đè lên
    canvas = paint_hair_color(canvas, both & ~hm & ~face_solid)
    under[~near_face] = 0
    under[face_solid] = 0  # trong khung mặt đã có da của chính mặt: da lót thừa ở đây khác tông thành mảng vuông ở trán
    canvas = canvas + under * (1 - canvas[..., 3:] / 255)  # tóc đè lên da lót
    bake(canvas, D, texs, HAIR)
    fill_hair_cracks(texs, D)
    lost =((canvas[..., 3] > 128) & (hair_mesh == 0)).sum() / max((canvas[..., 3] > 128).sum(), 1)
    return k, dy, cov, lost


def swap(pid, k=None, features=False):
    """k=None: tự căn cỡ/vị trí tóc (fit_hair); có k (--k/--dy) thì dùng đúng k, HAIR_DY."""
    D, size = load_mesh(); W, H = size
    files, texs = load_textures()
    if HAIR_STYLE == "mau":  # dáng tóc model, màu tóc pixar: không cần vá trán hay căn tóc
        recolor_part(texs, D, HAIR, part_rgb(pid, "hair")); k, dy, cov, lost = 0.0, 0.0, 1.0, 0.0
    elif HAIR_STYLE == "tuan":  # tóc của Tuấn (tuan_hair.py): đã tự lấp khe trên ảnh gốc của rig
        import tuan_hair
        tuan_hair.bake_hair(D, texs, pid, size); k, dy, cov, lost = 0.0, 0.0, 1.0, 0.0
    else:
        k, dy, cov, lost = paste_hair(D, texs, pid, k, size)
    # khung mặt: lưu riêng (bộ phận khung_mat). KEEP_FACE: giữ nguyên khung mặt model gốc (chỉ đổi màu da), không gọt theo ảnh
    jaw = (texs[D[FACE]["tex"]].copy() if KEEP_FACE else reshape_face(D, texs, pid, size)) if features else None
    if features:
        swap_features(D, texs, pid, size)

    out =os.path.join(HERE, "work", pid)  # bản nháp (cấu trúc như custom1); split_parts tách từ đây, merge_parts ghép ra out/
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(SRC, out)
    for f, t in zip(files, texs):
        a = t[..., 3:]
        t[..., :3] = np.where(a > 0, t[..., :3] * 255 / np.maximum(a, 1e-6), 0)
        Image.fromarray(np.clip(t + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(out, f))
    if jaw is not None:  # texture mặt đã gọt khung, split_parts lấy làm bộ phận khung_mat
        a = jaw[..., 3:]; jaw[..., :3] = np.where(a > 0, jaw[..., :3] * 255 / np.maximum(a, 1e-6), 0)
        Image.fromarray(np.clip(jaw + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(out, "khung_mat.png"))
    if features and EYE_STYLE == "dataset_cut":  # da mặt gốc đã lấp hốc mắt (eye_cut): split_parts lấy làm bộ phận hoc_mat
        import eye_cut
        if eye_cut.FACE_PAGE is not None:
            pg = eye_cut.FACE_PAGE[1].copy(); a = pg[..., 3:]
            pg[..., :3] = np.where(a > 0, pg[..., :3] * 255 / np.maximum(a, 1e-6), 0)
            Image.fromarray(np.clip(pg + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(out, "hoc_mat.png"))
    if features:  # màu da pixar: merge_parts đổi màu da khi bộ kết quả có mau_da
        json.dump({"rgb": skin_rgb(pid)}, open(os.path.join(out, "mau_da.json"), "w"))
    warn = "  ⚠ CẦN XEM: tóc phủ ít (hở thái dương/trán)" if cov < QC_COVER else ""
    warn += "  ⚠ CẦN XEM: nhiều tóc rơi ngoài lưới" if lost > QC_CUT else ""
    print(f"{pid}: -> {out}  (cỡ tóc k={k:.2f}, kéo xuống {dy:.0%}; phủ {cov:.1%}, bị cắt {lost:.1%}){warn}")
    return out


def rank(ids, k):
    """Xếp hạng tóc: 'phủ' = % vùng tóc gốc được tóc mới che (thấp -> hở trán/da bên dưới), 'cắt' = % tóc mới rơi ngoài mesh tóc."""
    D, size = load_mesh()
    _, texs = load_textures()
    old, mesh = render(D, texs, HAIR, size); old = old[..., 3] > 128
    rows = []
    for pid in ids:
        hair = load_hair(pid)
        new = cv2.warpAffine(hair[..., 3], place(hair, old.astype(np.float32) * 255, k), size) > 128
        rows.append((pid, (old & new).sum() / old.sum(), (new & (mesh == 0)).sum() / max(new.sum(), 1)))
    for pid, cov, lost in sorted(rows, key=lambda r: -r[1]):
        print(f"{pid}  phủ {cov:6.1%}  cắt {lost:5.1%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    k = float(a.pop(a.index("--k") + 1)) if "--k" in a else None  # không có --k/--dy: tự căn tóc
    a = [x for x in a if x != "--k"]
    if "--dy" in a:
        HAIR_DY = float(a.pop(a.index("--dy") + 1)); a.remove("--dy"); k = k or 0.82
    if "--shape" in a:
        FACE_SHAPE = a.pop(a.index("--shape") + 1); a.remove("--shape")
        assert FACE_SHAPE == "auto" or FACE_SHAPE in SHAPES, f"--shape: auto hoặc {', '.join(SHAPES)}"
    if "--doi-mat" in a:
        KEEP_FACE = False; a.remove("--doi-mat")
    if "--catch" in a:
        CATCH = tuple(map(float, a.pop(a.index("--catch") + 1).split(","))); a.remove("--catch")
    if "--rank" in a:
        a.remove("--rank")
        rank(a or sorted(os.listdir(PARTS)), k or 0.82)
    else:
        f = "--face" in a
        a = [x for x in a if x != "--face"]
        for p in a or ["0035"]:
            swap(p, k, f)
