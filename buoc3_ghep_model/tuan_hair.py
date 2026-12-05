"""Xử lý tóc theo Tuấn (tuan/atlas_baker.py::_bake_hair_sheet), chạy ở độ phân giải cao, ghép vào atlas của mình; phần còn lại của luồng giữ nguyên.

Luồng: ảnh tóc cắt sát (từ ảnh pixar phóng x4) -> hair_sheet_hq (bỏ viền trắng, vẽ đỉnh đầu tròn, cắt theo sọ, ôm sọ = bóp tóc vào đầu,
lấp khe viền; không lót tóc mẫu) -> ghi vào atlas theo UV hair2 (phép biến đổi lớp -> atlas giống make_cmo3, chiều ngược lại);
ArtMesh/0/1 (tóc mai) để trống như bản của Tuấn. Chỗ trống giữa tóc và mép mặt (thái dương) và lỗ nhỏ do swap_hair.swap lấp sau đó.
Atlas trang tóc cần đủ lớn để giữ độ nét: swap_hair.TEX_TARGET.
"""
import io, os, sys
import cv2, numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_cmo3 as mc  # noqa: E402  (caff, cmo3_map, layer_to_atlas, SRC_CMO3)
import swap_hair as sh  # noqa: E402

_LAYER = None
_LAYER_KEY = None


def layer_and_map(D, S, texs=None):
    """Ảnh lớp tóc chính (RGBA, H x W) và affine lớp -> atlas của mình (trang chứa HAIR_MAIN, cỡ S)."""
    global _LAYER, _LAYER_KEY
    key_id = (sh.CMO3, sh.HAIR_MAIN, S)
    if _LAYER is None or _LAYER_KEY != key_id:
        src = open(sh.CMO3, "rb").read(); key, ents = mc.caff.parse(src); E = {e[0]: e for e in ents}
        xml = mc.caff.read_main(sh.CMO3).decode("utf-8")
        a = mc.cmo3_map.artmeshes(xml)[sh.HAIR_MAIN]; W, H, fn = a["res"]
        if not a.get("texname", "").startswith("Texture"):
            raw = bytes(b ^ mc.caff.KB for b in src[E[fn][1]:E[fn][1] + E[fn][2]])
            layer = np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))
            uv = np.array(a["uv"]).reshape(-1, 2)
            P = np.stack([uv[:, 0] / a["affine"][0] * W, uv[:, 1] / a["affine"][4] * H], 1)
            M = mc.layer_to_atlas(P, sh.uvpx(D[sh.HAIR_MAIN], S))
        else:
            # Model dùng chung TextureAtlas / Texture2 (vd. BaseBoy, BaseGirl): dựng khung 590x428 thẳng theo tâm mặt (tránh lệch trái khi mesh tóc lệch tâm mặt)
            W, H = 590, 428
            xy = D[sh.HAIR_MAIN]["xy"].astype(np.float32)
            f_xy = D[sh.FACE]["xy"].astype(np.float32) if sh.FACE in D else xy
            x0 = round(float(f_xy[:, 0].min() + f_xy[:, 0].max()) / 2 - W / 2)
            y0 = round(float(xy[:, 1].min())) + 2
            A_c2a, _ = cv2.estimateAffine2D(xy, sh.uvpx(D[sh.HAIR_MAIN], S).astype(np.float32))
            M_l2c = np.float32([[1, 0, x0], [0, 1, y0]])
            M = (np.vstack([A_c2a, [0, 0, 1]]) @ np.vstack([M_l2c, [0, 0, 1]]))[:2]
            if texs is not None:
                t_pre = texs[D[sh.HAIR_MAIN]["tex"]]
                a_ch = t_pre[..., 3:]
                t_rgba = np.zeros_like(t_pre)
                t_rgba[..., :3] = np.where(a_ch > 0, t_pre[..., :3] * 255 / np.maximum(a_ch, 1e-6), 0)
                t_rgba[..., 3:] = a_ch
                t_u8 = np.clip(t_rgba + 0.5, 0, 255).astype(np.uint8)
            else:
                raw = bytes(b ^ mc.caff.KB for b in src[E[fn][1]:E[fn][1] + E[fn][2]])
                t_u8 = np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))
                if t_u8.shape[0] != S:
                    t_u8 = cv2.resize(t_u8, (S, S), interpolation=cv2.INTER_CUBIC)
            layer = cv2.warpAffine(t_u8, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=0)
            ys_l = np.nonzero(layer[..., 3] > 20)[0]
            if len(ys_l) and int(ys_l.min()) > 20:
                y0 += int(ys_l.min()) - 20
                M_l2c = np.float32([[1, 0, x0], [0, 1, y0]])
                M = (np.vstack([A_c2a, [0, 0, 1]]) @ np.vstack([M_l2c, [0, 0, 1]]))[:2]
                layer = cv2.warpAffine(t_u8, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=0)
        _LAYER = (layer, M)
        _LAYER_KEY = key_id
    return _LAYER


def _decontaminate_edge(bgr, a_work, skin_rgb=None):
    """Khử màu nền/da mặt dính ở pixel viền bán trong suốt và lấp ra viền ngoài trước khi resize/remap
    (tránh viền xám/trắng/hồng giả ở chân tóc cắt cua như 0008)."""
    b, g, r = cv2.split(bgr)
    not_bg = ~((r > 235) & (g > 235) & (b > 235))
    solid_mask = (a_work > 225) & not_bg
    if skin_rgb is not None:
        rgb_f = cv2.merge([r, g, b]).astype(np.float32)
        d_skin = np.linalg.norm(rgb_f - np.asarray(skin_rgb, np.float32)[None, None], axis=2)
        # Chỉ khử viền màu da ở vùng mép mỏng (distanceTransform <= 5), không chạm phụ kiện lớn
        dist_in = cv2.distanceTransform((a_work > 25).astype(np.uint8), cv2.DIST_L2, 5)
        solid_mask &= ~((dist_in <= 5.0) & (d_skin < 28.0))
    solid = solid_mask.astype(np.float32)
    if not solid.any():
        return bgr
    out = bgr.astype(np.float32)
    mask_fill = ~solid_mask
    for sig in (3.0, 8.0):
        den = cv2.GaussianBlur(solid, (0, 0), sig)[..., None]
        near = cv2.GaussianBlur(out * solid[..., None], (0, 0), sig) / np.maximum(den, 1e-6)
        upd = mask_fill & (den[..., 0] > 1e-3)
        out[upd] = near[upd]
        solid = np.maximum(solid, (den[..., 0] > 0.05).astype(np.float32))
        mask_fill &= ~upd
    return np.clip(out, 0, 255).astype(np.uint8)


def _rebuild_crown(clean, top_clipped=True):
    """Nếu đỉnh tóc bị cắt phẳng ở mép trên ảnh pixar (top_clipped=True), dựng lại vòm đầu trơn mượt bằng cách kéo giãn dải tóc đỉnh
    thay vì chép lật ngược (tránh tạo búi tóc/vết gợn lật ảnh trên đỉnh đầu)."""
    if not top_clipped:
        return clean
    h, w = clean.shape[:2]
    a = clean[..., 3] > 20
    cut = np.where(a[:2].any(0))[0]
    if len(cut) < 8:
        return clean
    c0, c1 = int(cut.min()), int(cut.max())
    if c1 - c0 < 60:
        return clean
    top = np.where(a.any(0), np.argmax(a, 0), h)
    m = int(0.25 * (c1 - c0)) + 4
    xl, xr = max(c0 - m, 0), min(c1 + m, w - 1)
    while xl < c0 and top[xl] >= h:
        xl += 1
    while xr > c1 and top[xr] >= h:
        xr -= 1
    if xr <= xl + 10:
        return clean
    yl, yr = float(top[xl]), float(top[xr])
    hair_h = int(np.nonzero(a.any(1))[0].max()) if a.any() else h
    band = max(16, int(0.28 * hair_h))
    h_dome = int(np.clip((c1 - c0) * 0.16, 16, 75))
    pad_top = h_dome + 8
    out = np.zeros((h + pad_top, w, 4), np.uint8)
    out[pad_top:] = clean
    out[:pad_top, :, :3] = clean[0:1, :, :3]
    cx, rx = (xl + xr) / 2.0, (xr - xl) / 2.0 + 1e-6
    band_idx = np.arange(h, dtype=np.float32)
    for x in range(xl, xr + 1):
        base_line = yl + (yr - yl) * (x - xl) / max(xr - xl, 1)
        dome = base_line - (base_line + h_dome) * np.sqrt(max(0.0, 1.0 - ((x - cx) / rx) ** 2))
        t0 = float(top[x])
        if t0 >= h or dome >= t0 - 0.5:
            continue
        col = clean[:, x].astype(np.float32)
        new_top = pad_top + dome
        end = min(h + pad_top, int(pad_top + t0 + band))
        y_start = max(0, int(np.ceil(new_top)))
        if y_start >= end:
            continue
        ys = np.arange(y_start, end, dtype=np.float32)
        src_y = t0 + (ys - new_top) * band / max(end - new_top, 1e-3)
        for c in range(4):
            out[y_start:end, x, c] = np.clip(np.interp(src_y, band_idx, col[:, c]), 0, 255).astype(np.uint8)
        frac = y_start - new_top
        if y_start - 1 >= 0 and frac > 0:
            out[y_start - 1, x] = out[y_start, x]
            out[y_start - 1, x, 3] = int(out[y_start, x, 3] * frac)
    return out


def hair_crop(pid, return_x0=False):
    """Ảnh tóc BGRA cắt sát (như FaceAssetExtractor): màu từ ảnh pixar, alpha từ hair.png.
    Gọt sạch lông mày (kể cả phần bị mái che một bên), viền tai/má dưới mắt và viền da sáng bám ở mép cắt."""
    rgb = np.array(Image.open(os.path.join(sh.PIXAR_FULL, f"{pid}.png")).convert("RGB"))[..., ::-1]
    a = np.array(Image.open(os.path.join(sh.PARTS, pid, "hair.png")).convert("RGBA"))[..., 3]
    a = cv2.resize(a, rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    acc_mask_full = None
    acc_p = os.path.join(sh.PARTS, pid, "hair_accessory.png")
    if os.path.exists(acc_p):
        acc_mask_full = cv2.resize(
            np.array(Image.open(acc_p).convert("RGBA"))[..., 3],
            rgb.shape[1::-1],
            interpolation=cv2.INTER_NEAREST,
        ) > 25
    try:
        lm = sh.landmarks(pid)
    except Exception:
        lm = None

    bp = os.path.join(sh.PARTS, pid, "brows.png")
    if os.path.exists(bp):  # mái sát lông mày: mặt nạ tóc nuốt cả lông mày -> vệt đen chéo/đốm dưới mái (9004, 0010, 0020)
        b = cv2.resize(np.array(Image.open(bp).convert("RGBA"))[..., 3], rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 15
        r = max(6, rgb.shape[0] // 80)
        b_mask = cv2.dilate(b.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
        if lm is not None:  # chỉ đối xứng khi một bên lông mày bị cắt khuyết (>25%) và chỉ gọt sát mép ngoài (không đục lỗ giữa tóc mái như 0020)
            cx_n = int(round(float(lm[168, 0])))
            cnt_l, cnt_r = int(b[:, :cx_n].sum()), int(b[:, cx_n:].sum())
            if min(cnt_l, cnt_r) < 0.75 * max(cnt_l, cnt_r, 1):
                w_im = b.shape[1]
                xs_src = np.arange(w_im)
                xs_mir = 2 * cx_n - xs_src
                ok = (xs_mir >= 0) & (xs_mir < w_im)
                b_mir = np.zeros_like(b)
                b_mir[:, xs_src[ok]] = b[:, xs_mir[ok]]
                b_mask |= cv2.dilate(b_mir.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        a[b_mask] = 0

    fp = os.path.join(sh.PARTS, pid, "face.png")
    if os.path.exists(fp):
        face_rgba = np.array(Image.open(fp).convert("RGBA"))
        if face_rgba.shape[:2] != rgb.shape[:2]:
            face_rgba = cv2.resize(face_rgba, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        fa = face_rgba[..., 3] > 200
        if fa.any():
            ys_f, xs_f = np.where(fa)
            # Dưới ngang mắt: gọt viền tai/má Pixar còn dính ở mép cắt hair.png (an toàn, không chạm tóc mái trên trán)
            eye_y = int(round(float(lm[[33, 133, 362, 263], 1].mean()))) if lm is not None else int(ys_f.min() + 0.42 * (ys_f.max() - ys_f.min()))
            dist_hole = cv2.distanceTransform((a > 25).astype(np.uint8), cv2.DIST_L2, 5)
            below_eye = np.arange(rgb.shape[0])[:, None] >= eye_y
            face_ear_rim = (cv2.dilate((face_rgba[..., 3] > 20).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & below_eye & (dist_hole <= 16.0)
            a[face_ear_rim] = 0

            # Trên cả trán/thái dương: gọt dải pixel màu da sáng dính ở mép cắt (<= 10px) mà không đụng tóc vàng nhạt (so sánh LAB với lõi tóc)
            cy, cx = int(np.median(ys_f)), int(np.median(xs_f))
            ry = max(10, int((ys_f.max() - ys_f.min()) * 0.15))
            rx = max(10, int((xs_f.max() - xs_f.min()) * 0.15))
            patch = face_rgba[max(0, cy - ry):cy + ry, max(0, cx - rx):cx + rx]
            pm = patch[..., 3] > 200
            if pm.any():
                skin_rgb = np.median(patch[pm, :3], 0).astype(np.uint8)
                skin_lab = cv2.cvtColor(skin_rgb[None, None], cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
                dist_hole = cv2.distanceTransform((a > 25).astype(np.uint8), cv2.DIST_L2, 5)
                core = dist_hole > 12.0
                if core.any():
                    hair_lab = cv2.cvtColor(rgb[..., ::-1], cv2.COLOR_RGB2LAB).astype(np.float32)
                    core_lab = np.median(hair_lab[core], 0)
                    d_skin = np.linalg.norm(hair_lab - skin_lab[None, None], axis=2)
                    d_hair = np.linalg.norm(hair_lab - core_lab[None, None], axis=2)
                    # Gọt cả vùng bóng da màu cam/nâu ấm dính mép tóc đen/tối (0020) dựa theo độ lệch sắc độ (a, b)
                    d_skin_ab = np.linalg.norm(hair_lab[..., 1:] - skin_lab[None, None, 1:], axis=2)
                    d_hair_ab = np.linalg.norm(hair_lab[..., 1:] - core_lab[None, None, 1:], axis=2)
                    is_skin = (d_skin < 34.0) & (d_skin < d_hair * 0.90)
                    is_skin_shadow = (d_skin_ab < 12.0) & (d_hair_ab > 16.0) & (d_skin_ab < d_hair_ab * 0.65)
                    near_face = cv2.dilate((face_rgba[..., 3] > 20).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                    if acc_mask_full is not None:
                        near_face &= ~acc_mask_full
                    a[(dist_hole <= 10.0) & (a > 0) & near_face & (is_skin | is_skin_shadow)] = 0

    ys, xs = np.where(a > 15)
    assert len(ys), f"{pid}: không có tóc để cắt"
    y0, x0_c = int(ys.min()), int(xs.min())
    sl = (slice(y0, ys.max() + 1), slice(x0_c, xs.max() + 1))
    out = np.ascontiguousarray(np.dstack([rgb[sl], a[sl]]))
    if return_x0:
        return out, y0 <= 2, x0_c
    return out, y0 <= 2


FIT_OUTLINE = os.environ.get("FIT_OUTLINE", "0") == "1"  # kéo viền ngoài tóc (đỉnh + hai bên) khớp viền tóc mẫu, xem fit_outline (tắt: người dùng chọn ép ngang 0.88, 2026-11-20)
FIT_MARGIN = 4  # px khung 428x590: viền tóc dừng trong viền tóc mẫu chừng này
SQUEEZE_X = float(os.environ.get("SQUEEZE_X", "1" if FIT_OUTLINE else "0.95"))  # bóp tóc theo chiều ngang (1 = không bóp). 0.95: tóc mai ôm mép mặt, che nếp
                                                       # thái dương; 0.88: tóc hẹp hơn đầu, hở da cạnh tai
MESH_MARGIN = 8  # px khung 428x590: đuôi tóc dừng cách mép dưới mesh hair2 chừng này
MESH_UP = 90  # px khung 428x590: kéo đáy tóc lên tối đa khi ôm theo mesh (cũ: 25)
LIFT_WIN = 61  # px khung 428x590: bề rộng vùng nâng đuôi tóc cùng nhau (lớn: giữ dáng lọn; nhỏ: nâng sát từng lọn)
FILL_BANGS = os.environ.get("FILL_BANGS", "1") == "1"  # ghi phần tóc ngoài hair2 vào 3 mảnh tóc mai, chồng mờ dần (xem cuối bake_hair)
BANG_OVERLAP = float(os.environ.get("BANG_OVERLAP", "24"))  # px canvas: dải tóc mai chồng lên hair2
MESH_LIFT = os.environ.get("MESH_LIFT", "1") == "1"  # nâng đuôi tóc ra ngoài cả 4 mảnh tóc vào trong vùng mảnh (chỉ phần không mảnh nào vẽ được)
ALPHA_LO, ALPHA_HI = 30, 230  # alpha tóc dưới ALPHA_LO bỏ (bóng mờ), trên ALPHA_HI đặc
HQ = 2  # hệ số độ phân giải của ảnh lớp tóc dựng lại (1 = như Tuấn: 428x590). Atlas phải đủ lớn: swap_hair.TEX_TARGET


def hair_sheet_hq(hair, base, s, mesh=None, base_all=None, top_clipped=True, target_scale=None, front_target_y=None, center_ctrl_y=300.0, center_max_down=12.0, return_geom=False, face_cx_crop=None, acc_crop=None):
    """Port của AtlasBaker._bake_hair_sheet (tuan/atlas_baker.py) chạy ở độ phân giải gấp s: mọi số đo px của khe 428x590 nhân s
    (cỡ, nhân điểm, bán kính). Giữ các bước: bỏ viền trắng + khử màu nền viền, vẽ đỉnh đầu tròn bằng kéo giãn, cắt theo sọ/mái,
    ôm sọ (bóp tóc vào đầu theo đường điểm tựa), lấp khe viền bằng inpaint.
    hair: BGRA cắt sát; base: ảnh lớp hair2 gốc BGRA (428*s, 590*s); base_all: cả 4 mảnh tóc gốc cùng khung (giữ nguyên phần mái)."""
    odd = lambda n: int(n) | 1
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(n), odd(n)))
    Hc, Wc = 428 * s, 590 * s
    skull_src = base_all if base_all is not None else base
    cranial_soft = cv2.GaussianBlur(
        cv2.dilate((skull_src[:, :, 3] > 20).astype(np.uint8), ell(25 * s)).astype(np.float32),
        (odd(21 * s), odd(21 * s)),
        7.0 * s,
    )

    b, g, r, a = cv2.split(hair)
    a_work = a.copy(); a_work[a_work < 25] = 0
    a_work[(a_work < 180) & (r > 215) & (g > 215) & (b > 215)] = 0  # viền trắng dính nền
    bgr_clean = _decontaminate_edge(cv2.merge([b, g, r]), a_work)
    ys_c, xs_c = np.where(a_work > 25)
    if len(ys_c):
        crop_y0, crop_x0 = int(ys_c.min()), int(xs_c.min())
        sl = (slice(crop_y0, ys_c.max() + 1), slice(crop_x0, xs_c.max() + 1))
        clean = np.dstack([bgr_clean[sl], a_work[sl]])
    else:
        crop_y0, crop_x0 = 0, 0
        clean = hair.copy()
    work = _rebuild_crown(clean, top_clipped=top_clipped)
    pad_top = work.shape[0] - clean.shape[0]
    wth, wtw = work.shape[:2]; w_a = work[:, :, 3]; mid = wtw // 2
    front_ys = [np.where(w_a[:, x] > 20)[0].max() for x in range(max(0, mid - 25), min(wtw, mid + 26)) if len(np.where(w_a[:, x] > 20)[0])]
    front_y = np.median(front_ys) if front_ys else wth * 0.5

    if target_scale is not None:
        scale = float(target_scale) * s
        target_w = max(1, int(round(wtw * scale)))
        target_h = max(1, int(round(wth * scale)))
    else:
        target_w = 570 * s; scale = target_w / float(max(1, wtw)); target_h = int(wth * scale)
    scaled_rgb = cv2.resize(work[:, :, :3], (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    scaled_a = cv2.resize(work[:, :, 3], (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    scaled = cv2.merge([scaled_rgb[:, :, 0], scaled_rgb[:, :, 1], scaled_rgb[:, :, 2], scaled_a])
    ft_y = (220.0 if front_target_y is None else float(front_target_y)) * s
    pos_y = max(4 * s, min(60 * s, int(ft_y - front_y * scale)))
    if face_cx_crop is not None:
        face_cx_work = float(face_cx_crop) - float(crop_x0)
        pos_x = int(round(Wc / 2.0 - face_cx_work * scale))
    else:
        pos_x = (Wc - target_w) // 2
    geom = dict(scale=scale, pos_x=pos_x, pos_y=pos_y, crop_x0=crop_x0, crop_y0=crop_y0, pad_top=pad_top)
    raw = np.zeros((Hc, Wc, 4), np.uint8)
    src_x0 = max(0, -pos_x); dst_x0 = max(0, pos_x)
    ph, pw = min(Hc - pos_y, target_h), min(Wc - dst_x0, target_w - src_x0)
    if ph > 0 and pw > 0:
        raw[pos_y:pos_y + ph, dst_x0:dst_x0 + pw] = scaled[:ph, src_x0:src_x0 + pw]

    trim = np.clip(cranial_soft / 0.75, 0.0, 1.0); trim[:130 * s, :] = 1.0  # cắt theo sọ + 4 mảnh tóc (không cắt mất mái)
    if acc_crop is not None and acc_crop.any():
        ah, aw = acc_crop.shape[:2]
        acc_work = np.zeros((wth, wtw), np.uint8)
        sy1, sx1 = min(ah - crop_y0, wth - pad_top), min(aw - crop_x0, wtw)
        if sy1 > 0 and sx1 > 0:
            acc_work[pad_top:pad_top + sy1, :sx1] = acc_crop[crop_y0:crop_y0 + sy1, crop_x0:crop_x0 + sx1].astype(np.uint8) * 255
        acc_scaled = cv2.resize(acc_work, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        acc_raw = np.zeros((Hc, Wc), np.uint8)
        if ph > 0 and pw > 0:
            acc_raw[pos_y:pos_y + ph, dst_x0:dst_x0 + pw] = acc_scaled[:ph, src_x0:src_x0 + pw]
        trim = np.where(acc_raw > 127, 1.0, trim)
    raw[:, :, 3] = (raw[:, :, 3].astype(np.float32) * trim).astype(np.uint8)

    ctrl_x = np.array([0, 50, 110, 180, 240, 295, 350, 410, 480, 540, 590]) * s  # ôm sọ: giữ mái ngang trán, chỉ nâng khi đè xuống lông mày
    ctrl_y = np.array([270, 320, 375, 325, (center_ctrl_y + 305) / 2.0, center_ctrl_y, (center_ctrl_y + 305) / 2.0, 325, 375, 320, 270]) * s
    poly_bot = np.interp(np.arange(Wc), ctrl_x, ctrl_y)
    up = 25.0 * s  # kéo đáy tóc lên tối đa
    mask = raw[:, :, 3] > 20; has = mask.any(0)
    lift = None
    if mesh is not None:
        # mesh 4 mảnh (cùng khung): phần tóc dưới mép mesh bị cắt thẳng khi vẽ. Nâng cả đám đuôi tóc lên một lượng mượt
        # theo vùng, vừa đủ cho lọn dài nhất lọt vào mesh: các lọn giữ độ dài tương đối, đuôi nhọn như cũ.
        mh = mesh.any(0); mb = np.where(mh, Hc - 1 - np.argmax(mesh[::-1], 0), Hc).astype(np.float32)
        lift = (mh, mb, np.where(has, Hc - 1 - np.argmax(mask[::-1], 0), 0).astype(np.float32))
        up = MESH_UP * s
    y_top = np.where(has, np.argmax(mask, 0), 20.0 * s).astype(np.float32)
    y_bot = np.where(has, Hc - 1 - np.argmax(mask[::-1], 0), 250.0 * s).astype(np.float32)
    y_top = cv2.GaussianBlur(y_top.reshape(1, -1), (odd(41 * s), 1), 15.0 * s)[0]; y_bot = cv2.GaussianBlur(y_bot.reshape(1, -1), (odd(41 * s), 1), 15.0 * s)[0]
    yg = np.arange(Hc, dtype=np.float32)[:, None]; t_row = y_top[None, :]
    side_w = np.clip((np.abs(np.arange(Wc, dtype=np.float32) - Wc / 2.0) - 110.0 * s) / (70.0 * s), 0.0, 1.0)
    max_down = (center_max_down + (45.0 - center_max_down) * side_w) * s  # trán giữ mái tự nhiên, hai bên mai kéo xuống ôm thái dương
    delta_b = np.clip(poly_bot - y_bot, -25.0 * s, max_down); den = poly_bot - y_top
    if lift is not None:
        # đuôi tóc sau bước ôm sọ vẫn quá mép mesh -> nâng thêm; mức nâng lấy lớn nhất trong vùng LIFT_WIN rồi làm mượt để các lọn kề nhau
        # nâng cùng nhau (giữ dáng lọn). Chỉ cột phải nâng mới đổi; cột khác giữ đúng như bản của Tuấn.
        mh, mb, yb_raw = lift
        room = np.where(mh & has, (mb - MESH_MARGIN * s) - (yb_raw + delta_b), 0).astype(np.float32)
        need = -cv2.dilate(-room.reshape(1, -1), np.ones((1, odd(LIFT_WIN * s)), np.uint8))[0]
        need = np.minimum(cv2.GaussianBlur(need.reshape(1, -1), (odd(LIFT_WIN * s), 1), LIFT_WIN * s / 4)[0], room)
        extra = np.minimum(need, 0); act = extra < 0
        delta_b = delta_b + extra; den = np.where(act, y_bot - y_top, den)
    factor = np.clip((yg - t_row) / np.maximum(10.0 * s, den)[None, :], 0.0, 1.0)
    delta_b = np.clip(delta_b, -up, 60.0 * s)[None, :]
    disp = cv2.GaussianBlur(np.where(yg >= t_row, delta_b * (factor ** 1.3), 0.0).astype(np.float32), (odd(35 * s), odd(35 * s)), 15.0 * s)
    gx, gy = np.meshgrid(np.arange(Wc, dtype=np.float32), np.arange(Hc, dtype=np.float32))
    w_rgb = cv2.remap(raw[:, :, :3], gx, gy - disp, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    w_a = cv2.remap(raw[:, :, 3], gx, gy - disp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    w_a[w_a < 25] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((w_a > 0).astype(np.uint8))  # bỏ mảnh lạc, giữ mảnh lớn nhất và các mảnh sát hai bên
    if n > 2:
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); keep = lab == big
        for i in range(1, n):
            if i != big:
                lx = np.where(lab == i)[1]
                if len(lx) and (lx.min() < 130 * s or lx.max() > 460 * s):
                    keep |= lab == i
        w_a[~keep] = 0
    opaque = (w_a > 30).astype(np.uint8)
    fringe = (cv2.dilate(opaque, cv2.getStructuringElement(cv2.MORPH_RECT, (odd(11 * s), odd(11 * s)))) > 0) & (opaque == 0)
    rgb = cv2.inpaint(w_rgb, (fringe * 255).astype(np.uint8), 6 * s, cv2.INPAINT_TELEA)  # màu cho khe viền (không có tóc mẫu để lót)
    out = cv2.merge([rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2], w_a])
    return (out, geom) if return_geom else out


def fit_outline(comp, base, s):
    """Kéo viền ngoài của tóc (comp, BGRA) khớp viền tóc mẫu (base: lớp hair2 gốc, cùng khung): mỗi cột kéo đỉnh tóc lên đỉnh tóc mẫu
    (chân mái giữ nguyên), rồi mỗi hàng kéo mép trái/phải ra mép tóc mẫu. Lý do: rig bóp/giãn mạnh (2-3 lần) các tam giác hair2 ở hai bên
    khi xoay ngang; viền tóc mẫu nằm sát mép mesh nên đi theo mép, còn viền tóc nhỏ hơn nằm giữa vùng co giãn -> tóc lúc to lúc nhỏ, méo
    (đo bằng Cubism Core trên 9001, 2026-11-20)."""
    odd = lambda n: int(n) | 1
    H, W = comp.shape[:2]; m = FIT_MARGIN * s
    ba = base[..., 3] > 40
    fill = lambda v, ok, n: np.interp(np.arange(n), np.nonzero(ok)[0], v[ok]).astype(np.float32)
    sm = lambda v, k: cv2.GaussianBlur(v.reshape(1, -1).astype(np.float32), (odd(k * s), 1), k * s / 4)[0]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    # dọc: [đỉnh tóc mẫu + m, chân tóc] <- [đỉnh tóc, chân tóc]
    ha = comp[..., 3] > 40; okc = ba.any(0) & ha.any(0)
    if okc.sum() < 10:
        return comp
    ytb = fill(np.argmax(ba, 0) + m, okc, W); yth = fill(np.argmax(ha, 0), okc, W); ybh = fill(H - 1 - np.argmax(ha[::-1], 0), okc, W)
    ytb, yth, ybh = sm(ytb, 31), sm(yth, 31), sm(ybh, 31)
    k = (ybh - yth) / np.maximum(ybh - ytb, 1)
    map_y = np.where(gy < ybh[None], ybh[None] - (ybh[None] - gy) * k[None], gy).astype(np.float32)
    v = cv2.remap(comp, gx, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # ngang: [mép trái mẫu + m, mép phải mẫu - m] <- [mép trái, mép phải] của tóc, chỉ ở hàng có cả hai
    ha = v[..., 3] > 40; okr = ba.any(1) & ha.any(1)
    if okr.sum() < 10:
        return v
    xlb = fill(np.argmax(ba, 1) + m, okr, H); xrb = fill(W - 1 - np.argmax(ba[:, ::-1], 1) - m, okr, H)
    xlh = fill(np.argmax(ha, 1), okr, H); xrh = fill(W - 1 - np.argmax(ha[:, ::-1], 1), okr, H)
    xlb, xrb, xlh, xrh = (sm(a, 31) for a in (xlb, xrb, xlh, xrh))
    wr = np.clip(sm(okr.astype(np.float32), 31), 0, 1)[:, None]  # hàng không có tóc mẫu: giữ nguyên
    map_x = xlh[:, None] + (gx - xlb[:, None]) * ((xrh - xlh) / np.maximum(xrb - xlb, 1))[:, None]
    map_x = (wr * map_x + (1 - wr) * gx).astype(np.float32)
    return cv2.remap(v, map_x, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def bake_hair(D, texs, pid, size):
    """Thay tóc trực tiếp trên không gian canvas (size = W, H) theo viền thái dương thật & mốc mắt:
    - Đối xứng tuyệt đối hai bên thái dương (khóa mở trong của tóc khớp bề ngang da thật của rig, chồng ~6px mỗi bên).
    - Giữ nguyên 100% độ dài tóc mái (không bóp poly_bot, không ép trên lông mày cho BaseBoy; BaseGirl chỉ nâng nhẹ mũi mái nếu vượt đáy mesh).
    - Với BaseGirl (có HAIR_BACK): đồng bộ cùng một ma trận M_aff giữa tóc trước & tóc sau, gọt phần đè lên tai ở lớp tóc trước để tai tròn tự nhiên.
    """
    main_hair = sh.HAIR_MAIN
    bangs = list(sh.HAIR_BANGS)
    W_c, H_c = size

    # 1. Đo vùng da thật (alpha > 128) từ texture GỐC của rig (khớp chính xác với biến thể out_giu_mat)
    orig_texs = texs
    try:
        import json as _json
        _m3 = _json.load(open(os.path.join(sh.RIG["src_path"], sh.RIG["model_json"]), encoding="utf-8"))
        orig_texs = [
            np.array(Image.open(os.path.join(sh.RIG["src_path"], t)).convert("RGBA"))
            for t in _m3["FileReferences"]["Textures"]
        ]
    except Exception:
        pass
    face_im, _ = sh.render(D, orig_texs, [sh.FACE], size)
    scl = np.concatenate([D["Sclera_L"]["xy"], D["Sclera_R"]["xy"]])
    eye_y_m = float(scl[:, 1].mean())
    ty0, ty1 = max(0, int(eye_y_m - 75)), max(1, int(eye_y_m - 25))
    skin_band = face_im[ty0:ty1, :, 3] > 128
    xs_l = [np.nonzero(skin_band[r])[0].min() for r in range(skin_band.shape[0]) if skin_band[r].any()]
    xs_r = [np.nonzero(skin_band[r])[0].max() for r in range(skin_band.shape[0]) if skin_band[r].any()]
    skin_L_m = float(np.median(xs_l)) if xs_l else 358.0
    skin_R_m = float(np.median(xs_r)) if xs_r else 757.0
    skin_cx_m = (skin_L_m + skin_R_m) / 2.0
    skin_w_m = skin_R_m - skin_L_m

    # 2. Đọc ảnh màu gốc + mặt nạ tóc (đã gộp phụ kiện nếu có), siết mượt viền halo (không cắt ngưỡng cứng gây gai đỉnh đầu),
    # gọt sạch da/tai lọt vào hair.png rồi khử viền màu
    rgb_full = np.array(Image.open(os.path.join(sh.PIXAR_FULL, f"{pid}.png")).convert("RGB"))
    ha_raw = np.array(Image.open(os.path.join(sh.PARTS, pid, "hair.png")).convert("RGBA"))[..., 3].astype(np.float32)
    if ha_raw.shape[:2] != rgb_full.shape[:2]:
        ha_raw = cv2.resize(ha_raw, (rgb_full.shape[1], rgb_full.shape[0]), interpolation=cv2.INTER_CUBIC)

    acc_mask_full = np.zeros(ha_raw.shape, dtype=bool)
    acc_p = os.path.join(sh.PARTS, pid, "hair_accessory.png")
    if os.path.exists(acc_p):
        acc_a = np.array(Image.open(acc_p).convert("RGBA"))[..., 3]
        if acc_a.shape[:2] != rgb_full.shape[:2]:
            acc_a = cv2.resize(acc_a, (rgb_full.shape[1], rgb_full.shape[0]), interpolation=cv2.INTER_NEAREST)
        acc_mask_full = acc_a > 80

    # Siết mượt dải alpha bán trong suốt của ViTMatte (92..235 -> 0..255) + làm mịn nhẹ để đỉnh tóc trơn tuyệt đối
    ha_tight = np.clip((ha_raw - 92.0) / (235.0 - 92.0) * 255.0, 0.0, 255.0)
    ha_smooth = cv2.GaussianBlur(ha_tight, (0, 0), 0.8)
    ha_full = np.where(acc_mask_full, ha_raw, ha_smooth).astype(np.uint8)

    skin_med = None
    fp = os.path.join(sh.PARTS, pid, "face.png")
    if os.path.exists(fp):
        fa_im = np.array(Image.open(fp).convert("RGBA"))
        if fa_im.shape[:2] != rgb_full.shape[:2]:
            fa_im = cv2.resize(fa_im, (rgb_full.shape[1], rgb_full.shape[0]), interpolation=cv2.INTER_LINEAR)
        face_m = fa_im[..., 3] > 20
        pm = fa_im[..., 3] > 200
        if pm.any():
            skin_med = np.median(fa_im[pm, :3], axis=0)
            skin_lab = cv2.cvtColor(skin_med.astype(np.uint8)[None, None], cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
            hair_core_m = (cv2.erode((ha_full > 180).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~acc_mask_full
            if not hair_core_m.any():
                hair_core_m = (ha_full > 180) & ~acc_mask_full
            if hair_core_m.any():
                img_lab = cv2.cvtColor(rgb_full, cv2.COLOR_RGB2LAB).astype(np.float32)
                core_lab = np.median(img_lab[hair_core_m], axis=0)
                d_skin = np.linalg.norm(img_lab - skin_lab[None, None], axis=2)
                d_hair = np.linalg.norm(img_lab - core_lab[None, None], axis=2)
                # Gọt cả tai/viền da lọt vào hair.png (vd: tai phải & viền má/ngôi 0010, vết tai 0009)
                is_skin_px = (d_skin < 34.0) & (d_skin < d_hair * 0.88) & (img_lab[..., 0] > core_lab[0] + 10.0)
                skin_zone_near = cv2.dilate(face_m.astype(np.uint8), np.ones((95, 95), np.uint8)) > 0
                seed = face_m | (is_skin_px & skin_zone_near & (ha_full > 0) & ~acc_mask_full)
                _, s_lab = cv2.connectedComponents(seed.astype(np.uint8))
                face_cc = np.unique(s_lab[face_m])
                face_cc = face_cc[face_cc > 0]
                skin_bleed = np.isin(s_lab, face_cc) & is_skin_px & (ha_full > 0) & ~acc_mask_full
                # Gọt thêm viền da mỏng (<= 6px) sát mép face.png bị pha màu ở má/trán
                face_rim = (cv2.dilate(face_m.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & ~acc_mask_full
                rim_skin = face_rim & (d_skin < 42.0) & (d_skin < d_hair * 0.95) & (ha_full > 0)
                ha_full[skin_bleed | rim_skin] = 0

    bgr_clean = _decontaminate_edge(rgb_full[..., ::-1], ha_full, skin_rgb=skin_med)
    if acc_mask_full.any():
        bgr_clean = np.where(acc_mask_full[..., None], rgb_full[..., ::-1], bgr_clean)
    rgb_clean = bgr_clean[..., ::-1].astype(np.float32)

    # 3. Tính ma trận căn chỉnh M_aff khớp thái dương & trục mắt
    lm = sh.landmarks(pid)
    eye_y_p = float(lm[[33, 133, 362, 263], 1].mean())
    w_lm = max(1.0, float(lm[454, 0] - lm[234, 0]))
    cx_lm = float(lm[234, 0] + lm[454, 0]) / 2.0

    by0, by1 = max(0, int(round(eye_y_p - 30))), max(1, int(round(eye_y_p - 5)))
    h_band = ha_full[by0:by1] > 90
    in_Ls, in_Rs = [], []
    mid = int(round(cx_lm))
    for r in range(h_band.shape[0]):
        xs = np.nonzero(h_band[r])[0]
        lh, rh = xs[xs < mid], xs[xs > mid]
        if len(lh) and len(rh):
            in_Ls.append(lh.max())
            in_Rs.append(rh.min())
    if len(in_Ls) >= 5:
        in_L_p, in_R_p = float(np.median(in_Ls)), float(np.median(in_Rs))
        cx_p = (in_L_p + in_R_p) / 2.0
        in_w_p = max(1.0, in_R_p - in_L_p)
        sx = (skin_w_m - (16.0 if not sh.HAIR_BACK else 12.0)) / in_w_p
    else:
        cx_p = cx_lm
        sx = (skin_w_m - 8.0) / w_lm
    base_s = skin_w_m / w_lm
    sy = float(np.clip(sx, 0.90 * base_s, 1.06 * base_s))
    tx = skin_cx_m - sx * cx_p
    ty = eye_y_m - sy * eye_y_p
    M_aff = np.float32([[sx, 0.0, tx], [0.0, sy, ty]])

    # 4. Dựng lớp tóc trước (HAIR_MAIN + HAIR_BANGS) với INTER_CUBIC cho viền đỉnh mượt
    a_front = ha_full.astype(np.float32)
    hair_front_pre = np.dstack([rgb_clean * (a_front[..., None] / 255.0), a_front])
    canvas_f = np.clip(cv2.warpAffine(hair_front_pre, M_aff, size, flags=cv2.INTER_CUBIC, borderValue=0), 0.0, 255.0)
    # Làm mượt nhẹ riêng đường biên ngoài của alpha trên canvas 1080x1920 để triệt tiêu hẳn vết lồi nhỏ từ ViTMatte
    edge_band = (canvas_f[..., 3] > 2) & (canvas_f[..., 3] < 248)
    if edge_band.any():
        a_sm = cv2.GaussianBlur(canvas_f[..., 3], (0, 0), 1.3)
        band_dil = cv2.dilate(edge_band.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rgb_u = np.where(canvas_f[..., 3:] > 1, canvas_f[..., :3] * 255.0 / np.maximum(canvas_f[..., 3:], 1e-6), 0.0)
        a_new = np.where(band_dil, a_sm, canvas_f[..., 3])
        canvas_f[..., 3] = a_new
        canvas_f[..., :3] = rgb_u * (a_new[..., None] / 255.0)

    # Với BaseBoy: lấp kín toàn bộ khe trắng ở góc trán/thái dương (như 0008, 0020) bằng flood-fill lỗ kín + close
    if not sh.HAIR_BACK:
        hm_solid = canvas_f[..., 3] > 180
        fm_solid = face_im[..., 3] > 220
        union_hf = (hm_solid | fm_solid).astype(np.uint8)
        inv_hf = (1 - union_hf).astype(np.uint8)
        _, cc_lab = cv2.connectedComponents(inv_hf)
        border_labs = set(np.unique(cc_lab[0, :])) | set(np.unique(cc_lab[-1, :])) | set(np.unique(cc_lab[:, 0])) | set(np.unique(cc_lab[:, -1]))
        enclosed_holes = (inv_hf > 0) & ~np.isin(cc_lab, list(border_labs))
        closed_hf = cv2.morphologyEx(union_hf, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))) > 0
        skull_gap = (enclosed_holes | (closed_hf & (union_hf == 0))) & (np.arange(H_c)[:, None] < eye_y_m)
        if skull_gap.any():
            gap_dil = cv2.dilate(skull_gap.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            loc_rgb, _ = _local_propagate_rgb(canvas_f, hm_solid)
            w_g = cv2.GaussianBlur(gap_dil.astype(np.float32), (0, 0), 2.0)[..., None]
            under_g = np.dstack([loc_rgb * w_g, w_g * 255.0])
            canvas_f = canvas_f + under_g * (1.0 - canvas_f[..., 3:] / 255.0)

    _, front_m = sh.render(D, texs, sh.HAIR, size)
    if sh.HAIR_BACK:
        # Trên BaseGirl: mảnh tóc mái giữa trán kết thúc ở y~748; chỉ nâng nhẹ đúng mũi mái nếu vượt đáy mesh để không bị cắt ngang
        fm_has = (front_m > 0).any(0)
        fm_bot = np.where(fm_has, H_c - 1 - np.argmax((front_m > 0)[::-1], 0), H_c).astype(np.float32)
        bx_l, bx_r = int(skin_L_m + 25), int(skin_R_m - 25)
        bang_zone = canvas_f[: int(eye_y_m + 15), bx_l:bx_r, 3] > 30
        lift_col = np.zeros(W_c, np.float32)
        for x in range(bx_l, bx_r):
            ys_b = np.nonzero(bang_zone[:, x - bx_l])[0]
            if len(ys_b):
                b_bot = float(ys_b.max())
                if b_bot > fm_bot[x] - 2.0:
                    lift_col[x] = (fm_bot[x] - 2.0) - b_bot
        if (lift_col < 0).any():
            lift_s = -cv2.dilate((-lift_col).reshape(1, -1), np.ones((1, 41), np.uint8))[0]
            lift_s = cv2.GaussianBlur(lift_s.reshape(1, -1), (61, 1), 15.0)[0]
            gx, gy = np.meshgrid(np.arange(W_c, dtype=np.float32), np.arange(H_c, dtype=np.float32))
            y_top_f = 420.0
            fac = np.clip((gy - y_top_f) / np.maximum(fm_bot[None, :] - y_top_f, 40.0), 0.0, 1.0)
            v_mask = np.clip((eye_y_m + 30.0 - gy) / 30.0, 0.0, 1.0)
            disp_y = lift_s[None, :] * (fac ** 1.3) * v_mask
            canvas_f = cv2.remap(canvas_f, gx, gy - disp_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # Gọt phần tóc trước đè lên vành tai rig (áp dụng cho CẢ BaseBoy lẫn BaseGirl để không che lỗ tai)
    ear_parts = [n for n in ("ear_L", "ear_R") if n in D]
    if ear_parts:
        ear_im, _ = sh.render(D, orig_texs, ear_parts, size)
        ear_a = ear_im[..., 3] > (30 if not sh.HAIR_BACK else 70)
        ys_e = np.nonzero(ear_a)[0]
        if len(ys_e):
            if not sh.HAIR_BACK:
                ear_cut = ear_a & (np.arange(H_c)[:, None] >= int(ys_e.min()) + 2)
                ear_keep = 1.0 - cv2.GaussianBlur(ear_cut.astype(np.float32), (0, 0), 1.5)
            else:
                ear_cut = ear_a & (np.arange(H_c)[:, None] >= int(ys_e.min()) + 10)
                ear_keep = 1.0 - cv2.GaussianBlur(ear_cut.astype(np.float32), (0, 0), 2.5)
            canvas_f *= ear_keep[..., None]

    # Xóa sạch texture tóc cũ rồi nướng tóc trước
    for n in sh.HAIR + list(sh.HAIR_BACK):
        if n in D:
            t = texs[D[n]["tex"]]
            t[sh.uv_mask(D, [n], t.shape[0])] = 0

    sh.bake(canvas_f, D, texs, [main_hair])
    if FILL_BANGS and bangs:
        h2 = sh.render(D, texs, [main_hair], size)[1]
        dist = cv2.distanceTransform((h2 > 0).astype(np.uint8), cv2.DIST_L2, 5)
        w = np.where(h2 > 0, np.clip(1.0 - dist / BANG_OVERLAP, 0.0, 1.0), 1.0).astype(np.float32)
        outside = ((h2 == 0) & (canvas_f[..., 3] > 8)) | ((h2 > 0) & (w > 0) & (canvas_f[..., 3] > 220))
        cut = ((canvas_f[..., 3] > 128) & (front_m == 0) & (np.arange(H_c)[:, None] < eye_y_m)).sum() / max((canvas_f[..., 3] > 128).sum(), 1)
        print(f"  {pid}: tóc trên mắt nằm ngoài mesh trước: {cut:.1%}", flush=True)
        sh.bake(canvas_f * w[..., None], D, texs, bangs, only=outside.astype(np.uint8))

    # 5. Dựng lớp tóc sau (HAIR_BACK / ArtMesh2 cho nữ) bằng ĐÚNG M_aff của tóc trước
    if sh.HAIR_BACK:
        ys_fg = np.where(rgb_full.min(2) < 245)[0]
        ys_ha = np.where(ha_full > 15)[0]
        ha_back = ha_full.astype(np.float32).copy()
        if len(ys_fg) and len(ys_ha) and (ys_fg.max() - ys_ha.max()) <= 5:
            y_max = int(ys_ha.max())
            fh = 36
            y0_f = max(0, y_max - fh + 1)
            fade = (np.linspace(1.0, 0.0, y_max - y0_f + 1, dtype=np.float32) ** 1.4)[:, None]
            ha_back[y0_f : y_max + 1] *= fade

        hair_back_pre = np.dstack([rgb_clean * (ha_back[..., None] / 255.0), ha_back])
        canvas_b = np.clip(cv2.warpAffine(hair_back_pre, M_aff, size, flags=cv2.INTER_CUBIC, borderValue=0), 0.0, 255.0)

        ds_white = cv2.erode((rgb_full.min(2) > 240).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        ds_white_c = cv2.warpAffine(ds_white, M_aff, size, flags=cv2.INTER_NEAREST, borderValue=1.0) > 0.5

        ha_b = canvas_b[..., 3] > 180
        if ha_b.any():
            hair_core = cv2.erode((canvas_b[..., 3] > 210).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            if not hair_core.any():
                hair_core = ha_b
            # Dùng alpha thật của face/Neck/ear (không dùng mesh polygon) để lấp kín khe hở giữa đầu rig và tóc sau (hết vằn 0003)
            neck_im, _ = sh.render(D, orig_texs, ["Neck"], size) if "Neck" in D else (np.zeros_like(face_im), None)
            ear_parts = [n for n in ("ear_L", "ear_R") if n in D]
            ear_im_b, _ = sh.render(D, orig_texs, ear_parts, size) if ear_parts else (np.zeros_like(face_im), None)
            rig_head_solid = (face_im[..., 3] > 180) | (neck_im[..., 3] > 180) | (ear_im_b[..., 3] > 180)

            union = (ha_b | rig_head_solid).astype(np.uint8)
            inv = (1 - union).astype(np.uint8)
            _, lab = cv2.connectedComponents(inv)
            bdr = set(np.unique(lab[0, :])) | set(np.unique(lab[-1, :])) | set(np.unique(lab[:, 0])) | set(np.unique(lab[:, -1]))
            enc = (inv > 0) & ~np.isin(lab, list(bdr))
            closed = cv2.morphologyEx(union, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))) > 0
            gap_raw = (enc | (closed & (union == 0))) & ~ds_white_c

            # Chỉ giữ các khe tiếp giáp với tóc thật (không tràn ra ngoài nền trắng của tóc buộc 2 bên như 0009)
            ha_dil = cv2.dilate(ha_b.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            _, glab = cv2.connectedComponents(gap_raw.astype(np.uint8))
            keep_g = np.unique(glab[gap_raw & ha_dil])
            keep_g = keep_g[keep_g > 0]
            gap_only = np.isin(glab, keep_g)

            # Lấp đặc 100% phía sau nửa trên khuôn mặt trên ArtMesh2 để khi xoay đầu trái/phải không bị hở lỗ đen (như 0005)
            upper_face_back = (cv2.erode((face_im[..., 3] > 200).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (
                np.arange(H_c)[:, None] < eye_y_m + 60
            )
            gap_only = gap_only | upper_face_back

            if gap_only.any():
                # Chồng mép 5px vào tóc/đầu để alpha đạt 255 liên tục tại ranh giới, triệt tiêu vằn sáng
                gap_fill = cv2.dilate(gap_only.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                local_rgb, strand_det = _local_propagate_rgb(canvas_b, hair_core)
                dist_in = cv2.distanceTransform((~ha_b).astype(np.uint8), cv2.DIST_L2, 5)
                shadow = 0.78 + 0.22 * np.exp(-dist_in / 40.0)
                strand_fade = np.exp(-dist_in / 55.0)[..., None]
                fill_rgb = np.clip(local_rgb + strand_det * strand_fade * 1.15, 0.0, 255.0) * shadow[..., None]
                fill_mask = cv2.GaussianBlur(gap_fill.astype(np.float32), (0, 0), 2.0)
                under_fill = np.zeros_like(canvas_b)
                under_fill[..., :3] = fill_rgb * fill_mask[..., None]
                under_fill[..., 3] = fill_mask * 255.0
                canvas_b = canvas_b + under_fill * (1.0 - canvas_b[..., 3:] / 255.0)

        sh.bake(canvas_b, D, texs, sh.HAIR_BACK)


def _local_propagate_rgb(canvas_rgba, solid_mask):
    """Lan màu tóc cục bộ mượt + vân sợi dọc từ các pixel tóc đặc (chạy cỡ 1/4 & 1/2 cho nhanh)."""
    H, W = canvas_rgba.shape[:2]
    rgb_u8 = np.zeros((H, W, 3), np.uint8)
    a = canvas_rgba[..., 3:] / 255.0
    rgb_u8[solid_mask] = np.clip(canvas_rgba[solid_mask, :3] / np.maximum(a[solid_mask], 1e-6), 0.0, 255.0).astype(np.uint8)
    sw, sh_ = max(1, W // 4), max(1, H // 4)
    small_rgb = cv2.resize(rgb_u8, (sw, sh_), interpolation=cv2.INTER_AREA)
    small_mask = (cv2.resize(solid_mask.astype(np.uint8), (sw, sh_), interpolation=cv2.INTER_NEAREST) == 0).astype(np.uint8)
    filled_s = cv2.inpaint(small_rgb, small_mask, 5, cv2.INPAINT_TELEA).astype(np.float32)
    smooth_s = cv2.GaussianBlur(filled_s, (0, 0), 3.5)
    smooth = cv2.resize(smooth_s, (W, H), interpolation=cv2.INTER_LINEAR)

    # Trích xuất vân sợi tóc dọc từ vùng tóc thật (cỡ 1/2) rồi kéo dọc vào vùng lấp gần mép
    hw, hh = max(1, W // 2), max(1, H // 2)
    hrgb = cv2.resize(rgb_u8, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    hkw = cv2.resize(solid_mask.astype(np.float32), (hw, hh), interpolation=cv2.INTER_NEAREST)
    base_den = np.maximum(cv2.GaussianBlur(hkw, (11, 3), 0)[..., None], 1e-4)
    base_loc = cv2.GaussianBlur(hrgb * hkw[..., None], (11, 3), 0) / base_den
    detail = np.where(hkw[..., None] > 0.5, hrgb - base_loc, 0.0)
    prop_den = cv2.GaussianBlur(hkw, (5, 71), 0)
    det_prop = cv2.GaussianBlur(detail * hkw[..., None], (5, 71), 0) / np.maximum(prop_den[..., None], 1e-4)
    det_prop = np.where(prop_den[..., None] > 1e-3, det_prop, 0.0)
    strand_full = cv2.resize(det_prop, (W, H), interpolation=cv2.INTER_LINEAR)

    w = cv2.GaussianBlur(solid_mask.astype(np.float32), (0, 0), 4.0)[..., None]
    base = rgb_u8.astype(np.float32) * w + smooth * (1.0 - w)
    return base, strand_full


def _bake_back_hair(D, texs, pid, size, old_a, hair_bgra, top_clipped, front_a=None, front_geom=None, Mc=None, layer_size=None, s=HQ):
    """Dựng và nướng tóc sau (Hair_BACK / ArtMesh2) cho model nữ: dùng cùng hệ quy chiếu căn chỉnh với tóc trước
    (đồng bộ tỉ lệ, tâm, SQUEEZE_X), giữ toàn bộ dáng đuôi tóc dài, chỉ lấp phần rỗng sau đầu/cổ bằng màu tóc cục bộ + bóng mượt."""
    for n in sh.HAIR_BACK:
        if n in D:
            t = texs[D[n]["tex"]]
            t[sh.uv_mask(D, [n], t.shape[0])] = 0

    b, g, r, a = cv2.split(hair_bgra)
    a_work = a.copy(); a_work[a_work < 25] = 0
    a_work[(a_work < 180) & (r > 215) & (g > 215) & (b > 215)] = 0
    # Gọt viền da/tai Pixar dính ở mép cắt bên trong của hair.png (nguyên nhân gây viền hồng hình mặt/tai sau má)
    fp = os.path.join(sh.PARTS, pid, "face.png")
    if os.path.exists(fp):
        ha_full = np.array(Image.open(os.path.join(sh.PARTS, pid, "hair.png")).convert("RGBA"))[..., 3]
        fa_full = np.array(Image.open(fp).convert("RGBA"))[..., 3]
        if fa_full.shape != ha_full.shape:
            fa_full = cv2.resize(fa_full, (ha_full.shape[1], ha_full.shape[0]), interpolation=cv2.INTER_NEAREST)
        ys_h, xs_h = np.where(ha_full > 15)
        if len(ys_h):
            fa_crop = fa_full[ys_h.min():ys_h.max() + 1, xs_h.min():xs_h.max() + 1]
            if fa_crop.shape == a_work.shape:
                face_rim = cv2.dilate((fa_crop > 20).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                a_work[face_rim] = 0
    bgr_clean = _decontaminate_edge(cv2.merge([b, g, r]), a_work)
    clean = np.dstack([bgr_clean, a_work])
    work = _rebuild_crown(clean, top_clipped=top_clipped)
    back_pad_top = work.shape[0] - clean.shape[0]

    # Làm mờ mềm 36-40px đáy nếu tóc chạm mép dưới tiền cảnh dataset (tránh đường cắt ngang cứng)
    pix_rgb = np.array(Image.open(os.path.join(sh.PIXAR_FULL, f"{pid}.png")).convert("RGB"))
    ys_fg_all = np.where(pix_rgb.min(2) < 245)[0]
    ha_full_check = np.array(Image.open(os.path.join(sh.PARTS, pid, "hair.png")).convert("RGBA"))[..., 3]
    ys_ha_all, xs_ha_all = np.where(ha_full_check > 15)
    touches_ds_bot = len(ys_fg_all) and len(ys_ha_all) and ((ys_fg_all.max() - ys_ha_all.max()) <= 5)
    if (a_work[-3:] > 30).any() or touches_ds_bot:
        fade_h = min(40, work.shape[0] // 6)
        fade = (np.linspace(1.0, 0.0, fade_h, dtype=np.float32) ** 1.4)[:, None]
        work[-fade_h:, :, 3] = (work[-fade_h:, :, 3].astype(np.float32) * fade).astype(np.uint8)

    work_rgba = cv2.cvtColor(work, cv2.COLOR_BGRA2RGBA).astype(np.float32)
    work_rgba[..., :3] *= work_rgba[..., 3:] / 255.0

    # Mặt nạ nền trắng gốc của dataset (để không tô mảng tóc giả vào khoảng trống giữa 2 chùm tóc buộc như 0009)
    ds_white_work = None
    if len(ys_ha_all):
        ds_white = cv2.erode((pix_rgb.min(2) > 240).astype(np.uint8), np.ones((5, 5), np.uint8))
        if ds_white.shape[:2] != ha_full_check.shape[:2]:
            ds_white = cv2.resize(ds_white, (ha_full_check.shape[1], ha_full_check.shape[0]), interpolation=cv2.INTER_NEAREST)
        ds_white_crop = ds_white[ys_ha_all.min():ys_ha_all.max() + 1, xs_ha_all.min():xs_ha_all.max() + 1]
        if ds_white_crop.shape == a_work.shape:
            ds_white_work = np.ones((work.shape[0], work.shape[1]), np.float32)
            ds_white_work[back_pad_top:] = ds_white_crop.astype(np.float32)

    if front_geom is not None and Mc is not None and layer_size is not None:
        # Dùng đúng chuỗi biến đổi của tóc trước (chỉ bỏ MESH_LIFT và cắt đuôi) để đỉnh & hai bên khớp liền với hair2
        W_l, H_l = layer_size
        Wc = 590.0 * s
        sc = front_geom["scale"]
        M_w2s = np.float32([
            [sc, 0.0, front_geom["pos_x"] - front_geom["crop_x0"] * sc],
            [0.0, sc, front_geom["pos_y"] + (front_geom["pad_top"] - front_geom["crop_y0"] - back_pad_top) * sc],
            [0.0, 0.0, 1.0],
        ])
        M_sq = np.float32([
            [SQUEEZE_X, 0.0, Wc * 0.5 * (1.0 - SQUEEZE_X)],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        M_s2n = np.float32([[W_l / 590.0, 0.0, 0.0], [0.0, H_l / 428.0, 0.0], [0.0, 0.0, 1.0]])
        M_n2c = np.vstack([np.float32(Mc) / 2.0, [0.0, 0.0, 1.0]])
        M = (M_n2c @ M_s2n @ M_sq @ M_w2s)[:2]
    else:
        ys_o, xs_o = np.nonzero(old_a > 128)
        sc = (xs_o.max() - xs_o.min()) / max(work.shape[1], 1)
        M = np.float32([[sc, 0, (xs_o.min() + xs_o.max()) / 2 - sc * work.shape[1] / 2], [0, sc, ys_o.min()]])

    canvas = cv2.warpAffine(work_rgba, M, size, flags=cv2.INTER_LINEAR, borderValue=0)
    ds_white_canvas = (
        cv2.warpAffine(ds_white_work, M, size, flags=cv2.INTER_NEAREST, borderValue=1.0) > 0.5
        if ds_white_work is not None
        else np.zeros(canvas.shape[:2], bool)
    )

    # Lấp khoảng trống sau đầu/tai/cổ bằng màu tóc cục bộ, KHÔNG lấp đè lên vùng vốn là nền trắng (giữ khoảng trống giữa 2 chùm tóc buộc)
    ha = canvas[..., 3] > 180
    if ha.any():
        hair_core = cv2.erode((canvas[..., 3] > 210).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if not hair_core.any():
            hair_core = ha
        _, face_occ = sh.render(D, texs, [sh.FACE], size)
        _, neck_occ = sh.render(D, texs, ["Neck"], size) if "Neck" in D else (None, np.zeros_like(face_occ))
        head_zone = (cv2.dilate((face_occ > 0).astype(np.uint8), np.ones((21, 45), np.uint8)) > 0) | (
            cv2.dilate((neck_occ > 0).astype(np.uint8), np.ones((9, 35), np.uint8)) > 0
        )
        ear_parts = [n for n in ("ear_L", "ear_R") if n in D]
        ear_zone = np.zeros(ha.shape, dtype=bool)
        if ear_parts:
            _, ear_occ = sh.render(D, texs, ear_parts, size)
            head_zone |= cv2.dilate((ear_occ > 0).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            ear_zone = cv2.dilate((ear_occ > 0).astype(np.uint8), np.ones((65, 65), np.uint8)) > 0
        interior = np.zeros(ha.shape, dtype=np.uint8)
        for y in np.nonzero(ha.any(1) & head_zone.any(1))[0]:
            xs = np.nonzero(ha[y])[0]
            if len(xs) >= 2 and (xs[-1] - xs[0]) > 40:
                interior[y, xs[0]:xs[-1] + 1] = 1
        interior = cv2.morphologyEx(interior, cv2.MORPH_CLOSE, np.ones((140, 1), np.uint8))
        closed_ha = cv2.morphologyEx(ha.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 110))) > 0
        gap_only = (((interior > 0) & head_zone) | (closed_ha & ear_zone)) & ~ds_white_canvas
        if gap_only.any():
            local_rgb, strand_det = _local_propagate_rgb(canvas, hair_core)
            dist_in = cv2.distanceTransform((~ha).astype(np.uint8), cv2.DIST_L2, 5)
            shadow = 0.78 + 0.22 * np.exp(-dist_in / 40.0)
            strand_fade = np.exp(-dist_in / 55.0)[..., None]
            fill_rgb = np.clip(local_rgb + strand_det * strand_fade * 1.15, 0.0, 255.0) * shadow[..., None]
            fill_mask = cv2.GaussianBlur(gap_only.astype(np.float32), (0, 0), 2.0)
            under_fill = np.zeros_like(canvas)
            under_fill[..., :3] = fill_rgb * fill_mask[..., None]
            under_fill[..., 3] = fill_mask * 255.0
            canvas = canvas + under_fill * (1.0 - canvas[..., 3:] / 255.0)

    sh.bake(canvas, D, texs, sh.HAIR_BACK)
