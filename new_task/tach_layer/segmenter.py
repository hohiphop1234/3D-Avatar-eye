"""Tách 8 layer khuôn mặt chibi/2D bằng SegFormer + MediaPipe + SAM 2.1 + ViTMatte + OpenCV.

Đầu ra 8 layer (PNG RGBA 512x512):
  hair, eye_left, eye_right, eyes, nose, mouth, face_skin, remainder
Cùng iris_left, iris_right nội bộ để bước 3 lấy màu tròng mắt.
"""

import os
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image
import torch

EYE = {
    "right": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "left": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
}
IRIS = {"right": [468, 469, 470, 471, 472], "left": [473, 474, 475, 476, 477]}
MOUTH_POLY = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    409, 270, 269, 267, 0, 37, 39, 40, 185,
]
OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
CLS = {"hair": [13], "eyes": [4, 5], "nose": [2], "mouth": [10, 11, 12]}
SKIN_IDS = (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17)
LAYER_NAMES = (
    "hair",
    "eye_left",
    "eye_right",
    "eyes",
    "nose",
    "mouth",
    "face_skin",
    "remainder",
)

OVERLAY_COLORS = {
    "hair": (140, 80, 210),
    "hair_accessory": (255, 110, 180),
    "eye_left": (0, 200, 255),
    "eye_right": (0, 220, 180),
    "nose": (255, 160, 60),
    "mouth": (240, 70, 90),
    "face_skin": (255, 210, 150),
    "remainder": (80, 190, 120),
}


def _blob_points(mask: np.ndarray) -> list[list[int]]:
    """Điểm đại diện sâu nhất bên trong mỗi blob lớn của mask."""
    n, cl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return []
    max_area = st[1:, cv2.CC_STAT_AREA].max()
    pts = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.05 * max_area:
            continue
        d = cv2.distanceTransform((cl == i).astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(d.argmax(), d.shape)
        pts.append([int(x), int(y)])
    return pts


def _refine_landmarks(rgb: np.ndarray, m: dict[str, np.ndarray], pts: np.ndarray) -> dict[str, np.ndarray]:
    """Tinh chỉnh mask mắt, tròng mắt, mũi, miệng, tóc dựa trên 478 điểm MediaPipe."""
    h, w = rgb.shape[:2]
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    eye_sides = {}

    for side, idx in EYE.items():
        # MediaPipe "right" là mắt bên trái ảnh (x nhỏ), "left" là mắt bên phải ảnh (x lớn)
        img_side = "left" if side == "right" else "right"
        e = np.zeros((h, w), np.uint8)
        cv2.fillPoly(e, [pts[idx].astype(np.int32)], 1)

        seg = m["eyes"].astype(np.uint8)
        n_c, cl = cv2.connectedComponents(seg)
        cx, cy = pts[idx].mean(0)
        ew = max(1.0, pts[idx, 0].max() - pts[idx, 0].min())
        sel = np.zeros((h, w), np.uint8)
        for c in range(1, n_c):
            yy, xx = np.where(cl == c)
            if abs(xx.mean() - cx) < 0.6 * ew and abs(yy.mean() - cy) < 0.6 * ew:
                sel[cl == c] = 1

        both = np.argwhere((e | sel) > 0)[:, ::-1].astype(np.int32)
        e = np.zeros((h, w), np.uint8)
        if len(both) >= 3:
            cv2.fillConvexPoly(e, cv2.convexHull(both), 1)

        # Tròng mắt nội bộ (để bước 3 trích màu mắt)
        if len(pts) > 477:
            ic = pts[IRIS[side][0]]
            r = np.linalg.norm(pts[IRIS[side][1:]] - ic, axis=1).mean()
            pm = cv2.circle(np.zeros((h, w), np.uint8), (int(ic[0]), int(ic[1])), max(2, int(round(1.4 * r))), 1, -1)
            iris = (pm & e) > 0
            Rd = 1.4 * r
            yy, xx = np.mgrid[0:h, 0:w]
            outer = np.hypot(xx - ic[0], yy - ic[1]) > 0.6 * Rd
            sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
            bad = (luma > 140) & (sat < 80)
            if m["nose"].sum() > 50:
                labc = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                bad |= np.linalg.norm(labc - np.median(labc[m["nose"]], axis=0), axis=2) < 25
            iris &= ~(outer & bad)
            iris = cv2.morphologyEx(iris.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            pn, pl = cv2.connectedComponents(iris)
            if pn > 1:
                best = max(range(1, pn), key=lambda i: (pl == i).sum())
                yy2, xx2 = np.nonzero(pl == best)
                iris = (cv2.fillConvexPoly(np.zeros((h, w), np.uint8), cv2.convexHull(np.stack([xx2, yy2], 1).astype(np.int32)), 1) > 0) & (e > 0)
            else:
                iris = iris > 0
            m[f"iris_{img_side}"] = iris

        # Gộp thêm viền mi tối sát mép trên mắt cho eye_left/eye_right trông tự nhiên
        x0, x1 = pts[idx, 0].min(), pts[idx, 0].max()
        y0, y1 = pts[idx, 1].min(), pts[idx, 1].max()
        k = max(5, int(0.3 * (x1 - x0))) | 1
        ring = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        band = ring & (e == 0) & (np.arange(h)[:, None] < (y0 + y1) / 2)
        lash = np.zeros((h, w), bool)
        if band.sum():
            c = band & (luma < np.percentile(luma[band], 35))
            lash = cv2.morphologyEx(c.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0

        eye_sides[f"eye_{img_side}"] = (e > 0) | lash

    m["eye_left"] = eye_sides["eye_left"]
    m["eye_right"] = eye_sides["eye_right"]
    m["eyes"] = m["eye_left"] | m["eye_right"]

    # Mũi: cắt phần phía trên mắt, giữ blob gần đầu mũi nhất
    ey = np.where(m["eyes"])[0]
    if len(ey):
        m["nose"][: int(ey.min()), :] = False
    nn, nl = cv2.connectedComponents(m["nose"].astype(np.uint8))
    if nn > 2:
        tip = pts[1].astype(int)
        tip = (min(max(tip[1], 0), h - 1), min(max(tip[0], 0), w - 1))
        d = [(np.hypot(*(np.argwhere(nl == i).mean(0) - tip)), i) for i in range(1, nn)]
        m["nose"] = nl == min(d)[1]
    if m["nose"].sum() < 20:
        # Dự phòng nếu SegFormer bỏ sót mũi chấm chibi nhỏ
        tip_x, tip_y = int(round(pts[1][0])), int(round(pts[1][1]))
        r_nose = max(6, int(0.06 * (pts[:, 0].max() - pts[:, 0].min())))
        nm = cv2.circle(np.zeros((h, w), np.uint8), (tip_x, tip_y), r_nose, 1, -1) > 0
        m["nose"] = nm

    # Miệng: bổ sung nét miệng mảnh từ polygon MediaPipe nếu SegFormer bị hụt
    mp_poly = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mp_poly, [pts[MOUTH_POLY].astype(np.int32)], 1)
    mp_dil = cv2.dilate(mp_poly, np.ones((7, 7), np.uint8)) > 0
    if m["mouth"].sum() < 30 and mp_dil.sum() > 0:
        dark = mp_dil & (luma < np.percentile(luma[mp_dil], 25))
        m["mouth"] = m["mouth"] | dark
    else:
        m["mouth"] = m["mouth"] | (mp_poly > 0)

    # Tóc: giới hạn vùng đầu, loại phần lẹm vào mặt dưới tầm mắt & màu da
    fw = pts[:, 0].max() - pts[:, 0].min()
    cx = pts[:, 0].mean()
    eye_y = pts[EYE["right"], 1].mean()
    X = np.arange(w)[None, :]
    Y = np.arange(h)[:, None]
    zone = (np.abs(X - cx) < 0.95 * fw) & (Y < pts[:, 1].max() + 2.0 * fw)
    oval = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), cv2.convexHull(pts.astype(np.int32)), 1) > 0
    m["hair"] &= zone & ~(oval & (Y > eye_y))
    if m["nose"].sum() > 50:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        skin = np.median(lab[m["nose"]], axis=0)
        m["hair"] &= ~((np.linalg.norm(lab - skin, axis=2) < 22) & (Y > eye_y))
    m["hair"] = cv2.morphologyEx(m["hair"].astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    hn, hl, hs, _ = cv2.connectedComponentsWithStats(m["hair"].astype(np.uint8))
    if hn > 1:
        max_h = hs[1:, cv2.CC_STAT_AREA].max()
        m["hair"] = np.isin(hl, [i for i in range(1, hn) if hs[i, cv2.CC_STAT_AREA] >= 0.08 * max_h])
    return m


BROW_LM = {
    "left": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    "right": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
}


def _split_eye_subparts(
    rgb: np.ndarray,
    lab: np.ndarray,
    m: dict[str, np.ndarray],
    pts: np.ndarray | None,
    hair_bin: np.ndarray,
) -> dict[str, np.ndarray]:
    """Tách chi tiết mắt thành: tròng mắt (eye_iris), viền mắt trên (eye_lash), lòng trắng (eye_sclera) và lông mày (brows)."""
    h, w = rgb.shape[:2]
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    Y, X = np.mgrid[0:h, 0:w]

    eye_iris = np.zeros((h, w), bool)
    eye_lash = np.zeros((h, w), bool)
    eye_sclera = np.zeros((h, w), bool)
    out: dict[str, np.ndarray] = {}

    for img_side, eye_key in (("left", "eye_left"), ("right", "eye_right")):
        em = m[eye_key]
        if not em.any():
            continue
        ys_e, xs_e = np.nonzero(em)
        y_mid = (ys_e.min() + ys_e.max()) * 0.5
        ey_h = max(1.0, float(ys_e.max() - ys_e.min()))

        iris_m = m.get(f"iris_{img_side}", np.zeros((h, w), bool)) & em
        if not iris_m.any() and pts is not None and len(pts) > 477:
            mp_side = "right" if img_side == "left" else "left"
            ic = pts[IRIS[mp_side][0]]
            r = max(3.0, float(np.linalg.norm(pts[IRIS[mp_side][1:]] - ic, axis=1).mean()))
            iris_m = (np.hypot(X - ic[0], Y - ic[1]) <= r * 1.15) & em

        # Viền mắt trên / lông mi: các pixel tối thuộc nửa trên mắt, nằm ngoài vùng lòng trắng sáng & lõi tròng
        iris_dil = cv2.dilate(iris_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # Lòng trắng: phần sáng trong mắt không thuộc tròng
        sclera_cand = em & ~iris_dil & (luma > 135) & (sat < 95)
        # Viền mắt trên: dải tối ở nửa trên mắt (hoặc phía trên tâm tròng)
        top_band = em & (Y <= y_mid + 0.12 * ey_h)
        lash_cand = top_band & ~sclera_cand & (luma < 110)
        # Nếu viền mí liền với mép trên tròng mắt, tách theo ranh giới đường cong trên cùng của tròng
        if iris_m.any():
            iy, ix = np.nonzero(iris_m)
            icx, icy = float(ix.mean()), float(iy.mean())
            ir = max(4.0, float(np.sqrt(iris_m.sum() / np.pi)))
            # Giữ viền tối nằm trên vòm tròng hoặc ở hai khoé ngoài tròng
            lash_cand &= (np.hypot(X - icx, Y - icy) >= ir * 0.78) | (Y <= iy.min() + 2)
        lash_cand = cv2.morphologyEx(lash_cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0
        # Bỏ chấm nhiễu nhỏ
        ln, ll, ls, _ = cv2.connectedComponentsWithStats(lash_cand.astype(np.uint8))
        lash_clean = np.zeros((h, w), bool)
        for i in range(1, ln):
            if ls[i, cv2.CC_STAT_AREA] >= 12:
                lash_clean |= ll == i

        sclera_clean = em & ~iris_dil & ~lash_clean
        eye_iris |= iris_m
        eye_lash |= lash_clean
        eye_sclera |= sclera_clean
        out[f"lashes_{img_side}"] = lash_clean

    # Lông mày: kết hợp SegFormer (6, 7) và landmark MediaPipe, loại trừ vùng tóc mái che
    brows = np.isin(lab, [6, 7]) & ~hair_bin & ~m["eyes"]
    if pts is not None:
        bm_poly = np.zeros((h, w), np.uint8)
        for side_idx in BROW_LM.values():
            cv2.fillPoly(bm_poly, [pts[side_idx].astype(np.int32)], 1)
        bm_band = (cv2.dilate(bm_poly, np.ones((7, 7), np.uint8)) > 0) & ~hair_bin & ~m["eyes"]
        if bm_band.any():
            dark_brow = bm_band & (luma < np.percentile(luma[bm_band], 45))
            brows |= dark_brow
    brows = cv2.morphologyEx(brows.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0

    out["eye_iris"] = eye_iris
    out["eye_lash"] = eye_lash
    out["eye_sclera"] = eye_sclera
    out["brows"] = brows
    return out


def _render_overlay(rgb: np.ndarray, masks: dict[str, np.ndarray]) -> Image.Image:
    """Vẽ ảnh overlay tô màu từng layer + khung bbox để kiểm tra trực quan."""
    vis = rgb.astype(np.float32).copy()
    order = ("remainder", "face_skin", "hair", "hair_accessory", "eye_left", "eye_right", "nose", "mouth")
    for name in order:
        if name not in masks:
            continue
        mk = masks[name] > 127
        if not mk.any():
            continue
        col = np.array(OVERLAY_COLORS[name], np.float32)
        vis[mk] = vis[mk] * 0.45 + col * 0.55

    vis_u8 = np.clip(vis, 0, 255).astype(np.uint8)
    for name in ("hair", "hair_accessory", "eye_left", "eye_right", "nose", "mouth"):
        if name not in masks:
            continue
        mk = masks[name] > 127
        ys, xs = np.nonzero(mk)
        if len(xs) == 0:
            continue
        col = OVERLAY_COLORS[name]
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cv2.rectangle(vis_u8, (x0, y0), (x1, y1), col, 1)
        cv2.putText(vis_u8, name, (x0, max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
    return Image.fromarray(vis_u8)


class Segmenter:
    """Bộ tách 8 layer bằng SegFormer + MediaPipe + SAM 2.1 Large + ViTMatte."""

    def __init__(self, device: str | None = None, landmarker_path: str | None = None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.load_times: dict[str, float] = {}

        if self.dev == "cpu":
            torch.set_num_threads(os.cpu_count() or 4)

        # 1. SegFormer Face Parsing
        t0 = time.perf_counter()
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        m_seg = "jonathandinu/face-parsing"
        self.seg_proc = SegformerImageProcessor.from_pretrained(m_seg)
        self.seg_net = SegformerForSemanticSegmentation.from_pretrained(m_seg).eval().to(self.dev)
        self.load_times["segformer"] = round(time.perf_counter() - t0, 3)

        # 2. SAM 2.1 Large
        t0 = time.perf_counter()
        from transformers import Sam2Model, Sam2Processor

        self.sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
        self.sam_net = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").eval().to(self.dev)
        self.load_times["sam2"] = round(time.perf_counter() - t0, 3)

        # 3. ViTMatte
        t0 = time.perf_counter()
        from transformers import VitMatteForImageMatting, VitMatteImageProcessor

        self.mat_proc = VitMatteImageProcessor.from_pretrained("hustvl/vitmatte-small-composition-1k")
        self.mat_net = VitMatteForImageMatting.from_pretrained("hustvl/vitmatte-small-composition-1k").eval().to(self.dev)
        self.load_times["vitmatte"] = round(time.perf_counter() - t0, 3)

        # 4. MediaPipe Face Landmarker
        t0 = time.perf_counter()
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        if not landmarker_path or not os.path.exists(landmarker_path):
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            landmarker_path = os.path.join(repo_root, "models", "face_landmarker.task")
            if not os.path.exists(landmarker_path):
                url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
                urllib.request.urlretrieve(url, landmarker_path)
        self.lmk = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=landmarker_path))
        )
        self.load_times["mediapipe"] = round(time.perf_counter() - t0, 3)

    def _segment_hair_sam2_vitmatte(
        self, img_pil: Image.Image, hair_mask: np.ndarray
    ) -> tuple[np.ndarray, str, float, float, float]:
        """Dùng SAM 2.1 tinh chỉnh mask tóc, sau đó chạy ViTMatte lấy alpha mềm."""
        ys, xs = np.nonzero(hair_mask)
        if len(ys) == 0:
            return hair_mask.astype(np.float32), "empty", 0.0, 0.0, 0.0

        pts = _blob_points(hair_mask)
        if not pts:
            pts = [[int(xs.mean()), int(ys.mean())]]

        # SAM 2.1
        t_sam0 = time.perf_counter()
        inp = self.sam_proc(
            images=img_pil,
            input_boxes=[[[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]]],
            input_points=[[pts]],
            input_labels=[[[1] * len(pts)]],
            return_tensors="pt",
        ).to(self.dev)

        with torch.no_grad():
            if self.dev == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = self.sam_net(**inp, multimask_output=False)
            else:
                out = self.sam_net(**inp, multimask_output=False)

        sam_m = (
            self.sam_proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0]
            .reshape(-1, *hair_mask.shape)[0]
            .numpy()
            > 0
        )
        ms = sam_m & (cv2.dilate(hair_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
        iou = float((ms & hair_mask).sum() / max(1, (ms | hair_mask).sum()))
        if iou >= 0.5 and ms.sum() >= 0.85 * hair_mask.sum():
            alpha = ms.astype(np.float32)
            status = "sam2"
        else:
            alpha = hair_mask.astype(np.float32)
            status = "fallback_segformer"
        t_sam = time.perf_counter() - t_sam0

        # ViTMatte
        t_mat0 = time.perf_counter()
        k = np.ones((9, 9), np.uint8)
        fg = cv2.erode((alpha > 0).astype(np.uint8), k) > 0
        near = cv2.dilate((alpha > 0).astype(np.uint8), k) > 0
        tri = np.where(fg, 255, np.where(near, 128, 0)).astype(np.uint8)

        mat_inp = self.mat_proc(images=img_pil, trimaps=Image.fromarray(tri), return_tensors="pt").to(self.dev)
        with torch.no_grad():
            soft_a = self.mat_net(**mat_inp).alphas[0, 0].cpu().numpy()[: hair_mask.shape[0], : hair_mask.shape[1]]
        out_alpha = np.where(fg, 1.0, np.where(near, np.clip(soft_a, 0.0, 1.0), 0.0))
        t_mat = time.perf_counter() - t_mat0
        return out_alpha, status, iou, t_sam, t_mat

    def segment(self, img_pil: Image.Image) -> dict:
        """Tách 1 ảnh 512x512 thành 8 layer + iris nội bộ + overlay + timing + qa."""
        import mediapipe as mp

        t_total0 = time.perf_counter()
        rgb = np.array(img_pil.convert("RGB"))
        h, w = rgb.shape[:2]

        # 1. SegFormer
        t0 = time.perf_counter()
        with torch.no_grad():
            inp = {k: v.to(self.dev) for k, v in self.seg_proc(images=img_pil, return_tensors="pt").items()}
            if self.dev == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    lg = self.seg_net(**inp).logits
            else:
                lg = self.seg_net(**inp).logits
        lab = torch.nn.functional.interpolate(lg.float(), size=(h, w), mode="bilinear").argmax(1)[0].cpu().numpy()
        m: dict[str, np.ndarray] = {p: np.isin(lab, c) for p, c in CLS.items()}
        t_seg = time.perf_counter() - t0

        # 2. MediaPipe Landmarks
        t0 = time.perf_counter()
        res = self.lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        pts_arr = np.array([[l.x * w, l.y * h] for l in res.face_landmarks[0]]) if res.face_landmarks else None
        has_landmarks = pts_arr is not None
        if pts_arr is not None:
            _refine_landmarks(rgb, m, pts_arr)
        else:
            # Dự phòng tách eye_left / eye_right theo x
            mid = w // 2
            m["eye_left"] = m["eyes"].copy()
            m["eye_left"][:, mid:] = False
            m["eye_right"] = m["eyes"].copy()
            m["eye_right"][:, :mid] = False
        t_mp = time.perf_counter() - t0

        # Tiền cảnh toàn nhân vật trên nền trắng
        fg = (lab != 0) | (rgb.min(axis=2) < 245)
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        n_cc, cl, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
        if n_cc > 2:
            max_fg = st[1:, cv2.CC_STAT_AREA].max()
            fg = np.isin(cl, [i for i in range(1, n_cc) if st[i, cv2.CC_STAT_AREA] >= 0.02 * max_fg])

        ear_mask = np.isin(lab, [8, 9])
        skin_raw = np.isin(lab, SKIN_IDS).astype(np.uint8)
        skin_clean = cv2.morphologyEx(skin_raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0

        if pts_arr is not None:
            oval = np.zeros((h, w), np.uint8)
            cv2.fillPoly(oval, [pts_arr[OVAL].astype(np.int32)], 1)
            oval = cv2.morphologyEx(oval, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            eye_y = float(pts_arr[EYE["right"], 1].mean())
            chin_y = float(pts_arr[152, 1])
        else:
            oval = np.isin(lab, [1, 2, 4, 5, 6, 7, 10, 11, 12])
            eye_y = h * 0.45
            chin_y = h * 0.72

        # Loại tai ra khỏi tóc và khôi phục mảng tóc bị SegFormer xếp nhầm (vd: 0014)
        m["hair"] &= ~ear_mask
        if m["hair"].sum() > 100 and (lab == 1).sum() > 50:
            lab_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            hair_core_lab = np.median(lab_img[m["hair"]], axis=0)
            skin_core_lab = np.median(lab_img[lab == 1], axis=0)
            d_hair = np.linalg.norm(lab_img - hair_core_lab, axis=2)
            d_skin = np.linalg.norm(lab_img - skin_core_lab, axis=2)
            features_pre = m["eyes"] | m["nose"] | m["mouth"]
            rec_cand = (
                fg
                & ~ear_mask
                & ~oval
                & ~features_pre
                & ~np.isin(lab, [1, 17])
                & (d_hair < 28.0)
                & (d_skin > 24.0)
            )
            union_h = m["hair"] | rec_cand
            rn, rl = cv2.connectedComponents(union_h.astype(np.uint8))
            keep_ids = np.unique(rl[m["hair"]])
            keep_ids = keep_ids[keep_ids > 0]
            if len(keep_ids):
                m["hair"] = np.isin(rl, keep_ids)

        # Làm sạch mask nhỏ trước khi đưa tóc vào SAM 2
        for k_name in ("hair", "eye_left", "eye_right", "eyes", "nose", "mouth"):
            mk = m[k_name]
            if mk.sum() >= 20:
                m[k_name] = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            else:
                m[k_name] = np.zeros((h, w), bool)

        # 3 & 4. SAM 2.1 + ViTMatte cho tóc
        hair_alpha, sam_status, sam_iou, t_sam, t_mat = self._segment_hair_sam2_vitmatte(img_pil, m["hair"])
        # Không để tai hoặc phần má dưới mắt lọt vào hair_alpha sau SAM 2 / ViTMatte
        Y_grid = np.arange(h)[:, None]
        no_hair = ear_mask | (oval & (Y_grid > eye_y))
        hair_alpha = np.where(no_hair, 0.0, hair_alpha)

        # 5. Ghép 8 layer + phụ kiện tóc + các mảnh mắt (OpenCV)
        t0 = time.perf_counter()
        hair_bin = hair_alpha > 0.35
        features = m["eyes"] | m["nose"] | m["mouth"]

        # Tách chi tiết các mảnh mắt (tròng mắt, viền mắt trên, lòng trắng) và lông mày
        eye_sub = _split_eye_subparts(rgb, lab, m, pts_arr, hair_bin)

        # Tách phụ kiện trên tóc (nơ, băng đô, khăn...) tiếp xúc với tóc, phía trên cằm, loại bỏ viền da/tai
        # Lưu ý: giữ trọn class 14 (hat/headband) kể cả khi ViTMatte phủ bán trong suốt lên trên (vd: băng đô xanh 04)
        skin_zone = cv2.dilate((skin_clean | ear_mask | oval).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        hat_raw = np.isin(lab, [14]) & ~skin_zone & ~features & (Y_grid < chin_y)
        acc_cand = (
            (fg & ~(hair_alpha > 0.15) & ~skin_zone & ~features & ~np.isin(lab, [17, 18]))
            | hat_raw
        ) & (Y_grid < chin_y)
        if (lab == 1).sum() > 50:
            lab_img_acc = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            skin_ref = np.median(lab_img_acc[lab == 1], axis=0)
            acc_cand &= np.linalg.norm(lab_img_acc - skin_ref, axis=2) > 22.0
        acc_cand = cv2.morphologyEx(acc_cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        hair_near = cv2.dilate(hair_bin.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        an, al, ast, _ = cv2.connectedComponentsWithStats(acc_cand.astype(np.uint8))
        acc_mask = np.zeros((h, w), bool)
        for i in range(1, an):
            if ast[i, cv2.CC_STAT_AREA] >= 80:
                comp = al == i
                if (comp & hair_near).any():
                    acc_mask |= comp

        # Da mặt + tai + cổ: khoét lỗ mắt, mũi, miệng, trừ phần bị tóc/phụ kiện che
        face_skin_mask = (oval | skin_clean) & ~hair_bin & ~acc_mask & ~features

        # Remainder = tiền cảnh - tóc - phụ kiện tóc - ngũ quan
        remainder_mask = fg & ~(hair_alpha > 0.1) & ~acc_mask & ~features

        masks_u8: dict[str, np.ndarray] = {
            "hair": np.clip(hair_alpha * 255.0 + 0.5, 0, 255).astype(np.uint8),
            "eye_left": m["eye_left"].astype(np.uint8) * 255,
            "eye_right": m["eye_right"].astype(np.uint8) * 255,
            "eyes": m["eyes"].astype(np.uint8) * 255,
            "nose": m["nose"].astype(np.uint8) * 255,
            "mouth": m["mouth"].astype(np.uint8) * 255,
            "face_skin": face_skin_mask.astype(np.uint8) * 255,
            "remainder": remainder_mask.astype(np.uint8) * 255,
        }
        if acc_mask.any():
            masks_u8["hair_accessory"] = acc_mask.astype(np.uint8) * 255
        for sub_name in ("eye_iris", "eye_lash", "eye_sclera", "brows"):
            if sub_name in eye_sub and eye_sub[sub_name].any():
                masks_u8[sub_name] = eye_sub[sub_name].astype(np.uint8) * 255

        # Làm mịn nhẹ viền alpha 0.8px cho các layer nhị phân
        layers: dict[str, Image.Image] = {}
        for name, alpha_u8 in masks_u8.items():
            if name != "hair" and alpha_u8.any():
                alpha_u8 = cv2.GaussianBlur(alpha_u8.astype(np.float32), (0, 0), 0.8).astype(np.uint8)
            rgba = np.dstack([rgb, alpha_u8])
            layers[name] = Image.fromarray(rgba)

        # Iris & lash nội bộ theo từng bên (phục vụ bước 3)
        internal_iris = {}
        for side_key in ("iris_left", "iris_right", "lashes_left", "lashes_right"):
            src_m = eye_sub.get(side_key) if side_key.startswith("lashes_") else m.get(side_key)
            if src_m is not None and src_m.any():
                a_u8 = src_m.astype(np.uint8) * 255
                internal_iris[side_key] = Image.fromarray(np.dstack([rgb, a_u8]))

        overlay = _render_overlay(rgb, masks_u8)
        t_compose = time.perf_counter() - t0
        t_total = time.perf_counter() - t_total0

        areas = {name: int((masks_u8[name] > 127).sum()) for name in LAYER_NAMES}
        return {
            "layers": layers,
            "internal_iris": internal_iris,
            "overlay": overlay,
            "timing": {
                "segformer": round(t_seg, 3),
                "mediapipe": round(t_mp, 3),
                "sam2": round(t_sam, 3),
                "vitmatte": round(t_mat, 3),
                "compose": round(t_compose, 3),
                "total": round(t_total, 3),
            },
            "qa": {
                "has_landmarks": has_landmarks,
                "sam2_status": sam_status,
                "sam2_iou": round(sam_iou, 3),
                "areas": areas,
            },
        }
