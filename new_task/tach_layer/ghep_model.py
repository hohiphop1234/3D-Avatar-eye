"""Chạy bước 3 (buoc3_ghep_model) trong một tiến trình cho danh sách id đã tách layer.

Sử dụng biến thể `out_giu_mat` (thay tóc + mắt + lông mày theo màu tóc, KHÔNG vá trán).
"""

import json
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

VARIANT = "out_giu_mat"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
B3_DIR = os.path.join(REPO_ROOT, "buoc3_ghep_model")


def _clear_landmark_cache(pid: str) -> None:
    lm_path = os.path.join(B3_DIR, "landmarks_pixar.json")
    if os.path.exists(lm_path):
        try:
            cache = json.load(open(lm_path, encoding="utf-8"))
            if pid in cache:
                del cache[pid]
                json.dump(cache, open(lm_path, "w", encoding="utf-8"))
        except Exception:
            pass


def _verify_model(ket_qua_dir: str, pid: str) -> dict:
    """Kiểm tra thành phẩm Live2D của một id."""
    kq = os.path.join(ket_qua_dir, pid, "KET_QUA")
    cmo3_ok = os.path.isfile(os.path.join(kq, f"{pid}.cmo3"))
    mdir = os.path.join(kq, "model")
    moc3_ok = False
    mj_ok = False
    tex_ok = False
    if os.path.isdir(mdir):
        files = os.listdir(mdir)
        moc3_ok = any(f.endswith(".moc3") for f in files)
        mj_ok = any(f.endswith(".model3.json") for f in files)
        tex_ok = any(
            os.path.isdir(os.path.join(mdir, f)) and any(t.endswith(".png") for t in os.listdir(os.path.join(mdir, f)))
            for f in files
        )
    shot_path = os.path.join(kq, "anh_model.png")
    shot_ok = False
    if os.path.isfile(shot_path):
        arr = np.array(Image.open(shot_path).convert("RGB"))
        shot_ok = bool((arr < 250).any())

    ok = cmo3_ok and moc3_ok and mj_ok and tex_ok and shot_ok
    return {
        "ok": ok,
        "cmo3": cmo3_ok,
        "moc3": moc3_ok,
        "model3_json": mj_ok,
        "textures": tex_ok,
        "preview_non_blank": shot_ok,
    }


def _make_tong_hop(chibi_path: str, overlay_path: str, shot_path: str, out_path: str) -> None:
    h = 512
    cols = []
    for p in (chibi_path, overlay_path, shot_path):
        im = Image.open(p).convert("RGB")
        w = max(1, int(round(im.width * h / im.height)))
        cols.append(im.resize((w, h), Image.LANCZOS))
    sheet = Image.new("RGB", (sum(c.width for c in cols), h), "white")
    x = 0
    for c in cols:
        sheet.paste(c, (x, 0))
        x += c.width
    sheet.save(out_path)


def run_batch(
    pids: list[str],
    rig_map: dict[str, str],
    ket_qua_dir: str,
    b3_parts_dir: str,
    pixar_dir: str,
    eye_style: str = "dataset_cut",
) -> dict:
    """Ghép toàn bộ danh sách pid vào model base, trả về kết quả thời gian và QA."""
    cwd = os.getcwd()
    os.chdir(B3_DIR)
    if B3_DIR not in sys.path:
        sys.path.insert(0, B3_DIR)

    import chup_anh as ca
    import make_cmo3 as mc
    import merge_parts as mm
    import split_parts as sp
    import swap_hair as sh

    sh.PARTS = b3_parts_dir
    sh.PIXAR_FULL = pixar_dir
    sh.FACE_SHAPE = "auto"
    sh.EYE_STYLE = eye_style

    # Gom theo rig để chỉ đổi rig ít lần nhất
    ordered_pids = sorted(pids, key=lambda p: (rig_map.get(p, "baseboy"), p))
    current_rig = None
    crop_boxes: dict[str, tuple[int, int, int, int]] = {}
    mesh_size = None

    timings: dict[str, dict] = {}
    qa_models: dict[str, dict] = {}
    shots: dict[str, Image.Image] = {}

    try:
        for pid in ordered_pids:
            rig = rig_map.get(pid, "baseboy")
            t_id0 = time.perf_counter()
            step_t: dict[str, float] = {}
            try:
                if rig != current_rig:
                    sh.set_rig(rig)
                    sp.PARTS = sp.get_parts()
                    sp.RECOLOR = sp.get_recolor()
                    current_rig = rig
                    _, mesh_size = sh.load_mesh()
                    if rig not in crop_boxes:
                        base_img = ca.render(sh.SRC, mesh_size)
                        x0, y0, x1, y1 = ca.crop_box(base_img)
                        y0 = max(y0 - 80, 0)
                        crop_boxes[rig] = (x0, y0, x1, y1)

                _clear_landmark_cache(pid)
                sh.RESULT = os.path.join(ket_qua_dir, pid, "_model")
                os.makedirs(sh.RESULT, exist_ok=True)

                t0 = time.perf_counter()
                sh.swap(pid, None, True)
                step_t["3a_swap"] = round(time.perf_counter() - t0, 3)

                D, _ = sh.load_mesh()

                t0 = time.perf_counter()
                sp.split(pid, D, None)
                step_t["3b_split"] = round(time.perf_counter() - t0, 3)

                t0 = time.perf_counter()
                mm.merge(pid, D, VARIANT, None)
                step_t["3c_merge"] = round(time.perf_counter() - t0, 3)

                t0 = time.perf_counter()
                mc.make(pid, VARIANT)
                step_t["3d_cmo3"] = round(time.perf_counter() - t0, 3)

                # Chụp ảnh preview & đóng gói KET_QUA/
                t0 = time.perf_counter()
                kq_dir = os.path.join(ket_qua_dir, pid, "KET_QUA")
                shutil.rmtree(kq_dir, ignore_errors=True)
                os.makedirs(kq_dir, exist_ok=True)

                var_dir = os.path.join(sh.RESULT, VARIANT)
                shutil.copy(os.path.join(var_dir, f"{pid}.cmo3"), os.path.join(kq_dir, f"{pid}.cmo3"))
                model_dst = os.path.join(kq_dir, "model")
                shutil.copytree(os.path.join(var_dir, pid), model_dst)

                x0, y0, x1, y1 = crop_boxes[rig]
                shot_im = Image.fromarray(ca.render(model_dst, mesh_size)[y0:y1, x0:x1])
                shot_path = os.path.join(kq_dir, "anh_model.png")
                shot_im.save(shot_path)
                shots[pid] = shot_im

                chibi_p = os.path.join(pixar_dir, f"{pid}.png")
                overlay_p = os.path.join(ket_qua_dir, pid, "overlay.png")
                if os.path.exists(chibi_p) and os.path.exists(overlay_p):
                    _make_tong_hop(chibi_p, overlay_p, shot_path, os.path.join(kq_dir, "tong_hop.png"))
                step_t["3e_render"] = round(time.perf_counter() - t0, 3)

                step_t["total"] = round(time.perf_counter() - t_id0, 3)
                timings[pid] = step_t
                qa_models[pid] = {"rig": rig, **_verify_model(ket_qua_dir, pid)}
                print(f"[Ghep] {pid} ({rig}): ok={qa_models[pid]['ok']} | {step_t['total']:.2f}s", flush=True)
            except Exception as e:
                step_t["total"] = round(time.perf_counter() - t_id0, 3)
                timings[pid] = step_t
                qa_models[pid] = {"rig": rig, "ok": False, "error": f"{type(e).__name__}: {e}"}
                print(f"[Ghep] {pid} ({rig}): LOI {type(e).__name__}: {e}", flush=True)
    finally:
        os.chdir(cwd)

    # Tạo contact_sheet.png 20 model (5 cột x 4 hàng)
    if shots:
        ordered_shots = [(pid, shots[pid]) for pid in sorted(shots)]
        tw, th = 256, 256
        cols_n = 5
        rows_n = (len(ordered_shots) + cols_n - 1) // cols_n
        sheet = Image.new("RGB", (cols_n * tw, rows_n * th), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (pid, im) in enumerate(ordered_shots):
            r, c = divmod(i, cols_n)
            rim = im.copy()
            rim.thumbnail((tw, th), Image.LANCZOS)
            px = c * tw + (tw - rim.width) // 2
            py = r * th + (th - rim.height) // 2
            sheet.paste(rim, (px, py))
            dr.text((c * tw + 6, r * th + 6), f"{pid} ({rig_map.get(pid, '')})", fill="red")
        sheet.save(os.path.join(ket_qua_dir, "contact_sheet.png"))

    return {"timings": timings, "qa": qa_models}
