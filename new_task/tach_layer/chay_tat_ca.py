"""Pipeline hoàn chỉnh cho task mới: Tách 8 layer -> Ghép model Live2D (không vá trán).

Đo thời gian chính xác từ dòng đầu tiên (trước mọi import thư viện nặng) đến khi xuất xong toàn bộ model.
"""

import time

T0 = time.perf_counter()

import argparse
import json
import os
import shutil
import sys

import cv2
import mediapipe
import numpy as np
from PIL import Image
import torch
import transformers

T_IMPORT = round(time.perf_counter() - T0, 3)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ghep_model
from segmenter import LAYER_NAMES, Segmenter


def _save_crop(im: Image.Image, out_path: str) -> None:
    arr = np.array(im)
    ys, xs = np.nonzero(arr[..., 3] > 0)
    if len(xs) == 0:
        im.save(out_path)
        return
    crop = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    crop.save(out_path)


def _write_timing_md(path: str, report: dict) -> None:
    lines = [
        "# Báo cáo thời gian & QA tách layer + ghép model Live2D",
        "",
        f"- **Thiết bị:** `{report['device']}` ({report.get('gpu_name', 'CPU')})",
        f"- **Số ảnh:** `{len(report['ids'])}` (kích thước xử lý `512x512`)",
        f"- **Biến thể ghép:** `{ghep_model.VARIANT}` (không vá trán)",
        "",
        "## Tổng hợp thời gian",
        "",
        "| Giai đoạn | Thời gian (s) |",
        "|---|---:|",
        f"| Import thư viện (`torch`, `transformers`, `mediapipe`, `cv2`, ...) | {report['t_import']:.3f} |",
        f"| Nạp model (`SegFormer` + `SAM 2.1` + `ViTMatte` + `MediaPipe`) | {report['t_load_total']:.3f} |",
    ]
    for k, v in report["t_load_models"].items():
        lines.append(f"| &nbsp;&nbsp;↳ `{k}` | {v:.3f} |")
    lines.extend([
        f"| Tách layer ({len(report['ids'])} ảnh) | {report['t_tach_total']:.3f} (TB {report['t_tach_avg']:.3f}s/ảnh) |",
        f"| Ghép model Live2D ({len(report['ids'])} model) | {report['t_ghep_total']:.3f} (TB {report['t_ghep_avg']:.3f}s/model) |",
        f"| **TỔNG END-TO-END (từ lúc import)** | **{report['t_total_e2e']:.3f}** |",
        "",
        "## Chi tiết từng ảnh",
        "",
        "| ID | Rig | Tách (s) | SAM2 | Landmark | Ghép (s) | Model OK |",
        "|---|---|---:|---|---|---:|---|",
    ])
    for pid in report["ids"]:
        tt = report["tach_timings"].get(pid, {})
        tq = report["qa_tach"].get(pid, {})
        gt = report["ghep_timings"].get(pid, {})
        gq = report["qa_models"].get(pid, {})
        lines.append(
            f"| `{pid}` | `{gq.get('rig', '')}` | {tt.get('total', 0):.3f} | "
            f"`{tq.get('sam2_status', '-')}` ({tq.get('sam2_iou', 0):.2f}) | "
            f"{'OK' if tq.get('has_landmarks') else 'FAIL'} | "
            f"{gt.get('total', 0):.3f} | {'OK' if gq.get('ok') else 'FAIL'} |"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tách 8 layer + ghép 20 model Live2D + đo thời gian")
    parser.add_argument("--ids", nargs="*", help="Danh sách id (vd: 01 02), mặc định chạy cả 01..20")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None, help="Ép thiết bị chạy tách layer")
    parser.add_argument("--eye-style", choices=["dataset_cut", "dataset_shape", "tach_manh", "pixar", "goc"], default="dataset_cut", help="Kiểu mắt ghép lên model (mặc định: dataset_cut = cắt lớp mắt thật từ dataset)")
    parser.add_argument("--skip-ghep", action="store_true", help="Chỉ chạy tách layer, bỏ qua bước ghép model")
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(HERE, "..", ".."))
    in_dir = os.path.join(repo_root, "new_task", "20_be", "output")
    out_root = os.path.join(HERE, "ket_qua_new")
    b3_parts = os.path.join(out_root, "_b3_parts")
    pixar_dir = os.path.join(out_root, "_pixar")
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(b3_parts, exist_ok=True)
    os.makedirs(pixar_dir, exist_ok=True)

    rig_map = json.load(open(os.path.join(HERE, "rig_map.json"), encoding="utf-8"))
    if args.ids:
        raw_ids = [f"{int(x):02d}" for x in args.ids]
    else:
        raw_ids = [f"{i:02d}" for i in range(1, 21)]
    pids = [f"00{s}" if len(s) == 2 else s for s in raw_ids]

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" and torch.cuda.is_available() else "CPU"
    print(f"[Init] Device={dev} ({gpu_name}) | Import={T_IMPORT:.3f}s", flush=True)

    t_load0 = time.perf_counter()
    seg = Segmenter(device=dev)
    t_load_total = round(time.perf_counter() - t_load0, 3)
    print(f"[Load] Tong nap 4 model: {t_load_total:.3f}s -> {seg.load_times}", flush=True)

    # Warmup nhẹ trên CUDA nếu có để số đo từng ảnh ổn định? Không, đo thực tế luôn gồm lần đầu!
    tach_timings: dict[str, dict] = {}
    qa_tach: dict[str, dict] = {}
    t_tach0 = time.perf_counter()

    for raw, pid in zip(raw_ids, pids):
        src_path = os.path.join(in_dir, f"{raw}.png")
        img_512 = Image.open(src_path).convert("RGB").resize((512, 512), Image.LANCZOS)
        img_512.save(os.path.join(pixar_dir, f"{pid}.png"))

        res = seg.segment(img_512)
        tach_timings[pid] = res["timing"]
        qa_tach[pid] = res["qa"]

        pid_dir = os.path.join(out_root, pid)
        lay_dir = os.path.join(pid_dir, "layers")
        crop_dir = os.path.join(pid_dir, "layers_crop")
        shutil.rmtree(lay_dir, ignore_errors=True)
        shutil.rmtree(crop_dir, ignore_errors=True)
        os.makedirs(lay_dir, exist_ok=True)
        os.makedirs(crop_dir, exist_ok=True)

        for name, im in res["layers"].items():
            im.save(os.path.join(lay_dir, f"{name}.png"))
            _save_crop(im, os.path.join(crop_dir, f"{name}.png"))
        res["overlay"].save(os.path.join(pid_dir, "overlay.png"))

        # Chuẩn bị thư mục tạm _b3_parts/<pid> cho bước 3 (suy từ 8 layer + phụ kiện + iris nội bộ)
        b3_p = os.path.join(b3_parts, pid)
        shutil.rmtree(b3_p, ignore_errors=True)
        os.makedirs(b3_p, exist_ok=True)
        hair_b3 = res["layers"]["hair"]
        if "hair_accessory" in res["layers"]:
            acc_im = res["layers"]["hair_accessory"]
            hair_b3 = Image.alpha_composite(hair_b3.convert("RGBA"), acc_im.convert("RGBA"))
            acc_im.save(os.path.join(b3_p, "hair_accessory.png"))
        hair_b3.save(os.path.join(b3_p, "hair.png"))
        res["layers"]["face_skin"].save(os.path.join(b3_p, "face.png"))
        res["layers"]["eyes"].save(os.path.join(b3_p, "eyes.png"))
        res["layers"]["nose"].save(os.path.join(b3_p, "nose.png"))
        res["layers"]["mouth"].save(os.path.join(b3_p, "mouth.png"))
        for opt_k in ("eye_sclera", "eye_lash", "eye_iris", "brows"):
            if opt_k in res["layers"]:
                res["layers"][opt_k].save(os.path.join(b3_p, f"{opt_k}.png"))
        for iris_k, iris_im in res["internal_iris"].items():
            iris_im.save(os.path.join(b3_p, f"{iris_k}.png"))

        print(
            f"[Tach] {pid}: {res['timing']['total']:.3f}s "
            f"(seg={res['timing']['segformer']:.2f}, mp={res['timing']['mediapipe']:.2f}, "
            f"sam={res['timing']['sam2']:.2f}, mat={res['timing']['vitmatte']:.2f}) "
            f"| {res['qa']['sam2_status']} iou={res['qa']['sam2_iou']:.2f}",
            flush=True,
        )

    t_tach_total = round(time.perf_counter() - t_tach0, 3)

    if args.skip_ghep:
        ghep_res = {"timings": {}, "qa": {}}
        t_ghep_total = 0.0
    else:
        t_ghep0 = time.perf_counter()
        ghep_res = ghep_model.run_batch(pids, rig_map, out_root, b3_parts, pixar_dir, eye_style=args.eye_style)
        t_ghep_total = round(time.perf_counter() - t_ghep0, 3)

    t_total_e2e = round(time.perf_counter() - T0, 3)

    # Kiểm tra diện tích bất thường (0.3x - 3x trung vị) nếu chạy >= 3 ảnh
    if len(pids) >= 3:
        for lname in LAYER_NAMES:
            if lname == "remainder":
                continue
            vals = [qa_tach[p]["areas"][lname] for p in pids]
            med = float(np.median(vals))
            for p in pids:
                a = qa_tach[p]["areas"][lname]
                if a == 0 or (med > 0 and (a < 0.3 * med or a > 3.0 * med)):
                    qa_tach[p].setdefault("warnings", []).append(f"{lname}={a} (med={int(med)})")

    report = {
        "device": dev,
        "gpu_name": gpu_name,
        "ids": pids,
        "t_import": T_IMPORT,
        "t_load_models": seg.load_times,
        "t_load_total": t_load_total,
        "t_tach_total": t_tach_total,
        "t_tach_avg": round(t_tach_total / max(1, len(pids)), 3),
        "t_ghep_total": t_ghep_total,
        "t_ghep_avg": round(t_ghep_total / max(1, len(pids)), 3),
        "t_total_e2e": t_total_e2e,
        "tach_timings": tach_timings,
        "ghep_timings": ghep_res["timings"],
        "qa_tach": qa_tach,
        "qa_models": ghep_res["qa"],
    }

    with open(os.path.join(out_root, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_root, "qa.json"), "w", encoding="utf-8") as f:
        json.dump({"tach": qa_tach, "models": ghep_res["qa"]}, f, ensure_ascii=False, indent=2)
    _write_timing_md(os.path.join(out_root, "timing.md"), report)

    print(
        f"\n=== HOAN TAT ===\n"
        f"Import: {T_IMPORT:.3f}s | Load: {t_load_total:.3f}s | "
        f"Tach: {t_tach_total:.3f}s | Ghep: {t_ghep_total:.3f}s | "
        f"TONG E2E: {t_total_e2e:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
