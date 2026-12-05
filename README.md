# 3D-Avatar — mắt cắt lớp từ dataset (`EYE_STYLE = dataset_cut`)

Bản tách riêng phần ghép mắt cho model Live2D chibi (rig `BaseBoy` / `BaseGirl`), lấy từ repo gốc `langle1doi/3D-Avatar` (nhánh `hdtuan-new-task`).

Mắt của model được **cắt từ chính ảnh dataset của từng bé**, không vẽ lại nữa:

| Lớp dataset | Drawable rig | Xử lý |
|---|---|---|
| Khe mắt (lòng trắng) | `Sclera_L` | Đúng dáng khe mắt thật; chỗ tròng được inpaint bằng lòng trắng |
| Tròng (`iris_left`) | `Pupil_L` | Pixel thật (màu, vân, chấm sáng), dựng lại thành hình tròn rồi cắt phẳng dưới viền mi (rig **không có clipping mask**) |
| Viền mi | `Eyelid_L` | Phần tối so với da, tách alpha khỏi màu da (giữ eyeliner + đuôi mi) |
| — | `MN_L` | Mi lúc nhắm: nét gốc của rig, đổi màu theo viền mi của bé |
| — | `DA_L` + da mặt | Lấp mảng bóng hốc mắt to cũ của rig; mí da khi nhắm lấy đúng màu da bên dưới |

Ba lớp được đặt bằng **một phép co giãn chung** (giữ đúng vị trí tương đối như dataset). Cỡ mắt theo tỉ lệ mắt/mặt của bé (landmark MediaPipe), vị trí chọn sao cho mỗi lớp nằm trong lưới của nó. Độ phủ của từng bé ghi trong `new_task/tach_layer/ket_qua_new/qa.json`.

## File chính
- `buoc3_ghep_model/eye_cut.py` — toàn bộ logic cắt lớp + đặt mắt + sửa DA/MN/da hốc mắt.
- `buoc3_ghep_model/mesh_basegirl_closed.json`, `mesh_baseboy_closed.json` — lưới DA/MN/Eyelid ở tư thế nhắm mắt.
- `buoc3_ghep_model/swap_hair.py` — thêm nhánh `EYE_STYLE == "dataset_cut"` và lưu `work/<id>/hoc_mat.png`.
- `buoc3_ghep_model/split_parts.py` — thêm bộ phận `mi_da` (DA_L/R) và `hoc_mat` (da mặt gốc đã lấp hốc mắt) vào `out_giu_mat`.
- `buoc3_ghep_model/chup_anh.py` — render premultiplied alpha như Cubism/PIXI (hết viền tối/sáng giả ở mép).
- `buoc3_ghep_model/eye_lab/` — `dump_pose.js` (dump lưới ở tham số bất kỳ qua Cubism Core) và `eyecore.py` (render nhanh theo tư thế).
- `new_task/tach_layer/ghep_model.py`, `chay_tat_ca.py` — mặc định `eye_style = "dataset_cut"`.
- `new_task/tach_layer/run_eye.py` — ghép lại vài bé mà không cần tách layer lại.
- `new_task/tach_layer/so_sanh_mat.py` — ảnh đối chiếu: dataset | mở mắt | nhắm mắt | liếc + nghiêng đầu.

## Chạy
```bash
# cần: Python (opencv, numpy, pillow, mediapipe) + node (để dump tư thế nhắm mắt)
python new_task/tach_layer/run_eye.py 0003 0009        # ghép lại vài bé
python new_task/tach_layer/so_sanh_mat.py               # ảnh đối chiếu 20 bé
```
Ảnh dataset 1024 px được đọc từ `new_task/20_be/output/<NN>.png` (hoặc biến môi trường `EYE_FULL_DIR`); mask lấy từ `ket_qua_new/_b3_parts/<id>/`.

## Kết quả
`new_task/tach_layer/ket_qua_new/so_sanh_mat.png` (20 bé), `contact_sheet.png`, `qa.json` (20/20 `ok=True`).

## Hạn chế
- Lưới `Eyelid_L` của rig chỉ cao ~28 px ở giữa mắt nên một số bé (`0003`, `0004`, `0009`, `0014`, `0015`, `0020`) có mắt nhỏ hơn dataset 10–18%; muốn đúng cỡ phải nới lưới này trong Cubism Editor.
- Mắt phải là bản lật gương của mắt trái (hai bên dùng chung đảo UV).
