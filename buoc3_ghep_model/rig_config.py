"""Cấu hình các bộ model Live2D Rig dùng cho Bước 3 & Bước 4.

Mỗi rig định nghĩa:
  - src_dir   : thư mục runtime export (.moc3, .model3.json, textures)
  - model_json: tên file .model3.json trong src_dir
  - mesh_json : file mesh trích từ .moc3 (tạo bằng extract_mesh.py)
  - cmo3      : đường dẫn file .cmo3 gốc (tính từ buoc3_ghep_model/)
  - hair_main : ID drawable của mảnh tóc nền chính
  - hair_bangs: danh sách ID drawable các mảnh tóc mái
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

RIGS = {
    "baseboy": {
        "src_dir": "BaseBoy_runtime",
        "model_json": "BaseBoy.model3.json",
        "mesh_json": "mesh_baseboy.json",
        "cmo3": os.path.join("New_Model_Rig", "BaseBoy.cmo3"),
        "hair_main": "ArtMesh15",
        "hair_bangs": ["ArtMesh14", "ArtMesh12", "ArtMesh13"],
    },
    "basegirl": {
        "src_dir": "BaseGirl_runtime",
        "model_json": "BaseGirl.model3.json",
        "mesh_json": "mesh_basegirl.json",
        "cmo3": os.path.join("New_Model_Rig", "BaseGirl.cmo3"),
        "hair_main": "hair2",
        "hair_bangs": ["ArtMesh", "ArtMesh0", "ArtMesh1"],
        "hair_back": ["ArtMesh2"],
    },
}

DEFAULT_RIG = "baseboy"


def get_rig(name: str | None = None) -> dict:
    key = (name or os.environ.get("AVATAR_RIG") or DEFAULT_RIG).strip().lower()
    if key not in RIGS:
        raise ValueError(f"Rig không hợp lệ '{key}'. Chọn một trong: {', '.join(RIGS)}")
    cfg = dict(RIGS[key])
    cfg["name"] = key
    cfg["src_path"] = os.path.join(HERE, cfg["src_dir"])
    cfg["mesh_path"] = os.path.join(HERE, cfg["mesh_json"])
    cfg["cmo3_path"] = os.path.join(HERE, cfg["cmo3"])
    cfg["hair"] = [cfg["hair_main"]] + list(cfg["hair_bangs"])
    cfg["hair_back"] = list(cfg.get("hair_back", []))
    return cfg
