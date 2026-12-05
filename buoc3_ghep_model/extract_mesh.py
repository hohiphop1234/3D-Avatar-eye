"""Trích xuất thông tin mesh mặc định (canvas, drawables: id, tex, order, op, pos, uv, idx) từ file .moc3
bằng `live2dcubismcore.min.js` (chạy qua Node.js, không cần cài thêm thư viện).

Cách dùng:
  python extract_mesh.py BaseBoy_runtime/BaseBoy.moc3 mesh_baseboy.json
  python extract_mesh.py BaseGirl_runtime/BaseGirl.moc3 mesh_basegirl.json
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CORE_JS = os.path.join(HERE, "..", "buoc4_xem_model", "web_viewer", "libs", "live2dcubismcore.min.js")

_NODE_EXTRACT_JS = r"""
const fs = require("fs");
const vm = require("vm");

const [corePath, mocPath, outPath] = process.argv.slice(2);
const code = fs.readFileSync(corePath, "utf8");
const ctx = {
  console, process, Buffer, WebAssembly, TextDecoder, TextEncoder,
  atob: (s) => Buffer.from(s, "base64").toString("binary"),
  btoa: (s) => Buffer.from(s, "binary").toString("base64"),
  document: {},
  navigator: { userAgent: "node" },
  Uint8Array, Uint16Array, Uint32Array, Int8Array, Int16Array, Int32Array,
  Float32Array, Float64Array, ArrayBuffer, DataView, Math, Date, JSON,
  Object, Array, String, Number, Boolean, Error, TypeError, RangeError,
  setTimeout, clearTimeout, setInterval, clearInterval,
};
ctx.global = ctx;
ctx.window = ctx;
ctx.self = ctx;
vm.createContext(ctx);
const em = vm.runInContext(code, ctx);

const Core = ctx.Live2DCubismCore;
if (!Core || !Core.Moc) {
  throw new Error("Không nạp được Live2DCubismCore từ " + corePath);
}

function runExtract() {
  let buf = fs.readFileSync(mocPath);
  // Tương thích MOC3 v6 (Cubism 5.x) với Cubism 4 Core JS (clamp header version byte 6 -> 5)
  if (buf.length > 4 && buf.slice(0, 4).toString("ascii") === "MOC3" && buf[4] > 5) {
    buf = Buffer.from(buf);
    buf[4] = 5;
  }
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const moc = Core.Moc.fromArrayBuffer(ab);
  if (!moc) {
    throw new Error("Không parse được file MOC3: " + mocPath);
  }
  const model = Core.Model.fromMoc(moc);
  if (!model) {
    moc.release();
    throw new Error("Không tạo được Model từ MOC3: " + mocPath);
  }
  model.update();

  const ci = model.canvasinfo;
  const dr = model.drawables;
  const drawables = [];
  for (let i = 0; i < dr.count; i++) {
    drawables.push({
      id: dr.ids[i],
      tex: dr.textureIndices[i],
      order: dr.renderOrders ? dr.renderOrders[i] : dr.drawOrders[i],
      op: Math.round(dr.opacities[i] * 10000) / 10000,
      pos: Array.from(dr.vertexPositions[i], v => Math.round(v * 10000) / 10000),
      uv: Array.from(dr.vertexUvs[i], v => Math.round(v * 10000) / 10000),
      idx: Array.from(dr.indices[i]),
    });
  }

  const result = {
    canvas: {
      CanvasWidth: ci.CanvasWidth,
      CanvasHeight: ci.CanvasHeight,
      CanvasOriginX: ci.CanvasOriginX,
      CanvasOriginY: ci.CanvasOriginY,
      PixelsPerUnit: ci.PixelsPerUnit,
    },
    drawables,
  };

  fs.writeFileSync(outPath, JSON.stringify(result));
  if (typeof model._release === "function") model._release();
  else if (typeof model.release === "function") model.release();
  if (typeof moc._release === "function") moc._release();
  else if (typeof moc.release === "function") moc.release();
  console.log(`Extracted ${drawables.length} drawables (${ci.CanvasWidth}x${ci.CanvasHeight}) -> ${outPath}`);
}

if (em && typeof em.then === "function") {
  em.then(runExtract);
} else {
  setTimeout(runExtract, 50);
}
"""


def extract(moc_path: str, out_path: str) -> str:
    moc_abs = os.path.abspath(moc_path)
    out_abs = os.path.abspath(out_path)
    core_abs = os.path.abspath(CORE_JS)
    assert os.path.exists(moc_abs), f"Không tìm thấy {moc_abs}"
    assert os.path.exists(core_abs), f"Không tìm thấy {core_abs}"
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(_NODE_EXTRACT_JS)
        js_path = tf.name
    try:
        r = subprocess.run(["node", js_path, core_abs, moc_abs, out_abs], capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"extract_mesh thất bại:\n{r.stderr or r.stdout}")
        print(r.stdout.strip())
    finally:
        if os.path.exists(js_path):
            os.remove(js_path)
    return out_abs


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 3:
        print("Cách dùng: python extract_mesh.py <input.moc3> <output.json>")
        sys.exit(1)
    extract(sys.argv[1], sys.argv[2])
