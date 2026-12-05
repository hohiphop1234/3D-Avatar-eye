
const fs = require("fs");
const vm = require("vm");

const [corePath, mocPath, outPath, paramJson] = process.argv.slice(2);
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
  const P = JSON.parse(paramJson || "{}");
  const pr = model.parameters;
  for (let i = 0; i < pr.count; i++) { if (P[pr.ids[i]] !== undefined) pr.values[i] = P[pr.ids[i]]; }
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
      masks: dr.masks ? Array.from(dr.masks[i]).map(j => dr.ids[j]) : [],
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
    params: Array.from(model.parameters.ids),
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
