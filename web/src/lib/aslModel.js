import * as ort from "onnxruntime-web";

export const ASL_CLASSES = [
  "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
  "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
  "del", "nothing", "space",
];

const MODEL_URL = "/asl_model.onnx";
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

let sessionPromise = null;

function getSession() {
  if (!sessionPromise) {
    // Single-threaded avoids needing COOP/COEP response headers
    // (SharedArrayBuffer) that most static hosts don't send by default.
    // The matching wasm binary is served from /public (see web/public/ort-wasm-simd.wasm).
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = "/";
    sessionPromise = ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    });
  }
  return sessionPromise;
}

/**
 * Crops the hand region from the video frame, resizes to 64x64, and
 * normalizes with ImageNet mean/std in CHW layout - reproducing
 * utils/hand_detection.py's preprocess_for_model exactly.
 */
function preprocessCrop(videoEl, bbox) {
  const cropW = bbox.xMax - bbox.xMin;
  const cropH = bbox.yMax - bbox.yMin;
  if (cropW <= 0 || cropH <= 0) return null;

  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(videoEl, bbox.xMin, bbox.yMin, cropW, cropH, 0, 0, 64, 64);
  const { data } = ctx.getImageData(0, 0, 64, 64);

  const chw = new Float32Array(3 * 64 * 64);
  const plane = 64 * 64;
  for (let i = 0; i < plane; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    chw[i] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    chw[plane + i] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    chw[plane * 2 + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return chw;
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

/** Runs real inference on the hand crop. Returns null if no valid crop. */
export async function predictSign(videoEl, bbox) {
  const input = preprocessCrop(videoEl, bbox);
  if (!input) return null;

  const session = await getSession();
  const tensor = new ort.Tensor("float32", input, [1, 3, 64, 64]);
  const results = await session.run({ input: tensor });
  const logits = Array.from(results.output.data);
  const probs = softmax(logits);

  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }

  return { label: ASL_CLASSES[bestIdx], confidence: probs[bestIdx] };
}

export function preloadModel() {
  return getSession();
}
