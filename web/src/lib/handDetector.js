import { HandLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const WASM_BASE =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.17/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

let landmarkerPromise = null;

function getLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = FilesetResolver.forVisionTasks(WASM_BASE).then((fileset) =>
      HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.7,
        minTrackingConfidence: 0.5,
      })
    );
  }
  return landmarkerPromise;
}

/**
 * Detects a hand in the given video frame and returns its landmarks plus a
 * bounding box with 20% padding - mirroring utils/hand_detection.py's
 * get_hand_bbox exactly, so the crop the model sees matches training.
 */
export async function detectHand(videoEl, timestampMs) {
  const landmarker = await getLandmarker();
  const result = landmarker.detectForVideo(videoEl, timestampMs);

  if (!result.landmarks || result.landmarks.length === 0) {
    return { hasHand: false, landmarks: null, bbox: null };
  }

  const landmarks = result.landmarks[0];
  const w = videoEl.videoWidth;
  const h = videoEl.videoHeight;

  const xs = landmarks.map((p) => p.x * w);
  const ys = landmarks.map((p) => p.y * h);
  let xMin = Math.min(...xs);
  let xMax = Math.max(...xs);
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);

  const padX = (xMax - xMin) * 0.2;
  const padY = (yMax - yMin) * 0.2;
  xMin = Math.max(0, xMin - padX);
  yMin = Math.max(0, yMin - padY);
  xMax = Math.min(w, xMax + padX);
  yMax = Math.min(h, yMax + padY);

  return {
    hasHand: true,
    landmarks,
    bbox: { xMin, yMin, xMax, yMax },
  };
}

// 21-point connections for drawing the real detected hand skeleton.
export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];
