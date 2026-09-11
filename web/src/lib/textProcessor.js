// Port of utils/text_processor.py's TextProcessor - same confidence
// threshold and same-prediction hold-duration logic, so a letter only
// commits once it's been held steadily, not on every flickering frame.

export function createTextProcessor({ confidenceThreshold = 0.7, holdDurationMs = 1000 } = {}) {
  let textBuffer = "";
  let currentWord = "";
  let lastPrediction = null;
  let lastConfidence = 0;
  let lastPredictionTime = 0;

  function addToBuffer(prediction) {
    if (prediction === "nothing") return;
    if (prediction === "space") {
      if (currentWord) {
        textBuffer += currentWord + " ";
        currentWord = "";
      }
    } else if (prediction === "del") {
      if (currentWord) {
        currentWord = currentWord.slice(0, -1);
      } else if (textBuffer && textBuffer[textBuffer.length - 1] !== " ") {
        textBuffer = textBuffer.slice(0, -1);
      }
    } else {
      currentWord += prediction;
    }
  }

  return {
    /** Feed a new (label, confidence) reading in from the model. */
    processPrediction(prediction, confidence, now = Date.now()) {
      if (confidence < confidenceThreshold) return;

      if (prediction === lastPrediction) {
        if (now - lastPredictionTime >= holdDurationMs) {
          addToBuffer(prediction);
          lastPredictionTime = now;
        }
      } else {
        lastPrediction = prediction;
        lastConfidence = confidence;
        lastPredictionTime = now;
      }
    },
    reset() {
      lastPrediction = null;
    },
    getState() {
      return {
        lastPrediction,
        lastConfidence,
        currentWord,
        fullText: textBuffer + currentWord,
      };
    },
    clearText() {
      textBuffer = "";
      currentWord = "";
      lastPrediction = null;
      lastConfidence = 0;
      lastPredictionTime = 0;
    },
    clearWord() {
      currentWord = "";
    },
  };
}
