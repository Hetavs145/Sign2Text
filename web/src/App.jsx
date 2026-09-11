import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Camera,
  CameraOff,
  Volume2,
  Copy,
  Check,
  Activity,
  Cpu,
  Keyboard,
  Loader2,
  AlertTriangle,
} from 'lucide-react';
import { detectHand, HAND_CONNECTIONS } from './lib/handDetector';
import { predictSign, preloadModel, ASL_CLASSES } from './lib/aslModel';
import { createTextProcessor } from './lib/textProcessor';

const DISPLAY_CLASSES = ASL_CLASSES.map((c) =>
  c === 'space' ? 'SPACE' : c === 'del' ? 'DELETE' : c === 'nothing' ? 'NOTHING' : c
);

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const textProcessorRef = useRef(createTextProcessor());
  const rafRef = useRef(null);
  const runningRef = useRef(false);

  const [isCameraActive, setIsCameraActive] = useState(false);
  const [modelStatus, setModelStatus] = useState('idle'); // idle | loading | ready | error
  const [modelError, setModelError] = useState('');
  const [prediction, setPrediction] = useState({ label: null, confidence: 0 });
  const [hasHand, setHasHand] = useState(false);
  const [accumulatedText, setAccumulatedText] = useState('');
  const [copied, setCopied] = useState(false);
  const [lastInferenceMs, setLastInferenceMs] = useState(null);

  useEffect(() => {
    setModelStatus('loading');
    preloadModel()
      .then(() => setModelStatus('ready'))
      .catch((err) => {
        console.error(err);
        setModelError((err && (err.message || String(err))) || 'Failed to load the ONNX model.');
        setModelStatus('error');
      });
  }, []);

  const stopLoop = useCallback(() => {
    runningRef.current = false;
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
  }, []);

  const toggleCamera = async () => {
    if (isCameraActive) {
      stopLoop();
      if (videoRef.current?.srcObject) {
        videoRef.current.srcObject.getTracks().forEach((t) => t.stop());
        videoRef.current.srcObject = null;
      }
      setIsCameraActive(false);
      setHasHand(false);
      setPrediction({ label: null, confidence: 0 });
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setIsCameraActive(true);
      runningRef.current = true;
      runLoop();
    } catch (err) {
      console.error('Webcam permission denied or camera not found.', err);
      setModelError('Could not access your camera. Check browser permissions.');
    }
  };

  const runLoop = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || !runningRef.current) return;

    const ctx = canvas.getContext('2d');
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    const tick = async () => {
      if (!runningRef.current || !video.videoWidth) {
        rafRef.current = requestAnimationFrame(tick);
        return;
      }

      const t0 = performance.now();
      const hand = await detectHand(video, performance.now());
      setHasHand(hand.hasHand);

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (hand.hasHand) {
        // Draw the REAL detected landmarks (mirrored to match the
        // horizontally-flipped video the user sees).
        const w = canvas.width;
        const pts = hand.landmarks.map((p) => ({ x: (1 - p.x) * w, y: p.y * canvas.height }));

        ctx.strokeStyle = 'rgba(59, 130, 246, 0.8)';
        ctx.lineWidth = 2.5;
        HAND_CONNECTIONS.forEach(([a, b]) => {
          ctx.beginPath();
          ctx.moveTo(pts[a].x, pts[a].y);
          ctx.lineTo(pts[b].x, pts[b].y);
          ctx.stroke();
        });
        pts.forEach((p, i) => {
          ctx.fillStyle = i === 0 ? '#10B981' : '#3B82F6';
          ctx.beginPath();
          ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
          ctx.fill();
        });

        const bx = canvas.width - hand.bbox.xMax;
        const bw = hand.bbox.xMax - hand.bbox.xMin;
        ctx.strokeStyle = 'rgba(16, 185, 129, 0.7)';
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(bx, hand.bbox.yMin, bw, hand.bbox.yMax - hand.bbox.yMin);
        ctx.setLineDash([]);

        try {
          const result = await predictSign(video, hand.bbox);
          if (result) {
            setPrediction(result);
            textProcessorRef.current.processPrediction(result.label, result.confidence);
            setAccumulatedText(textProcessorRef.current.getState().fullText);
          }
        } catch (err) {
          console.error('Inference error:', err);
        }
      } else {
        setPrediction({ label: null, confidence: 0 });
        textProcessorRef.current.reset();
      }

      setLastInferenceMs(Math.round(performance.now() - t0));
      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
  }, []);

  useEffect(() => stopLoop, [stopLoop]);

  const speakText = () => {
    if (!accumulatedText.trim() || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(accumulatedText));
  };

  const copyToClipboard = () => {
    if (!accumulatedText) return;
    navigator.clipboard.writeText(accumulatedText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleManualInput = (label) => {
    if (label === 'space') {
      setAccumulatedText((prev) => prev + ' ');
    } else if (label === 'del') {
      setAccumulatedText((prev) => prev.slice(0, -1));
    } else if (label !== 'nothing') {
      setAccumulatedText((prev) => prev + label);
    }
  };

  const clearText = () => {
    textProcessorRef.current.clearText();
    setAccumulatedText('');
  };

  return (
    <div className="min-h-screen bg-[#080C16] text-gray-100 font-sans selection:bg-blue-600 selection:text-white">
      <header className="border-b border-white/10 bg-[#0C1222]/90 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-blue-500/10 border border-blue-500/30 flex items-center justify-center text-blue-400">
              <Activity className="w-5 h-5" />
            </div>
            <div>
              <span className="font-bold text-white tracking-tight text-lg">Sign2Text</span>
              <p className="text-xs text-gray-400 font-mono hidden sm:block">
                Real-time ASL recognition - MobileNetV2, running entirely in your browser
              </p>
            </div>
          </div>
          <div className="flex items-center gap-3 text-xs font-mono">
            <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#0F172A] border border-white/5 text-gray-300">
              {modelStatus === 'ready' ? (
                <>
                  <Activity className="w-3.5 h-3.5 text-emerald-400" />
                  <span>{lastInferenceMs != null ? `Inference: ${lastInferenceMs} ms` : 'Model ready'}</span>
                </>
              ) : modelStatus === 'loading' ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Loading model...</span>
                </>
              ) : (
                <>
                  <AlertTriangle className="w-3.5 h-3.5 text-red-400" />
                  <span>Model error</span>
                </>
              )}
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8 space-y-6">
        {modelError && (
          <div className="p-4 rounded-2xl bg-red-950/40 border border-red-800 text-red-300 text-sm font-mono">
            {modelError}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 studio-panel rounded-2xl p-5 flex flex-col">
            <div className="flex items-center justify-between mb-4 text-xs font-mono">
              <span className="text-gray-400 flex items-center gap-2">
                <Camera className="w-4 h-4 text-blue-400" />
                Live Camera - Real MediaPipe Hand Detection
              </span>
              <button
                onClick={toggleCamera}
                disabled={modelStatus !== 'ready'}
                className={`px-3 py-1.5 rounded-lg font-mono text-xs flex items-center gap-1.5 transition-colors border disabled:opacity-40 ${
                  isCameraActive
                    ? 'bg-red-500/10 border-red-500/30 text-red-400 hover:bg-red-500/20'
                    : 'bg-blue-500/10 border-blue-500/30 text-blue-400 hover:bg-blue-500/20'
                }`}
              >
                {isCameraActive ? (<><CameraOff className="w-3.5 h-3.5" /><span>Stop Camera</span></>) : (<><Camera className="w-3.5 h-3.5" /><span>Enable Live Camera</span></>)}
              </button>
            </div>

            <div className="relative aspect-[4/3] rounded-xl overflow-hidden bg-[#050811] border border-white/10 flex items-center justify-center">
              <video ref={videoRef} autoPlay playsInline muted className={`absolute inset-0 w-full h-full object-cover transform -scale-x-100 ${isCameraActive ? 'opacity-100' : 'hidden'}`} />
              <canvas ref={canvasRef} className="absolute inset-0 z-10 w-full h-full block" />

              {!isCameraActive && (
                <p className="text-sm text-gray-500 font-mono z-20">Camera off - enable it to start real recognition</p>
              )}

              {isCameraActive && (
                <div className="absolute top-4 left-4 z-20 flex items-center gap-3 p-3 rounded-xl bg-[#0F172A]/90 backdrop-blur-md border border-white/10 font-mono">
                  <span className="text-3xl font-bold text-white px-3 py-1 rounded-lg bg-blue-600/30 border border-blue-500/40 min-w-[3.5rem] text-center">
                    {prediction.label ? DISPLAY_CLASSES[ASL_CLASSES.indexOf(prediction.label)] : '-'}
                  </span>
                  <div>
                    <span className="text-[11px] text-gray-400 block">{hasHand ? 'Live Prediction' : 'No hand detected'}</span>
                    <span className="text-xs font-semibold text-emerald-400">
                      {hasHand ? `${(prediction.confidence * 100).toFixed(1)}% Confidence` : '-'}
                    </span>
                  </div>
                </div>
              )}
            </div>

            <p className="text-xs text-gray-500 mt-3 font-mono">
              Hold a sign steady for ~1 second to add it to the text buffer (confidence must be above 70%).
            </p>
          </div>

          <div className="lg:col-span-5 space-y-6">
            <div className="studio-panel rounded-2xl p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-white/10 pb-3">
                <span className="text-xs uppercase tracking-widest font-mono text-blue-400 font-bold">Text Buffer & Speech</span>
                <span className="text-xs font-mono text-gray-400">{accumulatedText.length} Characters</span>
              </div>

              <div className="p-4 rounded-xl bg-[#080C16] border border-white/10 min-h-[120px] flex flex-col justify-between">
                <p className="font-mono text-lg text-white tracking-wide break-words">
                  {accumulatedText || <span className="text-gray-600 italic">No gestures accumulated yet...</span>}
                  <span className="inline-block w-2 h-5 bg-blue-500 ml-1 animate-pulse" />
                </p>
                <div className="flex items-center justify-between pt-3 border-t border-white/5 text-xs font-mono text-gray-500">
                  <span>Words: {accumulatedText.trim() ? accumulatedText.trim().split(/\s+/).length : 0}</span>
                  {accumulatedText && <button onClick={clearText} className="text-gray-400 hover:text-red-400 transition-colors">Clear Buffer</button>}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 pt-1 font-mono text-xs">
                <button onClick={speakText} disabled={!accumulatedText.trim()} className="px-4 py-3 rounded-xl bg-blue-600 hover:bg-blue-500 text-white font-semibold transition-all flex items-center justify-center gap-2 shadow-md shadow-blue-600/20 disabled:opacity-40 disabled:cursor-not-allowed">
                  <Volume2 className="w-4 h-4" /><span>Synthesize Voice</span>
                </button>
                <button onClick={copyToClipboard} disabled={!accumulatedText.trim()} className="px-4 py-3 rounded-xl bg-[#0F172A] hover:bg-[#1E293B] border border-white/10 text-gray-200 transition-all flex items-center justify-center gap-2 disabled:opacity-40 disabled:cursor-not-allowed">
                  {copied ? <Check className="w-4 h-4 text-emerald-400" /> : <Copy className="w-4 h-4" />}<span>{copied ? 'Copied' : 'Copy Text'}</span>
                </button>
              </div>
            </div>

            <div className="studio-panel rounded-2xl p-5 space-y-3 font-mono text-xs">
              <span className="text-xs uppercase tracking-widest text-emerald-400 font-bold flex items-center gap-2"><Cpu className="w-4 h-4" />Model Info</span>
              <div className="space-y-2 pt-2 text-xs">
                <div className="flex justify-between p-2.5 rounded-lg bg-[#080C16]"><span className="text-gray-400">Backbone Model</span><span className="text-white font-semibold">MobileNetV2 (transfer learning)</span></div>
                <div className="flex justify-between p-2.5 rounded-lg bg-[#080C16]"><span className="text-gray-400">Input Resolution</span><span className="text-blue-400 font-bold">64 x 64 x 3 RGB</span></div>
                <div className="flex justify-between p-2.5 rounded-lg bg-[#080C16]"><span className="text-gray-400">Output Classes</span><span className="text-emerald-400 font-bold">29 (A-Z, space, delete, nothing)</span></div>
                <div className="flex justify-between p-2.5 rounded-lg bg-[#080C16]"><span className="text-gray-400">Runtime</span><span className="text-white font-semibold">ONNX Runtime Web (WASM), on-device</span></div>
              </div>
            </div>
          </div>
        </div>

        {/* Manual input - a real, separate typing fallback, not a camera simulation */}
        <div className="studio-panel rounded-2xl p-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
            <div>
              <span className="text-xs font-mono uppercase tracking-widest text-blue-400 font-bold flex items-center gap-2">
                <Keyboard className="w-3.5 h-3.5" /> Manual Input (Backup)
              </span>
              <h3 className="text-lg font-bold text-white tracking-tight mt-0.5">Type letters directly</h3>
            </div>
            <span className="text-xs font-mono text-gray-400">For when a camera isn't available</span>
          </div>

          <div className="grid grid-cols-6 sm:grid-cols-8 md:grid-cols-10 lg:grid-cols-15 gap-2 font-mono">
            {ASL_CLASSES.map((cls, idx) => (
              <button
                key={cls}
                type="button"
                onClick={() => handleManualInput(cls)}
                className="p-3 rounded-xl flex flex-col items-center justify-center transition-all border bg-[#080C16] border-white/5 hover:border-white/20 text-gray-300 hover:bg-[#0F172A]"
              >
                <span className="text-base sm:text-lg font-bold">{DISPLAY_CLASSES[idx]}</span>
              </button>
            ))}
          </div>
        </div>
      </main>
    </div>
  );
}
