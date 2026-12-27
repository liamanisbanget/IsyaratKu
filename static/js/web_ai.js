/* ============================================================================
 * IsyaratKu — Browser-Side Real-Time AI Engine (MediaPipe Tasks Vision + MLP)
 * Menjalankan deteksi 21 titik tangan (hingga 2 tangan) & klasifikasi 32 kelas
 * BISINDO/SIBI 100% langsung di browser (Vercel) tanpa server backend.
 *
 * ATURAN ANTI-FAKE DETECTION:
 * Modul ini 100% memakai bobot neural network nyata dari static/models/web_model.json
 * dan detektor tangan nyata MediaPipe HandLandmarker. Tidak ada prediksi acak/palsu.
 * ============================================================================ */

(() => {
  'use strict';

  const VISION_CDN_BUNDLE =
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';
  const VISION_WASM_DIR =
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
  const HAND_LANDMARKER_MODEL =
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
  const WEB_MODEL_URL = '/static/models/web_model.json?v=2';

  // Persis sama dengan core/detector.py (zero train-serving skew)
  const FINGER_ANGLE_TRIPLETS = [
    [0, 1, 2], [1, 2, 3], [2, 3, 4],
    [0, 5, 6], [5, 6, 7], [6, 7, 8],
    [0, 9, 10], [9, 10, 11], [10, 11, 12],
    [0, 13, 14], [13, 14, 15], [14, 15, 16],
    [0, 17, 18], [17, 18, 19], [18, 19, 20],
  ];

  const FINGER_DIST_PAIRS = [
    [0, 4], [0, 8], [0, 12], [0, 16], [0, 20],
    [4, 8], [4, 12], [4, 16], [4, 20], [8, 12],
  ];

  let compiledModel = null;
  let modelLoadPromise = null;
  let handLandmarker = null;
  let landmarkerInitPromise = null;
  let lastVideoTimestamp = -1;

  function handGeometryFeatures(hand63) {
    let hasSignal = false;
    for (let i = 0; i < 63; i += 1) {
      if (Math.abs(hand63[i]) > 1e-7) {
        hasSignal = true;
        break;
      }
    }
    if (!hasSignal) return new Array(25).fill(0.0);

    const out = [];
    for (let t = 0; t < FINGER_ANGLE_TRIPLETS.length; t += 1) {
      const [a, b, c] = FINGER_ANGLE_TRIPLETS[t];
      const ax = hand63[a * 3], ay = hand63[a * 3 + 1], az = hand63[a * 3 + 2];
      const bx = hand63[b * 3], by = hand63[b * 3 + 1], bz = hand63[b * 3 + 2];
      const cx = hand63[c * 3], cy = hand63[c * 3 + 1], cz = hand63[c * 3 + 2];

      const v1x = ax - bx, v1y = ay - by, v1z = az - bz;
      const v2x = cx - bx, v2y = cy - by, v2z = cz - bz;
      const n1 = Math.hypot(v1x, v1y, v1z);
      const n2 = Math.hypot(v2x, v2y, v2z);
      if (n1 < 1e-6 || n2 < 1e-6) {
        out.push(0.0);
      } else {
        const cosVal = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2);
        out.push(Math.max(-1.0, Math.min(1.0, cosVal)));
      }
    }

    for (let p = 0; p < FINGER_DIST_PAIRS.length; p += 1) {
      const [a, b] = FINGER_DIST_PAIRS[p];
      const dx = hand63[a * 3] - hand63[b * 3];
      const dy = hand63[a * 3 + 1] - hand63[b * 3 + 1];
      out.push(Math.hypot(dx, dy));
    }

    return out;
  }

  function normalizeSingleHand(landmarks) {
    const wrist = landmarks[0];
    const deltas = new Array(21);
    let maxDist = 1e-6;
    for (let i = 0; i < 21; i += 1) {
      const lm = landmarks[i];
      const dx = lm.x - wrist.x;
      const dy = lm.y - wrist.y;
      const dz = (lm.z || 0) - (wrist.z || 0);
      const dist = Math.hypot(dx, dy, dz);
      if (dist > maxDist) maxDist = dist;
      deltas[i] = [dx, dy, dz];
    }

    const coords = new Array(63);
    for (let i = 0; i < 21; i += 1) {
      coords[i * 3] = deltas[i][0] / maxDist;
      coords[i * 3 + 1] = deltas[i][1] / maxDist;
      coords[i * 3 + 2] = deltas[i][2] / maxDist;
    }
    return { coords, maxDist };
  }

  function extractFeatures179(multiHandLandmarks) {
    const ordered = [...multiHandLandmarks].sort((a, b) => a[0].x - b[0].x);
    const h1 = normalizeSingleHand(ordered[0]);
    let hand2Coords;
    let relation;

    if (ordered.length >= 2) {
      const h2 = normalizeSingleHand(ordered[1]);
      hand2Coords = h2.coords;
      const avgScale = Math.max((h1.maxDist + h2.maxDist) * 0.5, 1e-6);
      const w1 = ordered[0][0];
      const w2 = ordered[1][0];
      relation = [
        1.0,
        (w2.x - w1.x) / avgScale,
        (w2.y - w1.y) / avgScale,
      ];
    } else {
      hand2Coords = new Array(63).fill(0.0);
      relation = [0.0, 0.0, 0.0];
    }

    const base129 = h1.coords.concat(hand2Coords, relation);
    const h1Geo = handGeometryFeatures(h1.coords);
    const h2Geo = handGeometryFeatures(hand2Coords);
    return Float32Array.from(base129.concat(h1Geo, h2Geo));
  }

  function compileModelPayload(raw) {
    const mean = Float32Array.from(raw.scaler.mean);
    const scale = Float32Array.from(raw.scaler.scale);
    const layers = raw.layers.map((layer) => {
      const inDim = layer.w.length;
      const outDim = layer.b.length;
      const wFlat = new Float32Array(inDim * outDim);
      for (let i = 0; i < inDim; i += 1) {
        const row = layer.w[i];
        const offset = i * outDim;
        for (let j = 0; j < outDim; j += 1) {
          wFlat[offset + j] = row[j];
        }
      }
      return {
        inDim,
        outDim,
        w: wFlat,
        b: Float32Array.from(layer.b),
        activation: layer.activation,
      };
    });

    return {
      featureDim: raw.feature_dim,
      labels: raw.labels.map(String),
      mean,
      scale,
      layers,
    };
  }

  function predictFromFeatures(features179) {
    if (!compiledModel) return { label: null, confidence: 0.0 };
    const { mean, scale, layers, labels } = compiledModel;

    // 1. StandardScaler
    let cur = new Float32Array(features179.length);
    for (let i = 0; i < features179.length; i += 1) {
      const s = scale[i] || 1.0;
      cur[i] = (features179[i] - mean[i]) / s;
    }

    // 2. Forward pass MLP (ReLU -> ReLU -> Softmax)
    for (let l = 0; l < layers.length; l += 1) {
      const { inDim, outDim, w, b, activation } = layers[l];
      const next = new Float32Array(outDim);
      for (let j = 0; j < outDim; j += 1) {
        next[j] = b[j];
      }
      for (let i = 0; i < inDim; i += 1) {
        const xi = cur[i];
        if (xi === 0) continue;
        const offset = i * outDim;
        for (let j = 0; j < outDim; j += 1) {
          next[j] += xi * w[offset + j];
        }
      }
      if (activation === 'relu') {
        for (let j = 0; j < outDim; j += 1) {
          if (next[j] < 0) next[j] = 0;
        }
      } else if (activation === 'softmax') {
        let maxVal = -Infinity;
        for (let j = 0; j < outDim; j += 1) {
          if (next[j] > maxVal) maxVal = next[j];
        }
        let sumExp = 0;
        for (let j = 0; j < outDim; j += 1) {
          const e = Math.exp(next[j] - maxVal);
          next[j] = e;
          sumExp += e;
        }
        for (let j = 0; j < outDim; j += 1) {
          next[j] = sumExp > 0 ? next[j] / sumExp : 0;
        }
      }
      cur = next;
    }

    let bestIdx = 0;
    let bestProb = cur[0] || 0;
    for (let j = 1; j < cur.length; j += 1) {
      if (cur[j] > bestProb) {
        bestProb = cur[j];
        bestIdx = j;
      }
    }

    return {
      label: labels[bestIdx] || String(bestIdx),
      confidence: Number(bestProb) || 0.0,
    };
  }

  async function loadModel() {
    if (compiledModel) {
      return {
        loaded: true,
        labels: compiledModel.labels,
        featureDim: compiledModel.featureDim,
      };
    }
    if (!modelLoadPromise) {
      modelLoadPromise = (async () => {
        const res = await fetch(WEB_MODEL_URL, { cache: 'force-cache' });
        if (!res.ok) throw new Error(`Gagal memuat model web (${res.status})`);
        const raw = await res.json();
        if (!raw || !Array.isArray(raw.labels) || !Array.isArray(raw.layers)) {
          throw new Error('Format web_model.json tidak valid.');
        }
        compiledModel = compileModelPayload(raw);
        return {
          loaded: true,
          labels: compiledModel.labels,
          featureDim: compiledModel.featureDim,
        };
      })().catch((err) => {
        modelLoadPromise = null;
        throw err;
      });
    }
    return modelLoadPromise;
  }

  async function initHandLandmarker() {
    if (handLandmarker) return handLandmarker;
    if (!landmarkerInitPromise) {
      landmarkerInitPromise = (async () => {
        const visionMod = await import(VISION_CDN_BUNDLE);
        const FilesetResolver = visionMod.FilesetResolver;
        const HandLandmarker = visionMod.HandLandmarker;
        const fileset = await FilesetResolver.forVisionTasks(VISION_WASM_DIR);

        const baseOptions = { modelAssetPath: HAND_LANDMARKER_MODEL };
        const commonOpts = {
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.35,
          minHandPresenceConfidence: 0.35,
          minTrackingConfidence: 0.35,
        };

        try {
          handLandmarker = await HandLandmarker.createFromOptions(fileset, {
            ...commonOpts,
            baseOptions: { ...baseOptions, delegate: 'GPU' },
          });
        } catch {
          // Fallback CPU jika WebGL delegate tidak tersedia di perangkat mobile tertentu
          handLandmarker = await HandLandmarker.createFromOptions(fileset, {
            ...commonOpts,
            baseOptions: { ...baseOptions, delegate: 'CPU' },
          });
        }
        return handLandmarker;
      })().catch((err) => {
        landmarkerInitPromise = null;
        throw err;
      });
    }
    return landmarkerInitPromise;
  }

  function processVideoFrame(videoEl, mode = 'BISINDO', confidenceThreshold = 0.5) {
    if (
      !handLandmarker ||
      !compiledModel ||
      !videoEl ||
      videoEl.readyState < 2 ||
      !videoEl.videoWidth ||
      !videoEl.videoHeight
    ) {
      return null;
    }

    const nowMs = Math.floor(performance.now());
    const ts = nowMs > lastVideoTimestamp ? nowMs : lastVideoTimestamp + 1;
    lastVideoTimestamp = ts;

    const result = handLandmarker.detectForVideo(videoEl, ts);
    const hands = result && Array.isArray(result.landmarks) ? result.landmarks : [];

    if (hands.length === 0) {
      return {
        type: 'result',
        status: 'no_hand_detected',
        model_loaded: true,
        prediction: null,
        confidence: 0.0,
        hands_detected: false,
        hand_count: 0,
        landmarks: [],
        mediapipe_ready: true,
        mode,
      };
    }

    const overlayHands = hands.map((handLms) =>
      handLms.map((lm) => [Math.round(lm.x * 10000) / 10000, Math.round(lm.y * 10000) / 10000])
    );

    const features = extractFeatures179(hands);
    const { label, confidence } = predictFromFeatures(features);

    if (confidence >= confidenceThreshold && label) {
      return {
        type: 'result',
        status: 'detected',
        model_loaded: true,
        prediction: label,
        confidence,
        hands_detected: true,
        hand_count: hands.length,
        landmarks: overlayHands,
        mediapipe_ready: true,
        mode,
      };
    }

    return {
      type: 'result',
      status: 'low_confidence',
      model_loaded: true,
      prediction: null,
      top_prediction: label,
      confidence,
      hands_detected: true,
      hand_count: hands.length,
      landmarks: overlayHands,
      mediapipe_ready: true,
      mode,
    };
  }

  window.IsyaratWebAI = {
    loadModel,
    initHandLandmarker,
    extractFeatures179,
    predictFromFeatures,
    processVideoFrame,
    isModelLoaded: () => Boolean(compiledModel),
    isLandmarkerReady: () => Boolean(handLandmarker),
    getLabels: () => (compiledModel ? compiledModel.labels : []),
  };
})();
